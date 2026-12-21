import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { DatabaseSync } from "node:sqlite";

const require = createRequire(import.meta.url);
const lib = require("../../desktop/library.cjs");
const i18n = require("../../desktop/i18n.cjs");

i18n.setLocale("en");

const GB = 1024 * 1024 * 1024;
const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "as-lib-loc-test-"));

function makeSqliteDb(filePath) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const db = new DatabaseSync(filePath);
  db.exec("CREATE TABLE items(id TEXT PRIMARY KEY, name TEXT); INSERT INTO items VALUES('1', 'crate');");
  db.close();
}

function makeFakeStatfs(freeBytes) {
  return () => ({ bsize: 4096, bavail: Math.floor(freeBytes / 4096), bfree: Math.floor(freeBytes / 4096) });
}

try {
  // 1. Windows suggestion: picks fixed non-system drive with MOST free space; ignores removable (2) & network (4).
  {
    const sug = lib.suggestLibraryPath({
      platform: "win32",
      env: { SystemDrive: "C:", USERPROFILE: "C:\\Users\\indie" },
      drives: [
        { deviceId: "C:", driveType: 3, freeBytes: 900 * GB },
        { deviceId: "D:", driveType: 3, freeBytes: 120 * GB },
        { deviceId: "E:", driveType: 3, freeBytes: 480 * GB },
        { deviceId: "F:", driveType: 2, freeBytes: 2000 * GB }, // removable USB
        { deviceId: "Z:", driveType: 4, freeBytes: 8000 * GB }, // network NAS
      ],
    });
    assert.equal(sug.path, "E:\\AssetStudio");
    assert.equal(sug.freeBytes, 480 * GB);
    assert.equal(sug.isSystemDrive, false);
  }

  // 2. Windows suggestion: when system drive is the only fixed drive, falls back to %USERPROFILE%\AssetStudio with isSystemDrive=true.
  {
    const sug = lib.suggestLibraryPath({
      platform: "win32",
      env: { SystemDrive: "C:", USERPROFILE: "C:\\Users\\indie" },
      drives: [
        { deviceId: "C:", driveType: 3, freeBytes: 250 * GB },
        { deviceId: "G:", driveType: 2, freeBytes: 1000 * GB },
        { deviceId: "N:", driveType: 4, freeBytes: 4000 * GB },
      ],
    });
    assert.equal(sug.path, "C:\\Users\\indie\\AssetStudio");
    assert.equal(sug.freeBytes, 250 * GB);
    assert.equal(sug.isSystemDrive, true);
  }

  // 3. macOS and Linux suggestions: ~/AssetStudio, never a hidden app-data folder.
  {
    const macSug = lib.suggestLibraryPath({
      platform: "darwin",
      homedir: "/Users/indie",
      fsImpl: { existsSync: () => true, statSync: () => ({ isDirectory: () => true }) },
      statfsImpl: makeFakeStatfs(80 * GB),
    });
    assert.equal(macSug.path, "/Users/indie/AssetStudio");
    assert.equal(macSug.isSystemDrive, false);
    assert.equal(macSug.freeBytes, 80 * GB);

    const linuxSug = lib.suggestLibraryPath({
      platform: "linux",
      homedir: "/home/indie",
      fsImpl: { existsSync: () => true, statSync: () => ({ isDirectory: () => true }) },
      statfsImpl: makeFakeStatfs(40 * GB),
    });
    assert.equal(linuxSug.path, "/home/indie/AssetStudio");
    assert.equal(linuxSug.isSystemDrive, false);
  }

  // 4. Validation cases
  {
    const installDir = path.join(tmpRoot, "app-install");
    const insideInstall = path.join(installDir, "data");
    fs.mkdirSync(installDir, { recursive: true });

    const rInstall = lib.validateLibraryPath(insideInstall, {
      installDir,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rInstall.ok, false);
    assert.equal(rInstall.code, "INSIDE_INSTALL_DIR");

    // Windows refuses paths over 260 characters, and library files sit deep below the folder.
    const rLong = lib.validateLibraryPath("C:\\" + "projects\\".repeat(12), { platform: "win32", statfsImpl: makeFakeStatfs(50 * GB) });
    assert.equal(rLong.ok, false);
    assert.equal(rLong.code, "PATH_TOO_LONG");
    const rLongPosix = lib.validateLibraryPath("/" + "projects/".repeat(12), { platform: "linux", statfsImpl: makeFakeStatfs(50 * GB) });
    assert.notEqual(rLongPosix.code, "PATH_TOO_LONG");

    const filePath = path.join(tmpRoot, "a-file.txt");
    fs.writeFileSync(filePath, "hello");
    const rFile = lib.validateLibraryPath(filePath, { statfsImpl: makeFakeStatfs(50 * GB) });
    assert.equal(rFile.ok, false);
    assert.equal(rFile.code, "NOT_DIRECTORY");

    const nonEmpty = path.join(tmpRoot, "non-empty");
    fs.mkdirSync(nonEmpty, { recursive: true });
    fs.writeFileSync(path.join(nonEmpty, "notes.txt"), "user file");
    const rNonEmpty = lib.validateLibraryPath(nonEmpty, { statfsImpl: makeFakeStatfs(50 * GB) });
    assert.equal(rNonEmpty.ok, false);
    assert.equal(rNonEmpty.code, "NON_EMPTY_DIR");

    // Existing library (has library.json or catalog.sqlite3) is accepted on first launch / locate, rejected as move destination.
    const existingLib = path.join(tmpRoot, "existing-lib");
    lib.ensureLibraryMeta(existingLib);
    const rExistingAllow = lib.validateLibraryPath(existingLib, {
      allowExistingLibrary: true,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rExistingAllow.ok, true);
    assert.equal(rExistingAllow.isExistingLibrary, true);

    const rExistingMove = lib.validateLibraryPath(existingLib, {
      allowExistingLibrary: false,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rExistingMove.ok, false);
    assert.equal(rExistingMove.code, "DEST_NOT_EMPTY");

    // Low disk space (< 5 GB)
    const emptyTarget = path.join(tmpRoot, "empty-ok");
    fs.mkdirSync(emptyTarget, { recursive: true });
    const rLowSpace = lib.validateLibraryPath(emptyTarget, {
      statfsImpl: makeFakeStatfs(2 * GB),
    });
    assert.equal(rLowSpace.ok, false);
    assert.equal(rLowSpace.code, "LOW_DISK_SPACE");

    // Not writable (injected fsImpl)
    const roFs = {
      ...fs,
      writeFileSync() {
        const err = new Error("EACCES");
        err.code = "EACCES";
        throw err;
      },
    };
    const rNotWritable = lib.validateLibraryPath(emptyTarget, {
      fsImpl: roFs,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rNotWritable.ok, false);
    assert.equal(rNotWritable.code, "NOT_WRITABLE");

    // Same / nested path checks for move
    const rSame = lib.validateLibraryPath(existingLib, {
      currentLibraryDir: existingLib,
      allowExistingLibrary: false,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rSame.ok, false);
    assert.equal(rSame.code, "SAME_PATH");

    const rNested = lib.validateLibraryPath(path.join(existingLib, "sub"), {
      currentLibraryDir: existingLib,
      allowExistingLibrary: false,
      statfsImpl: makeFakeStatfs(50 * GB),
    });
    assert.equal(rNested.ok, false);
    assert.equal(rNested.code, "NESTED_PATH");
  }

  // 5. First launch & missing library startup resolution
  {
    const cfg = path.join(tmpRoot, "cfg-startup");
    assert.equal(lib.resolveStartupLibrary({ configDir: cfg }).status, "needs_setup");

    const libDir = path.join(tmpRoot, "lib-startup");
    lib.ensureLibraryMeta(libDir);
    lib.writePointer(cfg, libDir);
    const ready = lib.resolveStartupLibrary({ configDir: cfg });
    assert.equal(ready.status, "ready");
    assert.equal(ready.path, path.resolve(libDir));

    // Delete library folder -> must report missing and NEVER silently recreate it.
    fs.rmSync(libDir, { recursive: true, force: true });
    const missing = lib.resolveStartupLibrary({ configDir: cfg });
    assert.equal(missing.status, "missing");
    assert.equal(missing.path, path.resolve(libDir));
    assert.equal(fs.existsSync(libDir), false);
  }

  // 6. Refusal while tasks are running
  {
    const cfg = path.join(tmpRoot, "cfg-busy");
    const fromDir = path.join(tmpRoot, "lib-busy-from");
    const toDir = path.join(tmpRoot, "lib-busy-to");
    lib.ensureLibraryMeta(fromDir);
    lib.writePointer(cfg, fromDir);
    let stopped = false;
    const res = await lib.moveLibrary({
      fromDir,
      toDir,
      configDir: cfg,
      statfsImpl: makeFakeStatfs(50 * GB),
      getActiveTasks: async () => [{ kind: "production", id: "job-1", label: "Production job · retarget" }],
      stopDaemon: async () => { stopped = true; },
    });
    assert.equal(res.ok, false);
    assert.equal(res.code, "TASKS_RUNNING");
    assert.equal(res.activeTasks.length, 1);
    assert.equal(stopped, false);
    assert.equal(fs.existsSync(fromDir), true);
    assert.equal(fs.existsSync(toDir), false);
  }

  // 7. Move on the same volume (rename path)
  {
    const cfg = path.join(tmpRoot, "cfg-rename");
    const fromDir = path.join(tmpRoot, "lib-rename-a");
    const toDir = path.join(tmpRoot, "lib-rename-b");
    lib.ensureLibraryMeta(fromDir);
    makeSqliteDb(path.join(fromDir, "catalog.sqlite3"));
    fs.mkdirSync(path.join(fromDir, "objects"), { recursive: true });
    fs.writeFileSync(path.join(fromDir, "objects", "mesh.glb"), Buffer.alloc(4096, 7));
    lib.writePointer(cfg, fromDir);

    const events = [];
    const started = [];
    const res = await lib.moveLibrary({
      fromDir,
      toDir,
      configDir: cfg,
      statfsImpl: makeFakeStatfs(50 * GB),
      stopDaemon: async () => { events.push("stop"); },
      startDaemon: async (dir) => { started.push(dir); },
    });
    assert.equal(res.ok, true);
    assert.equal(res.mode, "rename");
    assert.equal(fs.existsSync(fromDir), false);
    assert.equal(fs.existsSync(path.join(toDir, "objects", "mesh.glb")), true);
    assert.equal(lib.readPointer(cfg).path, path.resolve(toDir));
    assert.deepEqual(started, [path.resolve(toDir)]);
    const meta = lib.readLibraryMeta(toDir);
    assert.ok(meta.previousRoots.includes(path.resolve(fromDir)));
  }

  // 8. Move across volumes (forced copy path): verifies count, size, SQLite integrity, progress, non-cancellable delete phase
  {
    const cfg = path.join(tmpRoot, "cfg-copy");
    const fromDir = path.join(tmpRoot, "lib-copy-a");
    const toDir = path.join(tmpRoot, "lib-copy-b");
    lib.ensureLibraryMeta(fromDir);
    makeSqliteDb(path.join(fromDir, "catalog.sqlite3"));
    makeSqliteDb(path.join(fromDir, "production", "motion_docs.db"));
    fs.mkdirSync(path.join(fromDir, "objects"), { recursive: true });
    fs.writeFileSync(path.join(fromDir, "objects", "hero.glb"), Buffer.alloc(65536, 42));
    lib.writePointer(cfg, fromDir);

    const phases = [];
    const started = [];
    const res = await lib.moveLibrary({
      fromDir,
      toDir,
      configDir: cfg,
      forceCrossVolume: true,
      statfsImpl: makeFakeStatfs(50 * GB),
      stopDaemon: async () => {},
      startDaemon: async (dir) => { started.push(dir); },
      onProgress: (ev) => phases.push({ phase: ev.phase, canCancel: ev.canCancel, copiedBytes: ev.copiedBytes, currentFile: ev.currentFile }),
    });
    assert.equal(res.ok, true);
    assert.equal(res.mode, "copy");
    assert.equal(fs.existsSync(fromDir), false);
    assert.equal(fs.existsSync(path.join(toDir, "objects", "hero.glb")), true);
    assert.equal(lib.readPointer(cfg).path, path.resolve(toDir));
    assert.deepEqual(started, [path.resolve(toDir)]);
    assert.ok(lib.readLibraryMeta(toDir).previousRoots.includes(path.resolve(fromDir)));

    assert.ok(phases.some((p) => p.phase === "copying" && p.canCancel === true && p.currentFile.includes("hero.glb")));
    assert.ok(phases.some((p) => p.phase === "verifying"));
    assert.ok(phases.some((p) => p.phase === "deleting" && p.canCancel === false));
    assert.ok(phases.some((p) => p.phase === "starting" && p.canCancel === false));
  }

  // 9. Failure in the middle of copy leaves source intact & in use, pointer unchanged, and removes partial target
  {
    const cfg = path.join(tmpRoot, "cfg-fail");
    const fromDir = path.join(tmpRoot, "lib-fail-a");
    const toDir = path.join(tmpRoot, "lib-fail-b");
    lib.ensureLibraryMeta(fromDir);
    makeSqliteDb(path.join(fromDir, "catalog.sqlite3"));
    fs.mkdirSync(path.join(fromDir, "objects"), { recursive: true });
    fs.writeFileSync(path.join(fromDir, "objects", "a.glb"), Buffer.alloc(2048, 1));
    fs.writeFileSync(path.join(fromDir, "objects", "b.glb"), Buffer.alloc(2048, 2));
    lib.writePointer(cfg, fromDir);

    let count = 0;
    const started = [];
    const res = await lib.moveLibrary({
      fromDir,
      toDir,
      configDir: cfg,
      forceCrossVolume: true,
      statfsImpl: makeFakeStatfs(50 * GB),
      stopDaemon: async () => {},
      startDaemon: async (dir) => { started.push(dir); },
      copyFileImpl: async (src, dest, _item, onChunk) => {
        count++;
        if (count === 2) throw new Error("Simulated disk I/O error mid-copy");
        const buf = fs.readFileSync(src);
        fs.writeFileSync(dest, buf);
        onChunk(buf.length);
      },
    });
    assert.equal(res.ok, false);
    assert.match(res.message, /Simulated disk I\/O error/);
    // Old library intact and restarted; pointer untouched; partial target cleaned up!
    assert.equal(fs.existsSync(path.join(fromDir, "objects", "a.glb")), true);
    assert.equal(fs.existsSync(path.join(fromDir, "objects", "b.glb")), true);
    assert.equal(lib.readPointer(cfg).path, path.resolve(fromDir));
    assert.equal(fs.existsSync(toDir), false);
    assert.deepEqual(started, [path.resolve(fromDir)]);
  }

  // 10. Failure on SQLite integrity check removes partial target and keeps source intact
  {
    const cfg = path.join(tmpRoot, "cfg-bad-sql");
    const fromDir = path.join(tmpRoot, "lib-bad-sql-a");
    const toDir = path.join(tmpRoot, "lib-bad-sql-b");
    lib.ensureLibraryMeta(fromDir);
    fs.writeFileSync(path.join(fromDir, "catalog.sqlite3"), "NOT A VALID SQLITE DATABASE");
    lib.writePointer(cfg, fromDir);

    const started = [];
    const res = await lib.moveLibrary({
      fromDir,
      toDir,
      configDir: cfg,
      forceCrossVolume: true,
      statfsImpl: makeFakeStatfs(50 * GB),
      stopDaemon: async () => {},
      startDaemon: async (dir) => { started.push(dir); },
    });
    assert.equal(res.ok, false);
    assert.equal(fs.existsSync(path.join(fromDir, "catalog.sqlite3")), true);
    assert.equal(lib.readPointer(cfg).path, path.resolve(fromDir));
    assert.equal(fs.existsSync(toDir), false);
    assert.deepEqual(started, [path.resolve(fromDir)]);
  }

  console.log("LIBRARY_LOCATION_NODE_TESTS_PASSED");
} finally {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}
