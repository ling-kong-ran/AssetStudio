import "../../test-temp.mjs";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { DatabaseSync } from "node:sqlite";

const require = createRequire(import.meta.url);
const lib = require("../../../desktop/library.cjs");
const i18n = require("../../../desktop/i18n.cjs");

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

/** One folder with a pointer to it, moved by `move`; the daemon only notes where it was started. */
function library(name, files = {}) {
  const from = path.join(tmpRoot, `${name}-from`);
  const to = path.join(tmpRoot, `${name}-to`);
  const configDir = path.join(tmpRoot, `${name}-cfg`);
  lib.ensureLibraryMeta(from);
  for (const [file, size] of Object.entries(files)) {
    fs.mkdirSync(path.dirname(path.join(from, file)), { recursive: true });
    fs.writeFileSync(path.join(from, file), Buffer.alloc(size, 7));
  }
  lib.writePointer(configDir, from);
  const started = [];
  const move = (options = {}) => lib.moveLibrary({
    fromDir: from,
    toDir: to,
    configDir,
    statfsImpl: makeFakeStatfs(50 * GB),
    stopDaemon: async () => {},
    startDaemon: async (dir) => { started.push(dir); },
    ...options,
  });
  const inUse = () => lib.readPointer(configDir).path;
  return { from, to, move, started, inUse };
}

try {
  // Windows: the fixed drive with the most free space that is not the system drive; removable (2) and network (4) drives do not count.
  {
    const windows = (...drives) => lib.suggestLibraryPath({
      platform: "win32",
      env: { SystemDrive: "C:", USERPROFILE: "C:\\Users\\indie" },
      drives: drives.map(([deviceId, driveType, free]) => ({ deviceId, driveType, freeBytes: free * GB })),
    });
    assert.deepEqual(
      windows(["C:", 3, 900], ["D:", 3, 120], ["E:", 3, 480], ["F:", 2, 2000], ["Z:", 4, 8000]),
      { path: "E:\\AssetStudio", freeBytes: 480 * GB, isSystemDrive: false },
    );
    assert.deepEqual(
      windows(["C:", 3, 250], ["G:", 2, 1000], ["N:", 4, 4000]),
      { path: "C:\\Users\\indie\\AssetStudio", freeBytes: 250 * GB, isSystemDrive: true },
    );
  }

  // macOS and Linux: ~/AssetStudio, never a hidden app-data folder.
  for (const [platform, homedir] of [["darwin", "/Users/indie"], ["linux", "/home/indie"]]) {
    const suggested = lib.suggestLibraryPath({
      platform,
      homedir,
      fsImpl: { existsSync: () => true, statSync: () => ({ isDirectory: () => true }) },
      statfsImpl: makeFakeStatfs(80 * GB),
    });
    assert.deepEqual(suggested, { path: `${homedir}/AssetStudio`, freeBytes: 80 * GB, isSystemDrive: false }, platform);
  }

  // Which folders are accepted
  {
    const at = (...names) => path.join(tmpRoot, ...names);
    const existing = at("existing-lib");
    lib.ensureLibraryMeta(existing);
    fs.mkdirSync(at("app-install"));
    fs.mkdirSync(at("empty"));
    fs.mkdirSync(at("non-empty"));
    fs.writeFileSync(at("a-file.txt"), "hello");
    fs.writeFileSync(at("non-empty", "notes.txt"), "user file");
    const readOnly = { ...fs, writeFileSync() { throw Object.assign(new Error("EACCES"), { code: "EACCES" }); } };
    const move = { currentLibraryDir: existing, allowExistingLibrary: false };
    for (const [code, folder, options] of [
      ["INSIDE_INSTALL_DIR", at("app-install", "data"), { installDir: at("app-install") }],
      // Windows refuses paths over 260 characters, and library files sit deep below the folder.
      ["PATH_TOO_LONG", "C:\\" + "projects\\".repeat(12), { platform: "win32" }],
      ["NOT_DIRECTORY", at("a-file.txt")],
      ["NON_EMPTY_DIR", at("non-empty")],
      ["DEST_NOT_EMPTY", existing, { allowExistingLibrary: false }],
      ["LOW_DISK_SPACE", at("empty"), { statfsImpl: makeFakeStatfs(2 * GB) }],
      ["NOT_WRITABLE", at("empty"), { fsImpl: readOnly }],
      ["SAME_PATH", existing, move],
      ["NESTED_PATH", path.join(existing, "sub"), move],
    ]) {
      const refused = lib.validateLibraryPath(folder, { statfsImpl: makeFakeStatfs(50 * GB), ...options });
      assert.deepEqual([refused.ok, refused.code], [false, code]);
    }
    const onLinux = lib.validateLibraryPath("/" + "projects/".repeat(12), { platform: "linux", statfsImpl: makeFakeStatfs(50 * GB) });
    assert.notEqual(onLinux.code, "PATH_TOO_LONG");
    // On the first launch an existing library is opened.
    const opened = lib.validateLibraryPath(existing, { allowExistingLibrary: true, statfsImpl: makeFakeStatfs(50 * GB) });
    assert.deepEqual([opened.ok, opened.isExistingLibrary], [true, true]);
  }

  // Startup: nothing chosen yet, the chosen folder, and a folder that is gone, which is reported and never silently made again.
  {
    const configDir = path.join(tmpRoot, "cfg-startup");
    assert.equal(lib.resolveStartupLibrary({ configDir }).status, "needs_setup");
    const folder = path.join(tmpRoot, "lib-startup");
    lib.ensureLibraryMeta(folder);
    lib.writePointer(configDir, folder);
    const ready = lib.resolveStartupLibrary({ configDir });
    assert.deepEqual([ready.status, ready.path], ["ready", path.resolve(folder)]);
    fs.rmSync(folder, { recursive: true, force: true });
    const missing = lib.resolveStartupLibrary({ configDir });
    assert.deepEqual([missing.status, missing.path], ["missing", path.resolve(folder)]);
    assert.equal(fs.existsSync(folder), false);
  }

  // A damaged pointer or library file is named; it does not look like a first start or an empty folder.
  {
    const names = (file) => (error) => error.message.includes(file) && error.cause instanceof SyntaxError;
    const configDir = path.join(tmpRoot, "cfg-damaged");
    const pointer = lib.pointerPath(configDir);
    fs.mkdirSync(configDir);
    fs.writeFileSync(pointer, "{corrupt");
    assert.throws(() => lib.readPointer(configDir), names(pointer));
    const start = lib.resolveStartupLibrary({ configDir });
    assert.deepEqual([start.status, start.path, start.error.includes(pointer)], ["missing", null, true]);

    const folder = path.join(tmpRoot, "lib-damaged");
    fs.mkdirSync(folder);
    fs.writeFileSync(path.join(folder, lib.LIBRARY_META_FILE), "{corrupt");
    assert.throws(() => lib.readLibraryMeta(folder), names(lib.LIBRARY_META_FILE));
    assert.throws(() => lib.isExistingLibrary(folder), names(lib.LIBRARY_META_FILE));
  }

  // Refused while tasks are running
  {
    const busy = library("busy");
    let stopped = false;
    const res = await busy.move({
      getActiveTasks: async () => [{ kind: "production", id: "job-1", label: "Production job · retarget" }],
      stopDaemon: async () => { stopped = true; },
    });
    assert.deepEqual([res.ok, res.code, res.activeTasks.length], [false, "TASKS_RUNNING", 1]);
    assert.deepEqual([stopped, fs.existsSync(busy.from), fs.existsSync(busy.to)], [false, true, false]);
  }

  // A move within a volume is a rename, one to another volume a checked copy.
  for (const mode of ["rename", "copy"]) {
    const moved = library(mode, { "objects/hero.glb": 65536 });
    makeSqliteDb(path.join(moved.from, "catalog.sqlite3"));
    makeSqliteDb(path.join(moved.from, "production", "motion_docs.db"));
    const phases = [];
    let stops = 0;
    const res = await moved.move({
      forceCrossVolume: mode === "copy",
      stopDaemon: async () => { stops += 1; },
      onProgress: (event) => phases.push({ ...event }),
    });
    assert.deepEqual([res.ok, res.mode, stops], [true, mode, 1]);
    assert.equal(fs.existsSync(moved.from), false, mode);
    assert.equal(fs.readFileSync(path.join(moved.to, "objects", "hero.glb")).length, 65536, mode);
    assert.deepEqual([moved.inUse(), moved.started], [path.resolve(moved.to), [path.resolve(moved.to)]], mode);
    assert.ok(lib.readLibraryMeta(moved.to).previousRoots.includes(path.resolve(moved.from)), mode);
    if (mode === "copy") {
      const seen = (phase, test = () => true) => phases.some((event) => event.phase === phase && test(event));
      assert.ok(seen("copying", (event) => event.canCancel === true && event.currentFile.includes("hero.glb")));
      assert.ok(seen("verifying"));
      assert.ok(seen("deleting", (event) => event.canCancel === false) && seen("starting", (event) => event.canCancel === false));
    }
  }

  // A copy that fails, on the way or in the final check, or is cancelled leaves the old library in use and nothing at the new place.
  {
    let copied = 0, asked = 0;
    const halfWay = async (src, dest, _item, onChunk) => {
      copied += 1;
      if (copied === 2) throw new Error("Simulated disk I/O error mid-copy");
      const bytes = fs.readFileSync(src);
      fs.writeFileSync(dest, bytes);
      onChunk(bytes.length);
    };
    for (const [name, files, options, message] of [
      ["fail", { "objects/a.glb": 2048, "objects/b.glb": 2048 }, { copyFileImpl: halfWay }, /Simulated disk I\/O error/],
      ["bad-sql", { "catalog.sqlite3": 27 }, {}, /file is not a database/],
      ["cancelled", { "objects/a.glb": 2048 }, { isCancelled: () => ++asked > 1 }, /cancel/i],
    ]) {
      const kept = library(name, files);
      const res = await kept.move({ forceCrossVolume: true, ...options });
      assert.equal(res.ok, false, name);
      assert.match(res.message, message, name);
      for (const file of Object.keys(files)) assert.ok(fs.existsSync(path.join(kept.from, file)), file);
      assert.equal(fs.existsSync(kept.to), false, name);
      assert.deepEqual([kept.inUse(), kept.started], [path.resolve(kept.from), [path.resolve(kept.from)]], name);
    }

    // The daemon does not come back on the old library either: the result and the last event say that as well.
    const events = [];
    const stuck = await library("stuck", { "catalog.sqlite3": 27 }).move({
      forceCrossVolume: true,
      startDaemon: async () => { throw new Error("daemon failed to restart"); },
      onProgress: (event) => events.push({ ...event }),
    });
    assert.deepEqual([stuck.ok, stuck.restartError], [false, "daemon failed to restart"]);
    assert.match(stuck.message, /daemon failed to restart/);
    assert.equal(events.findLast((event) => event.phase === "error")?.restartError, "daemon failed to restart");
  }

  console.log("LIBRARY_LOCATION_NODE_TESTS_PASSED");
} finally {
  fs.rmSync(tmpRoot, { recursive: true, force: true });
}
