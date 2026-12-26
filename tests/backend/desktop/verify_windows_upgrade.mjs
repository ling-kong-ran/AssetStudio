/**
 * Real two-version Windows NSIS auto-update E2E verification.
 *
 * Builds isolated test installers (0.1.0 and 0.1.1) with appId
 * "studio.openasset.upgrade-fixture", installs 0.1.0, seeds a real user
 * GLB asset in an isolated data dir, serves 0.1.1 + latest.yml on 127.0.0.1,
 * launches the installed 0.1.0 Electron app with ASSET_STUDIO_TEST_UPDATE=1,
 * verifies electron-updater downloads and applies 0.1.1 on quit/install,
 * confirms installed package.json is now 0.1.1 AND the seeded user asset &
 * SQLite catalog survived intact, then cleanly uninstalls the test fixture.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { spawn, spawnSync } from "node:child_process";
import { packageApp, root } from "../../../build/package.mjs";

const workDir = path.join(root, ".cache", "tmp", "upgrade-e2e");
const v010Dir = path.join(workDir, "dist-0.1.0");
const v011Dir = path.join(workDir, "dist-0.1.1");
const userDataDir = path.join(workDir, "user-data");
const coreDataDir = path.join(workDir, "core-data");
const installRoot = path.join(workDir, "asset-studio");
const installedExe = path.join(installRoot, "AssetStudioUpgradeTest.exe");
const uninstallerExe = path.join(installRoot, "Uninstall AssetStudioUpgradeTest.exe");

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

function readInstalledVersion() {
  const asarPath = path.join(installRoot, "resources", "app.asar");
  if (!fs.existsSync(asarPath)) return null;
  const buf = fs.readFileSync(asarPath);
  const headerSize = buf.readUInt32LE(12);
  const header = JSON.parse(buf.subarray(16, 16 + headerSize).toString("utf8"));
  const pkgEntry = header?.files?.["package.json"];
  if (!pkgEntry) return null;
  const dataOffset = 8 + buf.readUInt32LE(4) + Number(pkgEntry.offset);
  const pkg = JSON.parse(buf.subarray(dataOffset, dataOffset + Number(pkgEntry.size)).toString("utf8"));
  return pkg.version ?? null;
}

function killApp() {
  spawnSync("taskkill.exe", ["/F", "/T", "/IM", path.basename(installedExe)], {
    stdio: "ignore",
    windowsHide: true,
  });
}

function uninstallIfPresent() {
  killApp();
  if (fs.existsSync(uninstallerExe)) {
    spawnSync(uninstallerExe, ["/S"], { stdio: "ignore", windowsHide: true, timeout: 60_000 });
  }
}

async function main() {
  uninstallIfPresent();
  fs.rmSync(workDir, { recursive: true, force: true });
  fs.mkdirSync(v010Dir, { recursive: true });
  fs.mkdirSync(v011Dir, { recursive: true });
  fs.mkdirSync(coreDataDir, { recursive: true });

  console.log("[1/5] Building isolated NSIS test installers 0.1.0 and 0.1.1...");
  packageApp("0.1.0", v010Dir, true);
  packageApp("0.1.1", v011Dir, true);

  const setup010 = path.join(v010Dir, "AssetStudio-0.1.0-x64-Setup.exe");
  const setup011 = path.join(v011Dir, "AssetStudio-0.1.1-x64-Setup.exe");
  const latestYml = path.join(v011Dir, "latest.yml");
  assert.ok(fs.existsSync(setup010), "Missing 0.1.0 test installer");
  assert.ok(fs.existsSync(setup011), "Missing 0.1.1 test installer");
  assert.ok(fs.existsSync(latestYml), "Missing 0.1.1 latest.yml");

  // Serve v0.1.1 feed over loopback HTTP
  const hits = [];
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || "/").split("?")[0].replace(/^\/+/, ""));
    hits.push(clean);
    const target = path.join(v011Dir, path.basename(clean));
    if (!clean || !fs.existsSync(target) || !fs.statSync(target).isFile()) {
      res.writeHead(404);
      res.end("not found");
      return;
    }
    const stat = fs.statSync(target);
    res.writeHead(200, { "Content-Length": stat.size });
    fs.createReadStream(target).pipe(res);
  });

  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const feedUrl = `http://127.0.0.1:${port}`;
  console.log(`[2/5] Local update feed listening at ${feedUrl}`);

  try {
    console.log("[3/5] Installing 0.1.0 silently...");
    // NSIS requires an unquoted /D= path as its final argument.
    const inst = spawnSync(setup010, ["/S", `/D=${installRoot}`], {
      stdio: "inherit", windowsHide: true, windowsVerbatimArguments: true, timeout: 120_000,
    });
    assert.equal(inst.status, 0, "0.1.0 installer failed");
    assert.ok(fs.existsSync(installedExe), "Installed 0.1.0 exe missing");
    assert.equal(readInstalledVersion(), "0.1.0", "Expected installed version 0.1.0");

    // Seed a real user asset in coreDataDir via Python Store
    const seedRes = spawnSync(
      path.join(root, ".venv", "Scripts", "python.exe"),
      [
        "-c",
        `import sys; sys.path.insert(0, r'${root}'); from pathlib import Path; from core_daemon.store import Store; from tests.backend.helpers.glb_fixture import sample_glb; p = Path(r'${workDir}') / 'seed.glb'; p.write_bytes(sample_glb()); s = Store(Path(r'${coreDataDir}')); a = s.import_path(p, 'local', name='upgrade-keeper.glb'); print(a['id'])`,
      ],
      { encoding: "utf8", windowsHide: true },
    );
    assert.equal(seedRes.status, 0, seedRes.stderr);
    const seededId = seedRes.stdout.trim();
    assert.ok(seededId.startsWith("glb-"), "Seeded asset ID invalid: " + seededId);
    console.log(`[4/5] Seeded user asset ${seededId}; launching 0.1.0 to auto-download 0.1.1...`);

    const child = spawn(installedExe, [`--user-data-dir=${userDataDir}`], {
      env: {
        ...process.env,
        ASSET_STUDIO_TEST_UPDATE: "1",
        ASSET_STUDIO_TEST_UPDATE_AUTO_INSTALL: "1",
        ASSET_STUDIO_UPDATE_URL: feedUrl,
        ASSET_STUDIO_DATA_DIR: coreDataDir,
        TEMP: path.join(root, ".cache", "tmp"),
        TMP: path.join(root, ".cache", "tmp"),
      },
      stdio: "ignore",
      windowsHide: true,
    });

    // Wait until latest.yml AND 0.1.1 Setup.exe have been fetched, verified, and auto-installed by electron-updater
    const upgradeDeadline = Date.now() + 180_000;
    let upgradedVersion = readInstalledVersion();
    while (Date.now() < upgradeDeadline && upgradedVersion !== "0.1.1") {
      await sleep(1000);
      upgradedVersion = readInstalledVersion();
    }
    console.log("  Updater fetched:", hits);
    assert.ok(hits.some((h) => h.endsWith("latest.yml")), "Updater never fetched latest.yml");
    assert.equal(upgradedVersion, "0.1.1", `Expected upgrade to 0.1.1, got ${upgradedVersion}`);
    child.kill();
    console.log("[5/5] Upgraded successfully to version:", upgradedVersion);

    // Verify seeded user asset survived intact!
    const verifyRes = spawnSync(
      path.join(root, ".venv", "Scripts", "python.exe"),
      [
        "-c",
        `import sys; sys.path.insert(0, r'${root}'); from pathlib import Path; from core_daemon.store import Store; s = Store(Path(r'${coreDataDir}')); p = s.asset_path('${seededId}'); assert p.is_file(); print('PRESERVED', s.asset('${seededId}')['name'])`,
      ],
      { encoding: "utf8", windowsHide: true },
    );
    assert.equal(verifyRes.status, 0, verifyRes.stderr);
    assert.ok(verifyRes.stdout.includes("PRESERVED upgrade-keeper.glb"));
    console.log("WINDOWS_TWO_VERSION_AUTO_UPDATE_E2E_PASSED:", verifyRes.stdout.trim());
  } finally {
    server.close();
    uninstallIfPresent();
    fs.rmSync(workDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error("UPGRADE_E2E_FAILED:", err);
  process.exit(1);
});
