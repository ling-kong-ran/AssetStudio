import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { PLATFORMS, hostPlatform, cacheDir } = require("../../build/platform.cjs");
const { CORE_EXE, createGateway } = require("../../desktop/service.cjs");
const { suggestLibraryPath } = require("../../desktop/library.cjs");

// The frozen backend name must be identical for the build script and the desktop launcher.
assert.equal(CORE_EXE, hostPlatform().exe);
assert.equal(PLATFORMS.win32.exe, "assetstudio-core.exe");
assert.equal(PLATFORMS.darwin.exe, "assetstudio-core");
assert.equal(PLATFORMS.linux.exe, "assetstudio-core");
assert.equal(PLATFORMS.win32.cacheName, "windows-build");
assert.throws(() => hostPlatform("freebsd"), /Unsupported/);
assert.match(cacheDir("/r", "linux").replaceAll("\\", "/"), /\/r\/\.cache\/linux-build$/);

// Packaged builds require an explicit library path (never silently default to %LOCALAPPDATA%).
const envLibrary = process.env.ASSET_STUDIO_DATA_DIR;
try {
  delete process.env.ASSET_STUDIO_DATA_DIR;
  assert.throws(() => createGateway({ root: "/r", resources: "/res" }), /资产库|library/i);
} finally {
  if (envLibrary !== undefined) process.env.ASSET_STUDIO_DATA_DIR = envLibrary;
}
// Suggestion never points to a hidden appdata directory and avoids the Windows system drive when another fixed drive exists.
const winSug = suggestLibraryPath({
  platform: "win32",
  env: { SystemDrive: "C:", USERPROFILE: "C:\\Users\\dev" },
  drives: [
    { deviceId: "C:", driveType: 3, freeBytes: 500e9 },
    { deviceId: "D:", driveType: 3, freeBytes: 200e9 },
  ],
});
assert.equal(winSug.path, "D:\\AssetStudio");
assert.equal(winSug.isSystemDrive, false);

// Merging the per-arch macOS feeds keeps one entry per installer.
const { mergeFeeds } = await import("../../build/merge-update-feeds.mjs");
const arm = { version: "1.2.3", files: [{ url: "A-arm64.zip" }, { url: "A-arm64.dmg" }], path: "A-arm64.zip" };
const x64 = { version: "1.2.3", files: [{ url: "A-x64.zip" }, { url: "A-arm64.zip" }], path: "A-x64.zip" };
assert.deepEqual(mergeFeeds([arm, x64]).files.map((f) => f.url), ["A-arm64.zip", "A-arm64.dmg", "A-x64.zip"]);
assert.throws(() => mergeFeeds([arm, { ...x64, version: "9.9.9" }]), /mismatch/);

// Regression: electron-builder extracts CJS helpers (e.g. icon-tool.js) inside ELECTRON_BUILDER_CACHE;
// buildEnv() must isolate that cache directory from the repo's `"type": "module"`.
const { execFileSync } = await import("node:child_process");
const fs = await import("node:fs");
const path = await import("node:path");
const { buildEnv } = await import("../../build/package.mjs");
const bEnv = buildEnv();
const nested = path.join(bEnv.ELECTRON_BUILDER_CACHE, "_cjs_regression_probe");
fs.mkdirSync(nested, { recursive: true });
const probe = path.join(nested, "icon-tool.js");
try {
  fs.writeFileSync(probe, 'const p = require("node:path"); console.log("CJS_OK:" + p.basename(__filename));');
  const out = execFileSync(process.execPath, [probe], { encoding: "utf8" }).trim();
  assert.equal(out, "CJS_OK:icon-tool.js");
} finally {
  fs.rmSync(nested, { recursive: true, force: true });
}

console.log("PLATFORM_BUILD_TEST_PASSED");
