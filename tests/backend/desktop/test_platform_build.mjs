import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { PLATFORMS, hostPlatform, cacheDir } = require("../../../build/platform.cjs");
const { CORE_EXE, createGateway } = require("../../../desktop/service.cjs");
const builder = require("../../../build/electron-builder.cjs");
const manifest = require("../../../package.json");

// Vite has already bundled these renderer packages. Only desktop runtime modules need a second copy.
assert.deepEqual(builder.electronLanguages, require("../../../desktop/i18n.cjs").LOCALES);
assert.ok(manifest.dependencies["electron-updater"]);
for (const name of ["@types/qrcode", "lucide-react", "qrcode", "react", "react-dom", "three"]) {
  assert.ok(manifest.devDependencies[name]);
  assert.equal(manifest.dependencies[name], undefined);
}

// Full and Lite must not overwrite each other's installers or update metadata.
const previousEdition = process.env.ASSET_STUDIO_LITE;
try {
  const config = require.resolve("../../../build/electron-builder.cjs");
  function edition(value) {
    process.env.ASSET_STUDIO_LITE = value;
    delete require.cache[config];
    return require(config);
  }
  const full = edition("0"), lite = edition("1");
  assert.notEqual(full.artifactName, lite.artifactName);
  assert.notEqual(full.nsis.artifactName, lite.nsis.artifactName);
  assert.equal(full.publish.channel, undefined);
  assert.equal(lite.publish.channel, "lite");
  assert.equal(full.appId, lite.appId);
  delete require.cache[config];
} finally {
  if (previousEdition === undefined) delete process.env.ASSET_STUDIO_LITE;
  else process.env.ASSET_STUDIO_LITE = previousEdition;
}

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

// Merging the per-arch macOS feeds keeps one entry per installer.
const { mergeFeeds } = await import("../../../build/merge-update-feeds.mjs");
const arm = { version: "1.2.3", files: [{ url: "A-arm64.zip" }, { url: "A-arm64.dmg" }], path: "A-arm64.zip" };
const x64 = { version: "1.2.3", files: [{ url: "A-x64.zip" }, { url: "A-arm64.zip" }], path: "A-x64.zip" };
assert.deepEqual(mergeFeeds([arm, x64]).files.map((f) => f.url), ["A-arm64.zip", "A-arm64.dmg", "A-x64.zip"]);
assert.throws(() => mergeFeeds([arm, { ...x64, version: "9.9.9" }]), /mismatch/);

// Regression: electron-builder extracts CJS helpers (e.g. icon-tool.js) inside ELECTRON_BUILDER_CACHE;
// buildEnv() must isolate that cache directory from the repo's `"type": "module"`.
const { execFileSync } = await import("node:child_process");
const fs = await import("node:fs");
const path = await import("node:path");
const { buildEnv } = await import("../../../build/package.mjs");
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
