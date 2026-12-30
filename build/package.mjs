import { mkdirSync, existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";

const { hostPlatform, cacheDir } = createRequire(import.meta.url)("./platform.cjs");

export const DEFAULT_RELEASE_FEED_URL =
  "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download";

export const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
export const host = hostPlatform();
export const cache = cacheDir(root);
export const core = path.join(cache, "backend", "assetstudio-core", host.exe);
export const python = process.env.ASSET_STUDIO_BUILD_PYTHON || path.join(root, ".venv", ...host.python);
export const cloudConfig = path.join(root, "core_daemon", "data", "cloud_public_key.json");
const cloudMarker = path.join(cache, "backend", "cloud-config.json");

export function frozenCloudUrl() {
  try {
    return JSON.parse(readFileSync(cloudMarker, "utf8")).cloudUrl || null;
  } catch {
    return null;
  }
}

export function buildEnv(extra = {}) {
  const tmp = path.join(root, ".cache", "tmp");
  const env = {
    ...process.env,
    TEMP: tmp,
    TMP: tmp,
    TMPDIR: tmp,
    PYTHONUTF8: "1",
    ELECTRON_BUILDER_CACHE: path.join(cache, "builder"),
    ELECTRON_CACHE: path.join(cache, "electron"),
    PYINSTALLER_CONFIG_DIR: path.join(cache, "pyinstaller"),
    PIP_CACHE_DIR: path.join(cache, "pip"),
    MPLCONFIGDIR: path.join(cache, "matplotlib"),
    npm_config_cache: path.join(cache, "npm"),
    ...extra,
  };
  for (const key of [
    "TEMP",
    "ELECTRON_BUILDER_CACHE",
    "ELECTRON_CACHE",
    "PYINSTALLER_CONFIG_DIR",
    "PIP_CACHE_DIR",
    "MPLCONFIGDIR",
    "npm_config_cache",
  ]) {
    mkdirSync(env[key], { recursive: true });
  }
  // Isolate electron-builder's extracted CJS helpers (e.g. icon-tool.js) from the repo's `"type": "module"`.
  writeFileSync(path.join(env.ELECTRON_BUILDER_CACHE, "package.json"), '{"type":"commonjs"}\n');
  return env;
}

export function run(exe, args, env = buildEnv()) {
  const result = spawnSync(exe, args, { cwd: root, env, stdio: "inherit", windowsHide: true });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(path.basename(exe) + " returned " + result.status);
}

// PyInstaller and electron-builder targets only produce host-native output, so each OS/arch
// installer is built on a matching runner.
export function builderTargets() {
  const arch = process.arch;
  if (host.id === "win") {
    if (arch !== "x64") throw Error("Windows installers currently target x64 only.");
    return ["--win", "nsis", "--x64"];
  }
  if (host.id === "mac") {
    if (arch !== "x64" && arch !== "arm64") throw Error("Unsupported macOS CPU architecture: " + arch);
    return ["--mac", "dmg", "zip", "--" + arch];
  }
  // mediapipe 0.10.21 publishes no Linux aarch64 wheel, so the frozen backend targets x64.
  if (arch !== "x64") throw Error("Linux installers currently target x64 only.");
  return ["--linux", "AppImage", "deb", "--x64"];
}

export function freezeCore() {
  if (!existsSync(python)) {
    throw Error(
      "Python 3.11 environment with build/requirements.txt is required (.venv or ASSET_STUDIO_BUILD_PYTHON): " +
        python,
    );
  }
  // Regenerate cloud_public_key.json from ASSET_STUDIO_CLOUD_URL / ASSET_STUDIO_LICENCE_KEYS
  // (GitHub repository variables in Release workflow) before every freeze so stale local config never leaks.
  rmSync(cloudConfig, { force: true });
  run(python, ["scripts/write_cloud_client_config.py", "--from-env", "--out", cloudConfig]);
  const cloudUrl = existsSync(cloudConfig) ? JSON.parse(readFileSync(cloudConfig, "utf8")).cloudUrl : null;
  if (cloudUrl) {
    run(python, ["scripts/sync_published_skills_for_build.py", "--config", cloudConfig]);
  } else {
    rmSync(path.join(root, ".cache", "published-presets"), { recursive: true, force: true });
  }
  // Let this Python driver supply its own Chromium. Keep installers and unrelated user
  // browser revisions out of the freezer's input.
  const renderer = buildEnv({ PLAYWRIGHT_BROWSERS_PATH: path.join(cache, "renderer") });
  run(python, ["-m", "playwright", "install", "chromium", "--no-shell"], renderer);
  run(python, [
    "-m",
    "PyInstaller",
    "--noconfirm",
    "--distpath",
    path.join(cache, "backend"),
    "--workpath",
    path.join(cache, "analysis"),
    "build/core.spec",
  ], renderer);
  run(core, ["--self-test"], buildEnv({ PLAYWRIGHT_BROWSERS_PATH: "0" }));
  writeFileSync(cloudMarker, JSON.stringify({ cloudUrl }));
}

export function packageApp(version, outDir, testBuild = false) {
  if (!existsSync(core)) throw Error("Run `npm run package:core` first.");
  if (!/^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$/.test(version)) throw Error("Invalid release version: " + version);
  const cloudUrl = frozenCloudUrl();
  if (!testBuild && process.env.ASSET_STUDIO_REQUIRE_CLOUD === "1" && !cloudUrl) {
    throw Error(
      "ASSET_STUDIO_REQUIRE_CLOUD=1 but ASSET_STUDIO_CLOUD_URL was not configured during package:core.",
    );
  }
  if (cloudUrl) {
    console.log("Packaged client cloud account service:", cloudUrl);
  } else {
    console.warn("Building standalone local-only client installer (ASSET_STUDIO_CLOUD_URL not set).");
  }
  const rawChannel = process.env.ASSET_STUDIO_RELEASE_FEED_URL;
  const channel = (rawChannel === undefined ? DEFAULT_RELEASE_FEED_URL : rawChannel).trim();
  if (channel) {
    const parsed = new URL(channel);
    if (parsed.protocol !== "https:" || parsed.username || parsed.password || parsed.search || parsed.hash) {
      throw Error("Release update feed URL must be a clean HTTPS directory URL.");
    }
  }
  // macOS Squirrel updates only apply to signed builds; desktop/updates.cjs reads this marker.
  const signed = host.id === "mac" && Boolean(process.env.CSC_LINK || process.env.CSC_NAME);
  writeFileSync(
    path.join(cache, "update-channel.json"),
    JSON.stringify({ url: channel || null, ...(signed ? { signed: true } : {}) }),
  );
  const env = buildEnv({
    ASSET_STUDIO_BUILD_VERSION: version,
    ASSET_STUDIO_LITE: existsSync(path.join(path.dirname(core), "_internal", "chromium-lite.json")) ? "1" : "0",
    ASSET_STUDIO_BUILD_OUTPUT: outDir,
    ASSET_STUDIO_TEST_INSTALLER: testBuild ? "1" : "0",
    ASSET_STUDIO_RELEASE_FEED_URL: channel,
  });
  run(
    process.execPath,
    [
      "node_modules/electron-builder/cli.js",
      ...builderTargets(),
      "--publish",
      "never",
      "--config",
      "build/electron-builder.cjs",
    ],
    env,
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const mode = process.argv[2] || "release";
  if (!["backend", "installer", "release"].includes(mode)) throw Error("Unknown build mode");
  const expected = process.argv[3];
  if (expected && expected !== host.id) {
    throw Error(`This command must run on a ${expected} host (current host: ${host.id}).`);
  }
  if (mode !== "installer") freezeCore();
  if (mode !== "backend") {
    run(process.execPath, ["node_modules/typescript/bin/tsc", "--noEmit"]);
    run(process.execPath, ["node_modules/vite/bin/vite.js", "build"]);
    const { version } = JSON.parse(readFileSync(path.join(root, "package.json"), "utf8"));
    packageApp(version, path.join(root, "release"));
  }
}
