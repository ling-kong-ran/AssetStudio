import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { createUpdates } = require("../../desktop/updates.cjs");

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "assetstudio-updates-test-"));

try {
  // 1. Development mode check & URL validation
  const devApp = { isPackaged: false, getVersion: () => "0.1.0", getPath: () => tmpDir };
  const devUpd = createUpdates({ app: devApp, configDir: tmpDir });
  assert.equal(devUpd.getState().status, "development");
  assert.equal(devUpd.getState().supported, false);

  assert.throws(() => devUpd.configure("http://example.com/feed"), /HTTPS/);
  assert.throws(() => devUpd.configure("https://user:pass@example.com/feed"), /credentials/);
  assert.throws(() => devUpd.configure("https://example.com/feed?token=1"), /query/);

  const saved = devUpd.configure("https://releases.example.com/assetstudio/");
  assert.equal(saved.url, "https://releases.example.com/assetstudio");
  devUpd.dispose();

  // 2. Persisted channel reload
  const reloaded = createUpdates({ app: devApp, configDir: tmpDir });
  assert.equal(reloaded.getState().url, "https://releases.example.com/assetstudio");
  reloaded.configure(null);
  assert.equal(reloaded.getState().url, null);
  reloaded.dispose();

  // 3. Local test update feed allowed when ASSET_STUDIO_TEST_UPDATE=1
  process.env.ASSET_STUDIO_TEST_UPDATE = "1";
  const localUpd = createUpdates({ app: devApp, configDir: tmpDir });
  const localState = localUpd.configure("http://127.0.0.1:19999/feed/");
  assert.equal(localState.url, "http://127.0.0.1:19999/feed");
  delete process.env.ASSET_STUDIO_TEST_UPDATE;
  // Without ASSET_STUDIO_TEST_UPDATE=1, loading the persisted http:// URL must fail rather than silently dropping it.
  assert.throws(() => createUpdates({ app: devApp, configDir: tmpDir }), /HTTPS/);
  localUpd.configure(null);
  localUpd.dispose();

  // 4. GitHub Releases generic feed URL validation & bundled update-channel.json autoload
  const ghFeed = "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download/";
  const ghUpd = createUpdates({ app: devApp, configDir: tmpDir });
  assert.equal(ghUpd.configure(ghFeed).url, "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download");
  ghUpd.configure(null);
  ghUpd.dispose();

  const fakeRes = fs.mkdtempSync(path.join(os.tmpdir(), "assetstudio-res-"));
  const origRes = process.resourcesPath;
  try {
    fs.writeFileSync(
      path.join(fakeRes, "update-channel.json"),
      JSON.stringify({ url: "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download", signed: true }),
    );
    Object.defineProperty(process, "resourcesPath", { value: fakeRes, configurable: true });
    const bundledUpd = createUpdates({ app: devApp, configDir: tmpDir });
    assert.equal(bundledUpd.getState().url, "https://github.com/ling-kong-ran/AssetStudio/releases/latest/download");
    bundledUpd.dispose();
  } finally {
    Object.defineProperty(process, "resourcesPath", { value: origRes, configurable: true });
    fs.rmSync(fakeRes, { recursive: true, force: true });
  }

  console.log("UPDATES_UNIT_TEST_PASSED");
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
