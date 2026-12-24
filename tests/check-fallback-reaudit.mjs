// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-fallback-reaudit.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { createRequire } from "node:module";

import { WorkspaceBus } from "../src/commandBus.ts";
import { sceneAudioEngine } from "../src/audioEngine.ts";

const require = createRequire(import.meta.url);

test("desktop/service.cjs loadInitialSecrets throws on decrypt or parse failure instead of signing out", () => {
  const { loadInitialSecrets } = require("../desktop/service.cjs");
  assert.equal(loadInitialSecrets({ load: () => null }), "{}");
  assert.equal(loadInitialSecrets({ load: () => '{"token":"ok"}' }), '{"token":"ok"}');
  assert.throws(
    () => loadInitialSecrets({ load: () => { throw new Error("DPAPI decrypt failed"); } }),
    /DPAPI decrypt failed/,
  );
  assert.throws(
    () => loadInitialSecrets({ load: () => "{corrupt" }),
    SyntaxError,
  );
  assert.throws(
    () => loadInitialSecrets({ load: () => "[]" }),
    /JSON object/,
  );
});

test("desktop/service.cjs relaySecrets surfaces secrets.save failure to onSecretError or throws", () => {
  const { relaySecrets } = require("../desktop/service.cjs");
  const makeProc = () => {
    const stdin = Object.assign(new EventEmitter(), { end() {} });
    const stdout = new EventEmitter();
    return { stdin, stdout };
  };
  const payload = Buffer.from(JSON.stringify({ token: "abc" }), "utf8").toString("base64");

  const reported = [];
  const proc1 = makeProc();
  relaySecrets(
    proc1,
    { save: () => { throw new Error("keychain locked"); } },
    "{}",
    (err) => reported.push(err),
  );
  proc1.stdout.emit("data", Buffer.from(`@@assetstudio-secrets@@ ${payload}\n`));
  assert.equal(reported.length, 1);
  assert.match(reported[0].message, /keychain locked/);

  const proc2 = makeProc();
  relaySecrets(
    proc2,
    { save: () => { throw new Error("disk full"); } },
    "{}",
  );
  assert.throws(
    () => proc2.stdout.emit("data", Buffer.from(`@@assetstudio-secrets@@ ${payload}\n`)),
    /disk full/,
  );
});

test("desktop/i18n.cjs starts with a corrupt locale.json, reports it and writes it again", () => {
  const i18n = require("../desktop/i18n.cjs");
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "as-i18n-audit-"));
  try {
    // Missing file (ENOENT) is fine on first run
    const freshDir = path.join(tmp, "fresh");
    fs.mkdirSync(freshDir);
    assert.equal(i18n.init({ userDataDir: freshDir, systemLanguages: ["en-US"] }), "en");

    // A corrupt language file must not stop the app: system language, reported, repaired by the next report of the renderer
    const corruptDir = path.join(tmp, "corrupt");
    fs.mkdirSync(corruptDir);
    fs.writeFileSync(path.join(corruptDir, "locale.json"), "{broken", "utf8");
    const damaged = [];
    const onDamaged = (file, error) => damaged.push([file, error.message]);
    assert.equal(i18n.init({ userDataDir: corruptDir, systemLanguages: ["en-US"], onDamaged }), "en");
    assert.equal(damaged.length, 1);
    assert.equal(damaged[0][0], path.join(corruptDir, "locale.json"));
    i18n.setLocale("en");
    assert.equal(JSON.parse(fs.readFileSync(path.join(corruptDir, "locale.json"), "utf8")).locale, "en");
    assert.equal(i18n.init({ userDataDir: corruptDir, systemLanguages: ["ja-JP"], onDamaged }), "en");
    assert.equal(damaged.length, 1, "a readable file is not reported");

    // A save target that cannot be written: starting works, saving the language throws
    const dirCollision = path.join(tmp, "dir-collision");
    fs.mkdirSync(path.join(dirCollision, "locale.json"), { recursive: true });
    assert.equal(i18n.init({ userDataDir: dirCollision, systemLanguages: ["en-US"], onDamaged }), "en");
    assert.equal(damaged.length, 2);
    assert.throws(() => i18n.setLocale("ja"));
    // Reset saveFile to clean state for subsequent tests
    i18n.init({ userDataDir: freshDir, systemLanguages: ["en-US"] });
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("desktop/library.cjs throws on corrupt pointer/meta and reports rollback daemon restart errors", async () => {
  const lib = require("../desktop/library.cjs");
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "as-lib-audit-"));
  try {
    // A corrupt pointer file asks the user to locate the library; it must not look like a first run
    const cfg = path.join(tmp, "cfg");
    fs.mkdirSync(cfg);
    fs.writeFileSync(lib.pointerPath(cfg), "{corrupt", "utf8");
    assert.throws(() => lib.readPointer(cfg), (err) => err.message.includes(lib.pointerPath(cfg)) && err.cause instanceof SyntaxError);
    const start = lib.resolveStartupLibrary({ configDir: cfg });
    assert.equal(start.status, "missing");
    assert.equal(start.path, null);
    assert.ok(start.error.includes(lib.pointerPath(cfg)));
    const empty = path.join(tmp, "cfg-empty");
    fs.mkdirSync(empty);
    assert.equal(lib.resolveStartupLibrary({ configDir: empty, defaultPath: path.join(tmp, "none") }).status, "needs_setup");

    // Corrupt library metadata file must throw in readLibraryMeta and isExistingLibrary
    const badLib = path.join(tmp, "bad-lib");
    fs.mkdirSync(badLib);
    fs.writeFileSync(path.join(badLib, lib.LIBRARY_META_FILE), "{corrupt", "utf8");
    const namesTheFile = (err) => err.message.includes(lib.LIBRARY_META_FILE) && err.cause instanceof SyntaxError;
    assert.throws(() => lib.readLibraryMeta(badLib), namesTheFile);
    assert.throws(() => lib.isExistingLibrary(badLib), namesTheFile);

    // Failed move rollback where startDaemon(source) also fails reports restartError
    const src = path.join(tmp, "src-lib");
    const dst = path.join(tmp, "dst-lib");
    const cfgOk = path.join(tmp, "cfg-ok");
    fs.mkdirSync(src);
    fs.mkdirSync(cfgOk);
    lib.ensureLibraryMeta(src);
    fs.writeFileSync(path.join(src, "sample.txt"), "hello", "utf8");
    const events = [];
    const res = await lib.moveLibrary({
      fromDir: src,
      toDir: dst,
      configDir: cfgOk,
      forceCrossVolume: true,
      getActiveTasks: async () => [],
      isCancelled: () => true,
      stopDaemon: async () => {},
      startDaemon: async () => { throw new Error("daemon failed to restart"); },
      onProgress: (ev) => events.push(ev),
    });
    assert.equal(res.ok, false);
    assert.equal(res.restartError, "daemon failed to restart");
    assert.match(res.message, /daemon failed to restart/);
    const lastErr = events.findLast((e) => e.phase === "error");
    assert.equal(lastErr?.restartError, "daemon failed to restart");
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test("desktop/updates.cjs throws when release-channel.json or bundled update-channel.json is corrupt or has invalid URL", () => {
  const { createUpdates } = require("../desktop/updates.cjs");
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "as-upd-audit-"));
  const fakeRes = fs.mkdtempSync(path.join(os.tmpdir(), "as-upd-res-"));
  const origRes = process.resourcesPath;
  try {
    const devApp = { isPackaged: false, getVersion: () => "0.1.0", getPath: () => tmp };
    fs.writeFileSync(path.join(tmp, "release-channel.json"), "{not json", "utf8");
    assert.throws(() => createUpdates({ app: devApp, configDir: tmp }), SyntaxError);

    fs.writeFileSync(path.join(tmp, "release-channel.json"), JSON.stringify({ url: "http://insecure.example.com" }), "utf8");
    assert.throws(() => createUpdates({ app: devApp, configDir: tmp }), /HTTPS/);

    fs.unlinkSync(path.join(tmp, "release-channel.json"));
    fs.writeFileSync(path.join(fakeRes, "update-channel.json"), "{broken", "utf8");
    Object.defineProperty(process, "resourcesPath", { value: fakeRes, configurable: true });
    assert.throws(() => createUpdates({ app: devApp, configDir: tmp }), SyntaxError);
  } finally {
    Object.defineProperty(process, "resourcesPath", { value: origRes, configurable: true });
    fs.rmSync(tmp, { recursive: true, force: true });
    fs.rmSync(fakeRes, { recursive: true, force: true });
  }
});

test("desktop/workflowNotifications.cjs forwards openRun click errors to onError", async () => {
  const { startWorkflowNotifications } = require("../desktop/workflowNotifications.cjs");
  const created = [];
  class FakeNotif extends EventEmitter {
    static isSupported() { return true; }
    constructor(opts) { super(); this.opts = opts; created.push(this); }
    show() { this.emit("show"); }
    close() {}
  }
  const reported = [];
  let timers = [];
  const ctrl = startWorkflowNotifications({
    gateway: {
      request: async (route) => {
        if (route.includes("/pending")) {
          return {
            ok: true,
            status: 200,
            json: async () => ({ messages: [{ id: 1, event: "interrupt", runId: "r1", domain: "vfx", title: "t", summary: "s" }] }),
          };
        }
        return { ok: true, status: 200, body: { cancel: async () => {} } };
      },
    },
    Notification: FakeNotif,
    getWindow: () => null,
    openRun: async () => { throw new Error("window open boom"); },
    isSupported: () => true,
    onError: (err) => reported.push(err),
    setTimer: (fn) => { timers.push(fn); return timers.length; },
    clearTimer: () => {},
  });
  // Trigger first poll
  timers.shift()?.();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(created.length, 1);
  created[0].emit("click");
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  ctrl.stop();
  assert.equal(reported.length, 1);
  assert.match(reported[0].message, /window open boom/);
});

test("src/commandBus.ts fails with PERSIST_FAILED instead of bypassing stale check when getItem throws", () => {
  let failGet = false;
  const store = new Map();
  const fakeStorage = {
    length: 0,
    clear() { store.clear(); },
    key() { return null; },
    removeItem(k) { store.delete(k); },
    getItem(k) {
      if (failGet) throw new Error("storage read denied");
      return store.get(k) ?? null;
    },
    setItem(k, v) { store.set(k, v); },
  };
  const bus = new WorkspaceBus(fakeStorage, { draftKey: "test-key" });
  failGet = true;
  const res = bus.dispatchCommand({ type: "scene.rename", name: "Next", requestId: "req-1" });
  assert.equal(res.ok, false);
  assert.equal(res.code, "PERSIST_FAILED");
  assert.ok(bus.getSnapshot().storageError);
});

test("src/audioEngine.ts propagates HTTP errors in loadBuffer, audition, and scheduleFromFrame", async () => {
  const origWindow = globalThis.window;
  const origFetch = globalThis.fetch;
  class FakeAudioContext {
    state = "running";
    currentTime = 0;
    destination = {};
    async resume() {}
    async decodeAudioData() { return { duration: 1 }; }
    createBufferSource() { return { connect() {}, start() {}, stop() {}, disconnect() {}, onended: null, buffer: null }; }
    createGain() { return { gain: { value: 1 }, connect() {} }; }
  }
  globalThis.window = { AudioContext: FakeAudioContext };
  globalThis.fetch = async () => new Response("missing", { status: 404 });
  try {
    await assert.rejects(() => sceneAudioEngine.loadBuffer("/__studio/api/audio/missing.wav"), /404/);
    await assert.rejects(() => sceneAudioEngine.audition("/__studio/api/audio/missing2.wav"), /404/);
    const errors = [];
    sceneAudioEngine.scheduleFromFrame(
      0,
      [{ id: "c1", audioId: "a1", name: "hit", url: "/__studio/api/audio/missing3.wav", startFrame: 0, durationSec: 1, volume: 1, muted: false, waveform: [] }],
      (err) => errors.push(err),
    );
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, /404/);
  } finally {
    globalThis.window = origWindow;
    globalThis.fetch = origFetch;
  }
});

const opsApi = new URL("../private/src/admin/opsApi.ts", import.meta.url);
test("private/src/admin/opsApi.ts rejects invalid JSON on HTTP 200 instead of returning {}", {
  skip: !fs.existsSync(opsApi) && "needs the closed cloud server checked out as private/",
}, async () => {
  const { opsRequest } = await import(opsApi.href);
  const origFetch = globalThis.fetch;
  const origSession = globalThis.sessionStorage;
  globalThis.sessionStorage = { getItem: () => null };
  globalThis.fetch = async () => new Response("<html>not json</html>", { status: 200 });
  try {
    await assert.rejects(() => opsRequest("/ops/test"), SyntaxError);
  } finally {
    globalThis.fetch = origFetch;
    globalThis.sessionStorage = origSession;
  }
});
