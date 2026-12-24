// node --test tests/check-desktop-startup.mjs
// A failed start must end with a message, not with a process that has no window. main.cjs runs against a stand-in for
// Electron that records what the user would see.
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import Module, { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const require = createRequire(import.meta.url);
const mainFile = require.resolve("../desktop/main.cjs");

/** Accepts any call and property, for the parts of Electron a start-up only passes through. */
const anything = () => new Proxy(function () {}, {
  get: (_target, key) => (key === "then" || key === Symbol.toPrimitive ? undefined : key === Symbol.iterator ? [][Symbol.iterator] : anything()),
  apply: () => undefined,
  construct: () => anything(),
});

async function startWith({ files = {}, env = {} }) {
  const userData = fs.mkdtempSync(path.join(os.tmpdir(), "as-start-"));
  for (const [name, text] of Object.entries(files)) fs.writeFileSync(path.join(userData, name), text);
  const seen = { errors: [], quits: 0, windows: [] };
  let ended;
  const end = new Promise((resolve) => { ended = resolve; });
  const app = {
    isPackaged: false, commandLine: { appendSwitch: () => {} },
    getPath: () => userData, getLocale: () => "en-US", getPreferredSystemLanguages: () => ["en-US"],
    whenReady: () => Promise.resolve(), setAppUserModelId: () => {},
    on: () => app, once: () => app,
    quit: () => { seen.quits += 1; ended(); },
  };
  class BrowserWindow {
    constructor(options) { seen.windows.push(options); throw new Error("the window could not be created"); }
    static getAllWindows() { return []; }
  }
  const electron = new Proxy({
    app, BrowserWindow,
    dialog: { showErrorBox: (title, text) => seen.errors.push([title, text]) },
  }, { get: (target, key) => target[key] ?? anything() });

  const load = Module._load, before = { ...process.env }, exitCode = process.exitCode;
  Module._load = function (request, ...rest) { return request === "electron" ? electron : load.call(this, request, ...rest); };
  Object.assign(process.env, env);
  try {
    for (const key of Object.keys(require.cache)) if (key.startsWith(path.dirname(mainFile) + path.sep)) delete require.cache[key];
    require(mainFile);
    await Promise.race([end, new Promise((_resolve, reject) => setTimeout(() => reject(new Error("the app neither started nor quit")), 10_000).unref())]);
    return { ...seen, exitCode: process.exitCode, userData };
  } finally {
    Module._load = load;
    for (const key of Object.keys(env)) if (!(key in before)) delete process.env[key];
    process.exitCode = exitCode;
  }
}

test("a start-up that fails says why and quits", async () => {
  // A folder where the library should be created cannot be made: its parent is a file.
  const blocked = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "as-blocked-")), "file");
  fs.writeFileSync(blocked, "x");
  const run = await startWith({ env: { ASSET_STUDIO_FORCE_LAUNCHER: "1", ASSET_STUDIO_DATA_DIR: path.join(blocked, "library") } });
  assert.equal(run.quits, 1);
  assert.equal(run.errors.length, 1);
  assert.equal(run.errors[0][0], "AssetStudio cannot start");
  assert.ok(run.errors[0][1].length > 0);
  assert.equal(run.exitCode, 1);
});

test("damaged language and library files: the first is reported, the second leads to the window that locates the library", async () => {
  const library = require("../desktop/library.cjs");
  const pointer = path.basename(library.pointerPath("/x"));
  const run = await startWith({ files: { "locale.json": "{broken", [pointer]: "{broken" }, env: { ASSET_STUDIO_FORCE_LAUNCHER: "1" } });
  assert.match(run.errors[0][1], /language settings file is damaged/i);
  assert.ok(run.errors[0][1].includes(path.join(run.userData, "locale.json")));
  // The stand-in refuses every window. That one was asked for shows that the start went on to the library.
  assert.equal(run.windows.length, 1);
  assert.equal(run.errors.at(-1)[0], "AssetStudio cannot start");
});

test("a language file that cannot be read is reported and repaired by the next choice; one that cannot be written throws", () => {
  const i18n = require("../desktop/i18n.cjs");
  const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "as-locale-"));
  const file = path.join(userDataDir, "locale.json");
  const damaged = [];
  const start = (systemLanguages) => i18n.init({ userDataDir, systemLanguages, onDamaged: (at) => damaged.push(at) });
  assert.equal(start(["en-US"]), "en");
  assert.deepEqual(damaged, [], "a first start has no file yet");
  fs.writeFileSync(file, "{broken");
  assert.equal(start(["en-US"]), "en");
  assert.deepEqual(damaged, [file]);
  i18n.setLocale("en");
  assert.equal(start(["ja-JP"]), "en");
  assert.equal(damaged.length, 1);

  fs.rmSync(file);
  fs.mkdirSync(file);
  assert.equal(start(["en-US"]), "en");
  assert.equal(damaged.length, 2);
  assert.throws(() => i18n.setLocale("ja"));
});

test("account secrets that cannot be read stop the start, and ones that cannot be saved are reported: nobody is signed out unnoticed", () => {
  const { loadInitialSecrets, relaySecrets } = require("../desktop/service.cjs");
  const load = (text) => loadInitialSecrets({ load: () => text });
  assert.equal(load(null), "{}");
  assert.equal(load('{"token":"ok"}'), '{"token":"ok"}');
  assert.throws(() => load("{corrupt"), SyntaxError);
  assert.throws(() => load("[]"), /JSON object/);
  assert.throws(() => loadInitialSecrets({ load: () => { throw new Error("DPAPI decrypt failed"); } }), /DPAPI decrypt failed/);

  // The daemon hands changed secrets over on its output.
  const line = Buffer.from(`@@assetstudio-secrets@@ ${Buffer.from('{"token":"abc"}').toString("base64")}\n`);
  const relay = (save, onSecretError) => {
    const proc = { stdin: Object.assign(new EventEmitter(), { end() {} }), stdout: new EventEmitter() };
    relaySecrets(proc, { save }, "{}", onSecretError);
    proc.stdout.emit("data", line);
  };
  const saved = [], reported = [];
  relay((text) => saved.push(text));
  assert.deepEqual(saved, ['{"token":"abc"}']);
  const locked = () => { throw new Error("keychain locked"); };
  relay(locked, (error) => reported.push(error.message));
  assert.deepEqual(reported, ["keychain locked"]);
  assert.throws(() => relay(locked), /keychain locked/);
});
