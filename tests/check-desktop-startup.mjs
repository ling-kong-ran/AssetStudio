// node --test tests/check-desktop-startup.mjs
// A failed start must end with a message, not with a process that has no window. main.cjs runs against a stand-in for
// Electron that records what the user would see.
import "./test-temp.mjs";
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import fs from "node:fs";
import Module, { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const require = createRequire(import.meta.url);
const mainFile = require.resolve("../desktop/main.cjs");
const scratch = fs.mkdtempSync(path.join(os.tmpdir(), "desktop-startup-"));
test.after(() => fs.rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 200 }));

test("desktop fixtures and child processes use the checkout volume", () => {
  const base = path.dirname(scratch);
  for (const key of ["TMPDIR", "TMP", "TEMP"]) assert.equal(process.env[key], base);
  assert.equal(path.parse(base).root, path.parse(mainFile).root);
});

/** Accepts any call and property, for the parts of Electron a start-up only passes through. */
const anything = () => new Proxy(function () {}, {
  get: (_target, key) => (key === "then" || key === Symbol.toPrimitive ? undefined : key === Symbol.iterator ? [][Symbol.iterator] : anything()),
  apply: () => undefined,
  construct: () => anything(),
});

async function startWith({ files = {}, env = {} }) {
  const userData = fs.mkdtempSync(path.join(scratch, "as-start-"));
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
  const blocked = path.join(fs.mkdtempSync(path.join(scratch, "as-blocked-")), "file");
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
  const userDataDir = fs.mkdtempSync(path.join(scratch, "as-locale-"));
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

test("a service that does not start is told by its last words without colours, and by where the whole log lies", async () => {
  const folder = fs.mkdtempSync(path.join(scratch, "as-core-")), data = path.join(folder, "library"), logs = path.join(folder, "logs");
  const { createGateway, CORE_EXE } = require("../desktop/service.cjs");
  require("../desktop/i18n.cjs").init({ userDataDir: folder, systemLanguages: ["en-US"] });
  // Node itself in the place of the service; its first argument is `serve`.
  fs.mkdirSync(path.join(folder, "core"));
  fs.copyFileSync(process.execPath, path.join(folder, "core", CORE_EXE));
  const start = (lines, logDir = logs) => {
    fs.writeFileSync(path.join(folder, "serve.js"), `process.stderr.write(${JSON.stringify(lines.join("\r\n") + "\r\n")}, () => process.exit(3))`);
    return createGateway({ root: folder, resources: folder, dataDir: data, logDir }).ensureStarted().then(() => assert.fail("it started"), (error) => error.message);
  };
  const log = path.join(logs, "asset-service-start.log");
  const port = ["\x1b[32mINFO\x1b[0m:     Waiting for application startup.", "\x1b[31mERROR\x1b[0m:    [Errno 10048] the port is taken: 用过", "\x1b[32mINFO\x1b[0m:     Application shutdown complete."];
  assert.equal(await start(port), `The asset service failed to start.\nERROR:    [Errno 10048] the port is taken: 用过\nThe whole log: ${log}`);
  assert.equal(fs.readFileSync(log, "utf8"), "INFO:     Waiting for application startup.\r\nERROR:    [Errno 10048] the port is taken: 用过\r\nINFO:     Application shutdown complete.\r\n");
  const broken = ["Traceback (most recent call last):", '  File "store.py", line 4, in open', "    self.read()", "OSError: the disk cannot be read"];
  assert.equal(await start(broken), `The asset service failed to start.\nOSError: the disk cannot be read\nThe whole log: ${log}`);
  assert.match(await start(broken, path.join(log, "below a file")), /OSError: the disk cannot be read\nThe log could not be written: /);
  // One that is still at it when the wait is over says nothing itself.
  fs.writeFileSync(path.join(folder, "serve.js"), "setInterval(() => {}, 1000)");
  const slow = createGateway({ root: folder, resources: folder, dataDir: data, logDir: logs, patience: 1 });
  await assert.rejects(slow.ensureStarted(), { message: `The asset service failed to start.\nIt neither answered nor ended for 1 seconds. This happens when the computer is very busy; try again in a while.\nThe whole log: ${log}` });
});

test("dev reloads coalesce pending starts without replaying a write or switching libraries", async () => {
  const http = await import("node:http");
  const data = fs.mkdtempSync(path.join(scratch, "as-reload-"));
  fs.writeFileSync(path.join(data, "token"), "t");
  require("../desktop/i18n.cjs").init({ userDataDir: data, systemLanguages: ["en-US"] });
  const { createGateway } = require("../desktop/service.cjs");
  let probes = 0, writes = 0;
  const server = http.createServer((req, res) => {
    if (req.url === "/assets") probes++;
    if (req.method === "POST") writes++;
    req.resume();
    res.end("{}");
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const before = process.env.ASSET_STUDIO_CORE_PORT;
  process.env.ASSET_STUDIO_CORE_PORT = String(server.address().port);
  const waiting = [];
  const gateway = createGateway({ root: data, dataDir: data, beforeStart: () => new Promise(resolve => waiting.push(resolve)) });
  try {
    const first = gateway.request("/production/sfx/library", "POST", "{}");
    gateway.restart();
    const second = gateway.ensureStarted();
    gateway.restart();
    const third = gateway.ensureStarted();
    assert.equal(waiting.length, 3);
    waiting[1]();
    waiting[0]();
    waiting[2]();
    assert.deepEqual(await second, await third);
    const result = await first;
    assert.equal(result.status, 200);
    assert.equal(probes, 1);
    assert.equal(writes, 1);
    gateway.restart();
    const stale = gateway.ensureStarted();
    await gateway.stop();
    waiting[3]();
    await assert.rejects(stale, { message: "The asset service has stopped" });
    assert.equal(probes, 1);
  } finally {
    gateway.close();
    if (before === undefined) delete process.env.ASSET_STUDIO_CORE_PORT; else process.env.ASSET_STUDIO_CORE_PORT = before;
    server.closeAllConnections();
    await new Promise(resolve => server.close(resolve));
  }
});

test("a daemon that goes away under a request is told in words, and the next request finds the one that took its place", async () => {
  const http = await import("node:http");
  const data = fs.mkdtempSync(path.join(scratch, "as-gateway-"));
  fs.writeFileSync(path.join(data, "token"), "t");
  require("../desktop/i18n.cjs").init({ userDataDir: data, systemLanguages: ["en-US"] });
  // Another process runs the daemon of this library, as with two windows of the source version.
  const serve = async (port, answer) => {
    const server = http.createServer((req, res) => (req.url === "/assets" ? res.end("[]") : answer(req, res)));
    await new Promise((resolve) => server.listen(port, "127.0.0.1", resolve));
    server.unref();
    return server;
  };
  const stop = (server) => new Promise((resolve) => { server.close(resolve); server.closeAllConnections(); });
  const first = await serve(0, (req) => req.socket.destroy()), port = first.address().port;
  const before = process.env.ASSET_STUDIO_CORE_PORT;
  process.env.ASSET_STUDIO_CORE_PORT = String(port);
  try {
    const gateway = require("../desktop/service.cjs").createGateway({ root: data, dataDir: data });
    const request = () => gateway.request("/production/sfx/library", "GET", undefined, undefined, undefined, undefined, "en");
    await assert.rejects(request(), /asset service stopped/i);
    await stop(first);
    // Nothing runs, and this folder holds no program to start: that is said, not the lost connection of before.
    await assert.rejects(request(), /runtime/i);
    const second = await serve(port, (_req, res) => res.end("{}"));
    assert.equal((await request()).status, 200);
    await stop(second);
  } finally {
    if (before === undefined) delete process.env.ASSET_STUDIO_CORE_PORT; else process.env.ASSET_STUDIO_CORE_PORT = before;
  }
});
