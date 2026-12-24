import assert from 'node:assert/strict';
import { createHook } from 'node:async_hooks';
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { once } from 'node:events';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { setTimeout as delay } from 'node:timers/promises';

const require = createRequire(import.meta.url);
const script = fileURLToPath(import.meta.url);
const root = path.resolve(path.dirname(script), '../..');
const tempRoot = path.join(root, '.cache', 'tmp');
const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aPfMAAAAASUVORK5CYII=', 'base64');
// The same behaviour on both websites, each with its own rules and the way it answers about a task.
const sites = {
  tripo: {name: 'Tripo', tasks: '/api/tasks', created: {task_id: 'local-fixture'},
    running: {id: 'local-fixture', status: 'running', progress: 63}},
  meshy: {name: 'Meshy', tasks: '/openapi/v2/text-to-3d', created: {result: 'local-fixture'},
    running: {id: 'local-fixture', status: 'IN_PROGRESS', progress: 63}},
};
const provider = process.env.TRIPO_E2E_SITE;
const site = sites[provider];

async function launch(provider) {
  fs.mkdirSync(tempRoot, {recursive: true});
  const run = fs.mkdtempSync(path.join(tempRoot, 'tripo-electron-'));
  try {
    for (const dir of ['profile', 'logs', 'crashes', 'downloads', 'session', 'appData']) {
      fs.mkdirSync(path.join(run, dir));
    }
    const env = {
      ...process.env, TEMP: run, TMP: run, TMPDIR: run, USERPROFILE: run,
      APPDATA: path.join(run, 'appData'), LOCALAPPDATA: path.join(run, 'appData'),
      XDG_CONFIG_HOME: run, XDG_CACHE_HOME: run, XDG_DATA_HOME: run,
      NODE_COMPILE_CACHE: path.join(run, 'node-cache'), PYTHONPYCACHEPREFIX: path.join(run, 'pycache'),
      PYTHONDONTWRITEBYTECODE: '1', MPLCONFIGDIR: path.join(run, 'matplotlib'),
      ASSET_STUDIO_DATA_DIR: path.join(run, 'store'), TRIPO_E2E_DIR: run, TRIPO_E2E_SITE: provider,
    };
    delete env.ELECTRON_RUN_AS_NODE;
    delete env.ASSET_STUDIO_TOKEN;
    const esbuild = require.resolve('@esbuild/' + process.platform + '-' + process.arch +
      (process.platform === 'win32' ? '/esbuild.exe' : '/bin/esbuild'));
    execFileSync(esbuild, ['tests/backend/tripo_web_fixture.jsx', '--bundle', '--platform=browser',
      '--define:process.env.NODE_ENV="production"', '--outfile=' + path.join(run, 'fixture.js')],
    {cwd: root, env, stdio: 'inherit', windowsHide: true});
    const python = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
    execFileSync(python, ['-B', '-c',
      "import sys; from pathlib import Path; sys.path.insert(0, 'tests/backend'); from glb_fixture import sample_glb; Path(sys.argv[1]).write_bytes(sample_glb())",
      path.join(run, 'fixture.glb')], {cwd: root, env, stdio: 'inherit', windowsHide: true});
    const bin = require('electron');
    const child = spawn(bin, ['--disable-background-networking', '--disable-gpu',
      '--user-data-dir=' + path.join(run, 'profile'), script],
    {cwd: root, env, stdio: 'inherit'});
    const watchdog = setTimeout(() => {
      console.error('Electron E2E for ' + provider + ' exceeded its three-minute deadline');
      child.kill();
    }, 180_000);
    try {
      const [code, signal] = await once(child, 'exit');
      assert.equal(code, 0, 'Electron E2E failed for ' + provider + (signal ? ' (' + signal + ')' : ''));
    } finally {
      clearTimeout(watchdog);
    }
  } finally {
    assert.equal(path.dirname(path.resolve(run)), tempRoot);
    fs.rmSync(run, {recursive: true, force: true, maxRetries: 10, retryDelay: 300});
  }
}

async function makeServer() {
  const fixture = fs.readFileSync(path.join(process.env.TRIPO_E2E_DIR, 'fixture.js'));
  const glb = fs.readFileSync(path.join(process.env.TRIPO_E2E_DIR, 'fixture.glb'));
  const digest = createHash('sha256').update(glb).digest('hex');
  let fileRequests = 0;
  const server = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://localhost').pathname;
    res.setHeader('Cache-Control', 'no-store');
    if (pathname === '/fixture.js') {
      res.setHeader('Content-Type', 'application/javascript');
      res.end(fixture);
    } else if (pathname === '/fixture.glb') {
      fileRequests++;
      res.writeHead(200, {'Content-Type': 'model/gltf-binary', 'Content-Disposition': 'attachment; filename="fixture.glb"'});
      res.end(glb);
    } else if (pathname === '/studio') {
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.end(`<!doctype html><title>${site.name} fixture</title><div id="root" data-site="${site.name}" data-tasks="${site.tasks}"></div><script src="/fixture.js"></script>`);
    } else if (pathname === '/challenge') {
      res.setHeader('Content-Type', 'text/html');
      res.end(`<label><input type="checkbox">I am human</label><script>
        for (const type of ['pointerdown','click','keydown','input']) {
          document.addEventListener(type, () => parent.fixtureAudit.authInteractions.push('challenge:' + type), true);
        }
      </script>`);
    } else if (pathname.startsWith(site.tasks)) {
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify(req.method === 'POST' ? site.created : site.running));
    } else {
      res.writeHead(404).end();
    }
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  return { server, origin: 'http://127.0.0.1:' + server.address().port, glb, digest,
    fileRequests: () => fileRequests };
}

async function until(check, description, timeout = 15_000) {
  const end = Date.now() + timeout;
  do {
    const value = await check();
    if (value) return value;
    await delay(80);
  } while (Date.now() < end);
  throw Error('Timed out waiting for ' + description);
}

async function exercise() {
  const {BaseWindow, WebContentsView} = require('electron');
  require('../../desktop/i18n.cjs').setLocale('zh-CN');  // the messages below are compared as written
  const {createGateway} = require('../../desktop/service.cjs');
  const {createProviderDownloads} = require('../../desktop/providerDownloads.cjs');
  const {createWebProviderDriver} = require('../../desktop/webProviderDriver.cjs');
  const run = process.env.TRIPO_E2E_DIR;
  const fixture = await makeServer();
  const gateway = createGateway({root});
  const win = new BaseWindow({show: false, width: 1024, height: 800});
  const view = new WebContentsView({webPreferences: {partition: 'persist:' + provider + '-e2e',
    sandbox: true, contextIsolation: true, nodeIntegration: false, backgroundThrottling: false}});
  win.contentView.addChildView(view);
  view.setBounds({x: 0, y: 0, width: 1000, height: 770});
  const wc = view.webContents;
  wc.session.webRequest.onBeforeRequest((details, reply) => {
    const url = new URL(details.url);
    reply({cancel: url.protocol !== 'about:' && url.origin !== fixture.origin});
  });
  const evaluate = wc.executeJavaScript.bind(wc);
  let domReads = 0;
  const inWorld = wc.executeJavaScriptInIsolatedWorld.bind(wc);
  wc.executeJavaScriptInIsolatedWorld = (...args) => { domReads++; return inWorld(...args); };
  const audit = () => evaluate('window.fixtureAudit');
  const captures = createProviderDownloads({gateway, tempRoot: path.join(run, 'downloads'), onAsset: () => {}});
  captures.attach(provider, wc.session, () => wc);
  const shown = [];
  const events = [];
  const driver = createWebProviderDriver({
    getProviderView: () => ({webContents: wc, trustedOrigin: fixture.origin}),
    showProviderWindow: (name, {asked} = {}) => { assert.ok(!asked); shown.push(name); },  // stays hidden, as in the app
    registerDownloadCapture: (...args) => captures.registerDownloadCapture(...args),
    gateway, onProgress: event => events.push(event),
  });
  async function load(query = '') {
    await wc.loadURL(fixture.origin + '/studio' + query);
    await until(() => evaluate('window.fixtureReady'), 'React fixture mount');
  }
  function start(jobId, options) {
    const pending = driver.runAutomation({jobId, provider, showWindow: false,
      timeoutMs: 45_000, ...options});
    pending.catch(() => {});  // Some assertions run while the operation is still pending.
    return pending;
  }
  function hasStage(jobId, stage) {
    return events.some(event => event.jobId === jobId && event.stage === stage);
  }
  async function assertArchived(result, jobId, prompt) {
    assert.equal(result.ok, true);
    assert.equal(result.asset.id, 'glb-' + fixture.digest);
    assert.equal(result.asset.source, provider);
    const route = '/assets/' + result.asset.id;
    const saved = await gateway.request(route + '/file');
    assert.equal(saved.status, 200);
    assert.deepEqual(Buffer.from(await saved.arrayBuffer()), fixture.glb);
    const history = await (await gateway.request(route + '/history')).json();
    const revision = history.revisions.find(r => r.id === result.asset.revisionId);
    assert.equal(revision.source, provider);
    assert.equal(revision.operation.kind, provider + '_web_auto');
    assert.equal(revision.operation.automated, true);
    assert.equal(revision.operation.provider, provider);
    assert.equal(revision.operation.prompt ?? '', prompt);
    for (const stage of ['submitting', 'generating', 'exporting_glb', 'capturing_download', 'succeeded']) {
      assert.ok(hasStage(jobId, stage), 'missing progress stage ' + stage + ' for ' + jobId);
    }
    const page = await audit();
    assert.equal(page.submissions.length, 1);
    assert.equal(page.staleExports, 0);
    assert.equal(page.exports, 1);
    assert.deepEqual(page.formats, ['GLB']);
    assert.equal(page.downloads, 1);
    assert.equal(wc.debugger.isAttached(), false);
    return page;
  }
  try {
    await assert.rejects(driver.runAutomation({prompt: 'a spoon'}), {code: 'INVALID_PROVIDER'}, 'no website is picked for the caller');
    await load('?wall=1');
    assert.deepEqual(await driver.checkLogin(provider, {settleMs: 400}), {ok: true, loggedIn: false,
      reason: (await driver.checkLogin(provider, {settleMs: 400})).reason});
    await assert.rejects(start('fixture-signed-out', {prompt: 'a spoon', loginWaitMs: 500}),
      error => error.code === 'LOGIN_REQUIRED' && error.submitted === false);
    await assert.rejects(start('fixture-deadline', {prompt: 'a spoon', timeoutMs: 2500}),
      error => error.code === 'LOGIN_REQUIRED' && error.message.includes(site.name));
    assert.deepEqual((await audit()).submissions, []);
    assert.deepEqual((await audit()).authInteractions, []);
    win.hide();
    shown.length = 0;
    await load();
    assert.equal((await driver.checkLogin(provider, {settleMs: 400})).loggedIn, true);
    assert.deepEqual([shown, (await audit()).submissions, driver.getAutomationState()], [[], [], []]);
    await wc.loadURL('about:blank');
    assert.equal((await driver.checkLogin(provider, {settleMs: 400, timeoutMs: 1500})).loggedIn, null);
    console.log('PASS: the sign-in check reads the page only, and a signed-out job stops without submitting');

    await load('?wall=1');
    const prompt = '一只碧玉兔子 "A&B"\nwith a bronze bell';
    const job = start('fixture-text', {prompt});
    await until(() => hasStage('fixture-text', 'awaiting_auth') && shown.includes(provider), 'manual login handoff');
    assert.equal(win.isVisible(), false);
    assert.equal(events.find(e => e.stage === 'awaiting_auth').message,
      '检测到登录或人机验证，请在 ' + site.name + ' 窗口中完成后任务将自动继续');
    await delay(1800);
    assert.deepEqual((await audit()).authInteractions, []);
    assert.equal(hasStage('fixture-text', 'submitting'), false);
    await evaluate('window.fixtureSignIn()');
    const first = await job;
    const textAudit = await assertArchived(first, 'fixture-text', prompt);
    assert.equal(hasStage('fixture-text', 'needs_attention'), false);
    assert.deepEqual(textAudit.authInteractions, []);
    assert.deepEqual(textAudit.submissions[0], {mode: 'text', prompt, file: null});
    assert.ok(textAudit.prompts.includes(prompt), 'controlled React input received the complete prompt');
    console.log('PASS: manual login handoff, automatic resume, React text input, real GLB download and Store revision');

    win.hide();
    await load();
    // Like the real site, the image page has no description box: the picture alone is enough and nobody is asked.
    const imageJob = start('fixture-image', {prompt: 'a copper mug', imageName: 'reference.png', imageBytes: image});
    const imageAudit = await assertArchived(await imageJob, 'fixture-image', 'a copper mug');
    assert.equal(imageAudit.submissions[0].mode, 'image');
    assert.equal(imageAudit.files.length, 1);
    assert.equal(imageAudit.files[0].name, 'reference.png');
    assert.deepEqual(imageAudit.files[0].bytes, [...image]);
    assert.equal(hasStage('fixture-image', 'needs_attention'), false);
    console.log('PASS: Electron file input received the exact reference image and automatically exported GLB');

    await load('?hold=1&blank=1');
    await assert.rejects(start('fixture-blank', {prompt: 'a spoon', timeoutMs: 9000}),
      error => error.code === 'TIMEOUT' && error.submitted);
    assert.equal(hasStage('fixture-blank', 'exporting_glb'), false);
    assert.equal(hasStage('fixture-blank', 'needs_attention'), false);
    assert.equal((await audit()).submissions.length, 1);
    assert.equal((await audit()).exports, 0);
    assert.equal((await audit()).staleExports, 0);

    await load('?unfamiliar=1');
    await assert.rejects(start('fixture-unfamiliar', {prompt: 'a spoon', loginWaitMs: 500}),
      error => error.code === 'TIMEOUT' && error.submitted === false && /描述/.test(error.message));
    assert.ok(hasStage('fixture-unfamiliar', 'needs_attention'));
    assert.deepEqual((await audit()).submissions, []);
    console.log('PASS: a page nobody helps with is given up before anything is submitted');

    await load('?changed=1');
    const fallbackPrompt = 'a wooden spoon';
    const fallback = start('fixture-fallback', {prompt: fallbackPrompt});
    const handoffs = shown.length;
    await until(() => hasStage('fixture-fallback', 'needs_attention') && shown.length > handoffs,
      'handoff on changed export confirmation label', 25_000);
    assert.deepEqual((await audit()).formats, ['GLB']);
    assert.equal((await audit()).downloads, 0);
    await evaluate("Array.from(document.querySelectorAll('dialog button')).find(el => el.textContent === 'Save to computer').click()");
    await assertArchived(await fallback, 'fixture-fallback', fallbackPrompt);
    console.log('PASS: one manual click on an unfamiliar export control resumed the queued archive');

    await load('?hold=1');
    const oldListeners = wc.debugger.listenerCount('message');
    const timers = new Set();
    let observedTimers = 0;
    const timerHook = createHook({
      init(id, type) {
        if (type === 'Timeout' && new Error().stack?.includes('webProviderDriver.cjs')) {
          timers.add(id);
          observedTimers++;
        }
      },
      destroy(id) { timers.delete(id); },
    });
    timerHook.enable();
    try {
      const canceled = start('fixture-cancel', {prompt: 'stop after submission'});
      await until(async () => hasStage('fixture-cancel', 'generating') && (await audit()).submissions.length,
        'cancelable generation');
      assert.ok(wc.debugger.isAttached());
      assert.equal(await driver.cancelAutomation('fixture-cancel'), true);
      await assert.rejects(canceled, error => error.code === 'CANCELED');
      assert.ok(hasStage('fixture-cancel', 'canceled'));
      assert.deepEqual(driver.getAutomationState(), []);
      assert.equal(wc.debugger.isAttached(), false);
      assert.equal(wc.debugger.listenerCount('message'), oldListeners);
      const countAtCancel = domReads;
      assert.ok(countAtCancel > 0, 'driver executed the fixture DOM in its isolated world');
      const progressAtCancel = events.length;
      await evaluate('window.fixtureFinish()');
      await delay(2500);
      assert.ok(observedTimers > 0);
      assert.equal(timers.size, 0, 'driver retained timers after cancellation');
      assert.equal(domReads, countAtCancel, 'DOM polling continued after cancellation');
      assert.equal(events.length, progressAtCancel, 'progress continued after cancellation');
    } finally {
      timerHook.disable();
    }
    assert.equal((await audit()).exports, 0);
    assert.equal((await audit()).staleExports, 0);
    assert.equal(fixture.fileRequests(), 3);
    const {revisions} = await (await gateway.request('/assets/' + first.asset.id + '/history')).json();
    assert.equal(revisions.length, 3);
    console.log('PASS: cancellation released the debugger, stopped polling, and prevented export and archive');
  } catch (error) {
    console.error('Progress:', events.map(({jobId, stage, message}) => [jobId, stage, message]));
    console.error('Fixture:', await audit().catch(() => null));
    throw error;
  } finally {
    gateway.close();
    wc.close();
    win.destroy();
    fixture.server.closeAllConnections();
    await new Promise(resolve => fixture.server.close(resolve));
  }
}

if (process.versions.electron) {
  const {app} = require('electron');
  const run = process.env.TRIPO_E2E_DIR;
  assert.ok(run && path.dirname(path.resolve(run)) === tempRoot, 'launch this test with Node');
  for (const [key, dir] of Object.entries({temp: '.', userData: 'profile', appData: 'appData',
    sessionData: 'session', logs: 'logs', crashDumps: 'crashes', downloads: 'downloads'})) {
    app.setPath(key, path.join(run, dir));
  }
  app.on('window-all-closed', () => {});
  assert.ok(site, 'launch this test with Node');
  app.whenReady().then(exercise).then(() => app.exit(0)).catch(error => {
    console.error(error);
    app.exit(1);
  });
} else {
  for (const name of Object.keys(sites)) {
    console.log('Website: ' + sites[name].name);
    await launch(name);
  }
}
