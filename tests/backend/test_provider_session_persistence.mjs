import assert from 'node:assert/strict';
import {execFileSync, spawn} from 'node:child_process';
import {once} from 'node:events';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const require = createRequire(import.meta.url);
const script = fileURLToPath(import.meta.url);
const root = path.resolve(path.dirname(script), '../..');
const tempRoot = path.join(root, '.cache', 'tmp');
const kinds = ['tripo', 'meshy'];
const day = 86_400;
const host = '127.0.0.1';

function checkDomains() {
  const {isProviderCookieDomain} = require('../../desktop/providerSession.cjs');
  for (const [candidate, provider, matches] of [
    ['meshy.ai', 'meshy.ai', true],
    ['.meshy.ai', 'meshy.ai', true],
    ['app.meshy.ai', 'meshy.ai', true],
    ['tripo3d.ai', 'tripo3d.ai', true],
    ['.tripo3d.ai', 'tripo3d.ai', true],
    ['studio.tripo3d.ai', 'tripo3d.ai', true],
    ['.account.studio.tripo3d.ai', 'tripo3d.ai', true],
    ['APP.MESHY.AI', 'meshy.ai', true],
    ['evilmeshy.ai', 'meshy.ai', false],
    ['meshy.ai.evil.com', 'meshy.ai', false],
    ['google.com', 'tripo3d.ai', false],
    ['challenges.cloudflare.com', 'meshy.ai', false],
    [host, host, true],
  ]) assert.equal(isProviderCookieDomain(candidate, provider), matches, candidate);
  console.log('PASS: exact provider hosts, subdomains and unrelated domains');
}

function buildFixture(dir, env) {
  const windows = process.platform === 'win32';
  const esbuild = require.resolve('@esbuild/' + process.platform + '-' + process.arch +
    (windows ? '/esbuild.exe' : '/bin/esbuild'));
  const options = {cwd: root, env, stdio: 'inherit', windowsHide: true};
  execFileSync(esbuild, ['tests/backend/tripo_web_fixture.jsx', '--bundle', '--platform=browser',
    '--define:process.env.NODE_ENV="production"', '--outfile=' + path.join(dir, 'fixture.js')], options);
  const python = path.join(root, '.venv', windows ? 'Scripts/python.exe' : 'bin/python');
  execFileSync(python, ['-B', '-c',
    "import sys; from pathlib import Path; sys.path.insert(0, 'tests/backend'); from glb_fixture import sample_glb; Path(sys.argv[1]).write_bytes(sample_glb())",
    path.join(dir, 'fixture.glb')], options);
}

async function serveFixture(dir) {
  const bundle = fs.readFileSync(path.join(dir, 'fixture.js'));
  const glb = fs.readFileSync(path.join(dir, 'fixture.glb'));
  const audit = {seeding: true, seeded: [], submissions: 0, downloads: 0};
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://' + host);
    const kind = url.searchParams.get('provider');
    const cookies = (req.headers.cookie ?? '').split(/;\s*/);
    const has = (provider, name) => cookies.includes(name + '=' + provider + '-' + name);
    res.setHeader('Cache-Control', 'no-store');
    if (url.pathname === '/seed' && audit.seeding && kinds.includes(kind)) {
      audit.seeded.push(kind);
      res.setHeader('Set-Cookie', [
        'saved=' + kind + '-saved; Max-Age=86400; Path=/; HttpOnly; SameSite=Lax',
        'session=' + kind + '-session; Domain=' + host + '; Path=/; HttpOnly; SameSite=Lax',
        'host_session=' + kind + '-host_session; Path=/studio; SameSite=Strict',
      ]);
      res.writeHead(200, {'Content-Type': 'text/html'}).end('<title>Seed</title>');
    } else if (url.pathname === '/studio' && kinds.includes(kind)) {
      const signedIn = ['saved', 'session', 'host_session'].every(name => has(kind, name));
      res.setHeader('Content-Type', 'text/html; charset=utf-8');
      res.end(signedIn
        ? '<title>Studio</title><div id="root" data-site="' + kind + '" data-tasks="/api/tasks"></div><script src="/fixture.js"></script>'
        : '<title>Sign in</title><main data-testid="sign-in-wall">Sign in to continue</main>');
    } else if (url.pathname === '/fixture.js') {
      res.writeHead(200, {'Content-Type': 'application/javascript'}).end(bundle);
    } else if (url.pathname.startsWith('/api/tasks') && has('meshy', 'session')) {
      if (req.method === 'POST') audit.submissions++;
      res.writeHead(200, {'Content-Type': 'application/json'}).end(JSON.stringify(req.method === 'POST'
        ? {task_id: 'local-fixture'} : {id: 'local-fixture', status: 'running', progress: 63}));
    } else if (url.pathname === '/fixture.glb' && has('meshy', 'session')) {
      audit.downloads++;
      res.writeHead(200, {'Content-Type': 'model/gltf-binary',
        'Content-Disposition': 'attachment; filename="fixture.glb"'}).end(glb);
    } else {
      res.writeHead(404).end();
    }
  });
  server.listen(0, host);
  await once(server, 'listening');
  return {server, audit, origin: 'http://' + host + ':' + server.address().port};
}

async function runChild(phase, env) {
  const child = spawn(require('electron'), ['--disable-background-networking', '--disable-gpu',
    '--user-data-dir=' + path.join(env.PROVIDER_TEST_DIR, 'profile'), script, phase],
  {cwd: root, env, stdio: 'inherit'});
  const timeout = setTimeout(() => {
    console.error('Electron ' + phase + ' exceeded its two-minute deadline');
    child.kill();
  }, 120_000);
  try {
    const [code, signal] = await once(child, 'exit');
    assert.equal(code, 0, 'Electron ' + phase + ' failed' + (signal ? ' (' + signal + ')' : ''));
  } finally {
    clearTimeout(timeout);
  }
}

async function launch() {
  fs.mkdirSync(tempRoot, {recursive: true});
  const dir = fs.mkdtempSync(path.join(tempRoot, 'provider-reboot-'));
  let fixture;
  try {
    for (const name of ['profile', 'appData', 'logs', 'crashes', 'downloads']) {
      fs.mkdirSync(path.join(dir, name));
    }
    const env = {
      ...process.env, TEMP: dir, TMP: dir, TMPDIR: dir, USERPROFILE: dir, HOME: dir,
      APPDATA: path.join(dir, 'appData'), LOCALAPPDATA: path.join(dir, 'appData'),
      XDG_CONFIG_HOME: dir, XDG_CACHE_HOME: dir, XDG_DATA_HOME: dir,
      PYTHONDONTWRITEBYTECODE: '1', PYTHONPYCACHEPREFIX: path.join(dir, 'pycache'),
      NODE_COMPILE_CACHE: path.join(dir, 'node-cache'), MPLCONFIGDIR: path.join(dir, 'matplotlib'),
      ASSET_STUDIO_DATA_DIR: path.join(dir, 'store'), PROVIDER_TEST_DIR: dir,
    };
    delete env.ELECTRON_RUN_AS_NODE;
    delete env.ASSET_STUDIO_TOKEN;
    buildFixture(dir, env);
    fixture = await serveFixture(dir);
    env.PROVIDER_TEST_ORIGIN = fixture.origin;
    await runChild('seed', env);
    assert.deepEqual(fixture.audit.seeded, kinds);
    fixture.audit.seeding = false;
    await runChild('reopen', env);
    assert.equal(fixture.audit.submissions, 1);
    assert.equal(fixture.audit.downloads, 1);
  } finally {
    if (fixture) {
      fixture.server.closeAllConnections();
      await new Promise(resolve => fixture.server.close(resolve));
    }
    assert.equal(path.dirname(path.resolve(dir)), tempRoot);
    fs.rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 300});
  }
}

async function checkProfile(manager, wc, kind, origin, userDataDir, cleared = false) {
  const count = cleared ? 0 : 3;
  const status = await manager.getStatus(kind);
  assert.equal(status.provider, kind);
  assert.equal(status.persistent, true);
  assert.equal(status.partition, 'persist:' + kind + '-studio');
  assert.equal(status.storageDir, path.join(userDataDir, 'Partitions', kind + '-studio'));
  assert.equal(status.cookieCount, count);
  assert.equal(status.persistentCookieCount, count);
  assert.equal(status.hasSession, Boolean(count));

  await wc.loadURL(origin + '/studio?provider=' + kind);
  assert.equal(await wc.executeJavaScript('document.title'), cleared ? 'Sign in' : 'Studio', kind);
  assert.equal(await wc.executeJavaScript("localStorage.getItem('auth_token')"), cleared ? null : kind + '-test-token');
  const cookies = await wc.session.cookies.get({url: origin + '/studio'});
  assert.equal(cookies.length, count);
  if (cleared) return;
  const now = Date.now() / 1000;
  for (const name of ['saved', 'session', 'host_session']) {
    const cookie = cookies.find(entry => entry.name === name);
    assert.ok(cookie, kind + ' lacks ' + name);
    assert.equal(cookie.value, kind + '-' + name);
    assert.equal(cookie.session, false);
    assert.equal(cookie.secure, false);
    assert.equal(cookie.path, name === 'host_session' ? '/studio' : '/');
    assert.equal(cookie.httpOnly, name !== 'host_session');
    assert.equal(cookie.sameSite, name === 'host_session' ? 'strict' : 'lax');
    if (name === 'host_session') assert.equal(cookie.hostOnly, true);
    const lifetime = name === 'saved' ? day : 30 * day;
    assert.ok(Math.abs(cookie.expirationDate - now - lifetime) < 300, kind + ' ' + name + ' expiration');
  }
}

async function generateMeshy(wc, origin, dir) {
  const {createGateway} = require('../../desktop/service.cjs');
  const {createProviderDownloads} = require('../../desktop/providerDownloads.cjs');
  const {createWebProviderDriver} = require('../../desktop/webProviderDriver.cjs');
  const gateway = createGateway({root});
  try {
    const downloads = createProviderDownloads({gateway, tempRoot: path.join(dir, 'downloads')});
    downloads.attach('meshy', wc.session, () => wc);
    const stages = [];
    const driver = createWebProviderDriver({
      getProviderView: () => ({webContents: wc, trustedOrigin: origin}),
      showProviderWindow: () => assert.fail('Unexpected user handoff at ' + stages.at(-1)),
      registerDownloadCapture: downloads.registerDownloadCapture,
      onProgress: event => stages.push(event.stage),
    });
    const prompt = 'A jade teacup';
    const result = await driver.runAutomation({provider: 'meshy', jobId: 'meshy-after-reboot',
      prompt, timeoutMs: 50_000, showWindow: false});
    assert.equal(result.ok, true);
    assert.equal(result.asset.source, 'meshy');
    assert.ok(stages.includes('submitting') && stages.includes('succeeded'));
    assert.ok(!stages.includes('awaiting_auth'));
    const assetPath = '/assets/' + result.asset.id;
    const file = await gateway.request(assetPath + '/file');
    assert.equal(file.status, 200);
    assert.deepEqual(Buffer.from(await file.arrayBuffer()), fs.readFileSync(path.join(dir, 'fixture.glb')));
    const history = await (await gateway.request(assetPath + '/history')).json();
    const revision = history.revisions.find(entry => entry.id === result.asset.revisionId);
    assert.ok(revision);
    assert.equal(revision.source, 'meshy');
    assert.equal(revision.operation.kind, 'meshy_web_auto');
    assert.equal(revision.operation.prompt, prompt);
    console.log('PASS: Meshy used restored cookies to generate and archive the original GLB');
  } finally {
    gateway.close();
  }
}

async function exercise(app, dir, phase) {
  const {BaseWindow, WebContentsView} = require('electron');
  const {createProviderSessions} = require('../../desktop/providerSession.cjs');
  const origin = process.env.PROVIDER_TEST_ORIGIN;
  const userDataDir = app.getPath('userData');
  const providers = new Map(kinds.map(kind => [kind, {domain: host, url: origin + '/studio?provider=' + kind,
    partition: 'persist:' + kind + '-studio'}]));
  const manager = createProviderSessions({providers, userDataDir});
  const windows = new Map();
  try {
    for (const [kind, config] of providers) {
      const win = new BaseWindow({show: false, width: 1000, height: 760});
      const view = new WebContentsView({webPreferences: {
        partition: config.partition, sandbox: true, contextIsolation: true,
        nodeIntegration: false, backgroundThrottling: false,
      }});
      win.contentView.addChildView(view);
      view.setBounds({x: 0, y: 0, width: 980, height: 720});
      const wc = view.webContents;
      windows.set(kind, {win, wc});
      wc.session.webRequest.onBeforeRequest((request, reply) => {
        reply({cancel: new URL(request.url).origin !== origin});
      });
      if (phase === 'seed') {
        assert.equal((await manager.getStatus(kind)).cookieCount, 0);
        await wc.loadURL(origin + '/seed?provider=' + kind);
        await wc.executeJavaScript("localStorage.setItem('auth_token', " + JSON.stringify(kind + '-test-token') + ')');
        await manager.flush(kind);
      }
      await checkProfile(manager, wc, kind, origin, userDataDir);
    }
    if (phase === 'seed') {
      await manager.flushAll();
      console.log('PASS: both partitions flushed their seeded cookies and localStorage');
    } else {
      console.log('PASS: both independent partitions survived Electron process exit');
      const meshy = windows.get('meshy').wc;
      await generateMeshy(meshy, origin, dir);
      await manager.clear('meshy');
      await checkProfile(manager, meshy, 'meshy', origin, userDataDir, true);
      await checkProfile(manager, windows.get('tripo').wc, 'tripo', origin, userDataDir);
      console.log('PASS: clearing Meshy removed its cookies and storage while Tripo kept its session');
    }
  } finally {
    for (const {win, wc} of windows.values()) {
      wc.close();
      win.destroy();
    }
  }
}

if (process.versions.electron) {
  const {app} = require('electron');
  const dir = process.env.PROVIDER_TEST_DIR;
  const phase = process.argv.at(-1);
  assert.ok(dir && path.dirname(path.resolve(dir)) === tempRoot && ['seed', 'reopen'].includes(phase),
    'launch this test with Node');
  for (const [key, name] of Object.entries({temp: '.', appData: 'appData', userData: 'profile',
    sessionData: 'profile', logs: 'logs', crashDumps: 'crashes', downloads: 'downloads'})) {
    app.setPath(key, path.join(dir, name));
  }
  app.on('window-all-closed', () => {});
  app.whenReady().then(() => exercise(app, dir, phase)).then(() => app.exit(0)).catch(error => {
    console.error(error);
    app.exit(1);
  });
} else {
  checkDomains();
  if (!process.argv.includes('--unit-only')) await launch();
}
