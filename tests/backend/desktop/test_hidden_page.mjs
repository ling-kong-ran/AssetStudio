// A model website must keep animating and stay readable while its window is hidden. Run with Node; it starts Electron.
import "../../test-temp.mjs";
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import {createRequire} from 'node:module';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const require = createRequire(import.meta.url);
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

async function exercise() {
  const {BrowserWindow, WebContentsView} = require('electron');
  const {keepPainting} = require('../../../desktop/hiddenPage.cjs');
  const server = http.createServer((_request, reply) => {
    reply.setHeader('content-type', 'text/html');
    reply.end('<body style="background:red"><script>n=0;(function f(){n++;requestAnimationFrame(f)})()</script>');
  });
  await new Promise(resolve => server.listen(0, resolve));
  const site = name => `http://${name}:${server.address().port}/`;  // two names are two sites, each with its own process
  const main = new BrowserWindow({width: 500, height: 400});
  await main.loadURL('about:blank');
  const window = new BrowserWindow({parent: main, show: false, skipTaskbar: true, width: 700, height: 500});
  const view = new WebContentsView({webPreferences: {backgroundThrottling: false}});
  window.contentView.addChildView(view);
  view.setBounds({x: 0, y: 0, width: 680, height: 460});
  const wc = view.webContents, state = keepPainting(window, wc), place = window.getBounds();

  async function alive(what) {
    const end = Date.now() + 5000;
    while (window.isVisible() && Date.now() < end) await delay(20);
    assert.equal(window.isVisible(), false, what + ': hidden again');
    assert.deepEqual([window.getBounds(), window.getOpacity()], [place, 1], what + ': back in its place');
    const before = await wc.executeJavaScript('n');
    await delay(400);
    assert.ok(await wc.executeJavaScript('n') > before + 3, what + ': still animating');
    const image = await state.capture();
    assert.equal(window.isVisible(), false, what + ': hidden after the capture');
    assert.ok(image?.getSize().width > 0, what + ': can be captured');
  }
  const loading = wc.loadURL(site('127.0.0.1'));
  wc.once('did-navigate', () => assert.equal(state.visible(), false, 'being drawn does not count as visible'));
  await loading;
  await alive('first page');
  await wc.loadURL(site('localhost'));
  await alive('another site');
  await wc.loadURL(site('127.0.0.1'));
  await wc.loadURL(site('localhost'));
  await alive('two pages in quick succession');
  main.minimize();
  await wc.loadURL(site('127.0.0.1'));
  await alive('main window minimised');
  main.restore();

  wc.reload();
  await new Promise(resolve => wc.once('did-navigate', resolve));
  state.restore();
  window.show();
  await delay(700);
  assert.equal(state.visible(), true, 'a window the user opens meanwhile stays open');
  assert.deepEqual([window.getBounds(), window.getOpacity()], [place, 1]);
  assert.ok((await state.capture()).getSize().width > 0);
  assert.equal(window.isVisible(), true, 'a capture does not close the window the user opened');
  console.log('PASS: a hidden page keeps animating, can be captured and never appears on its own');
}

if (process.versions.electron) {
  const {app} = require('electron');
  require('../../../desktop/hiddenPage.cjs').drawCovered(app);
  app.setPath('userData', path.join(process.env.HIDDEN_PAGE_DIR, 'profile'));
  app.on('window-all-closed', () => {});
  app.whenReady().then(exercise).then(() => app.exit(0)).catch(error => { console.error(error); app.exit(1); });
} else {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hidden-page-'));
  const env = {...process.env, HIDDEN_PAGE_DIR: dir};
  delete env.ELECTRON_RUN_AS_NODE;
  const child = spawn(require('electron'), [fileURLToPath(import.meta.url)], {env, stdio: 'inherit'});
  const timer = setTimeout(() => child.kill(), 60_000);
  process.exitCode = await new Promise(resolve => child.once('exit', code => resolve(code ?? 1)));
  clearTimeout(timer);
  fs.rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
}
