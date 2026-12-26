// A model from a website, with every part of the app in its place: the real desktop app (desktop/main.cjs), its daemon, a run with
// the step that wants a model (website_step.py) and the tool over MCP. Invented are the two websites (website_stand_in/server.mjs), which stand at the addresses of the real ones,
// and the agent program (website_stand_in/agent.py). Run with Node after `npm run build`; it starts Electron itself.
// WEBSITE_RUN_TRACE=1 prints the log of every run and what the agent program did.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import fs from 'node:fs';
import {createRequire} from 'node:module';
import path from 'node:path';
import {setTimeout as delay} from 'node:timers/promises';
import {fileURLToPath} from 'node:url';

import {root} from '../helpers/places.mjs';

const require = createRequire(import.meta.url);
const script = fileURLToPath(import.meta.url);
const tempRoot = path.join(root, '.cache', 'tmp');
const run = process.env.WEBSITE_RUN_DIR;

/** The only program on the search path of the app, so that no real one can be started. */
function installAgent(dir) {
  const quoted = [path.join(root, '.venv', 'bin', 'python'), '-B', path.join(root, 'tests/backend/helpers/website_stand_in/agent.py'), dir]
    .map(part => `'${part.replaceAll("'", `'\\''`)}'`).join(' ');
  fs.mkdirSync(path.join(dir, 'bin'));
  fs.writeFileSync(path.join(dir, 'bin', 'claude'), `#!/bin/sh\nexec ${quoted} "$@"\n`, {mode: 0o755});
}

async function launch() {
  assert.notEqual(process.platform, 'win32', 'the agent program of this test is a shell script');
  assert.ok(fs.existsSync(path.join(root, 'dist', 'index.html')), 'run `npm run build` first: the app shows its interface');
  fs.mkdirSync(tempRoot, {recursive: true});
  const dir = fs.mkdtempSync(path.join(tempRoot, 'website-run-'));
  installAgent(dir);
  const nowhere = 'http://127.0.0.1:9';
  const env = {...process.env, HOME: dir, TMPDIR: dir, XDG_CONFIG_HOME: dir, XDG_CACHE_HOME: dir, XDG_DATA_HOME: dir, PATH: path.join(dir, 'bin'),
    HTTP_PROXY: nowhere, HTTPS_PROXY: nowhere, http_proxy: nowhere, https_proxy: nowhere, NO_PROXY: '127.0.0.1,localhost', no_proxy: '127.0.0.1,localhost',
    ASSET_STUDIO_DATA_DIR: path.join(dir, 'store'), ASSET_STUDIO_CORE_PORT: process.env.ASSET_STUDIO_CORE_PORT ?? '4178', ASSET_STUDIO_DEV_CLOUD: '0',
    PYTHONDONTWRITEBYTECODE: '1', PYTHONPATH: path.join(root, 'tests/backend/helpers/website_stand_in/daemon'), WEBSITE_RUN_DIR: dir};
  for (const name of ['ELECTRON_RUN_AS_NODE', 'ASSET_STUDIO_TOKEN', 'CLAUDE_CONFIG_DIR']) delete env[name];
  try {
    const child = spawn(require('electron'), ['--disable-background-networking', '--disable-gpu', '--no-proxy-server', script], {cwd: root, env, stdio: 'inherit'});
    const watchdog = setTimeout(() => { console.error('Electron took more than six minutes'); child.kill(); }, 360_000);
    const [code, signal] = await once(child, 'exit');
    clearTimeout(watchdog);
    assert.ok(code === 0 && fs.existsSync(path.join(dir, 'passed')), `the Electron part failed (${signal ?? code})`);
  } finally {
    fs.rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 200});
  }
}

if (process.versions.electron) {
  const {app, dialog} = require('electron');
  assert.ok(run && path.dirname(path.resolve(run)) === tempRoot, 'start this test with Node');
  const {startStandIns} = await import('../helpers/website_stand_in/server.mjs');
  const websites = JSON.parse(fs.readFileSync(path.join(root, 'core_daemon/data/websites.json'), 'utf8'));
  const host = site => new URL(websites[site].url).host;
  const standIns = await startStandIns({hosts: {[host('tripo')]: 'kiln', [host('meshy')]: 'garden'}});
  for (const [name, value] of Object.entries(standIns.switches)) app.commandLine.appendSwitch(name, value);
  app.setPath('userData', path.join(run, 'profile'));
  // The app has to quit like one that a person closes: only then does it stop its daemon.
  // Its exit code is 0 then, whatever happened, so the file `passed` tells whether all went well, up to its last moment.
  const passed = path.join(run, 'passed');
  const failed = why => { console.error(why); fs.rmSync(passed, {force: true}); app.quit(); };
  dialog.showErrorBox = (title, text) => failed(title + '\n' + text);
  require('../../../desktop/main.cjs');
  app.whenReady().then(() => exercise(standIns, websites)).catch(failed);
} else {
  await launch();
}

async function exercise({audit, lastModel}, websites) {
  const {app, BrowserWindow, nativeImage} = require('electron');
  const picture = nativeImage.createFromBitmap(Buffer.alloc(256 * 192 * 4, 0xb0), {width: 256, height: 192}).toDataURL();
  async function until(what, check, seconds = 60) {
    for (const end = Date.now() + seconds * 1000; Date.now() < end; await delay(150)) {
      const found = await check();
      if (found) return found;
    }
    throw Error('waited too long for ' + what + '\n' + JSON.stringify(told().slice(-6), null, 1));
  }
  /** What the agent program wrote down about itself, all its starts one after the other. */
  function told() {
    const file = path.join(run, 'agent.jsonl');
    return fs.existsSync(file) ? fs.readFileSync(file, 'utf8').trim().split('\n').map(line => JSON.parse(line)) : [];
  }
  const studio = await until('the window of the app', () => BrowserWindow.getAllWindows().find(({webContents: page}) =>
    !page.isLoading() && page.getURL().endsWith('/dist/index.html')));
  /** What the interface does goes through its own bridge. */
  const inStudio = code => studio.webContents.executeJavaScript(code);
  async function ask(route, method = 'GET', body) {
    const request = {route, method, contentType: 'application/json', locale: 'zh-CN', ...(body ? {body: JSON.stringify(body)} : {})};
    const {status, text} = await inStudio(`window.assetStudio.request(${JSON.stringify(request)})
      .then(({status, body}) => ({status, text: new TextDecoder().decode(body)}))`);
    assert.equal(status, 200, route + ': ' + text);
    return JSON.parse(text);
  }
  const start = async (site, prompt, more = {}) =>
    (await ask('/workflow/runs', 'POST', {workflow: 'model_3d.standard', input: {site, prompt, ...more}, title: prompt})).run.id;
  const reaches = (id, status) => until(id + ' to be ' + status, async () => {
    const {run: now} = await ask('/workflow/runs/' + encodeURIComponent(id));
    assert.ok(now.status === status || !['failed', 'cancelled', 'interrupted', 'completed', 'waiting_human'].includes(now.status),
      now.status + ' instead of ' + status + ': ' + JSON.stringify([now.error, now.interrupts, told().slice(-4)], null, 1));
    return now.status === status && now;
  });
  async function logOf(id) {
    const {events} = await ask('/workflow/runs/' + encodeURIComponent(id) + '/events?after=0');
    const lines = events.filter(({kind}) => kind === 'log').map(({payload}) => payload.text);
    if (process.env.WEBSITE_RUN_TRACE) console.log(lines.join('\n') + '\n' + told().map(line => JSON.stringify(line).slice(0, 400)).join('\n'));
    return lines;
  }

  const windowOf = site => BrowserWindow.getAllWindows().find(win => win.getTitle().startsWith(websites[site].label));
  const inPage = (site, code) => windowOf(site).contentView.children[0].webContents.executeJavaScript(code);
  /** The person opens the site with the button of the app, signs in and closes the window. */
  async function signIn(site) {
    await inStudio(`window.assetStudio.openProvider(${JSON.stringify(site)}).then(() => {})`);
    assert.equal(windowOf(site).isVisible(), true);
    await inPage(site, 'document.querySelector("form").requestSubmit()');
    await until('the page after the sign-in', () => inPage(site, 'document.querySelectorAll("form").length === 0 && document.readyState === "complete"').catch(() => false));
    windowOf(site).close();
    await until('the window to close', () => !windowOf(site));
  }
  /** The run has the file of the work that was made last on the site, under the task its agent had. */
  async function delivered(site, kind, {digest}, log) {
    const saved = await inStudio(`window.assetStudio.request({route: ${JSON.stringify('/assets/' + digest.assetId + '/file')}, method: 'GET'})
      .then(({body}) => Array.from(body))`);
    assert.deepEqual(Buffer.from(saved), lastModel(kind), 'the library has what the site made');
    const {source} = (await ask('/assets')).assets.find(({id}) => id === digest.assetId);
    assert.equal(source, site);
    assert.ok(log.some(line => line.includes(websites[site].label)) && !log.some(line => line.includes('没有成功')), log.join('\n'));
    await until('the page to be let go', async () => (await inStudio('window.assetStudio.providerWindows.getState()')).length === 0, 10);
    assert.equal(windowOf(site), undefined, 'the window that was opened for the task is gone');
  }

  await until('the desktop app to be connected', async () => (await ask('/workflow/providers')).providers.every(({desktopOnline}) => desktopOnline));

  // ---------------------------------------------------------------- from a site where nobody is signed in to the model
  const bell = await start('tripo', '铜铃', {imageBase64: picture});
  const {interrupts: [question]} = await reaches(bell, 'waiting_human');
  assert.deepEqual([question.kind, question.personOnly, question.data.provider], ['manual_action', true, 'tripo']);
  assert.match(question.title, /登录/);
  assert.deepEqual(told(), [], 'a site without cookies needs no model to tell that nobody is signed in');
  await signIn('tripo');
  await ask('/workflow/runs/' + encodeURIComponent(bell) + '/resume', 'POST', {interruptId: question.interruptId, action: 'approve'});
  const made = await reaches(bell, 'completed');
  assert.equal(made.digest.summary, 'glazed piece, 20 clay', 'the person reads what the agent chose');
  const lines = await logOf(bell);
  await delivered('tripo', 'kiln', made, lines);
  assert.equal(audit.started.kiln.length, 1);
  const [{text, picture: sent, kind}] = audit.started.kiln;
  const {task: brief} = told().find(({task}) => task);
  assert.deepEqual([text, kind, sent.name], ['铜铃', 'glazed', brief.file]);
  assert.ok(sent.bytes.length > 60, 'the picture arrived');
  const [begun] = told().filter(({tools}) => tools);
  assert.deepEqual([begun.tools, begun.resources, begun.builtin], [['provider_browser'], 0, ''], 'the agent has the page and nothing else');
  assert.ok(told().some(({judged, signedIn}) => judged && signedIn), 'with cookies the agent program says who is signed in');
  assert.ok(told().filter(({action}) => action).every(({action, picture: shown}) => action === 'finish' ? !shown.length : shown[0] === 'image/jpeg'),
    'every answer about the page came with its picture');
  for (const line of ['上传参考图', '点击“Fire it”', '点击“GLB”']) assert.ok(lines.includes(line), line + ' in\n' + lines.join('\n'));
  console.log('PASS: question, sign-in by the person, picture and text to the first site, its model in the library');

  // ---------------------------------------------------------------- the other site, with a program that does not exit
  await signIn('meshy');
  fs.writeFileSync(path.join(run, 'stay'), '');
  const rabbit = await start('meshy', 'うさぎの壺', {imageBase64: picture});
  await delivered('meshy', 'garden', await reaches(rabbit, 'completed'), await logOf(rabbit));
  assert.deepEqual(audit.started.garden.map(({text: wish, picture: given}) => [wish, Boolean(given)]), [['うさぎの壺', true]]);
  fs.rmSync(path.join(run, 'stay'));
  console.log('PASS: the same steps on a site with another layout and language, and a program that stays after its model is accepted');

  // ---------------------------------------------------------------- the program dies after it has started a generation
  fs.writeFileSync(path.join(run, 'linger'), '');
  const before = told().length;
  const moon = await start('meshy', '月の皿');
  const {pid} = await until('the agent to start a generation', () => told().slice(before).find(({lingers}) => lingers));
  assert.equal(audit.started.garden.length, 2);
  process.kill(pid, 'SIGKILL');
  const taken = await reaches(moon, 'completed');  // no question on the way: `reaches` fails when there is one
  const log = await logOf(moon);
  await delivered('meshy', 'garden', taken, log);
  const briefs = told().slice(before).filter(({task}) => task).map(({task}) => task);
  assert.equal(briefs.length, 2);
  assert.deepEqual([briefs[0].earlier, briefs[0].models], [[], []]);
  assert.deepEqual(briefs[1].earlier.map(({kind: how, what, ended}) => [how, what, ended > briefs[1].began]), [['broke_off', null, true]], 'the next session is told');
  assert.equal(briefs[1].began, briefs[0].began, 'it is the same task');
  assert.equal(audit.started.garden.length, 2, 'the agent took the model it found in the list of the site');
  assert.equal(taken.digest.summary, '一覧にあった作品です');
  assert.ok(log.some(line => line.includes('没有做完')), log.join('\n'));
  console.log('PASS: a killed agent program is followed by a session that takes the finished model from the site');

  // ---------------------------------------------------------------- the person stops a run, then closes the app in the middle of one
  const lingering = async wish => {
    const from = told().length;
    fs.writeFileSync(path.join(run, 'linger'), '');
    const id = await start('meshy', wish);
    await until('the agent to start a generation', () => told().slice(from).find(({lingers}) => lingers));
    return id;
  };
  const stopped = await lingering('古い皿 2');
  await ask('/workflow/runs/' + encodeURIComponent(stopped) + '/cancel', 'POST');
  await until('the stopped run to say that the site goes on', async () =>
    (await ask('/workflow/runs/' + encodeURIComponent(stopped))).run.error?.includes('会接着做完'));
  await lingering('星の皿');
  assert.ok(windowOf('meshy'), 'the site is open for the agent');
  console.log('PASS: a stopped run says what goes on without it');
  fs.writeFileSync(path.join(run, 'passed'), '');
  studio.close();  // an error on the way out shows a box, which makes this program fail
  await once(app, 'quit');
}
