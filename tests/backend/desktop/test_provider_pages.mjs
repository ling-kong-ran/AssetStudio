// The desktop side of core_daemon/website_task.py: an agent's commands on two invented websites (website_stand_in/), in the
// hidden windows the app uses. Run with Node; it starts Electron and a daemon of its own.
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
const run = process.env.PROVIDER_PAGES_DIR;
const contract = JSON.parse(fs.readFileSync(path.join(root, 'tests/backend/helpers/fixtures/website_contract.json'), 'utf8'));
const picture = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aPfMAAAAASUVORK5CYII=', 'base64');

async function launch() {
  fs.mkdirSync(tempRoot, {recursive: true});
  const dir = fs.mkdtempSync(path.join(tempRoot, 'provider-pages-'));
  try {
    const env = {...process.env, TEMP: dir, TMP: dir, TMPDIR: dir, XDG_CONFIG_HOME: dir, XDG_CACHE_HOME: dir, XDG_DATA_HOME: dir,
      PYTHONDONTWRITEBYTECODE: '1', ASSET_STUDIO_DATA_DIR: path.join(dir, 'store'), PROVIDER_PAGES_DIR: dir};
    delete env.ELECTRON_RUN_AS_NODE;
    delete env.ASSET_STUDIO_TOKEN;
    const child = spawn(require('electron'), ['--disable-background-networking', '--disable-gpu', script], {cwd: root, env, stdio: 'inherit'});
    const watchdog = setTimeout(() => { console.error('Electron took more than four minutes'); child.kill(); }, 240_000);
    const [code, signal] = await once(child, 'exit');
    clearTimeout(watchdog);
    assert.equal(code, 0, 'the Electron part failed' + (signal ? ' (' + signal + ')' : ''));
  } finally {
    assert.equal(path.dirname(path.resolve(dir)), tempRoot);
    fs.rmSync(dir, {recursive: true, force: true, maxRetries: 10, retryDelay: 300});
  }
}

// ---------------------------------------------------------------- pages of the test, on the hosts of the stand-ins
const plain = (body, head = '') => `<!doctype html><meta charset=utf-8><title>Bench</title>${head}<body style="margin:0;font:16px sans-serif">${body}`;
const PAGES = {
  '/bench': plain(`
    <button id=under style="position:absolute;left:20px;top:20px;width:160px;height:40px" onclick="hits.push('under')">Under</button>
    <div style="position:absolute;left:0;top:0;width:220px;height:80px;background:#ddd">A notice</div>
    <button style="position:absolute;left:20px;top:100px;width:160px;height:40px" onclick="hits.push('free')">Free</button>
    <button id=turning style="position:absolute;left:20px;top:150px;width:160px;height:40px" onclick="hits.push('turning')">First name</button>
    <label style="position:absolute;left:240px;top:20px">Secret <input type=password id=secret value=hidden></label>
    <label style="position:absolute;left:240px;top:60px">Card <input id=card autocomplete="billing cc-number" value=4111></label>
    <label style="position:absolute;left:240px;top:100px">Note <input id=note value=old></label>
    <label style="position:absolute;left:240px;top:140px">Thief <input id=thief onfocus="secret.focus()"></label>
    <iframe src=/inside style="position:absolute;left:600px;top:20px;width:300px;height:120px;border:0"></iframe>
    <a style="position:absolute;left:20px;top:220px" href="https://talk.elsewhere.test/room">Another website</a>
    <a style="position:absolute;left:20px;top:250px" href="/bench2" target=_blank>A new window</a>
    <a style="position:absolute;left:20px;top:280px" href="https://files.depot.test/gone">A file that is gone</a>
    <a style="position:absolute;left:20px;top:310px" href="https://accounts.google.com/">Sign in elsewhere</a>
    <button style="position:absolute;left:20px;top:340px;width:160px;height:40px" onclick="made()">Made here</button>
    <div style="position:absolute;left:240px;top:200px;width:300px;height:160px;overflow:auto" id=box><div style="height:900px;padding:8px">Inner
      <button style="margin-top:700px" onclick="hits.push('deep')">Deep</button></div></div>
    <div id=rich contenteditable role=textbox aria-label=Rich style="position:absolute;left:600px;top:200px;width:300px;height:60px">before</div>
    <bench-field style="position:absolute;left:600px;top:290px"></bench-field>
    <p style="position:absolute;top:1400px">The end</p>
    <script>
      hits = [];
      customElements.define('bench-field', class extends HTMLElement {
        constructor() { super(); this.attachShadow({mode: 'open'}).innerHTML = '<input aria-label=Shadow><button>Shadow button</button>';
          this.shadowRoot.querySelector('button').onclick = () => hits.push('shadow'); }
      });
      addEventListener('keydown', event => hits.push(event.key + ':' + event.isTrusted));
      async function made() {
        const link = document.createElement('a');
        link.href = URL.createObjectURL(await (await fetch('/model')).blob());
        link.click();  // no download attribute: the page goes to an address of its own making
      }
    </script>`),
  '/bench2': plain('<h1>Second page</h1><button onclick="window.open(\'about:blank\')">Empty window</button><button onclick="this.textContent = String(confirm(\'Throw it away?\'))">Throw away</button><button onclick="document.open()">Wipe</button>'),
  '/inside': plain('<button style="width:300px;height:120px">Inside a frame</button>'),
  '/stuck': plain('<h1>Leaving asks</h1><button>Something</button><script>addEventListener("beforeunload", event => event.preventDefault())</script>'),
  '/many': plain(Array.from({length: 300}, (_, i) => `<button style="width:30px;height:16px;padding:0">${i}</button>`).join('') +
    `<dialog id=d>Question <button>The answer</button></dialog><script>d.showModal()</script>`),
  '/slow': plain('<h1>Ready to read</h1><button>Go on</button><img src=/never>'),
  '/never': null,
  // Everything a script of the page cannot look into: a frame over a button, a field, a password.
  '/closed': plain(`
    <button style="position:absolute;left:20px;top:20px;width:160px;height:40px" onclick="hits.push('under')">Under a frame</button>
    <bench-check style="position:absolute;left:20px;top:20px;width:160px;height:40px"></bench-check>
    <bench-form style="position:absolute;left:20px;top:120px"></bench-form>
    <script>
      hits = [];
      let check, form;
      customElements.define('bench-check', class extends HTMLElement {
        constructor() { super(); check = this.attachShadow({mode: 'closed'}); check.innerHTML = '<iframe src=/inside style="border:0;width:160px;height:40px"></iframe>'; }
      });
      customElements.define('bench-form', class extends HTMLElement {
        constructor() { super(); form = this.attachShadow({mode: 'closed'}); form.innerHTML = '<input id=wish value=old style="width:200px"> <input id=word type=password style="width:200px"><p style="height:2000px"></p>'; }
      });
      const place = name => { const box = form.getElementById(name).getBoundingClientRect(); return [box.x + box.width / 2, box.y + box.height / 2, innerWidth]; };
      const held = () => [form.getElementById('wish').value, form.getElementById('word').value];
      const intoFrame = () => { const frame = check.querySelector('iframe'); frame.focus(); frame.contentDocument.querySelector('button').focus(); };
    </script>`),
  '/closes': plain('<h1>Goes away</h1><button onclick="window.close()">Close</button><button onclick="window.open(\'/passing\')">Small window</button>'),
  '/passing': plain('<h1>One moment</h1><script>setTimeout(() => window.close(), 700)</script>'),
  // Example text that types itself, a button with a clock, a part that is built anew all the time, and one that is not the same any more.
  '/restless': plain(`<textarea id=wish style="width:300px;height:60px"></textarea> <button id=clock onclick="hits.push('clock')"></button><div id=part></div>
    <script>
      hits = [];
      let n = 0, pressed = false;
      onmousedown = () => { pressed = true; };
      onmouseup = () => { pressed = false; };
      setInterval(() => {
        n++;
        wish.placeholder = 'An old teapot'.slice(0, n % 14) + '|';
        clock.textContent = 'Link valid for ' + (900 - n);
        if (pressed) return;  // nobody could click a button that is replaced in the middle of the click
        part.innerHTML = '<p>Working, ' + n + ' %</p><button>Save</button> <select><option>OBJ<option>GLB</select> <input type=file style="display:none">';
        part.querySelector('button').onclick = () => hits.push('save');
        part.querySelector('select').onchange = event => hits.push(event.target.value);
        part.querySelector('input').onchange = event => hits.push(event.target.files[0].name);
      }, 100);
    </script>`),
  // The site answers after a while: once with something new, once with a word that does not stay.
  '/patient': plain(`<button onclick="ask('Made')">Make</button><button onclick="ask('Too small, nothing was made')">Make small</button><button onclick="fetch('/never')">Ask in vain</button><p id=news>Balance 100</p>
    <script>async function ask(word) { await fetch('/late'); news.textContent = word; if (word !== 'Made') setTimeout(() => { news.textContent = 'Balance 100'; }, 3500); }</script>`),
  '/late': {html: '{}', seconds: 1.4},
  '/pane': plain(`<h1>Terms</h1><div id=box style="position:absolute;left:700px;top:60px;width:300px;height:300px;overflow:auto">${'<p>Words to read.</p>'.repeat(40)}<button>Accept</button></div>`),
  '/long': plain(`<p>${'The page behind says much. '.repeat(120)}</p>
    <div style="position:absolute;left:200px;top:60px;width:420px;background:#fff;padding:20px">This piece costs 60 and the balance is 40. <button>Go on</button></div>
    <div style="height:0">${Array.from({length: 150}, (_, i) => `<button style="width:20px;height:12px;padding:0;font-size:8px">${i}</button>`).join('')}<input aria-label="Last field"></div>`),
  '/later': plain(`<p id=state>In the queue: 9</p><script>let n = 9; const timer = setInterval(() => { state.textContent = 'In the queue: ' + --n; }, 300);
    setTimeout(() => { clearInterval(timer); state.textContent = 'Ready to save'; }, 2600);</script>`),
};

if (process.versions.electron) {
  const {app} = require('electron');
  assert.ok(run && path.dirname(path.resolve(run)) === tempRoot, 'start this test with Node');
  const {startStandIns} = await import('../helpers/website_stand_in/server.mjs');
  const standIns = await startStandIns({hosts: {'www.kiln.test': 'kiln', 'garden.test': 'garden'}, pages: PAGES});
  for (const [name, value] of Object.entries(standIns.switches)) app.commandLine.appendSwitch(name, value);
  require('../../../desktop/hiddenPage.cjs').drawCovered(app);
  app.setPath('userData', path.join(run, 'profile'));
  app.on('window-all-closed', () => {});
  app.whenReady().then(() => exercise(standIns)).then(() => app.exit(0)).catch(error => { console.error(error); app.exit(1); });
} else {
  await launch();
}

async function exercise(standIns) {
  const {BrowserWindow, dialog, nativeImage, session} = require('electron');
  require('../../../desktop/i18n.cjs').setLocale('en');
  const {createGateway} = require('../../../desktop/service.cjs');
  const {createProviderSessions} = require('../../../desktop/providerSession.cjs');
  const {createProviderViews, onSite} = require('../../../desktop/providerView.cjs');
  const {audit} = standIns;
  const main = new BrowserWindow({width: 900, height: 600});
  await main.loadURL('about:blank');
  const gateway = createGateway({root});
  const uploads = [], sent = [];
  const watched = {request: (route, ...rest) => { uploads.push(new URL(route, 'http://x')); return gateway.request(route, ...rest); }};
  // The daemon accepts these two names as the source of a model; what they stand for here are the invented sites.
  const sites = new Map([['tripo', {name: 'Kiln', url: 'https://www.kiln.test/', domain: 'kiln.test'}],
    ['meshy', {name: 'Garden', url: 'https://garden.test/', domain: 'garden.test'}]]);
  for (const [kind, site] of sites) site.partition = `persist:${kind}-pages`;
  const views = createProviderViews({sites, gateway: watched, tempRoot: run, parent: () => main, holdMs: 6000,
    sessions: createProviderSessions({providers: sites, userDataDir: path.join(run, 'profile')}),
    send: (channel, value) => sent.push([channel, value])});
  const file = path.join(run, 'run7_pot_1_1.png');
  fs.writeFileSync(file, picture);

  const replies = [];
  async function ask(kind, task, action, fields = {}) {
    const began = Date.now();
    const reply = await views.run({type: 'provider.browser', provider: kind, ...(task ? {task} : {}), action, ...fields});
    assert.ok(Date.now() - began < 20_000, action + ' was answered in time');
    if (process.env.PROVIDER_PAGES_TRACE) console.log(Date.now() - began, kind, task, action, JSON.stringify(fields), JSON.stringify({...reply, screenshot: Boolean(reply.screenshot)}));
    replies.push([action, reply]);
    return reply;
  }
  async function done(...args) {
    const reply = await ask(...args);
    assert.equal(reply.ok, true, JSON.stringify({...reply, screenshot: undefined}));
    if (reply.screenshot === null) assert.fail('a hidden window has a picture');
    return reply;
  }
  async function refused(code, ...args) {
    const reply = await ask(...args);
    assert.equal(reply.code, code, JSON.stringify({...reply, screenshot: undefined}));
    assert.equal(reply.ok, false);
    return reply;
  }
  const pick = ({elements}, role, name) => {
    const found = elements.filter(el => el.role === role && (name instanceof RegExp ? name.test(el.name) : el.name === name));
    assert.equal(found.length, 1, `${role} ${name}: ` + JSON.stringify(elements));
    return found[0].n;
  };
  const windowOf = kind => BrowserWindow.getAllWindows().find(win => win.getTitle().startsWith(sites.get(kind).name));
  const inPage = (kind, code) => windowOf(kind).contentView.children[0].webContents.executeJavaScript(code);
  /** The middle of something in the picture, as an agent that looks at the picture would name it. */
  const spot = (kind, view, selector) => pointAt(kind, view, `(() => { const b = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
      return [b.left + b.width / 2, b.top + b.height / 2, innerWidth]; })()`);
  async function pointAt(kind, {screenshot}, code) {
    const [x, y, width] = await inPage(kind, code);
    return {x: Math.round(x * screenshot.width / width), y: Math.round(y * screenshot.width / width)};
  }
  async function waitFor(kind, task, view, until) {
    for (let i = 0; i < 20; i++) {
      if (until(view)) return view;
      await ask(kind, task, 'state', {view: view.view, seconds: 1});
      view = await done(kind, task, 'look');
      assert.ok(i < 19, 'waited for too long: ' + view.text);
    }
  }
  const hidden = () => assert.deepEqual(BrowserWindow.getAllWindows().filter(win => win !== main && win.isVisible() && win.getOpacity() > 0), [],
    'no window appears in front of the person');

  try {
    await signIn();
    await twoSites();
    await obstacles();
    await outOfReach();
    await restless();
    await patience();
    await goingAway();
    await downloads();
    await holding();
    shapes();
  } finally {
    gateway.close();
    await standIns.close();
  }

  async function signIn() {
    assert.deepEqual(await ask('tripo', null, 'session'), {ok: true, hasCookies: false});
    assert.deepEqual([views.list(), BrowserWindow.getAllWindows().length], [[], 1], 'cookies are looked at without a window');
    const door = await done('tripo', null, 'look');
    assert.deepEqual(door.elements.map(({role, name, value}) => [role, name, value]),
      [['textbox', 'Mail', ''], ['textbox', 'Pass phrase', null], ['textbox', 'Code from your phone', null], ['button', 'Come in', null]]);
    assert.equal(BrowserWindow.getAllWindows().length, 1, 'the window was opened only for this look');
    assert.ok(!sent.some(([channel, value]) => channel === 'studio:provider-windows' && value.length), 'the check shows no icon');
    for (const kind of sites.keys()) {
      await views.open(kind);
      assert.equal(windowOf(kind).isVisible(), true);
      await inPage(kind, 'document.querySelector("form").requestSubmit()');
      for (let i = 0; i < 60 && !await inPage(kind, 'document.querySelectorAll("form").length === 0').catch(() => false); i++) await delay(100);
      windowOf(kind).close();
    }
    assert.deepEqual(await ask('tripo', null, 'session'), {ok: true, hasCookies: true});
    console.log('PASS: the sign-in check takes no page, shows nothing and closes what it opened');
  }

  /** Everything by what a person sees: a drop area, a question, icons without a name, a menu under the mouse. */
  async function kiln(task, words) {
    const w = words ? {drop: /photo goes/, tell: 'What do you wish for', glazed: 'Shiny', start: 'Begin', yes: 'Fine', bundle: 'Everything'}
      : {drop: /Drop a picture/, tell: 'Tell us about the piece', glazed: 'Glazed', start: 'Fire it', yes: 'Go ahead', bundle: 'Bundle'};
    const before = audit.started.kiln.length;
    let view = await done('tripo', task, 'look');
    hidden();
    assert.deepEqual(views.list(), [{provider: 'tripo', name: 'Kiln', visible: false, working: true}]);
    assert.deepEqual(view.elements.find(el => el.name === w.start).state, ['disabled']);
    view = await done('tripo', task, 'upload', {view: view.view, element: pick(view, 'generic', w.drop), file});
    assert.ok(view.text.includes('run7_pot_1_1.png'), 'the page took the file from a field that was never part of it');
    hidden();
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', w.tell), text: 'a pot "A&B"\nwith a lid'});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'radio', w.glazed)});
    assert.deepEqual(view.elements.find(el => el.name === w.glazed).state, ['selected']);
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', w.start)});
    assert.equal(audit.started.kiln.length, before, 'the question comes first');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', w.yes)});
    assert.equal(audit.started.kiln.length, before + 1);
    assert.deepEqual(audit.started.kiln.at(-1), {text: 'a pot "A&B"\nwith a lid', picture: {name: 'run7_pot_1_1.png', bytes: [...picture]}, kind: 'glazed'});
    const icons = found => found.elements.filter(el => el.role === 'generic' && el.name === '' ).length;
    view = await waitFor('tripo', task, view, found => icons(found) >= 2);
    assert.ok(!view.elements.some(el => el.name === 'GLB'), 'the menu is closed');
    const at = await spot('tripo', view, '.tool:nth-child(3)');
    const shown = nativeImage.createFromBuffer(Buffer.from(view.screenshot.jpeg, 'base64'));
    assert.deepEqual(shown.getSize(), {width: view.screenshot.width, height: view.screenshot.height});
    const [blue, green, red] = shown.toBitmap().subarray(4 * ((at.y - 15) * view.screenshot.width + at.x - 15));
    assert.ok(Math.abs(red - 0x45) < 12 && Math.abs(green - 0x3c) < 12 && Math.abs(blue - 0x50) < 12, 'the picture shows the icon there: ' + [red, green, blue]);
    view = await done('tripo', task, 'hover', {view: view.view, ...at});
    assert.ok(view.elements.some(el => el.name === 'GLB'), 'the menu is open');
    await delay(400);
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'generic', w.bundle)});
    view = await waitFor('tripo', task, view, found => found.refused.length);
    assert.deepEqual([view.refused[0].name, view.refused[0].reason, view.filed], ['piece.glb', 'not a GLB file', []]);
    view = await done('tripo', task, 'hover', {view: view.view, ...at});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'generic', 'GLB')});
    view = await waitFor('tripo', task, view, found => found.filed.length);
    assert.equal(view.url, 'https://www.kiln.test/', 'the other host was never visited');
    assert.equal(view.downloading, 0);
    await filed(view, 'tripo', task);
    assert.deepEqual(await ask('tripo', task, 'release'), {ok: true});
    assert.equal(windowOf('tripo'), undefined, 'the window that was opened for the task is gone');
    hidden();
    console.log('PASS: drop area, question, icon without a name, menu under the mouse, file on another host');
  }

  async function filed(view, source, task) {
    const [{assetId, name, at}] = view.filed;
    assert.ok(name.endsWith('.glb') && Math.abs(at - Date.now() / 1000) < 60);
    const saved = await gateway.request('/assets/' + assetId + '/file');
    assert.deepEqual(Buffer.from(await saved.arrayBuffer()), standIns.lastModel(source === 'tripo' ? 'kiln' : 'garden'));
    const search = uploads.filter(url => url.pathname === '/assets').at(-1).searchParams;
    assert.deepEqual(Object.fromEntries(search), {source, name, task});
    assert.deepEqual(sent.filter(([channel]) => channel === 'studio:asset').at(-1)[1].asset.id, assetId);
  }

  async function garden(task, words) {
    const w = words ? {picture: '写真', tell: '内容', format: '種類', start: '始める · 20 粒', save: '受け取る'}
      : {picture: '画像を選ぶ', tell: '説明', format: '形式', start: '作る · 20 枚', save: '保存'};
    const before = audit.started.garden.length;
    let view = await done('meshy', task, 'look');
    assert.deepEqual([view.elements[0].role, view.elements[0].name], ['file', w.picture], 'a hidden file field is listed');
    assert.deepEqual(view.elements.find(el => el.name === (words ? '一覧' : '作品')).state, ['selected']);
    view = await done('meshy', task, 'upload', {view: view.view, element: 1, file});
    view = await done('meshy', task, 'type', {view: view.view, element: pick(view, 'textbox', w.tell), text: 'うさぎの壺'});
    assert.equal(view.elements.find(el => el.name === w.tell).value, 'うさぎの壺', 'React kept the text');
    const list = await refused('WRONG_ELEMENT', 'meshy', task, 'click', {view: view.view, element: pick(view, 'combobox', w.format)});
    assert.equal(list.sent, false);
    view = await done('meshy', task, 'click', {view: list.view, element: pick(list, 'option', 'GLB')});
    assert.equal(view.elements.find(el => el.name === w.format).value, 'GLB');
    const saves = found => found.elements.filter(el => el.name === w.save);
    const old = saves(view).length;
    view = await done('meshy', task, 'click', {view: view.view, element: pick(view, 'button', w.start)});
    assert.equal(audit.started.garden.length, before + 1);
    assert.deepEqual(audit.started.garden.at(-1), {text: 'うさぎの壺', picture: {name: 'run7_pot_1_1.png', bytes: [...picture]}});
    view = await waitFor('meshy', task, view, found => saves(found).length > old);
    view = await done('meshy', task, 'click', {view: view.view, element: saves(view)[0].n});
    view = await waitFor('meshy', task, view, found => found.filed.length);
    assert.equal(view.filed[0].name, '作品.glb');
    assert.equal(view.url, 'https://garden.test/');
    assert.equal(BrowserWindow.getAllWindows().filter(win => win !== main).length, 1, 'no second window');
    await filed(view, 'meshy', task);
    assert.deepEqual(await ask('meshy', task, 'release'), {ok: true});
    console.log('PASS: hidden file field, controlled React field, list of the system, table of works, new window that sends on');
  }

  /** A model from each site, then once more on pages that say everything with other words: the records are the same. */
  async function twoSites() {
    async function record(words, tasks) {
      audit.words = words;
      const steps = [], ends = [];
      for (const [site, task] of [[kiln, tasks[0]], [garden, tasks[1]]]) {
        const from = replies.length;
        await site(task, words);
        for (const [action, {ok, code, sent: received, elements}] of replies.slice(from)) {
          // The first model is on the page the second time, with buttons and icons of its own.
          if (action !== 'state' && action !== 'look') steps.push({action, ok, code, received,
            elements: elements?.filter(({role}) => role !== 'button' && role !== 'generic').map(({role, state}) => [role, state])});
        }
        // Whether a file is there when the click answers is a matter of time. What the task got in the end is not.
        const {filed: got, refused: not} = replies.slice(from).findLast(([, reply]) => reply.filed)[1];
        ends.push([got.length, not.map(({reason}) => reason)]);
      }
      return {steps, ends};
    }
    const first = await record(0, ['t1', 't2']);
    assert.deepEqual(await record(1, ['t3', 't4']), first);
    audit.words = 0;
    console.log('PASS: other words on the pages change nothing');
  }

  async function obstacles() {
    const task = 'bench';
    const go = url => done('tripo', task, 'go', {url: 'https://www.kiln.test' + url});
    const hits = () => inPage('tripo', 'hits');
    let view = await go('/bench');
    const under = await refused('COVERED', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Under')});
    assert.equal(under.sent, false);
    const stale = await refused('STALE_VIEW', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Free')});
    view = await done('tripo', task, 'click', {view: stale.view, element: pick(stale, 'button', 'Free')});
    assert.deepEqual(await hits(), ['free']);
    await inPage('tripo', 'turning.textContent = "Second name"');
    view = await refused('PAGE_CHANGED', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'First name')});
    view = await refused('NOT_IN_VIEW', 'tripo', task, 'click', {view: view.view, element: 500});
    const frame = await spot('tripo', view, 'iframe');
    view = await refused('COVERED', 'tripo', task, 'click', {view: view.view, ...frame});
    view = await refused('COVERED', 'tripo', task, 'hover', {view: view.view, ...frame});
    view = await refused('NOT_IN_VIEW', 'tripo', task, 'click', {view: view.view, x: view.screenshot.width, y: 5});
    for (const [role, name] of [['textbox', 'Secret'], ['textbox', 'Card'], ['textbox', 'Thief']]) {
      view = await refused('PROTECTED_FIELD', 'tripo', task, 'type', {view: view.view, element: pick(view, role, name), text: 'x'});
      assert.equal(view.sent, false);
    }
    assert.deepEqual(view.elements.filter(el => ['Secret', 'Card'].includes(el.name)).map(el => el.value), [null, null]);
    assert.deepEqual(await inPage('tripo', '[secret.value, card.value]'), ['hidden', '4111']);
    view = await refused('WRONG_ELEMENT', 'tripo', task, 'type', {view: view.view, element: pick(view, 'button', 'Free'), text: 'x'});
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', 'Note'), text: 'new'});
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', 'Rich'), text: 'after'});
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', 'Shadow'), text: 'inside'});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Shadow button')});
    assert.deepEqual(['Note', 'Rich', 'Shadow'].map(name => view.elements.find(el => el.name === name).value), ['new', 'after', 'inside']);
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', 'Note'), text: ''});
    assert.equal(view.elements.find(el => el.name === 'Note').value, '');
    const nothing = await refused('WRONG_ELEMENT', 'tripo', task, 'upload', {view: view.view, element: pick(view, 'button', 'Free'), file});
    assert.equal(nothing.sent, true, 'it was clicked to see whether it asks for a file');
    view = await done('tripo', task, 'press', {view: nothing.view, key: 'Escape'});
    view = await done('tripo', task, 'press', {view: view.view, key: 'Enter'});
    assert.deepEqual(await hits(), ['free', 'shadow', 'free', 'Escape:true', 'Enter:true', 'free'],
      'the key works like a real one: the button that was clicked last has the focus');
    await inPage('tripo', 'document.querySelector("iframe").contentDocument.querySelector("button").focus()');
    view = await refused('COVERED', 'tripo', task, 'press', {view: view.view, key: 'Enter'});

    const box = await spot('tripo', view, '#box');
    await inPage('tripo', 'box.scrollTop = 60');
    view = await refused('PAGE_CHANGED', 'tripo', task, 'click', {view: view.view, ...box});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Free')});
    assert.ok(!view.elements.some(el => el.name === 'Deep') && !view.text.includes('The end'));
    view = await done('tripo', task, 'scroll', {direction: 'down'});
    assert.ok(await inPage('tripo', 'scrollY') > 300);
    view = await done('tripo', task, 'scroll', {direction: 'up'});
    assert.equal(await inPage('tripo', 'scrollY'), 0);
    await inPage('tripo', 'scrollTo(0, 200)');
    view = await refused('PAGE_CHANGED', 'tripo', task, 'click', {view: view.view, x: 700, y: 500});
    view = await done('tripo', task, 'scroll', {direction: 'down', view: view.view, element: pick(view, 'textbox', 'Rich')});
    console.log('PASS: covered, stale, renamed, foreign frames, protected fields, focus that moves, shadow trees, keys, scrolling');

    view = await go('/bench');
    const changed = await ask('tripo', task, 'state', {view: view.view, seconds: 0.2, element: pick(view, 'textbox', 'Note')});
    assert.equal(changed.changed, false);
    await inPage('tripo', 'note.value = "other"');
    assert.equal((await ask('tripo', task, 'state', {view: view.view, seconds: 0})).changed, false, 'nobody asked for this element');
    assert.equal((await ask('tripo', task, 'state', {view: view.view, seconds: 5, element: pick(view, 'textbox', 'Note')})).changed, true);
    assert.equal((await ask('tripo', task, 'state', {view: 'v1', seconds: 5})).changed, true);
    const off = await refused('OFF_SITE', 'tripo', task, 'go', {url: 'https://talk.elsewhere.test/'});
    await refused('OFF_SITE', 'tripo', task, 'go', {url: 'http://www.kiln.test/'});
    await refused('OFF_SITE', 'tripo', task, 'go', {url: 'https://accounts.google.com/'});
    view = await done('tripo', task, 'look');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'link', 'Another website')});
    view = await waitFor('tripo', task, view, found => found.refused.length === 1);
    assert.deepEqual([view.url, view.refused[0].reason], [off.url, 'not a GLB file']);
    assert.ok(!audit.visited.some(url => url.includes('google')), 'a sign-in service is not reached while a task has the page');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'link', 'A new window')});
    assert.deepEqual([view.url, BrowserWindow.getAllWindows().length], ['https://www.kiln.test/bench2', 2], 'it opens in the page of the agent');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Empty window')});
    assert.equal(BrowserWindow.getAllWindows().length, 2);
    const showMessageBox = dialog.showMessageBox;
    const asks = new Promise(opened => { dialog.showMessageBox = () => new Promise(opened); });
    try {
      const began = Date.now();
      const waits = await refused('NO_PAGE', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Throw away')});
      assert.deepEqual([waits.sent, waits.error], [true, 'The page waits until the person answers a box of the system: Throw it away?']);
      assert.equal((await refused('NO_PAGE', 'tripo', task, 'look')).error, waits.error);
      assert.ok(Date.now() - began < 6000, 'it is said at once');
      (await asks)({response: 0, checkboxChecked: false});  // the person presses OK
    } finally {
      dialog.showMessageBox = showMessageBox;
    }
    view = await waitFor('tripo', task, view, found => found.elements.some(el => el.name === 'true'));
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Wipe')});
    assert.deepEqual([view.elements, view.text], [[], '']);
    await go('/stuck');
    await inPage('tripo', 'document.querySelector("button").click()');
    view = await go('/many');
    assert.equal(view.elements.length, 140);
    assert.ok(view.elements.some(el => el.name === 'The answer'), 'what lies on top is never cut off');
    const slow = await go('/slow');
    assert.ok(slow.text.includes('Ready to read'), 'a page that never finishes loading can be used');
    await done('tripo', task, 'click', {view: slow.view, element: pick(slow, 'button', 'Go on')});
    const bad = await refused('BAD_COMMAND', 'tripo', task, 'press', {view: 'v', key: 'Tab'});
    assert.deepEqual(bad, {ok: false, code: 'BAD_COMMAND', error: 'key must be Enter or Escape.', sent: false});
    await refused('BAD_COMMAND', 'tripo', task, 'upload', {view: 'v', element: 1, file: path.join(run, 'missing.png')});
    windowOf('tripo').contentView.children[0].webContents.forcefullyCrashRenderer();
    const crashed = await ask('tripo', task, 'look');
    if (!crashed.ok) assert.equal(crashed.code, 'NO_PAGE');
    view = await done('tripo', task, 'look');
    assert.equal(view.url, 'https://www.kiln.test/', 'after a crash the site opens anew');
    await ask('tripo', task, 'release');
    assert.deepEqual([onSite('https://kiln.test/', 'kiln.test'), onSite('https://a.kiln.test/x', 'kiln.test'), onSite('https://notkiln.test/', 'kiln.test'),
      onSite('https://kiln.test:8443/', 'kiln.test'), onSite('https://u@kiln.test/', 'kiln.test'), onSite('nonsense', 'kiln.test')],
      [true, true, false, false, false, false]);
    console.log('PASS: other addresses are fetched and never visited, new windows stay in the page, long and slow pages, crash');
  }

  function goTo(task, url) { return done('tripo', task, 'go', {url: 'https://www.kiln.test' + url}); }

  /** What lies in a closed shadow tree is in the picture only, and every place of an action can be a point of it. */
  async function outOfReach() {
    const task = 'reach';
    let view = await goTo(task, '/closed');
    const hits = () => inPage('tripo', 'hits');
    const frame = await spot('tripo', view, 'bench-check');
    for (const action of ['click', 'hover', 'scroll', 'type', 'upload']) {
      view = await refused('COVERED', 'tripo', task, action, {view: view.view, ...frame,
        ...(action === 'scroll' ? {direction: 'down'} : action === 'type' ? {text: 'x'} : action === 'upload' ? {file} : {})});
    }
    view = await refused('COVERED', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Under a frame')});
    await inPage('tripo', 'intoFrame()');
    view = await refused('COVERED', 'tripo', task, 'press', {view: view.view, key: 'Enter'});
    assert.ok(!view.elements.some(el => el.role === 'textbox'), 'the field is in the picture only');
    const wish = await pointAt('tripo', view, 'place("wish")');
    view = await done('tripo', task, 'type', {view: view.view, ...wish, text: 'a bell'});
    assert.deepEqual(await inPage('tripo', 'held()'), ['a bell', ''], 'it replaces what was there');
    view = await refused('PROTECTED_FIELD', 'tripo', task, 'type', {view: view.view, ...await pointAt('tripo', view, 'place("word")'), text: 'x'});
    assert.equal(view.sent, true, 'the click went there');
    view = await refused('WRONG_ELEMENT', 'tripo', task, 'type', {view: view.view, x: 900, y: 500, text: 'x'});
    assert.deepEqual([await inPage('tripo', 'held()'), await hits()], [['a bell', ''], []]);
    // The same points once the page has been scrolled.
    view = await done('tripo', task, 'scroll', {direction: 'down', view: view.view, x: 900, y: 300});
    assert.ok(await inPage('tripo', 'scrollY') > 100);
    await inPage('tripo', 'scrollTo(0, 60)');
    view = await done('tripo', task, 'look');
    view = await done('tripo', task, 'type', {view: view.view, ...await pointAt('tripo', view, 'place("wish")'), text: 'a gong'});
    assert.deepEqual(await inPage('tripo', 'held()'), ['a gong', '']);

    view = await goTo(task, '/pane');
    assert.deepEqual(view.elements, []);
    view = await done('tripo', task, 'scroll', {direction: 'down', view: view.view, ...await spot('tripo', view, '#box')});
    assert.ok(await inPage('tripo', 'box.scrollTop') > 100, 'the part under the point was scrolled');
    for (let i = 0; i < 12 && !view.elements.length; i++) {
      view = await done('tripo', task, 'scroll', {direction: 'down', view: view.view, ...await spot('tripo', view, '#box')});
    }
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Accept')});

    view = await goTo(task, '/long');
    assert.deepEqual([...view.cut].sort(), ['elements', 'text']);
    assert.ok(view.text.length <= 1800 && view.text.includes('This piece costs 60 and the balance is 40.'), view.text);
    pick(view, 'textbox', 'Last field');
    view = await goTo(task, '/bench2');
    assert.deepEqual(view.cut, []);
    await ask('tripo', task, 'release');
    console.log('PASS: closed shadow trees, a point for every action, a part that scrolls, what is cut off');
  }

  async function restless() {
    const task = 'restless';
    let view = await goTo(task, '/restless');
    const hits = () => inPage('tripo', 'hits');
    view = await done('tripo', task, 'type', {view: view.view, element: pick(view, 'textbox', /^A?n?.*\|$/), text: 'a clock'});
    assert.equal(await inPage('tripo', 'wish.value'), 'a clock');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Save')});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'option', 'GLB')});
    view = await done('tripo', task, 'upload', {view: view.view, element: 1, file});
    assert.deepEqual(await hits(), ['save', 'GLB', path.basename(file)], 'what replaced the element of the view was used');
    await delay(150);
    view = await refused('PAGE_CHANGED', 'tripo', task, 'click', {view: view.view, element: pick(view, 'button', /^Link valid/)});
    assert.match(view.error, /point of the picture/);
    view = await done('tripo', task, 'click', {view: view.view, ...await spot('tripo', view, '#clock')});
    assert.equal((await hits()).at(-1), 'clock');
    for (const more of [{}, {element: pick(view, 'button', 'Save')}, {element: pick(view, 'textbox', /\|$/)}]) {
      const still = await ask('tripo', task, 'state', {view: view.view, seconds: 0.8, ...more});
      assert.equal(still.changed, false, 'numbers, example texts and new copies of the same are no change: ' + JSON.stringify(more));
    }
    view = await goTo(task, '/later');
    const began = Date.now();
    let news = await ask('tripo', task, 'state', {view: view.view, seconds: 5});
    assert.ok(news.changed && Date.now() - began < 4000, 'something else to read ends the waiting');
    view = await done('tripo', task, 'look');
    assert.equal(view.text, 'Ready to save');
    await ask('tripo', task, 'release');
    console.log('PASS: example text that types itself, clocks, parts that are built anew, waiting for something new');
  }

  async function patience() {
    const task = 'patience';
    let view = await goTo(task, '/patient');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Make')});
    assert.deepEqual([view.text.includes('Made'), view.unanswered], [true, 0], 'the answer of the site is in the view');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Make small')});
    assert.ok(view.text.includes('nothing was made'), 'a word that goes away again was seen');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Ask in vain')});
    assert.equal(view.unanswered, 1, 'it says that the site has not answered');
    view = await done('tripo', task, 'look');
    assert.equal(view.unanswered, 1, 'to look again changes nothing about that');
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'button', 'Make')});
    assert.equal(view.unanswered, 0, 'only the last action counts');
    await ask('tripo', task, 'release');
    console.log('PASS: the view after an action waits for the answer of the site');
  }

  /** A page that closes itself takes nothing with it but its own window. */
  async function goingAway() {
    let view = await goTo('leaves', '/closes');
    const gone = await refused('NO_PAGE', 'tripo', 'leaves', 'click', {view: view.view, element: pick(view, 'button', 'Close')});
    assert.deepEqual([gone.error, gone.sent], ['The page closed itself.', true]);
    view = await done('tripo', 'leaves', 'look');
    assert.equal(view.url, 'https://www.kiln.test/', 'the site is opened anew');
    view = await goTo('leaves', '/closes');
    const small = await ask('tripo', 'leaves', 'click', {view: view.view, element: pick(view, 'button', 'Small window')});
    if (small.ok) await delay(900);  // it was looked at before it went away
    else assert.equal(small.code, 'NO_PAGE');
    assert.deepEqual(views.list(), [], 'no icon for a page that is gone');
    await views.open('tripo');
    assert.equal(windowOf('tripo').isVisible(), true, 'the person can open the site');
    assert.equal((await done('tripo', 'leaves', 'look')).url, 'https://www.kiln.test/');
    windowOf('tripo').contentView.children[0].webContents.close();
    await delay(100);
    assert.deepEqual(await ask('tripo', 'leaves', 'release'), {ok: true});
    view = await done('tripo', 'follows', 'look');
    windowOf('tripo').contentView.children[0].webContents.close();
    await delay(6400);  // the hold runs out on a page that is gone
    await done('tripo', 'another', 'look');
    await ask('tripo', 'another', 'release');
    assert.equal(windowOf('tripo'), undefined);
    console.log('PASS: a page or a new window that closes itself leaves the site usable');
  }

  async function downloads() {
    const task = 'last';
    let view = await done('tripo', task, 'go', {url: 'https://www.kiln.test/bench'});
    view = await done('tripo', task, 'click', {view: view.view, element: pick(view, 'link', 'A file that is gone')});
    view = await waitFor('tripo', task, view, found => found.refused.length === 1);
    assert.equal(view.refused[0].reason, 'the download did not finish');
    await ask('tripo', task, 'release');

    // The person fetches by hand what the task could not. The daemon learns only from which site: which question it answers is
    // not known here. The person is told what is refused.
    const told = sent.length;
    await views.open('tripo');
    windowOf('tripo').contentView.children[0].webContents.downloadURL('https://files.depot.test/w1?name=' + encodeURIComponent('hand.bin'));
    for (let i = 0; i < 80 && !sent.slice(told).some(([channel]) => channel === 'studio:asset'); i++) await delay(100);
    assert.deepEqual(Object.fromEntries(uploads.at(-1).searchParams), {source: 'tripo', name: 'hand.bin.glb'});
    await inPage('tripo', 'location.href = "https://talk.elsewhere.test/room"');
    for (let i = 0; i < 80 && !sent.slice(told).some(([, value]) => value.error); i++) await delay(100);
    const named = process.platform === 'win32' ? 'room.htm' : 'room.html';  // Chromium takes the ending from the system
    assert.equal(sent.find(([, value]) => value.error)[1].error, named + ' is not a GLB model and was not added to the library');
    // The first look of the next task takes over; nothing of the last one is told to it.
    view = await done('tripo', 'next', 'look');
    assert.deepEqual([view.filed, view.refused, windowOf('tripo').isVisible()], [[], [], true]);
    await ask('tripo', 'next', 'release');
    assert.equal(windowOf('tripo').isVisible(), true, 'the person is looking at it');
    const closing = windowOf('tripo');
    closing.close();
    await once(closing, 'closed');
    console.log('PASS: a failed download is reported, a download by hand belongs to no task');
  }

  async function holding() {
    await done('tripo', 'one', 'look');
    assert.deepEqual(await refused('BUSY', 'tripo', 'two', 'look'), {ok: false, code: 'BUSY', error: 'Another task has the page.'});
    assert.equal((await refused('BUSY', 'tripo', 'two', 'click', {view: 'v', element: 1})).sent, false);
    await refused('BUSY', 'tripo', null, 'look');
    assert.deepEqual(await ask('tripo', 'two', 'release'), {ok: true}, 'it lets go of nothing');
    await refused('BUSY', 'tripo', 'two', 'look');
    await done('meshy', 'two', 'look');  // the other site is free
    await ask('meshy', 'two', 'release');
    windowOf('tripo').show();
    windowOf('tripo').close();
    assert.equal(windowOf('tripo').isVisible(), false, 'closing the window of a page a task has only hides it');
    await delay(6400);
    assert.equal(windowOf('tripo'), undefined, 'a task that says nothing any more loses the page');
    const view = await done('tripo', 'two', 'look');
    setTimeout(() => windowOf('tripo').destroy(), 300);
    const gone = await ask('tripo', 'two', 'state', {view: view.view, seconds: 5});
    assert.deepEqual(gone, {ok: false, code: 'NO_PAGE', error: 'The window of the site was closed.'});
    await ask('tripo', 'two', 'release');
    await standIns.close();
    const dead = await ask('tripo', 'three', 'look');
    assert.equal(dead.code, 'NO_PAGE');
    assert.match(dead.error, /did not load/);
    assert.equal(windowOf('tripo'), undefined);
    console.log('PASS: one task at a time, the end of a hold, a closed window and a site that cannot be reached');
  }

  /** Every reply looks like the example of the contract. */
  function shapes() {
    const kindOf = value => value === null ? 'null' : Array.isArray(value) ? 'list' : typeof value;
    const shape = value => kindOf(value) === 'object' ? Object.fromEntries(Object.keys(value).sort().map(key => [key, kindOf(value[key])])) : kindOf(value);
    const seen = new Set();
    for (const [action, reply] of replies.filter(([, {ok}]) => ok)) {
      const {reply: example} = contract.commands.find(({command}) => command.action === action);
      assert.deepEqual({...shape(reply), screenshot: null}, {...shape(example), screenshot: null}, action);
      for (const list of ['elements', 'filed', 'refused']) for (const item of reply[list] ?? []) {
        const keys = {elements: ['n', 'name', 'role', 'state', 'value'], filed: ['assetId', 'at', 'name'], refused: ['at', 'name', 'reason']}[list];
        assert.deepEqual(Object.keys(item).sort(), keys);
      }
      if (reply.screenshot) assert.deepEqual(shape(reply.screenshot), {height: 'number', jpeg: 'string', width: 'number'});
      seen.add(action);
    }
    assert.deepEqual([...seen].sort(), [...new Set(contract.commands.map(({command}) => command.action))].sort(), 'every action was tried');
    const codes = new Map();
    for (const [, reply] of replies) if (!reply.ok) codes.set(reply.code + ('sent' in reply), Object.keys(reply).sort());
    for (const {reply} of contract.refusals) {
      const own = codes.get(reply.code + ('sent' in reply));
      if (own) assert.deepEqual(own, Object.keys(reply).sort(), reply.code);
    }
    const tried = new Set([...codes.keys()].map(key => key.replace(/true|false/, '')));
    assert.deepEqual([...tried].sort(), [...new Set(contract.refusals.map(({reply}) => reply.code))].sort(), 'every refusal was tried');
    console.log('PASS: every reply has the shape of the contract');
  }
}
