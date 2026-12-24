'use strict';

const fs = require('node:fs/promises');
const {randomBytes} = require('node:crypto');
const {setTimeout: delay} = require('node:timers/promises');
const {pageTools} = require('./pageTools.cjs');

/**
 * Carries out what an agent decides to do on the page of a website, one command at a time. It knows elements, points and
 * files, but no site. The commands, their replies and the refusals are declared in core_daemon/website_task.py; the tests
 * of both sides read tests/backend/fixtures/website_contract.json. All texts here are for the agent, in English.
 */

const ANSWER_MS = 18_000;   // everything but `state` is answered within 20 s, the way to the daemon and back included
const VIEW_MS = 5_000;      // of these, what is kept for looking at the page at the end
const OPENING_MS = 10_000;  // the most that is spent on waiting for a new document to be there
const REACTING_MS = 3_000;  // the same after something was done to the page
const HOLD_MS = 5 * 60_000; // a task that says nothing for so long is over: its daemon has died
const PICTURE_WIDTH = 1280;

// ---------------------------------------------------------------- commands
const isText = value => typeof value === 'string';
const isName = value => isText(value) && value !== '';
const isPlace = value => typeof value === 'number' && Number.isFinite(value);
const isIndex = value => Number.isInteger(value) && value > 0;
const oneOf = (...allowed) => Object.assign(value => allowed.includes(value), {allowed: allowed.join(' or ')});
const KINDS = {view: isName, element: isIndex, x: isPlace, y: isPlace, text: isText, file: isName,
  url: value => isText(value) && URL.canParse(value), key: oneOf('Enter', 'Escape'), direction: oneOf('up', 'down'),
  seconds: value => isPlace(value) && value >= 0 && value <= 5};
// action -> [the fields it must have, the fields it may have], as in website_task.COMMANDS
const ACTIONS = {
  look: [[], []], click: [['view'], ['element', 'x', 'y']], hover: [['view'], ['element', 'x', 'y']], press: [['view', 'key'], []],
  type: [['view', 'element', 'text'], []], upload: [['view', 'element', 'file'], []], scroll: [['direction'], ['view', 'element']],
  go: [['url'], []], state: [['view', 'seconds'], ['element']], session: [[], []], release: [[], []],
};
const SENDS = new Set(['click', 'hover', 'press', 'type', 'upload']);
const WITHOUT_TASK = new Set(['session', 'look']);

/** What is wrong with a command, or null. */
function flaw(command, sites) {
  const {type, provider, task, action, ...fields} = command ?? {};
  if (type !== 'provider.browser') return 'Unknown type of command.';
  if (!sites.has(provider)) return 'Unknown site. There are: ' + Array.from(sites.keys()).join(', ') + '.';
  if (!Object.hasOwn(ACTIONS, action ?? '')) return 'Unknown action. There are: ' + Object.keys(ACTIONS).join(', ') + '.';
  if (!isName(task) && !(task === undefined && WITHOUT_TASK.has(action))) return 'task is missing.';
  const [must, may] = ACTIONS[action];
  for (const name of must) if (!Object.hasOwn(fields, name)) return name + ' is missing.';
  for (const [name, value] of Object.entries(fields)) {
    if (!must.includes(name) && !may.includes(name)) return action + ' has no field ' + name + '.';
    if (!KINDS[name](value)) return KINDS[name].allowed ? name + ' must be ' + KINDS[name].allowed + '.' : name + ' is not valid.';
  }
  const has = name => Object.hasOwn(fields, name);
  if (action === 'click' || action === 'hover') {
    if (has('x') !== has('y') || has('element') === has('x')) return action + ' needs either element, or x and y.';
  }
  if (action === 'scroll' && has('element') && !has('view')) return 'element needs view.';
  return null;
}

class Refusal extends Error {
  constructor(code, message) { super(message); this.code = code; }
}

/** Not over: a document that went away while it was asked. The protocol refuses then, and the next document answers. */
const isOver = error => error instanceof Refusal || error.fault === true;

/** A page through the developer tools protocol: it answers while the page still loads, and needs neither focus nor screen. */
class Page {
  constructor(record, end) {
    this.record = record;
    this.client = record.view.webContents.debugger;
    this.end = end;
    this.opening = false;  // on the way to the start of the site
    this.stuck = new Promise((_resolve, reject) => { this.stop = reject; });
    this.stuck.catch(() => {});
  }
  left() { return this.end - Date.now(); }
  /** The outcome of something the page does, unless it closes or the time is over first. */
  async race(promise) {
    const {window} = this.record;
    let timer, closed;
    const over = new Promise((_resolve, reject) => {
      timer = setTimeout(() => reject(new Refusal('NO_PAGE', 'The page does not answer.')), Math.max(this.left(), 0));
      closed = () => reject(new Refusal('NO_PAGE', this.record.ended));
      if (window.isDestroyed()) closed();
      else window.once('closed', closed);
    });
    try {
      return await Promise.race([promise, over, this.stuck]);
    } finally {
      clearTimeout(timer);
      window.off('closed', closed);
    }
  }
  send(method, params) { return this.race(this.client.sendCommand(method, params)); }
  async evaluate(expression, asObject = false) {
    const {frameTree} = await this.send('Page.getFrameTree');
    const {executionContextId} = await this.send('Page.createIsolatedWorld', {frameId: frameTree.frame.id, worldName: 'assetstudio'});
    const {result, exceptionDetails} = await this.send('Runtime.evaluate',
      {expression, contextId: executionContextId, awaitPromise: true, returnByValue: !asObject});
    if (exceptionDetails) throw Object.assign(Error(exceptionDetails.exception?.description ?? exceptionDetails.text), {fault: true});
    return asObject ? result.objectId : result.value;
  }
  call(name, ...args) {
    return this.evaluate(`(globalThis.assetstudio ??= (${pageTools})()).${name}(...${JSON.stringify(args)})`);
  }
  /** Ask before acting. */
  async ask(name, ...args) {
    const answer = await this.call(name, ...args).catch(error => {
      if (isOver(error)) throw error;
      throw new Refusal('PAGE_CHANGED', 'The page loaded another document.');
    });
    if (answer.problem) throw new Refusal(answer.problem.code, answer.problem.error);
    return answer;
  }
  mouse(type, {x, y}, more) { return this.send('Input.dispatchMouseEvent', {type, x, y, ...more}); }
}

/**
 * `sites` maps a site to {url, domain}. `windows` is the live map site -> {window, view, page, checking, ended}, which
 * `openPage` adds to; `ended` says why the window is gone. `onHold` is told when a task takes a page or lets go of it.
 */
function createProviderBrowserUse({sites, windows, openPage, onSite, hasCookies, onHold = () => {}, holdMs = HOLD_MS}) {
  // site -> {task, held, opened, filed, refused, running, timer}: the last task that had the page. It stays the owner of
  // the downloads after it let go, because the person may fetch by hand what the agent could not.
  const owners = new Map();
  const start = randomBytes(2).toString('hex');  // views of an earlier run of the app must not be taken for new ones
  let views = 0;

  const held = kind => Boolean(owners.get(kind)?.held);

  function take(kind, task) {
    let mine = owners.get(kind);
    if (mine?.held && mine.task !== task) throw new Refusal('BUSY', 'Another task has the page.');
    if (mine?.task !== task) owners.set(kind, mine = {task, held: false, opened: false, filed: [], refused: [], running: 0});
    clearTimeout(mine.timer);
    if (!mine.held) {
      mine.held = true;
      onHold(kind);
    }
    return mine;
  }
  function letGo(kind, mine) {
    clearTimeout(mine.timer);
    if (!mine.held) return;
    mine.held = false;
    const record = windows.get(kind);
    if (record) {
      detach(record);
      if (mine.opened && !record.page.visible()) record.window.destroy();
    }
    mine.opened = false;
    onHold(kind);
  }

  function detach({view: {webContents: wc}, window}) {
    if (window.isDestroyed() || !wc.debugger.isAttached()) return;
    wc.debugger.removeAllListeners('message');
    wc.debugger.detach();
  }
  /** Get hold of the page. For a task, no file dialog opens in front of the person while it lasts. */
  async function attach(kind, record, end, mine) {
    const page = record.used = new Page(record, end);
    if (page.client.isAttached()) {
      if (record.box) throw record.box;
      return page;
    }
    page.client.attach('1.3');
    record.box = null;
    page.client.on('message', (_event, method, params) => {
      if (method === 'Page.fileChooserOpened') record.asked?.(params);
      if (method === 'Page.javascriptDialogClosed') record.box = null;
      if (method !== 'Page.javascriptDialogOpening') return;
      // alert() or confirm(): a box of the system in front of the person. Until it is answered nothing in the page runs.
      record.box = new Refusal('NO_PAGE', 'The page waits until the person answers a box of the system: ' + params.message);
      record.used.stop(record.box);
    });
    try {
      await page.send('Page.enable');
      if (!mine) return page;
      await page.send('Page.setInterceptFileChooserDialog', {enabled: true});
      await page.send('Emulation.setFocusEmulationEnabled', {enabled: true});
    } catch (error) {
      detach(record);  // the next command starts over, so that none works without what is set here
      throw error;
    }
    // The person may have left the page at a sign-in service, where no task may work.
    const address = record.view.webContents.getURL();
    page.opening = Boolean(address) && !onSite(address, sites.get(kind).domain);
    if (page.opening) go(record, sites.get(kind).url);
    return page;
  }
  // Its failure is reported by the window (providerView.cjs); a download or a second address in between is none.
  function go(record, url) { record.view.webContents.loadURL(url).catch(() => {}); }

  /** Until the page has stopped changing for a moment, or has had its time. A new document has to show some text as well. */
  async function settle(page, opening) {
    const wc = page.record.view.webContents;
    const begin = Date.now(), last = page.end - VIEW_MS;
    let mark = null, since = begin;
    await page.race(delay(opening ? 200 : 400));
    for (;;) {
      opening ||= wc.isLoadingMainFrame();
      const now = Date.now();
      if (now >= last || now - begin >= (opening ? OPENING_MS : REACTING_MS)) return;
      const pulse = await Promise.race([page.call('pulse').catch(error => { if (isOver(error)) throw error; return null; }),
        delay(last - now, null)]);
      if (!pulse || pulse.mark !== mark || wc.isWaitingForResponse()) { mark = pulse?.mark ?? null; since = Date.now(); }
      else if (Date.now() - since >= (opening ? 1200 : 300) && (pulse.text || !opening)) return;
      await page.race(delay(150));
    }
  }

  const facts = mine => ({downloading: mine?.running ?? 0, filed: [...mine?.filed ?? []], refused: [...mine?.refused ?? []]});

  /** What is visible, or null. */
  async function photograph(page) {
    const {record} = page;
    // A hidden window is on the screen for a moment while it is drawn, and the system reports a mouse that enters and
    // leaves it. That would close a menu the agent has just opened.
    const undisturbed = !record.page.visible();
    if (undisturbed) await page.send('Input.setIgnoreInputEvents', {ignore: true});
    try {
      const image = await page.race(Promise.race([record.page.capture(), delay(Math.max(page.left() - 1500, 0), null)]));
      if (undisturbed) await page.race(delay(50));
      return image?.getSize().width ? image : null;
    } finally {
      if (undisturbed) await page.send('Input.setIgnoreInputEvents', {ignore: false});
    }
  }

  async function look(page, mine) {
    const {record} = page;
    let shown, image, view;
    for (let attempt = 1; ; attempt++) {
      view = start + '-' + ++views;
      try {
        shown = await page.call('show', view);
      } catch (error) {
        if (isOver(error)) throw error;
        await page.race(delay(200));  // the next document is on its way, or the time is over
        continue;
      }
      image = await photograph(page);
      // The list and the picture have to show the same. A page that never stands still is shown as it is.
      if (attempt >= 3 || page.left() < VIEW_MS / 2 || await page.call('still', view).catch(() => false)) break;
    }
    const {width, height, ...rest} = shown;
    if (image?.getSize().width > PICTURE_WIDTH) image = image.resize({width: PICTURE_WIDTH, quality: 'good'});
    const size = image?.getSize();
    const now = facts(mine);
    record.latest = {view, url: rest.url, elements: rest.elements.length, facts: now,
      picture: size && {...size, toPage: ({x, y}) => ({x: (x + 0.5) * width / size.width, y: (y + 0.5) * height / size.height})}};
    return {view, ...rest, ...now, screenshot: size ? {...size, jpeg: image.toJPEG(80).toString('base64')} : null};
  }

  async function waitForChange(page, mine, {view, seconds, element}) {
    const until = Date.now() + seconds * 1000;
    const wc = page.record.view.webContents;
    const before = page.record.latest?.view === view ? page.record.latest : null;
    if (before && element > before.elements) throw new Refusal('NOT_IN_VIEW', 'This view has ' + before.elements + ' elements.');
    for (;;) {
      const shown = await page.call('same', view, element ?? 0).catch(error => {
        if (isOver(error)) throw error;
        return {same: false, url: wc.getURL(), title: wc.getTitle()};  // it is going to another document
      });
      const now = facts(mine);
      const changed = !before || !shown.same || shown.url !== before.url || now.downloading !== before.facts.downloading ||
        now.filed.length !== before.facts.filed.length || now.refused.length !== before.facts.refused.length;
      if (changed || Date.now() >= until) return {ok: true, changed, url: shown.url, title: shown.title, ...now};
      await page.race(delay(Math.min(250, Math.max(until - Date.now(), 0))));
    }
  }

  // ---------------------------------------------------------------- what can be done to a page
  /** Each returns whether a new document is expected. `trip.sent` is set as soon as the page may have received anything. */
  const act = {
    async look() {},
    async go({url}, {kind, page}) {
      if (!onSite(url, sites.get(kind).domain)) throw new Refusal('OFF_SITE', url + ' is not an https address of this site.');
      go(page.record, url);
      return true;
    },
    async scroll({direction, view, element}, {page}) {
      const {x, y, span} = await page.ask('wheel', view ?? null, element ?? 0);
      await page.mouse('mouseWheel', {x, y}, {deltaX: 0, deltaY: Math.round(span * 0.8) * (direction === 'down' ? 1 : -1)});
    },
    async hover(command, trip) {
      const spot = await aim(command, trip);
      trip.sent = true;
      await trip.page.mouse('mouseMoved', spot);
    },
    async click(command, trip) {
      const spot = await aim(command, trip);
      if (spot.option) {
        trip.sent = true;
        await trip.page.ask('choose', command.view, command.element);
        return;
      }
      if (spot.list) throw new Refusal('WRONG_ELEMENT', 'This is a list of the system. Its entries are elements of the view: click one of them.');
      await pressAt(spot, trip);
    },
    async press({view, key}, trip) {
      await trip.page.ask('keys', view);
      trip.sent = true;
      const code = key === 'Enter' ? 13 : 27;
      const event = {key, code: key, windowsVirtualKeyCode: code, nativeVirtualKeyCode: code};
      await trip.page.send('Input.dispatchKeyEvent', {type: 'keyDown', ...event, ...(key === 'Enter' ? {text: '\r'} : {})});
      await trip.page.send('Input.dispatchKeyEvent', {type: 'keyUp', ...event});
    },
    async type({view, element, text}, trip) {
      await trip.page.ask('field', view, element, !text);
      trip.sent = true;
      if (text) await trip.page.send('Input.insertText', {text});
    },
    async upload({view, element, file}, trip) {
      const {page} = trip;
      const target = await page.ask('upload', view, element);
      if (target.field) {
        const objectId = await page.evaluate('globalThis.assetstudio.fileField()', true);
        trip.sent = true;
        await page.send('DOM.setFileInputFiles', {files: [file], objectId});
        return;
      }
      const spot = await page.ask('place', view, element);
      const asked = new Promise(resolve => { page.record.asked = resolve; });
      try {
        await pressAt(spot, trip);
        const chooser = await page.race(Promise.race([asked, delay(2500, null)]));
        if (!chooser?.backendNodeId) throw new Refusal('WRONG_ELEMENT', 'Element ' + element + ' was clicked, but it asked for no file.');
        await page.send('DOM.setFileInputFiles', {files: [file], backendNodeId: chooser.backendNodeId});
      } finally {
        page.record.asked = null;
      }
    },
  };
  /** The middle of an element or a point of the picture, in pixels of the page. */
  function aim({view, element, x, y}, {page}) {
    if (element) return page.ask('place', view, element);
    const {picture} = page.record.latest;
    if (!picture) throw new Refusal('NOT_IN_VIEW', 'This view has no picture.');
    if (x < 0 || y < 0 || x >= picture.width || y >= picture.height) {
      throw new Refusal('NOT_IN_VIEW', 'The picture is ' + picture.width + ' x ' + picture.height + ' pixels.');
    }
    const spot = picture.toPage({x, y});
    return page.ask('point', view, spot.x, spot.y);
  }
  async function pressAt(spot, trip) {
    trip.sent = true;
    await trip.page.mouse('mouseMoved', spot);
    await delay(60);
    await trip.page.mouse('mousePressed', spot, {button: 'left', buttons: 1, clickCount: 1});
    await delay(40);
    await trip.page.mouse('mouseReleased', spot, {button: 'left', buttons: 0, clickCount: 1});
  }

  async function carryOut(command, mine, trip) {
    const {kind} = trip;
    const opened = !windows.has(kind);
    const record = openPage(kind);
    if (opened && mine) mine.opened = true;
    if (opened && !mine) record.checking = true;
    try {
      const page = trip.page = await attach(kind, record, trip.end, mine);
      if (command.action === 'state') return await waitForChange(page, mine, command);
      let problem = null;
      if (opened || page.opening) await settle(page, true);
      try {
        if (command.view !== undefined && command.view !== record.latest?.view) {
          throw new Refusal('STALE_VIEW', command.view + ' is not the latest view of this page.');
        }
        await settle(page, await act[command.action](command, trip));
      } catch (error) {
        if (!(error instanceof Refusal) || error.code === 'NO_PAGE') throw error;
        problem = {code: error.code, error: error.message};
      }
      return {ok: !problem, ...problem, ...(SENDS.has(command.action) ? {sent: trip.sent} : {}), ...await look(page, mine)};
    } finally {
      if (!mine) {
        record.checking = false;
        detach(record);
        if (opened && !record.window.isDestroyed() && !record.page.visible()) record.window.destroy();
      }
    }
  }

  async function execute(command) {
    const trip = {kind: command?.provider, sent: false, end: Date.now() + ANSWER_MS, page: null};
    let mine = null;
    try {
      const wrong = flaw(command, sites);
      if (wrong) throw new Refusal('BAD_COMMAND', wrong);
      const {provider: kind, task, action} = command;
      if (action === 'session') return {ok: true, hasCookies: await hasCookies(kind)};
      if (action === 'release') {
        if (owners.get(kind)?.task === task) letGo(kind, owners.get(kind));
        return {ok: true};
      }
      if (action === 'upload' && !(await fs.stat(command.file).catch(() => null))?.isFile()) {
        throw new Refusal('BAD_COMMAND', 'file does not exist.');
      }
      if (task === undefined && held(kind)) throw new Refusal('BUSY', 'A task has the page.');
      mine = task === undefined ? null : take(kind, task);
      return await carryOut(command, mine, trip);
    } catch (error) {
      if (!(error instanceof Refusal)) throw error;
      return {ok: false, code: error.code, error: error.message, ...(SENDS.has(command?.action) ? {sent: trip.sent} : {})};
    } finally {
      if (mine?.held) mine.timer = setTimeout(letGo, holdMs, command.provider, mine).unref();
    }
  }

  return {execute, held, owner: kind => owners.get(kind) ?? null};
}

module.exports = {createProviderBrowserUse, flaw};
