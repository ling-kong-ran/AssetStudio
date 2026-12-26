'use strict';

const fs = require('node:fs/promises');
const {randomBytes} = require('node:crypto');
const {setTimeout: delay} = require('node:timers/promises');
const {pageTools} = require('./pageTools.cjs');

/**
 * Carries out what an agent decides to do on the page of a website, one command at a time. It knows elements, points and
 * files, but no site. The commands, their replies and the refusals are declared in core_daemon/website_task.py; the tests
 * of both sides read tests/backend/helpers/fixtures/website_contract.json. All texts here are for the agent, in English.
 */

const ANSWER_MS = 18_000;   // everything but `state` is answered within 20 s, the way to the daemon and back included
const VIEW_MS = 5_000;      // of these, what is kept for looking at the page at the end
const OPENING_MS = 10_000;  // the most that is spent on waiting for a new document to be there
const REACTING_MS = 3_000;  // the most that is spent on what the page does after something was done to it
const CAUSED_MS = 400;      // what the page asks its site for within this time after an action, it asks because of the action
const FOLLOW_MS = 100;      // and what it asks for this soon after an answer to that belongs to it too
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
const PLACE = ['element', 'x', 'y'];  // where in the view: an element, or a point of its picture
// action -> [the fields it must have, the fields it may have], as in website_task.COMMANDS
const ACTIONS = {
  look: [[], []], click: [['view'], PLACE], hover: [['view'], PLACE], press: [['view', 'key'], []],
  type: [['view', 'text'], PLACE], upload: [['view', 'file'], PLACE], scroll: [['direction'], ['view', ...PLACE]],
  go: [['url'], []], state: [['view', 'seconds'], ['element']], session: [[], []], release: [[], []],
};
const SENDS = new Set(['click', 'hover', 'press', 'type', 'upload']);
// Kinds of requests that say nothing about an action: reports to the site, and what never ends.
const APART = new Set(['Ping', 'EventSource', 'WebSocket', 'Media']);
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
  if (may.includes('x')) {
    const placed = PLACE.some(has);
    if (placed ? has('x') !== has('y') || has('element') === has('x') : action !== 'scroll') return action + ' needs either element, or x and y.';
    if (placed && !has('view')) return 'element, x and y need view.';
  }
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
    if (record.wc.isDestroyed()) throw new Refusal('NO_PAGE', record.ended);
    this.client = record.wc.debugger;
    this.end = end;
    this.frame = this.world = null;  // the frame of the page itself, and the world of its document that pageTools runs in
    this.opening = false;  // on the way to the start of the site
    this.stuck = new Promise((_resolve, reject) => { this.stop = reject; });
    this.stuck.catch(() => {});
  }
  left() { return this.end - Date.now(); }
  /** The outcome of something the page does, unless it closes or the time is over first. */
  async race(promise) {
    const {window, wc} = this.record;
    let timer, closed;
    const over = new Promise((_resolve, reject) => {
      timer = setTimeout(() => reject(new Refusal('NO_PAGE', 'The page does not answer.')), Math.max(this.left(), 0));
      closed = () => reject(new Refusal('NO_PAGE', this.record.ended));
      if (window.isDestroyed()) closed();
      else window.once('closed', closed);
    });
    try {
      return await Promise.race([promise, over, this.stuck]);
    } catch (error) {
      // What was under way fails with a text of its own when the page goes, a moment before its window is closed.
      if (error instanceof Refusal || !await gone(wc)) throw error;
      throw new Refusal('NO_PAGE', this.record.ended);
    } finally {
      clearTimeout(timer);
      window.off('closed', closed);
    }
  }
  send(method, params) { return this.race(this.client.sendCommand(method, params)); }
  async evaluate(expression, asObject = false) {
    const {frameTree} = await this.send('Page.getFrameTree');
    this.frame = frameTree.frame.id;
    ({executionContextId: this.world} = await this.send('Page.createIsolatedWorld', {frameId: this.frame, worldName: 'assetstudio'}));
    return this.outcome(await this.send('Runtime.evaluate',
      {expression, contextId: this.world, awaitPromise: true, returnByValue: !asObject}), asObject);
  }
  outcome({result, exceptionDetails}, asObject) {
    if (exceptionDetails) throw Object.assign(Error(exceptionDetails.exception?.description ?? exceptionDetails.text), {fault: true});
    return asObject ? result.objectId : result.value;
  }
  call(name, ...args) { return this.evaluate(toolCall(name, args)); }
  /** The same with something of the page as the first argument, after `call`. */
  async callWith(objectId, name, args = [], asObject = false) {
    return this.outcome(await this.send('Runtime.callFunctionOn', {objectId, arguments: args.map(value => ({value})), returnByValue: !asObject,
      functionDeclaration: `function(...args) { return globalThis.assetstudio.${name}(this, ...args); }`}), asObject);
  }
  /** An object of the page by the number the protocol has for its node. */
  async objectOf(backendNodeId) {
    return (await this.send('DOM.resolveNode', {backendNodeId, executionContextId: this.world})).object.objectId;
  }
  /** Ask before acting. */
  ask(name, ...args) { return this.checked(this.call(name, ...args)); }
  async checked(question) {
    const answer = await question.catch(error => {
      if (isOver(error)) throw error;
      throw new Refusal('PAGE_CHANGED', 'The page loaded another document.');
    });
    if (answer?.problem) throw new Refusal(answer.problem.code, answer.problem.error);
    return answer;
  }
  /** `spot`, unless a frame lies there. No script of a page can see one in a closed shadow tree, but the protocol can. */
  async unframed(spot) {
    const {cssLayoutViewport: {pageX, pageY}} = await this.checked(this.send('Page.getLayoutMetrics'));  // it counts from the top of the document
    const {backendNodeId, frameId} = await this.checked(this.send('DOM.getNodeForLocation',
      {x: Math.floor(spot.x + pageX), y: Math.floor(spot.y + pageY)}));
    if (frameId !== this.frame) throw new Refusal('COVERED', 'There is a frame at this point.');
    await this.checked(this.objectOf(backendNodeId).then(node => this.callWith(node, 'outside')));
    return spot;
  }
  /** What has the focus, in closed shadow trees too, or null; never a frame. */
  async focused() {
    let found = null, next = await this.checked(this.evaluate(toolCall('focused'), true));
    while (next) {
      found = next;
      const {node} = await this.checked(this.send('DOM.describeNode', {objectId: found}));
      const tree = node.shadowRoots?.find(({shadowRootType}) => shadowRootType === 'closed');
      next = tree && await this.checked(this.objectOf(tree.backendNodeId).then(root => this.callWith(root, 'focused', [], true)));
    }
    if (found) await this.checked(this.callWith(found, 'outside'));
    return found;
  }
  mouse(type, {x, y}, more) { return this.send('Input.dispatchMouseEvent', {type, x, y, ...more}); }
}

const toolCall = (name, args = []) => `(globalThis.assetstudio ??= (${pageTools})()).${name}(...${JSON.stringify(args)})`;

/** What the page asks its site for from now until `until`: all of it, and what has no answer yet. */
const newCalls = until => ({all: new Set(), open: new Set(), until});

/** Whether the page is destroyed, or will be in a moment. */
async function gone(wc) {
  for (let i = 0; i < 10 && !wc.isDestroyed(); i++) await delay(20);
  return wc.isDestroyed();
}

/**
 * `sites` maps a site to {url, domain}. `windows` is the live map site -> {window, wc, page, checking, ended}, which
 * `openPage` adds to; `ended` says why the page is gone. `onHold` is told when a task takes a page or lets go of it.
 */
function createProviderBrowserUse({sites, windows, openPage, onSite, hasCookies, onHold = () => {}, holdMs = HOLD_MS}) {
  // site -> {task, held, opened, filed, refused, running, timer}: the last task that had the page. What it has downloaded is
  // kept, because it may come back.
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

  function detach({wc, window}) {
    if (window.isDestroyed() || wc.isDestroyed() || !wc.debugger.isAttached()) return;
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
    record.calls = newCalls(0);
    page.client.on('message', (_event, method, params) => {
      follow(record.calls, method, params);
      if (method === 'Page.fileChooserOpened') record.chooser?.(params);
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
      await page.send('Network.enable', {maxTotalBufferSize: 0, maxResourceBufferSize: 0});  // no content is read here
      await page.send('Emulation.setFocusEmulationEnabled', {enabled: true});
    } catch (error) {
      detach(record);  // the next command starts over, so that none works without what is set here
      throw error;
    }
    // The person may have left the page at a sign-in service, where no task may work.
    const address = record.wc.getURL();
    page.opening = Boolean(address) && !onSite(address, sites.get(kind).domain);
    if (page.opening) go(record, sites.get(kind).url);
    return page;
  }
  // Its failure is reported by the window (providerView.cjs); a download or a second address in between is none.
  function go(record, url) { record.wc.loadURL(url).catch(() => {}); }
  /** Keep in `calls.open` what the page asks its site for until `calls.until`, as long as there is no answer. The start of an answer
   *  counts: a page need not read the rest. */
  function follow(calls, method, {requestId, type, frame}) {
    if (method === 'Network.requestWillBeSent') {
      if (Date.now() <= calls.until && !APART.has(type)) for (const ids of [calls.all, calls.open]) ids.add(requestId);
    } else if (['Network.responseReceived', 'Network.loadingFinished', 'Network.loadingFailed'].includes(method)) {
      calls.open.delete(requestId);
      if (calls.all.has(requestId)) calls.until = Math.max(calls.until, Date.now() + FOLLOW_MS);
    } else if (method === 'Page.frameNavigated' && !frame.parentId) {  // nobody waits for the answers to the document before
      for (const id of calls.open) if (id !== frame.loaderId) calls.open.delete(id);
    }
  }

  /** Until the page has stopped changing for a moment and its site has answered it, or it has had its time. A new document has to
   *  show some text as well, and what it still loads does not count. */
  async function settle(page, opening) {
    const {wc, calls} = page.record;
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
      else if (Date.now() - since >= (opening ? 1200 : 300) && (opening ? pulse.text : !calls.open.size)) return;
      await page.race(delay(150));
    }
  }

  const facts = (mine, record) => ({unanswered: record.calls.open.size, downloading: mine?.running ?? 0,
    filed: [...mine?.filed ?? []], refused: [...mine?.refused ?? []]});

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
    const now = facts(mine, record);
    record.latest = {view, url: rest.url, elements: rest.elements.length, facts: now,
      picture: size && {...size, toPage: ({x, y}) => ({x: (x + 0.5) * width / size.width, y: (y + 0.5) * height / size.height})}};
    return {view, ...rest, ...now, screenshot: size ? {...size, jpeg: image.toJPEG(80).toString('base64')} : null};
  }

  async function waitForChange(page, mine, {view, seconds, element}) {
    const until = Date.now() + seconds * 1000;
    const {wc} = page.record;
    const before = page.record.latest?.view === view ? page.record.latest : null;
    if (before && element > before.elements) throw new Refusal('NOT_IN_VIEW', 'This view has ' + before.elements + ' elements.');
    for (;;) {
      const shown = await page.call('same', view, element ?? 0).catch(error => {
        if (isOver(error)) throw error;
        return {same: false, url: wc.getURL(), title: wc.getTitle()};  // it is going to another document
      });
      const now = facts(mine, page.record);
      const changed = !before || !shown.same || shown.url !== before.url || now.downloading !== before.facts.downloading ||
        now.filed.length !== before.facts.filed.length || now.refused.length !== before.facts.refused.length ||
        (!element && before.facts.unanswered > 0 && !now.unanswered);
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
    async scroll({direction, ...place}, trip) {
      const {page} = trip;
      const {x, y, span} = await page.ask('wheel', place.view ? await aim(place, trip) : null);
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
      await pressAt(spot, trip);
    },
    async press({view, key}, trip) {
      await trip.page.ask('keys', view);
      await trip.page.focused();
      trip.sent = true;
      const code = key === 'Enter' ? 13 : 27;
      const event = {key, code: key, windowsVirtualKeyCode: code, nativeVirtualKeyCode: code};
      await trip.page.send('Input.dispatchKeyEvent', {type: 'keyDown', ...event, ...(key === 'Enter' ? {text: '\r'} : {})});
      await trip.page.send('Input.dispatchKeyEvent', {type: 'keyUp', ...event});
    },
    async type({text, ...place}, trip) {
      const {page} = trip;
      if (place.element) await page.ask('enter', place.view, place.element);
      else await pressAt(await aim(place, trip), trip);
      const field = await page.focused();
      if (!field) throw new Refusal('WRONG_ELEMENT', 'Nothing there takes the focus.');
      await page.checked(page.callWith(field, 'write', [place.element ?? 0, !text]));
      trip.sent = true;
      if (text) await page.send('Input.insertText', {text});
    },
    async upload({file, ...place}, trip) {
      const {page} = trip;
      if (place.element && (await page.ask('upload', place.view, place.element)).field) {
        const objectId = await page.evaluate(toolCall('fileField'), true);
        trip.sent = true;
        await page.send('DOM.setFileInputFiles', {files: [file], objectId});
        return;
      }
      const spot = await aim(place, trip);
      const asked = new Promise(resolve => { page.record.chooser = resolve; });
      try {
        await pressAt(spot, trip);
        const chooser = await page.race(Promise.race([asked, delay(2500, null)]));
        if (!chooser?.backendNodeId) throw new Refusal('WRONG_ELEMENT', 'It was clicked, but it asked for no file.');
        await page.send('DOM.setFileInputFiles', {files: [file], backendNodeId: chooser.backendNodeId});
      } finally {
        page.record.chooser = null;
      }
    },
  };
  /** The middle of an element or a point of the picture, in pixels of the page. */
  async function aim({view, element, x, y}, {page}) {
    if (element) return page.unframed(await page.ask('place', view, element));
    const {picture} = page.record.latest;
    if (!picture) throw new Refusal('NOT_IN_VIEW', 'This view has no picture.');
    if (x < 0 || y < 0 || x >= picture.width || y >= picture.height) {
      throw new Refusal('NOT_IN_VIEW', 'The picture is ' + picture.width + ' x ' + picture.height + ' pixels.');
    }
    const spot = picture.toPage({x, y});
    return page.unframed(await page.ask('point', view, spot.x, spot.y));
  }
  async function pressAt(spot, trip) {
    if (spot.list) throw new Refusal('WRONG_ELEMENT', 'This is a list of the system. Its entries are elements of the view: click one of them.');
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
        if (command.action !== 'look') record.calls = newCalls(Infinity);
        const {calls} = record;
        const opening = await act[command.action](command, trip).finally(() => { calls.until = Math.min(calls.until, Date.now() + CAUSED_MS); });
        await settle(page, opening);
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

  /** The task that the downloads of a site belong to now: what the person fetches while none has the page is theirs. */
  const owner = kind => held(kind) ? owners.get(kind) : null;
  return {execute, held, owner};
}

module.exports = {createProviderBrowserUse, flaw};
