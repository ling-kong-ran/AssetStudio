'use strict';

const {BrowserWindow, WebContentsView, session} = require('electron');
const {t} = require('./i18n.cjs');
const {keepPainting} = require('./hiddenPage.cjs');
const {createProviderBrowserUse} = require('./providerBrowserUse.cjs');
const {createProviderDock} = require('./providerDock.cjs');
const {createProviderDownloads} = require('./providerDownloads.cjs');
const {isProviderCookieDomain} = require('./providerSession.cjs');

// Services that sign people in to other websites.
const signInHosts = new Set(['accounts.google.com', 'appleid.apple.com', 'discord.com', 'github.com', 'login.microsoftonline.com', 'login.live.com']);

function secureUrl(raw) {
  if (!URL.canParse(raw)) return null;
  const url = new URL(raw);
  return url.protocol === 'https:' && !url.username && !url.password && !url.port ? url : null;
}
/** Whether an address belongs to a site: its domain or a subdomain. */
function onSite(raw, domain) {
  const url = secureUrl(raw);
  return Boolean(url) && isProviderCookieDomain(url.hostname, domain);
}

/**
 * The websites that make models, each in a window of its own that stays hidden until the person asks for it.
 * `sites` is a map kind -> {name, url, domain, partition}, and all this file knows about them. `send(channel, value)`
 * reaches the interface, `parent()` is its window.
 */
function createProviderViews({sites, sessions, gateway, tempRoot, icon, parent, send, holdMs}) {
  const windows = new Map();
  const tasks = createProviderBrowserUse({sites, windows, openPage, onSite, holdMs,
    hasCookies: async kind => (await sessions.getStatus(kind)).hasSession,
    onHold: () => dock.changed()});
  const dock = createProviderDock({windows, providers: sites, busy: tasks.held, send: list => send('studio:provider-windows', list)});
  const downloads = createProviderDownloads({gateway, tempRoot, owner: tasks.owner, onAsset: detail => send('studio:asset', detail)});
  for (const [kind, {partition}] of sites) {
    const ps = session.fromPartition(partition);
    ps.setPermissionCheckHandler(() => false);
    ps.setPermissionRequestHandler((_wc, _permission, reply) => reply(false));
    downloads.attach(kind, ps);
  }

  /** Where a page may go. A sign-in service is for the person only, so not while a task has the page. */
  function admitted(kind, raw) {
    return onSite(raw, sites.get(kind).domain) || (!tasks.held(kind) && signInHosts.has(secureUrl(raw)?.hostname));
  }
  /** No other address is visited. Sites keep their files on other hosts, so what is there is fetched and judged by its content. */
  function fetchInstead(wc, raw) {
    if (/^(?:https|blob|data):/i.test(raw)) wc.downloadURL(raw);
  }
  function guard(wc, kind, window, children) {
    const {domain, partition} = sites.get(kind);
    const stay = event => {
      if (!event.isMainFrame || admitted(kind, event.url)) return;
      event.preventDefault();
      fetchInstead(wc, event.url);
    };
    wc.on('will-navigate', stay);
    wc.on('will-redirect', stay);
    // A page that asks "leave?" gets no answer from an agent. Without this it would stay, and nobody would know why.
    wc.on('will-prevent-unload', event => { if (tasks.held(kind)) event.preventDefault(); });
    // A provider callback can store tokens in localStorage without changing a
    // cookie. Include committed provider navigations in the same debounced flush.
    const onCommit = raw => { if (onSite(raw, domain)) sessions.scheduleFlush(kind); };
    wc.on('did-navigate', (_event, url) => onCommit(url));
    wc.on('did-navigate-in-page', (_event, url, isMainFrame) => { if (isMainFrame) onCommit(url); });
    wc.setWindowOpenHandler(({url, referrer}) => {
      if (!admitted(kind, url)) {
        fetchInstead(wc, url);
        return {action: 'deny'};
      }
      if (tasks.held(kind)) {  // the agent sees one page only
        wc.loadURL(url, {httpReferrer: referrer}).catch(() => {});  // did-fail-load reports a failure
        return {action: 'deny'};
      }
      return {action: 'allow', overrideBrowserWindowOptions: {parent: window, webPreferences: {
        partition, sandbox: true, contextIsolation: true, nodeIntegration: false,
      }}};
    });
    wc.on('did-create-window', child => {
      children.add(child);
      child.once('closed', () => {
        children.delete(child);
        // Some sign-in windows tell their opener and close without navigating it.
        sessions.scheduleFlush(kind);
      });
      guard(child.webContents, kind, child, children);
    });
  }

  const titleOf = ({name}) => t('{name} · 导出 GLB 后自动加入资产库', {name});
  /** The window of a site. A new one starts at the address of the site and stays hidden. */
  function openPage(kind) {
    const existing = windows.get(kind);
    if (existing) return existing;
    const site = sites.get(kind);
    if (!site) throw Error(t('未知模型供应商'));
    const window = new BrowserWindow({parent: parent() || undefined, show: false, skipTaskbar: true, title: titleOf(site), icon,
      width: 1220, height: 840, backgroundColor: '#121515', webPreferences: {sandbox: true, contextIsolation: true, nodeIntegration: false}});
    const view = new WebContentsView({webPreferences: {partition: site.partition, sandbox: true, contextIsolation: true,
      nodeIntegration: false, backgroundThrottling: false}});
    const wc = view.webContents;
    const record = {window, wc, children: new Set(), page: keepPainting(window, wc), checking: false,
      ended: 'The window of the site was closed.'};
    windows.set(kind, record);
    dock.watch(kind, record);
    window.contentView.addChildView(view);
    function fit() { const [width, height] = window.getContentSize(); view.setBounds({x: 0, y: 0, width, height}); }
    fit();
    window.on('resize', fit);
    guard(wc, kind, window, record.children);

    // A page that did not load, has crashed or has closed itself cannot be used, and its window would only show a blank area:
    // whoever needs the site from now on gets a new one.
    function lose(why) {
      if (windows.get(kind) !== record) return;
      record.ended = why;
      windows.delete(kind);
      setImmediate(() => { if (!window.isDestroyed()) window.destroy(); });
    }
    wc.on('did-fail-load', (_event, code, description, url, isMainFrame) => {
      if (isMainFrame && code !== -3) lose(url + ' did not load: ' + description);  // -3: replaced by another address or a download
    });
    wc.on('render-process-gone', (_event, {reason: how}) => { if (how !== 'clean-exit') lose('The page crashed.'); });
    wc.once('destroyed', () => lose('The page closed itself.'));
    window.on('closed', () => {
      if (windows.get(kind) === record) windows.delete(kind);
      if (!wc.isDestroyed()) wc.close();
      sessions.flush(kind).catch(() => console.warn('Could not flush provider storage on close:', kind));
    });
    record.ready = wc.loadURL(site.url);
    record.ready.catch(() => {});  // open() hands it to the person, tasks learn of it through did-fail-load
    return record;
  }

  /** Show a site to the person. */
  function open(kind) {
    const record = openPage(kind);
    record.page.restore();
    for (const window of [record.window, ...record.children]) {  // a sign-in window lies on top of the page it belongs to
      if (window.isMinimized()) window.restore();
      window.show();
    }
    dock.changed();
    const front = Array.from(record.children).at(-1);
    (front ?? record.window).focus();
    (front?.webContents ?? record.wc).focus();
    return record.ready;
  }

  return {
    open, run: tasks.execute, list: dock.list, leave: dock.leave,
    /** The language of the interface has changed. */
    retitle() { for (const [kind, {window}] of windows) window.setTitle(titleOf(sites.get(kind))); },
  };
}

module.exports = {createProviderViews, onSite};
