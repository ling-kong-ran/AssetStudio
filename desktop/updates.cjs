'use strict';

const fs = require('node:fs');
const path = require('node:path');

const CHANNEL_FILE = 'release-channel.json';
const BUNDLED_FILE = 'update-channel.json';
const UNSUPPORTED_MESSAGE = 'Updates are only available in packaged Windows NSIS, Linux AppImage and signed macOS builds.';
const INITIAL_DELAY_MS = 15_000;
const PERIODIC_MS = 4 * 60 * 60 * 1000;

const formatError = (err) =>
  !err ? 'Unknown update error.' : typeof err === 'string' ? err : err.message || String(err);

function clampPercent(value) {
  const n = Number(value);
  return Number.isFinite(n) ? Math.max(0, Math.min(100, Math.round(n * 10) / 10)) : null;
}

function validateFeedUrl(raw) {
  if (raw === null || raw === undefined) return null;
  if (typeof raw !== 'string') throw new Error('Update URL must be a string.');
  const trimmed = raw.trim();
  if (!trimmed) return null;
  if (/[\r\n\t\\?#]/.test(trimmed)) {
    throw new Error('Update URL must not contain query, fragment, or invalid characters.');
  }
  if (!/^https?:\/\//i.test(trimmed)) throw new Error('Update URL must use HTTPS.');
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error('Update URL is not valid.');
  }
  const authority = trimmed.slice(parsed.protocol.length + 2).split('/')[0];
  if (parsed.username || parsed.password || authority.includes('@')) {
    throw new Error('Update URL must not include credentials.');
  }
  if (parsed.search || parsed.hash) {
    throw new Error('Update URL must not contain query or fragment.');
  }
  const allowLocalTest =
    process.env.ASSET_STUDIO_TEST_UPDATE === '1' &&
    parsed.protocol === 'http:' &&
    parsed.hostname === '127.0.0.1';
  if ((parsed.protocol !== 'https:' && !allowLocalTest) || !parsed.hostname) {
    throw new Error('Update URL must use HTTPS.');
  }
  return `${parsed.origin}${parsed.pathname.replace(/\/+$/, '')}`;
}

function readChannelUrl(filePath) {
  if (!filePath) return null;
  let raw;
  try {
    raw = fs.readFileSync(filePath, 'utf8');
  } catch (err) {
    if (err && err.code === 'ENOENT') return null;
    throw err;
  }
  const data = JSON.parse(raw);
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error(`Update channel file is invalid: ${filePath}`);
  }
  if (typeof data.url !== 'string' || !data.url.trim()) return null;
  return validateFeedUrl(data.url);
}

function writeChannelUrl(filePath, url) {
  if (!filePath) throw new Error('Configuration directory is unavailable.');
  if (!url) {
    try {
      fs.unlinkSync(filePath);
    } catch (err) {
      if (err && err.code !== 'ENOENT') throw err;
    }
    return;
  }
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const tempPath = `${filePath}.${process.pid}.${Date.now()}.tmp`;
  try {
    fs.writeFileSync(tempPath, `${JSON.stringify({ url }, null, 2)}\n`, {
      encoding: 'utf8',
      mode: 0o600,
    });
    fs.renameSync(tempPath, filePath);
  } catch (err) {
    try {
      fs.unlinkSync(tempPath);
    } catch {}
    throw err;
  }
}

// macOS auto-update (Squirrel.Mac) only applies signed builds; package.mjs marks them in the bundled channel file.
function bundledSigned() {
  if (!process.resourcesPath) return false;
  const filePath = path.join(process.resourcesPath, BUNDLED_FILE);
  let raw;
  try {
    raw = fs.readFileSync(filePath, 'utf8');
  } catch (err) {
    if (err && err.code === 'ENOENT') return false;
    throw err;
  }
  const data = JSON.parse(raw);
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error(`Bundled update channel file is invalid: ${filePath}`);
  }
  return data.signed === true;
}

// Windows NSIS installs, Linux AppImage and signed macOS builds can self-update;
// deb packages are updated through the system package manager.
function platformSupportsUpdates() {
  if (process.platform === 'win32') return !process.windowsStore && !process.env.PORTABLE_EXECUTABLE_DIR;
  if (process.platform === 'linux') return Boolean(process.env.APPIMAGE);
  if (process.platform === 'darwin') return bundledSigned();
  return false;
}

function resolveInitialUrl(userFile) {
  const persisted = readChannelUrl(userFile);
  if (persisted) return persisted;
  if (typeof process.env.ASSET_STUDIO_UPDATE_URL === 'string' && process.env.ASSET_STUDIO_UPDATE_URL.trim()) {
    return validateFeedUrl(process.env.ASSET_STUDIO_UPDATE_URL);
  }
  return process.resourcesPath ? readChannelUrl(path.join(process.resourcesPath, BUNDLED_FILE)) : null;
}

function createUpdates({ app, onChange, configDir } = {}) {
  const dir = configDir || (app && typeof app.getPath === 'function' ? app.getPath('userData') : null);
  const channelFile = dir ? path.join(dir, CHANNEL_FILE) : null;
  const installedVersion = app && typeof app.getVersion === 'function' ? String(app.getVersion()) : '0.0.0';
  const packaged = Boolean(app && app.isPackaged);
  let supported = Boolean(packaged && platformSupportsUpdates());
  let updater = null;
  let loadError = null;

  if (supported) {
    try {
      ({ autoUpdater: updater } = require('electron-updater'));
      updater.autoDownload = true;
      updater.autoInstallOnAppQuit = true;
      updater.allowDowngrade = false;
    } catch (err) {
      supported = false;
      loadError = formatError(err);
    }
  }

  const initialUrl = resolveInitialUrl(channelFile);
  let disposed = false;
  let downloaded = false;
  let inFlightCheck = null;
  let initialTimer = null;
  let periodicTimer = null;

  let state = {
    status: !packaged ? 'development' : loadError ? 'error' : !supported || !initialUrl ? 'unconfigured' : 'up-to-date',
    supported,
    installedVersion,
    version: null,
    percent: null,
    url: initialUrl,
    autoInstallOnQuit: supported,
    lastCheckedAt: null,
    error: loadError,
  };

  const getState = () => ({ ...state });

  function emit(patch) {
    const next = { ...state, ...patch };
    const changed = Object.keys(next).some((k) => next[k] !== state[k]);
    state = next;
    if (changed && typeof onChange === 'function') {
      try { onChange(getState()); } catch {}
    }
    return getState();
  }

  function clearTimers() {
    if (initialTimer) { clearTimeout(initialTimer); initialTimer = null; }
    if (periodicTimer) { clearInterval(periodicTimer); periodicTimer = null; }
  }

  function scheduleChecks() {
    clearTimers();
    if (disposed || !supported || !updater || !state.url || downloaded) return;
    initialTimer = setTimeout(() => { initialTimer = null; check().catch(() => {}); }, INITIAL_DELAY_MS);
    periodicTimer = setInterval(() => { check().catch(() => {}); }, PERIODIC_MS);
    initialTimer.unref?.();
    periodicTimer.unref?.();
  }

  const applyFeed = (url) => {
    if (supported && updater && url) {
      const lite = process.resourcesPath && fs.existsSync(path.join(process.resourcesPath, 'core', '_internal', 'chromium-lite.json'));
      updater.setFeedURL({ provider: 'generic', url, ...(lite ? { channel: 'lite' } : {}) });
    }
  };

  const handlers = {
    'checking-for-update': () => !disposed && !downloaded && emit({ status: 'checking', error: null, percent: null }),
    'update-available': (info) =>
      !disposed && !downloaded && emit({ status: 'available', version: info?.version ? String(info.version) : null, percent: 0, error: null }),
    'update-not-available': () =>
      !disposed && !downloaded && emit({ status: 'up-to-date', version: null, percent: null, error: null, lastCheckedAt: new Date().toISOString() }),
    'download-progress': (p) =>
      !disposed && !downloaded && emit({ status: 'downloading', percent: clampPercent(p?.percent), error: null }),
    'update-downloaded': (info) => {
      if (disposed) return;
      downloaded = true;
      clearTimers();
      emit({ status: 'ready', version: info?.version ? String(info.version) : state.version, percent: 100, error: null, lastCheckedAt: new Date().toISOString() });
      if (process.env.ASSET_STUDIO_TEST_UPDATE === '1' && process.env.ASSET_STUDIO_TEST_UPDATE_AUTO_INSTALL === '1') {
        setTimeout(() => {
          try { updater.quitAndInstall(true, false); } catch {}
        }, 300);
      }
    },
    error: (err) => !disposed && !downloaded && emit({ status: 'error', percent: null, error: formatError(err) }),
  };

  if (supported && updater) {
    for (const [ev, fn] of Object.entries(handlers)) updater.on(ev, fn);
    if (state.url) {
      applyFeed(state.url);
      scheduleChecks();
    }
  }

  function configure(url) {
    if (disposed) throw new Error('Updater has been disposed.');
    const active = inFlightCheck || ['checking', 'available', 'downloading', 'ready'].includes(state.status);
    if (downloaded || active) {
      throw new Error(
        downloaded || state.status === 'ready'
          ? 'An update is already downloaded. Relaunch before changing the update channel.'
          : 'Cannot change update channel while an update check or download is active.'
      );
    }
    const nextUrl = validateFeedUrl(url);
    writeChannelUrl(channelFile, nextUrl);
    if (!supported || !updater) return emit({ url: nextUrl });
    if (!nextUrl) {
      clearTimers();
      return emit({ status: 'unconfigured', url: null, version: null, percent: null, error: null });
    }
    applyFeed(nextUrl);
    const nextState = emit({ status: 'up-to-date', url: nextUrl, version: null, percent: null, error: null });
    scheduleChecks();
    return nextState;
  }

  async function check() {
    if (disposed) throw new Error('Updater has been disposed.');
    if (!supported || !updater) throw new Error(UNSUPPORTED_MESSAGE);
    if (!state.url) throw new Error('Update feed URL is not configured.');
    if (downloaded || ['available', 'downloading', 'ready'].includes(state.status)) return getState();
    if (inFlightCheck) return inFlightCheck;
    applyFeed(state.url);
    emit({ status: 'checking', error: null, percent: null });
    const run = (async () => {
      try {
        await updater.checkForUpdates();
        return getState();
      } catch (err) {
        if (!disposed && !downloaded) emit({ status: 'error', percent: null, error: formatError(err) });
        throw err;
      } finally {
        if (inFlightCheck === run) inFlightCheck = null;
      }
    })();
    inFlightCheck = run;
    return run;
  }

  function install() {
    if (disposed) throw new Error('Updater has been disposed.');
    if (!supported || !updater) throw new Error(UNSUPPORTED_MESSAGE);
    if (!downloaded || state.status !== 'ready') throw new Error('No downloaded update is ready to install.');
    clearTimers();
    updater.quitAndInstall(false, true);
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    clearTimers();
    if (updater && typeof updater.removeListener === 'function') {
      for (const [ev, fn] of Object.entries(handlers)) updater.removeListener(ev, fn);
    }
  }

  return { getState, configure, check, install, dispose };
}

module.exports = { createUpdates };
