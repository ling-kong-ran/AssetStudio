const path = require('node:path');

const lifetimeSeconds = 30 * 24 * 60 * 60;
const storages = ['cookies', 'localstorage', 'indexdb', 'serviceworkers', 'cachestorage'];

function isProviderCookieDomain(cookieDomain, providerDomain) {
  if (typeof cookieDomain !== 'string' || typeof providerDomain !== 'string') return false;
  const host = cookieDomain.replace(/^\./, '').toLowerCase();
  const provider = providerDomain.replace(/^\./, '').toLowerCase();
  return Boolean(provider && /^[a-z0-9-]+(?:\.[a-z0-9-]+)*$/.test(host) &&
    (host === provider || host.endsWith('.' + provider)));
}

function cookieKey(cookie) {
  return JSON.stringify([cookie.domain, cookie.path, cookie.name]);
}

function cookieDetails(cookie) {
  const cookiePath = cookie.path || '/';
  const host = cookie.domain.replace(/^\./, '');
  const details = {
    url: (cookie.secure ? 'https://' : 'http://') + host + cookiePath,
    name: cookie.name, value: cookie.value, path: cookiePath,
    secure: cookie.secure, httpOnly: cookie.httpOnly, sameSite: cookie.sameSite,
    expirationDate: cookie.session ? Math.floor(Date.now() / 1000) + lifetimeSeconds : cookie.expirationDate,
  };
  if (cookie.hostOnly === false && !cookie.name.startsWith('__Host-')) details.domain = cookie.domain;
  return details;
}

function matchesWrite(cookie, details) {
  return !cookie.session && cookie.expirationDate === details.expirationDate &&
    cookie.value === details.value && cookie.secure === details.secure &&
    cookie.httpOnly === details.httpOnly && cookie.sameSite === details.sameSite;
}

async function finishAll(operations) {
  const results = await Promise.allSettled(operations);
  const failure = results.find(result => result.status === 'rejected');
  if (failure) throw failure.reason;
}

function managePartition(kind, config, ps, userDataDir) {
  const promoting = new Set();
  let revision = 0;
  let syncing = false;
  let clearing = false;
  let tail = Promise.resolve();
  let timer;

  function shutdownError(error) {
    return /destroyed|shut(?:ting)?[ -]?down/i.test(error?.message);
  }

  function reportBackgroundFailure(error) {
    if (!shutdownError(error)) console.warn('Could not persist the provider session for %s', kind);
  }

  function enqueue(operation) {
    const next = tail.then(operation);
    tail = next.catch(() => {});
    return next;
  }

  function scheduleFlush() {
    clearTimeout(timer);
    timer = setTimeout(() => flush().catch(reportBackgroundFailure), 400);
    timer.unref();
  }

  ps.cookies.on('changed', (_event, cookie, cause, removed) => {
    if (clearing || !isProviderCookieDomain(cookie.domain, config.domain)) return;
    revision++;
    const write = activeWrite(cookie);
    if (write) {
      // Electron 40 emits Chromium's INSERTED_NO_CHANGE_OVERWRITE as removed=true, cause='unknown'
      // when promoting a session cookie without changing its value.
      const ours = write.details && (removed
        ? cause === 'overwrite'
          || (cause === 'unknown' && matchesWrite(cookie, write.details))
          || (write.details.expirationDate === 0 && cause === 'expired-overwrite')
        : matchesWrite(cookie, write.details));
      if (!ours) write.latest = removed ? null : cookie;
    } else if (!removed && cookie.session) {
      startPromotion(cookie).catch(reportBackgroundFailure);
    }
    if (!syncing) scheduleFlush();
  });

  function activeWrite(cookie) {
    const key = cookieKey(cookie);
    return Array.from(promoting).find(write => write.key === key);
  }

  function startPromotion(cookie) {
    const existing = activeWrite(cookie);
    if (existing) return existing.done;
    const write = { key: cookieKey(cookie) };
    promoting.add(write);
    write.done = promote(write, cookie.name);
    return write.done;
  }

  async function promote(write, name) {
    async function currentCookie() {
      const matches = await ps.cookies.get({ domain: config.domain, name });
      return matches.find(item => cookieKey(item) === write.key);
    }
    try {
      do {
        // A notification can arrive after a later mutation has already reached Chromium.
        write.latest = undefined;
        write.details = undefined;
        const live = await currentCookie();
        if (write.latest !== undefined) continue;
        if (!live?.session) return;
        write.details = cookieDetails(live);
        for (;;) {
          await ps.cookies.set(write.details);
          const current = await currentCookie();
          if (write.latest === undefined) return;
          // A sign-out or rotation crossed our write. Repair only if our own write won.
          const ourWriteWon = write.details.expirationDate === 0 ? !current : current && matchesWrite(current, write.details);
          if (!ourWriteWon) break;
          write.details = write.latest ? cookieDetails(write.latest) : { ...write.details, value: '', expirationDate: 0 };
          write.latest = undefined;
        }
      } while (!clearing);
    } finally {
      promoting.delete(write);
    }
  }

  async function flushStorage() {
    await finishAll([
      Promise.resolve().then(() => ps.cookies.flushStore()),
      Promise.resolve().then(() => ps.flushStorageData()),
    ]);
  }

  async function persist() {
    syncing = true;
    clearTimeout(timer);
    try {
      const cookies = await ps.cookies.get({ domain: config.domain, session: true });
      for (const cookie of cookies) {
        if (cookie.session && isProviderCookieDomain(cookie.domain, config.domain)) startPromotion(cookie);
      }
      let changesBeforeFlush;
      do {
        try {
          await finishAll(Array.from(promoting, write => write.done));
        } finally {
          changesBeforeFlush = revision;
          await flushStorage();
        }
      } while (promoting.size || changesBeforeFlush !== revision);
    } catch (error) {
      if (!shutdownError(error)) throw error;
    } finally {
      syncing = false;
    }
  }

  function flush() {
    clearTimeout(timer);
    return enqueue(persist);
  }

  async function status() {
    const cookies = (await ps.cookies.get({})).filter(cookie => isProviderCookieDomain(cookie.domain, config.domain));
    return {
      provider: kind, persistent: true, partition: config.partition, cookieCount: cookies.length,
      persistentCookieCount: cookies.filter(cookie => !cookie.session).length, hasSession: cookies.length > 0,
      storageDir: path.join(userDataDir, 'Partitions', config.partition.replace(/^persist:/, '')),
    };
  }

  function clear() {
    clearTimeout(timer);
    return enqueue(async () => {
      clearing = true;
      try {
        await Promise.allSettled(Array.from(promoting, write => write.done));
        await ps.clearStorageData({ storages });
      } finally {
        clearing = false;
        // A new login may already have landed as Chromium finished clearing the partition.
        await persist();
      }
      return status();
    });
  }

  return { flush, scheduleFlush, getStatus: () => enqueue(status), clear };
}

function createProviderSessions({ providers, userDataDir, session = require('electron').session }) {
  const partitions = new Map();
  for (const [kind, config] of providers) {
    partitions.set(kind, managePartition(kind, config, session.fromPartition(config.partition), userDataDir));
  }
  function partition(kind) {
    if (!partitions.has(kind)) throw new Error('Unknown provider');
    return partitions.get(kind);
  }
  return {
    scheduleFlush: kind => partition(kind).scheduleFlush(),
    flush: async kind => partition(kind).flush(),
    flushAll: () => finishAll(Array.from(partitions.values(), item => item.flush())),
    getStatus: async kind => partition(kind).getStatus(),
    clear: async kind => partition(kind).clear(),
  };
}

module.exports = { createProviderSessions, isProviderCookieDomain };
