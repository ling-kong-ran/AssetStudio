import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import path from 'node:path';
import {test} from 'node:test';
import {setTimeout as delay} from 'node:timers/promises';
import sessionModule from '../../../desktop/providerSession.cjs';

const {createProviderSessions, isProviderCookieDomain} = sessionModule;
const cookie = {name: 'login', domain: '.meshy.ai', path: '/studio', value: 'original',
  hostOnly: false, secure: true, httpOnly: true, sameSite: 'strict', session: true};

// Model Chromium's overwrite pair and allow a server response to cross an
// outstanding Cookies.set request. Each fixture uses distinct cookie names.
function fixture() {
  const jar = new Map();
  const writes = [];
  const cookies = new EventEmitter();
  function remove(name, cause = 'explicit') {
    const old = jar.get(name);
    if (jar.delete(name)) cookies.emit('changed', {}, old, cause, true);
  }
  function receive(entry) {
    remove(entry.name, 'overwrite');
    jar.set(entry.name, entry);
    cookies.emit('changed', {}, entry, 'explicit', false);
  }
  cookies.get = async filter => [...jar.values()].filter(entry =>
    (!filter.name || filter.name === entry.name) && (!filter.domain || isProviderCookieDomain(entry.domain, filter.domain)) &&
    (filter.session === undefined || filter.session === entry.session));
  cookies.set = async details => {
    writes.push(details);
    await partition.beforeSet?.();
    if (details.expirationDate <= Date.now() / 1000) {
      remove(details.name, 'expired-overwrite');
      return;
    }
    receive({...details, domain: details.domain ?? new URL(details.url).hostname,
      session: details.expirationDate === undefined, hostOnly: details.domain === undefined});
  };
  const flushed = [];
  cookies.flushStore = async () => { flushed.push('cookies'); };
  const partition = {cookies, flushStorageData: () => { flushed.push('storage'); },
    clearStorageData: async ({storages}) => {
      assert.deepEqual(new Set(storages), new Set(['cookies', 'localstorage', 'indexdb', 'serviceworkers', 'cachestorage']));
      for (const name of jar.keys()) remove(name);
    }};
  const userDataDir = path.resolve('.cache/tmp');
  const manager = createProviderSessions({
    providers: new Map([['meshy', {domain: 'meshy.ai', partition: 'persist:meshy-studio'}]]), userDataDir,
    session: {fromPartition: name => { assert.equal(name, 'persist:meshy-studio'); return partition; }},
  });
  return {manager, cookies, partition, writes, flushed, jar, receive, remove};
}

test('promotion preserves domain and host cookies, flags, and existing expirations', async () => {
  const {manager, writes, jar, receive, flushed} = fixture();
  const start = Math.floor(Date.now() / 1000);
  const domain = {...cookie};
  const host = {...cookie, name: 'host', domain: 'app.meshy.ai', hostOnly: true, secure: false, sameSite: 'lax'};
  // Even inconsistent hostOnly metadata must never add Domain to __Host-.
  const prefixed = {...cookie, name: '__Host-local', domain: 'app.meshy.ai', path: '/'};
  const existing = {...cookie, name: 'existing', session: false, expirationDate: start + 600};
  for (const entry of [domain, host, prefixed, existing, {...cookie, name: 'third-party', domain: '.google.com'}]) receive(entry);
  await manager.flushAll();
  assert.deepEqual(writes.map(write => write.name).sort(), [domain.name, host.name, prefixed.name].sort());
  for (const entry of [domain, host, prefixed]) {
    const write = writes.find(item => item.name === entry.name);
    assert.equal(write.url, (entry.secure ? 'https://' : 'http://') + entry.domain.replace(/^\./, '') + entry.path);
    const hasDomain = !entry.hostOnly && !entry.name.startsWith('__Host-');
    assert.equal(Object.hasOwn(write, 'domain'), hasDomain);
    if (hasDomain) assert.equal(write.domain, entry.domain);
    for (const key of ['name', 'value', 'path', 'secure', 'httpOnly', 'sameSite']) assert.equal(write[key], entry[key]);
    assert.ok(write.expirationDate >= start + 30 * 86400);
    assert.ok(write.expirationDate <= Math.floor(Date.now() / 1000) + 30 * 86400);
  }
  assert.equal(jar.get('existing').expirationDate, existing.expirationDate);
  assert.equal(jar.get('third-party').session, true);
  assert.equal((await manager.getStatus('meshy')).persistentCookieCount, 4);
  assert.ok(flushed.includes('cookies') && flushed.includes('storage'));
  assert.equal((await manager.clear('meshy')).cookieCount, 0);
});

test('cookie changes and OAuth completion share a debounced disk flush', async () => {
  const {manager, receive, flushed, writes} = fixture();
  receive({...cookie, session: false});
  receive({...cookie, session: false, value: 'rotated'});
  manager.scheduleFlush('meshy');
  assert.deepEqual(flushed, []);
  await delay(700);
  assert.deepEqual(flushed.sort(), ['cookies', 'storage']);
  assert.deepEqual(writes, []);
});

test('clear waits for an outstanding promotion before wiping storage', async () => {
  const {manager, receive, partition, jar} = fixture();
  const started = Promise.withResolvers();
  const resume = Promise.withResolvers();
  partition.beforeSet = () => { started.resolve(); return resume.promise; };
  receive(cookie);
  await started.promise;
  const cleared = manager.clear('meshy');
  resume.resolve();
  assert.equal((await cleared).hasSession, false);
  await manager.flushAll();
  assert.equal(jar.size, 0);
});

test('a destroyed partition is safe to flush during shutdown', async () => {
  const {manager, cookies} = fixture();
  cookies.get = async () => { throw Error('Object has been destroyed'); };
  await manager.flushAll();
  await manager.flush('meshy');
});

for (const action of ['sign-out', 'session rotation', 'persistent rotation']) {
  test(action + ' wins over an in-flight promotion', {timeout: 3000}, async () => {
    const {manager, receive, remove, jar, partition} = fixture();
    const started = Promise.withResolvers();
    const resume = Promise.withResolvers();
    partition.beforeSet = () => { started.resolve(); return resume.promise; };
    receive(cookie);
    const done = manager.flush('meshy');
    await started.promise;
    const rotated = {...cookie, value: 'rotated'};
    if (action === 'persistent rotation') Object.assign(rotated, {session: false, expirationDate: Math.floor(Date.now() / 1000) + 60});
    if (action === 'sign-out') remove(cookie.name);
    else receive(rotated);
    resume.resolve();
    await done;
    if (action === 'sign-out') assert.equal(jar.has(cookie.name), false);
    else {
      assert.equal(jar.get(cookie.name).value, rotated.value);
      assert.equal(jar.get(cookie.name).session, false);
      if (!rotated.session) assert.equal(jar.get(cookie.name).expirationDate, rotated.expirationDate);
    }
  });
}
