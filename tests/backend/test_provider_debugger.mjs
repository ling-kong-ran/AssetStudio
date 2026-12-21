import assert from 'node:assert/strict';
import {EventEmitter} from 'node:events';
import {setImmediate} from 'node:timers/promises';
import {test} from 'node:test';
import debuggerModule from '../../desktop/providerDebugger.cjs';

test('CDP completion belongs to the submitted task and observation pauses during auth', async () => {
  const client = new EventEmitter();
  const bodies = new Map();
  const bodyReads = [];
  let attached = false;
  client.isAttached = () => attached;
  client.attach = () => { attached = true; };
  client.detach = () => { attached = false; client.emit('detach'); };
  client.sendCommand = async (method, params) => {
    if (method === 'Network.enable') return {};
    assert.equal(method, 'Network.getResponseBody');
    bodyReads.push(params.requestId);
    return {body: JSON.stringify(bodies.get(params.requestId)), base64Encoded: false};
  };
  const observer = debuggerModule.attachProviderDebugger({debugger: client}, 'https://studio.tripo3d.ai', 'tripo');
  async function response(requestId, method, path, json) {
    const emit = (name, fields) => client.emit('message', {}, 'Network.' + name, {requestId, ...fields});
    bodies.set(requestId, json);
    emit('requestWillBeSent', {request: {method, url: 'https://studio.tripo3d.ai' + path}});
    emit('responseReceived', {response: {status: 200, mimeType: 'application/json'}});
    emit('loadingFinished', {encodedDataLength: 32});
    await setImmediate();
  }
  try {
    await observer.enable();
    await response('before', 'POST', '/tasks', {id: 'old'});
    observer.startObserving();
    await response('create', 'POST', '/tasks', {data: {task_id: 'current'}});
    await response('stale', 'GET', '/tasks/old', {id: 'old', status: 'completed'});
    assert.equal(observer.state.id, 'current');
    assert.equal(observer.state.done, false);
    observer.pauseObserving();
    await response('during-auth', 'GET', '/tasks/current', {id: 'current', status: 'failed'});
    observer.startObserving();
    await response('login', 'POST', '/auth/tasks', {id: 'ignore'});
    await response('complete', 'GET', '/tasks/current', {id: 'current', status: 'succeeded', progress: 100});
    assert.deepEqual(bodyReads, ['create', 'complete']);
    assert.deepEqual(observer.state, {id: 'current', done: true, failed: false, percent: 100});
  } finally {
    observer.dispose();
  }
  assert.equal(attached, false);
  assert.equal(client.listenerCount('message'), 0);
});
