'use strict';

// Only observe task metadata from the provider. Login traffic, model files and
// unrelated page requests never need response bodies in the main process.
const taskRoute = /\/(?:tasks?|jobs?|generations?|text-to-3d|image-to-3d|generate)(?:\/|$)/i;
const maxBodyBytes = 64 * 1024;

function attachProviderDebugger(wc, trustedOrigin, provider) {
  const client = wc.debugger;
  const state = {id: null, done: false, failed: false, percent: null};
  const pending = new Map();
  let attached = false, observing = false;
  try {
    if (client && !client.isAttached()) {
      client.attach('1.3');
      attached = true;
    }
  } catch { /* DevTools may already own the session. DOM polling still works. */ }

  function isTaskUrl(url) {
    const domain = provider === 'tripo' ? 'tripo3d.ai' : 'meshy.ai';
    return (url.origin === trustedOrigin || (url.protocol === 'https:' &&
      (url.hostname === domain || url.hostname.endsWith('.' + domain)))) &&
      taskRoute.test(url.pathname) && !/\/(?:auth|captcha|login|challenge)\b/i.test(url.pathname);
  }

  const idOf = task => task.task_id ?? task.taskId ?? task.id;

  async function readTask(requestId, request) {
    const {body, base64Encoded} = await client.sendCommand('Network.getResponseBody', {requestId});
    if (!attached || !observing || base64Encoded || body.length > maxBodyBytes) return;
    const envelope = JSON.parse(body);
    const outer = envelope.data?.task ?? envelope.data ?? envelope.task ?? envelope;
    // `result` is the task itself, or only its id, when nothing beside it names one.
    const task = idOf(outer) == null && idOf(outer.result ?? {}) != null ? {...outer, ...outer.result} : outer;
    const id = idOf(task) ?? (typeof task.result === 'string' ? task.result : null);
    if (!state.id && request.create && typeof id === 'string' && id.length <= 200) state.id = id;
    if (!state.id || (id !== state.id && (id || !request.current))) return;
    const status = String(task.status ?? task.state ?? '').toLowerCase();
    if (/^(?:success|succeeded|completed|complete|finished|done)$/.test(status)) state.done = true;
    if (/^(?:failed|failure|canceled|cancelled|error)$/.test(status)) state.failed = true;
    const percent = Number(task.progress ?? task.percent ?? NaN);
    if (Number.isFinite(percent) && percent >= 0 && percent <= 100) state.percent = percent;
  }

  function message(_event, method, params) {
    if (!observing || !attached) return;
    const {requestId} = params;
    if (method === 'Network.requestWillBeSent') {
      pending.delete(requestId); // Redirects can reuse an ID.
      if (pending.size >= 128 || !URL.canParse(params.request.url)) return;
      const url = new URL(params.request.url);
      if (!isTaskUrl(url)) return;
      const create = !state.id && params.request.method === 'POST' &&
        !/\/(?:list|history|status|query|poll|batch)\b/i.test(url.pathname);
      const current = state.id && (url.pathname.split('/').includes(state.id) ||
        Array.from(url.searchParams.values()).includes(state.id));
      if (create || current) pending.set(requestId, {current, create});
      return;
    }
    const request = pending.get(requestId);
    if (!request) return;
    if (method === 'Network.responseReceived') {
      const response = params.response;
      if (response.status < 200 || response.status >= 300 || !/json/i.test(response.mimeType)) {
        pending.delete(requestId);
      } else request.json = true;
    } else if (method === 'Network.loadingFinished') {
      pending.delete(requestId);
      if (request.json && params.encodedDataLength <= maxBodyBytes) {
        readTask(requestId, request).catch(() => {}); // Bodies can expire on navigation.
      }
    } else if (method === 'Network.loadingFailed') pending.delete(requestId);
  }
  function detached() {
    attached = false;
    pending.clear();
  }
  if (attached) {
    client.on('message', message);
    client.once('detach', detached);
  }
  return {
    state,
    async enable() {
      if (attached) {
        try {
          await client.sendCommand('Network.enable', {
            maxTotalBufferSize: 512 * 1024, maxResourceBufferSize: maxBodyBytes,
          });
        } catch { /* Network observation is optional. */ }
      }
    },
    startObserving() { observing = true; },
    pauseObserving() { observing = false; pending.clear(); },
    async setFile(selector, file, check) {
      if (!attached) return false;
      const {root} = await client.sendCommand('DOM.getDocument', {depth: 0});
      const {nodeId} = await client.sendCommand('DOM.querySelector', {nodeId: root.nodeId, selector});
      if (!nodeId || !(await check())) return false;
      await client.sendCommand('DOM.setFileInputFiles', {nodeId, files: [file]});
      return true;
    },
    dispose() {
      observing = false;
      pending.clear();
      client?.removeListener('message', message);
      client?.removeListener('detach', detached);
      if (attached) {
        attached = false;
        try { client.detach(); } catch { /* The view may already have closed. */ }
      }
    },
  };
}

module.exports = {attachProviderDebugger};
