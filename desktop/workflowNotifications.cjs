'use strict';

const POLL_INTERVAL_MS = 2000;
const ERROR_BACKOFF_MS = 10000;
const PRESENCE_HEARTBEAT_MS = 3000;
const MAX_SEEN_IDS = 5000;

function isDestroyed(win) {
  if (!win) return true;
  if (typeof win.isDestroyed !== 'function') return false;
  try {
    return Boolean(win.isDestroyed());
  } catch {
    return true;
  }
}

function isWindowFocused(win) {
  if (isDestroyed(win)) return false;
  try {
    const visible = typeof win.isVisible === 'function' ? Boolean(win.isVisible()) : true;
    const minimized = typeof win.isMinimized === 'function' ? Boolean(win.isMinimized()) : false;
    const focused = typeof win.isFocused === 'function' ? Boolean(win.isFocused()) : false;
    return visible && !minimized && focused;
  } catch {
    return false;
  }
}

function removeListener(emitter, event, fn) {
  if (typeof emitter.removeListener === 'function') {
    emitter.removeListener(event, fn);
  } else if (typeof emitter.off === 'function') {
    emitter.off(event, fn);
  }
}

function parseNumericId(id) {
  if (typeof id === 'number' && Number.isFinite(id)) return id;
  if (typeof id === 'string' && /^\d+$/.test(id)) return Number(id);
  return null;
}

// Polls the daemon's desktop notification queue, shows native OS notifications,
// routes clicks back to the workflow run, and reports main window focus presence.
function startWorkflowNotifications({
  gateway,
  Notification,
  getWindow,
  openRun,
  isSupported,
  onError,
  setTimer,
  clearTimer,
}) {
  const scheduleTimer = setTimer || setTimeout;
  const cancelTimer = clearTimer || clearTimeout;

  let stopped = false;
  let polling = false;
  let pollTimer = null;
  let heartbeatTimer = null;
  let lastId = 0;
  let lastIdNum = 0;
  let attachedWin = null;
  let lastReportedFocused = false;

  // Keeps strong references to live Notification instances so GC cannot collect them before click/close.
  const active = new Set();
  const seenIds = new Set();

  function notificationsSupported() {
    try {
      if (typeof isSupported === 'function') return Boolean(isSupported());
      if (typeof isSupported === 'boolean') return isSupported;
      if (typeof Notification?.isSupported === 'function') return Boolean(Notification.isSupported());
      return Boolean(Notification);
    } catch {
      return false;
    }
  }

  function getLiveWindow() {
    try {
      const win = typeof getWindow === 'function' ? getWindow() : null;
      return !isDestroyed(win) ? win : null;
    } catch {
      return null;
    }
  }

  async function getJson(route) {
    const response = await gateway.request(route, 'GET');
    if (!response || !response.ok) {
      try { await response?.body?.cancel?.(); } catch {}
      throw Object.assign(Error('Workflow notification request failed'), {status: response?.status ?? 0});
    }
    return response.json();
  }

  async function postJson(route, body) {
    const response = await gateway.request(route, 'POST', JSON.stringify(body));
    if (!response || !response.ok) {
      try { await response?.body?.cancel?.(); } catch {}
      throw Object.assign(Error('Workflow notification request failed'), {status: response?.status ?? 0});
    }
    try { await response?.body?.cancel?.(); } catch {}
  }

  function sendAck(id, clicked) {
    if (stopped) return;
    postJson('/workflow/desktop/' + encodeURIComponent(String(id)) + '/ack', {clicked: Boolean(clicked)}).catch(() => {});
  }

  function reportPresence(focused) {
    if (stopped) return;
    const value = Boolean(focused);
    lastReportedFocused = value;
    postJson('/workflow/presence', {focused: value}).catch(() => {});
  }

  function setHeartbeat(enabled) {
    if (heartbeatTimer !== null) {
      cancelTimer(heartbeatTimer);
      heartbeatTimer = null;
    }
    if (enabled && !stopped) {
      heartbeatTimer = scheduleTimer(onHeartbeat, PRESENCE_HEARTBEAT_MS);
    }
  }

  function onHeartbeat() {
    heartbeatTimer = null;
    if (stopped) return;
    const prev = attachedWin;
    syncWindow();
    if (attachedWin !== prev) return;
    if (isWindowFocused(attachedWin)) {
      reportPresence(true);
      setHeartbeat(true);
    } else if (lastReportedFocused) {
      reportPresence(false);
    }
  }

  const onWindowStateEvent = () => {
    if (stopped) return;
    if (!attachedWin || isDestroyed(attachedWin)) {
      syncWindow();
      return;
    }
    const focused = isWindowFocused(attachedWin);
    setHeartbeat(focused);
    reportPresence(focused);
  };

  const onWindowVisibilityEvent = () => {
    if (stopped) return;
    if (!attachedWin || isDestroyed(attachedWin)) {
      syncWindow();
      return;
    }
    const focused = isWindowFocused(attachedWin);
    setHeartbeat(focused);
    if (focused !== lastReportedFocused) {
      reportPresence(focused);
    }
  };

  const onWindowClosed = () => {
    if (stopped) return;
    // The BrowserWindow is already destroyed on 'closed'; drop it without calling methods on it.
    attachedWin = null;
    setHeartbeat(false);
    if (lastReportedFocused) {
      reportPresence(false);
    }
  };

  const windowListeners = [
    ['focus', onWindowStateEvent],
    ['blur', onWindowStateEvent],
    ['minimize', onWindowStateEvent],
    ['restore', onWindowStateEvent],
    ['show', onWindowVisibilityEvent],
    ['hide', onWindowVisibilityEvent],
    ['closed', onWindowClosed],
  ];

  function detachWindow() {
    const win = attachedWin;
    attachedWin = null;
    if (!win || isDestroyed(win)) return;
    for (const [event, fn] of windowListeners) {
      try { removeListener(win, event, fn); } catch {}
    }
  }

  function attachWindow(win) {
    if (!win || isDestroyed(win)) return;
    attachedWin = win;
    for (const [event, fn] of windowListeners) {
      try { win.on?.(event, fn); } catch {}
    }
    const focused = isWindowFocused(win);
    setHeartbeat(focused);
    if (focused) {
      reportPresence(true);
    } else if (lastReportedFocused) {
      reportPresence(false);
    }
  }

  function syncWindow() {
    if (stopped) return;
    if (attachedWin && isDestroyed(attachedWin)) {
      attachedWin = null;
    }
    const next = getLiveWindow();
    if (next === attachedWin) {
      if (!attachedWin) {
        setHeartbeat(false);
        if (lastReportedFocused) reportPresence(false);
      }
      return;
    }
    detachWindow();
    if (next) {
      attachWindow(next);
    } else {
      setHeartbeat(false);
      if (lastReportedFocused) {
        reportPresence(false);
      }
    }
  }

  function focusWindow() {
    const win = getLiveWindow();
    if (!win) return;
    try {
      if (typeof win.isMinimized === 'function' && win.isMinimized()) {
        win.restore();
      }
      if (typeof win.show === 'function') {
        win.show();
      }
      if (typeof win.focus === 'function') {
        win.focus();
      }
    } catch { /* window closed concurrently */ }
  }

  function callOpenRun(msg) {
    if (typeof openRun !== 'function') return;
    try {
      const result = openRun({
        runId: msg.runId ?? null,
        interruptId: msg.interruptId ?? null,
        nodeId: msg.nodeId ?? null,
        domain: msg.domain ?? null,
      });
      if (result && typeof result.catch === 'function') {
        result.catch((err) => { onError?.(err); });
      }
    } catch (err) {
      onError?.(err);
    }
  }

  function advanceLastId(id) {
    const num = parseNumericId(id);
    if (num !== null) {
      if (lastIdNum === null || num > lastIdNum) {
        lastIdNum = num;
        lastId = id;
      }
    } else if (id !== undefined && id !== null && String(id) !== '') {
      lastIdNum = null;
      lastId = String(id);
    }
  }

  function recordSeen(key) {
    seenIds.add(key);
    if (seenIds.size > MAX_SEEN_IDS) {
      const oldest = seenIds.values().next().value;
      if (oldest !== undefined) seenIds.delete(oldest);
    }
  }

  function closeByInterrupt(interruptId) {
    if (!interruptId) return;
    for (const entry of [...active]) {
      if (entry.interruptId === interruptId) {
        entry.close();
      }
    }
  }

  function showNotification(msg) {
    if (stopped || !notificationsSupported() || !Notification) return;
    let notification;
    try {
      notification = new Notification({
        title: typeof msg.title === 'string' ? msg.title : '',
        body: typeof msg.summary === 'string' ? msg.summary : '',
        silent: false,
      });
    } catch {
      return;
    }

    let ackedShow = false;
    let ackedClick = false;
    let released = false;

    const entry = {
      id: msg.id,
      interruptId: msg.interruptId ?? null,
      notification,
      close() {
        release();
        try { notification.close?.(); } catch {}
      },
    };

    const onShow = () => {
      if (stopped || ackedShow || ackedClick) return;
      ackedShow = true;
      sendAck(msg.id, false);
    };

    const onClick = () => {
      if (stopped || ackedClick) return;
      ackedClick = true;
      release();
      focusWindow();
      callOpenRun(msg);
      syncWindow();
      sendAck(msg.id, true);
    };

    const onClose = () => {
      release();
      if (!stopped && !ackedShow && !ackedClick) {
        ackedShow = true;
        sendAck(msg.id, false);
      }
    };

    const onFailed = () => {
      release();
    };

    const notifListeners = [
      ['show', onShow],
      ['click', onClick],
      ['close', onClose],
      ['failed', onFailed],
    ];

    function release() {
      if (released) return;
      released = true;
      active.delete(entry);
      for (const [event, fn] of notifListeners) {
        try { removeListener(notification, event, fn); } catch {}
      }
    }

    for (const [event, fn] of notifListeners) {
      try { notification.on?.(event, fn); } catch {}
    }

    active.add(entry);
    try {
      notification.show?.();
    } catch {
      release();
    }
  }

  function handleMessage(msg) {
    if (!msg || typeof msg !== 'object' || msg.id === undefined || msg.id === null) return;
    advanceLastId(msg.id);
    const key = String(msg.id);
    if (seenIds.has(key)) return;
    recordSeen(key);
    if (msg.event === 'resolved') {
      closeByInterrupt(msg.interruptId);
      return;
    }
    showNotification(msg);
  }

  async function poll() {
    if (stopped || polling) return;
    polling = true;
    pollTimer = null;
    let delay = POLL_INTERVAL_MS;
    try {
      syncWindow();
      const payload = await getJson('/workflow/desktop/pending?after=' + encodeURIComponent(String(lastId)));
      const messages = Array.isArray(payload?.messages) ? payload.messages : [];
      for (const msg of messages) {
        if (stopped) break;
        handleMessage(msg);
      }
    } catch {
      delay = ERROR_BACKOFF_MS;
    } finally {
      polling = false;
      if (!stopped) {
        pollTimer = scheduleTimer(poll, delay);
      }
    }
  }

  syncWindow();
  if (notificationsSupported()) {
    pollTimer = scheduleTimer(poll, POLL_INTERVAL_MS);
  }

  return {
    syncWindow,
    stop() {
      if (stopped) return;
      stopped = true;
      if (pollTimer !== null) {
        cancelTimer(pollTimer);
        pollTimer = null;
      }
      setHeartbeat(false);
      detachWindow();
      for (const entry of [...active]) {
        entry.close();
      }
      active.clear();
    },
  };
}

module.exports = {startWorkflowNotifications};
