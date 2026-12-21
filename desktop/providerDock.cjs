'use strict';

const OVER = new Set(['succeeded', 'failed', 'canceled']);
const ATTENTION = new Set(['awaiting_auth', 'needs_attention']);

/**
 * Model websites work in hidden windows. The workspace shows each one as a small icon in its lower left corner and
 * opens the window only when the user asks for it. `windows` is the live map kind -> {window, page, checking}; `alert` is
 * called once when a hidden website starts to wait for the user.
 */
function createProviderDock({windows, providers, busy, send, alert}) {
  const stages = new Map();
  let leaving = false;

  function list() {
    return Array.from(windows).filter(([, record]) => !record.window.isDestroyed() && !record.checking)
      .map(([provider, record]) => ({
        provider, name: providers.get(provider).name, visible: record.page.visible(),
        ...(stages.get(provider) ?? {stage: null, message: null, percent: null}),
      }));
  }
  const changed = () => send(list());

  return {
    list, changed,
    watch(provider, {window}) {
      window.on('minimize', () => window.hide());
      window.on('show', changed);
      window.on('hide', changed);
      window.on('closed', () => { stages.delete(provider); changed(); });
      window.on('close', event => {
        // Closing the window of a running job puts it away; the job goes on.
        if (leaving || !busy(provider)) return;
        event.preventDefault();
        window.hide();
      });
    },
    note({provider, stage, message, percent}) {
      const before = stages.get(provider)?.stage;
      if (ATTENTION.has(stage) && !ATTENTION.has(before) && !windows.get(provider)?.page.visible()) {
        alert?.(provider, message);
      }
      if (OVER.has(stage)) stages.delete(provider);
      else stages.set(provider, {stage, message: message ?? null, percent: percent ?? null});
      changed();
    },
    // While the app closes, no window may hold it open.
    leave(value) { leaving = value; },
  };
}

module.exports = {createProviderDock};
