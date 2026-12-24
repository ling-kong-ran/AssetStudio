'use strict';

/**
 * Model websites work in hidden windows. The workspace shows each one as a small icon in its lower left corner and
 * opens the window only when the user asks for it. `windows` is the live map kind -> {window, page, checking}; `busy` says
 * whether a task has the page.
 */
function createProviderDock({windows, providers, busy, send}) {
  let leaving = false;

  function list() {
    return Array.from(windows).filter(([, record]) => !record.window.isDestroyed() && !record.checking)
      .map(([provider, record]) => ({
        provider, name: providers.get(provider).name, visible: record.page.visible(), working: busy(provider),
      }));
  }
  const changed = () => send(list());

  return {
    list, changed,
    watch(provider, {window}) {
      window.on('minimize', () => window.hide());
      window.on('show', changed);
      window.on('hide', changed);
      window.on('closed', changed);
      window.on('close', event => {
        // Closing the window of a page a task works on puts it away; the task goes on.
        if (leaving || !busy(provider)) return;
        event.preventDefault();
        window.hide();
      });
    },
    // While the app closes, no window may hold it open.
    leave(value) { leaving = value; },
  };
}

module.exports = {createProviderDock};
