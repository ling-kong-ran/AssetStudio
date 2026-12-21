'use strict';

function within(promise, ms) {
  let timer;
  return Promise.race([promise, new Promise(resolve => { timer = setTimeout(resolve, ms, null); })])
    .catch(() => null).finally(() => clearTimeout(timer));
}

/** Pages covered by another window are not drawn, so a website behind the workspace would stop. Call before ready. */
function drawCovered(app) {
  app.commandLine.appendSwitch('disable-features', 'CalculateNativeWinOcclusion');
}

/**
 * A page in a window that was never on screen counts as hidden: it stops animating and cannot be captured. Each new
 * document is therefore drawn once while its window is fully transparent and lets clicks through, and the window is
 * hidden again right after. This takes neither the focus nor a place in the taskbar, and the page then keeps running.
 */
function keepPainting(window, wc, {limit = 20000} = {}) {
  let drawing = null, waking = null, documents = 0;

  function restore() {
    if (!drawing) return;
    drawing = null;
    window.setIgnoreMouseEvents(false);
    window.setOpacity(1);
  }
  /** The picture that was drawn, or null. */
  function wake() {
    if (window.isDestroyed() || (window.isVisible() && !drawing)) return Promise.resolve(null);
    waking ??= draw().finally(() => { waking = null; });
    return waking;
  }
  async function draw() {
    let picture = null;
    const mine = drawing = {};
    window.setOpacity(0);
    window.setIgnoreMouseEvents(true);
    window.showInactive();
    const end = Date.now() + limit;
    while (drawing === mine && Date.now() < end && !wc.isDestroyed()) {
      const page = documents;
      // Not a script in the page: Electron runs those only once everything has loaded, which can take half a minute.
      const image = await within(wc.capturePage(), 2000);
      if (image?.getSize().width && page === documents) {  // a page that arrived meanwhile needs its own picture
        picture = image;
        break;
      }
      await new Promise(resolve => setTimeout(resolve, 50));
    }
    if (drawing !== mine || window.isDestroyed()) return picture;  // the user opened it meanwhile, or it is gone
    window.hide();
    restore();
    return picture;
  }
  wc.on('did-navigate', () => { documents++; void wake(); });
  return {
    /** On screen for the user, not just being drawn. */
    visible: () => !window.isDestroyed() && window.isVisible() && !drawing,
    /** A picture of the page, hidden or not; null when it does not draw in time. */
    capture: async () => await wake() ?? (window.isDestroyed() || !window.isVisible() ? null : within(wc.capturePage(), 5000)),
    /** Call before showing the window to the user. */
    restore,
  };
}

module.exports = {drawCovered, keepPainting};
