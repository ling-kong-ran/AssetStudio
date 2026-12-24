'use strict';

/**
 * Runs inside a page, in a JavaScript world of its own that the site cannot see. It says what is on the page and, before
 * anything is used, whether that is still what the last view showed. `providerBrowserUse.cjs` sends the source of this
 * function with every call; what it remembers lives as long as the document, so another document knows no view.
 *
 * It must stay free of outside references, and of anything that only one site has.
 */
function pageTools() {
  const MAX_ELEMENTS = 140, MAX_NAME = 120, MAX_VALUE = 100, MAX_TEXT = 1800;
  const ROLES = {a: 'link', button: 'button', summary: 'button', textarea: 'textbox', option: 'option', img: 'img'};
  const INPUTS = {file: 'file', checkbox: 'checkbox', radio: 'radio', range: 'slider', number: 'spinbutton', search: 'searchbox',
    button: 'button', submit: 'button', reset: 'button', image: 'button'};
  // The ARIA roles that stand for something to use.
  const WIDGETS = new Set(['button', 'checkbox', 'combobox', 'link', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option',
    'radio', 'searchbox', 'slider', 'spinbutton', 'switch', 'tab', 'textbox', 'treeitem']);
  const FRAMES = new Set(['iframe', 'frame', 'object', 'embed', 'fencedframe']);
  const PROTECTED = /^(?:current-password|new-password|one-time-code|cc-.+)$/;

  let seen = null;  // the last view: {view, url, width, height, elements, scrolled}

  const clean = (value, limit) => String(value ?? '').replace(/\s+/g, ' ').trim().slice(0, limit);
  const problem = (code, error) => ({problem: {code, error}});

  // ---------------------------------------------------------------- the page as a person sees it, open shadow trees included
  const parentOf = el => el.assignedSlot ?? (el.parentNode instanceof ShadowRoot ? el.parentNode.host : el.parentElement);
  function within(el, outer) {
    for (let node = el; node; node = parentOf(node)) if (node === outer) return true;
    return false;
  }
  function topAt(x, y) {
    let el = document.elementFromPoint(x, y);
    while (el?.shadowRoot) {
      const inner = el.shadowRoot.elementFromPoint(x, y);
      if (!inner || inner === el) break;
      el = inner;
    }
    return el;
  }
  function focused() {
    let el = document.activeElement;
    while (el?.shadowRoot?.activeElement) el = el.shadowRoot.activeElement;
    return el;
  }
  const isFrame = el => FRAMES.has(el?.localName);
  const isFile = el => el.localName === 'input' && el.type === 'file';
  const isEditor = el => el.isContentEditable && !parentOf(el)?.isContentEditable;
  /** Its largest box: the middle of a link over two lines lies beside the link. */
  function boxOf(el) {
    let best = null;
    for (const box of el.getClientRects()) if (!best || box.width * box.height > best.width * best.height) best = box;
    return best && best.width >= 4 && best.height >= 4 ? best : null;
  }
  const isVisible = el => el.isConnected && el.checkVisibility({checkOpacity: true, checkVisibilityCSS: true}) && Boolean(boxOf(el));
  const inWindow = box => box.right > 0 && box.bottom > 0 && box.left < innerWidth && box.top < innerHeight;
  const middleOf = box => ({x: box.left + box.width / 2, y: box.top + box.height / 2});
  /** Whether a click there reaches the element: it, something inside it, or its label. */
  function reaches(hit, el) {
    return Boolean(hit) && !isFrame(hit) && (within(hit, el) || Array.from(el.labels ?? []).some(label => within(hit, label)));
  }

  // ---------------------------------------------------------------- what an element is called
  function roleOf(el) {
    if (isFile(el)) return 'file';
    const given = clean(el.getAttribute('role'), 40).split(' ')[0];
    if (given) return given;
    if (el.localName === 'input') return INPUTS[el.type] ?? 'textbox';
    if (el.localName === 'select') return el.multiple || el.size > 1 ? 'listbox' : 'combobox';
    if (el.localName === 'a' && !el.hasAttribute('href')) return 'generic';
    return isEditor(el) ? 'textbox' : ROLES[el.localName] ?? 'generic';
  }
  /** The text of an element without what its fields hold. */
  function wordsOf(el) {
    if (!el.querySelector('select, textarea')) return el.innerText ?? el.textContent;
    const parts = [];
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    while (walker.nextNode()) {
      const holder = walker.currentNode.parentElement;
      if (!holder.closest('select, textarea') && holder.checkVisibility()) parts.push(walker.currentNode.data);
    }
    return parts.join(' ');
  }
  function nameOf(el) {
    const find = id => el.getRootNode().getElementById?.(id)?.textContent ?? '';
    const labels = Array.from(el.labels ?? [], wordsOf).join(' ');
    const picture = el.localName === 'img' || el.type === 'image' ? el : el.querySelector('img[alt]:not([alt=""])');
    const holds = isEditor(el) || ['input', 'textarea', 'select'].includes(el.localName);
    for (const name of [
      (el.getAttribute('aria-labelledby') ?? '').split(/\s+/).filter(Boolean).map(find).join(' '),
      el.getAttribute('aria-label'),
      labels,
      ['button', 'submit', 'reset'].includes(el.type) && el.localName === 'input' ? el.value : null,
      el.localName === 'option' ? el.label : null,
      holds ? el.getAttribute('placeholder') ?? el.getAttribute('aria-placeholder') ?? el.getAttribute('data-placeholder') : wordsOf(el),
      el.getAttribute('title'),
      picture?.getAttribute('alt'),
      el.querySelector('svg title')?.textContent,
    ]) {
      const text = clean(name, MAX_NAME);
      if (text) return text;
    }
    return '';
  }
  function stateOf(el) {
    const on = name => (el.getAttribute(name) ?? 'false') !== 'false' && el.getAttribute(name) !== 'mixed';
    const box = el.localName === 'label' ? el.control : el;
    return [
      ...(box?.matches(':disabled') || el.closest('[aria-disabled="true"]') ? ['disabled'] : []),
      ...(box?.checked || el.selected || ['aria-selected', 'aria-checked', 'aria-pressed', 'aria-current'].some(on) ? ['selected'] : []),
    ];
  }
  const isProtected = el => el.type === 'password' ||
    clean(el.getAttribute?.('autocomplete'), 200).toLowerCase().split(' ').some(token => PROTECTED.test(token));
  function valueOf(el) {
    if (isProtected(el)) return null;
    if (el.localName === 'select') return clean(Array.from(el.selectedOptions, option => option.label).join(', '), MAX_VALUE);
    if (takesText(el)) return clean(isEditor(el) ? el.innerText : el.value, MAX_VALUE);
    if (el.type === 'range') return el.value;
    return el.getAttribute('aria-valuetext') ?? el.getAttribute('aria-valuenow');
  }
  function takesText(el) {
    return isEditor(el) || el.localName === 'textarea' || (el.localName === 'input' &&
      ['text', 'search', 'email', 'tel', 'url', 'password', 'number'].includes(el.type));
  }
  const describe = el => ({role: roleOf(el), name: nameOf(el), state: stateOf(el), value: valueOf(el)});

  // ---------------------------------------------------------------- one view
  /** Every element and every text that is drawn within the window, in the order of the page, and every file field. */
  function survey() {
    const found = [], texts = [], scrolled = new Map();
    let lastHolder = null;
    /** `hand` is the name of what the page shows a hand over around this node; `widget` says that it lies in a link, a button and so on. */
    function travel(node, holder, hand, hidden, widget) {
      if (node.nodeType === Node.TEXT_NODE) {
        if (hidden || !node.data.trim()) return;
        const range = document.createRange();
        range.selectNodeContents(node);
        if (!Array.from(range.getClientRects()).some(inWindow)) return;
        texts.push((holder === lastHolder ? '' : ' ') + node.data);  // "63" and "%" of one element belong together
        lastHolder = holder;
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const style = getComputedStyle(node);
      const unseen = hidden || style.display === 'none' || Number(style.opacity) === 0;
      const drawn = !unseen && style.visibility === 'visible';
      if (node.scrollTop || node.scrollLeft) scrolled.set(node, [node.scrollLeft, node.scrollTop]);
      let inside = widget, around = null;
      if (isFile(node)) found.push({el: node, rank: 0});
      else if (drawn) {
        const role = clean(node.getAttribute('role'), 40).split(' ')[0];
        const natural = node.matches('a[href], button, input:not([type="hidden"]), textarea, select, summary') || isEditor(node) || WIDGETS.has(role);
        const box = boxOf(node);
        // Without a role of its own: what the page shows a hand over, the tab key stops at, or what stands for a hidden field.
        // What lies under one hand can still be several things, such as a menu inside its button: its parts with a text of
        // their own are listed as well.
        const underHand = !natural && !widget && style.cursor === 'pointer';
        const part = underHand && hand !== null;
        const used = natural || (underHand && (!part || (style.display !== 'inline' && nameOf(node) !== hand &&
          Array.from(node.childNodes).some(child => child.nodeType === Node.TEXT_NODE && child.data.trim())))) ||
          (!widget && ((node.hasAttribute('tabindex') && node.tabIndex >= 0 && Boolean(nameOf(node))) ||
            (node.localName === 'label' && node.control && !isFile(node.control) && !isVisible(node.control))));
        if (underHand) around = hand ?? nameOf(node);
        if (used && box && inWindow(box)) {
          const {x, y} = middleOf(box);
          const onTop = reaches(topAt(x, y), node);
          found.push({el: node, rank: onTop ? (part ? 2 : 1) : 3});
          if (node.localName === 'select') for (const option of node.options) found.push({el: option, rank: onTop ? 2 : 3});
        }
        inside ||= natural;
      }
      if (['select', 'textarea', 'script', 'style', 'noscript', 'template', 'svg'].includes(node.localName)) return;
      const given = node.localName === 'slot' ? node.assignedNodes() : [];
      const children = given.length ? given : (node.shadowRoot ?? node).childNodes;
      for (const child of children) travel(child, node, around, unseen || (child.nodeType === Node.TEXT_NODE && !drawn), inside);
    }
    if (document.documentElement) travel(document.documentElement, null, null, false, false);  // a page can empty itself
    return {found, text: clean(texts.join(''), MAX_TEXT), scrolled};
  }
  /** When there are too many elements, those that lie under others go first, then the parts of others. */
  function keep(found) {
    const order = Array.from(found.keys());
    const chosen = found.length <= MAX_ELEMENTS ? order
      : order.sort((a, b) => found[a].rank - found[b].rank || a - b).slice(0, MAX_ELEMENTS).sort((a, b) => a - b);
    // File fields come first: a page usually hides them, so nothing in the picture stands for them.
    return chosen.map(index => found[index]).sort((a, b) => Number(b.rank === 0) - Number(a.rank === 0)).map(({el}) => el);
  }
  function show(view) {
    const {found, text, scrolled} = survey();
    const elements = keep(found).map(el => ({el, ...describe(el)}));
    seen = {view, url: location.href, width: innerWidth, height: innerHeight, elements, scrolled};
    return {url: location.href, title: document.title, text, width: innerWidth, height: innerHeight,
      elements: elements.map(({el, ...shown}, index) => ({n: index + 1, ...shown}))};
  }

  // ---------------------------------------------------------------- is it still what that view showed?
  function changed(view) {
    if (seen?.view !== view) return problem('PAGE_CHANGED', 'The page loaded anew after this view.');
    if (location.href !== seen.url) return problem('PAGE_CHANGED', 'The page has another address since this view.');
    return null;
  }
  const scrolledSince = el => {
    const [left, top] = seen.scrolled.get(el) ?? [0, 0];
    return Math.abs(el.scrollLeft - left) > 1 || Math.abs(el.scrollTop - top) > 1;
  };
  /** Nothing moved between the list of elements and the picture. */
  function still(view) {
    const page = document.scrollingElement;
    return !changed(view) && innerWidth === seen.width && innerHeight === seen.height &&
      !Array.from(seen.scrolled.keys()).some(scrolledSince) && !(page && scrolledSince(page));
  }
  const alike = (a, b, keys) => keys.every(key => String(a[key]) === String(b[key]));
  function element(view, n) {
    const moved = changed(view);
    if (moved) return moved;
    const shown = seen.elements[n - 1];
    if (!shown) return problem('NOT_IN_VIEW', 'This view has ' + seen.elements.length + ' elements.');
    const {el} = shown;
    if (!el.isConnected || !(isFile(el) || isVisible(el.localName === 'option' ? el.closest('select') ?? el : el))) {
      return problem('PAGE_CHANGED', 'Element ' + n + ' is gone.');
    }
    const now = describe(el);
    if (!alike(now, shown, ['role', 'name', 'state'])) {
      return problem('PAGE_CHANGED', 'Element ' + n + ' is now: ' + [now.role, JSON.stringify(now.name), ...now.state].join(' ') + '.');
    }
    return {el, shown, now};
  }
  /** For waiting: whether the element, or without one the document, is as that view showed it. */
  function same(view, n) {
    if (seen?.view !== view) return {same: false, url: location.href, title: document.title};
    const found = n ? element(view, n) : null;
    return {same: !found || (!found.problem && alike(found.now, found.shown, ['value'])), url: location.href, title: document.title};
  }

  // ---------------------------------------------------------------- where to act
  /** The middle of an element, scrolled to when it cannot be reached where it is. */
  async function place(view, n) {
    const found = element(view, n);
    if (found.problem) return found;
    const el = found.el.localName === 'option' ? found.el.closest('select') ?? found.el : found.el;
    let spot = boxOf(el) && middleOf(boxOf(el));
    if (!spot || !reaches(topAt(spot.x, spot.y), el)) {
      el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
      await new Promise(resolve => setTimeout(resolve, 100));  // headers that slide in or out, lists that draw as they scroll
      const again = element(view, n);
      if (again.problem) return again;
      if (!boxOf(el)) return problem('COVERED', 'Element ' + n + ' cannot be brought into view.');
      spot = middleOf(boxOf(el));
    }
    const hit = topAt(spot.x, spot.y);
    if (!hit) return problem('COVERED', 'Element ' + n + ' cannot be brought into view.');
    if (isFrame(hit)) return problem('COVERED', 'A frame lies over element ' + n + '.');
    if (!reaches(hit, el)) return problem('COVERED', 'Something else lies over element ' + n + '.');
    return {...spot, list: el.localName === 'select' && el.size < 2 && !el.multiple, option: found.el.localName === 'option'};
  }
  /** A point of the picture, in pixels of the page. */
  function point(view, x, y) {
    const moved = changed(view);
    if (moved) return moved;
    if (innerWidth !== seen.width || innerHeight !== seen.height) return problem('PAGE_CHANGED', 'The window has another size since this view.');
    const hit = topAt(x, y);
    for (let el = hit ?? document.documentElement; el; el = parentOf(el)) {
      if (scrolledSince(el)) return problem('PAGE_CHANGED', 'The page was scrolled after this view.');
    }
    if (isFrame(hit)) return problem('COVERED', 'There is a frame at this point.');
    return {x, y, list: hit?.localName === 'select' && hit.size < 2 && !hit.multiple, option: false};
  }
  /** Pick an entry of a native list. The list itself opens outside the page, where nobody could see or click it. */
  function choose(view, n) {
    const found = element(view, n);
    if (found.problem) return found;
    const select = found.el.closest('select');
    if (select.multiple) found.el.selected = !found.el.selected;
    else found.el.selected = true;
    setTimeout(() => {  // after the answer: the page may go to another address because of it
      select.dispatchEvent(new Event('input', {bubbles: true, composed: true}));
      select.dispatchEvent(new Event('change', {bubbles: true}));
    });
    return {};
  }
  /** Where to turn the wheel, and how far what lies there shows at once. */
  async function wheel(view, n) {
    const spot = n ? await place(view, n) : {x: innerWidth / 2, y: innerHeight / 2};
    if (spot.problem) return spot;
    let span = innerHeight;
    for (let el = topAt(spot.x, spot.y); el; el = parentOf(el)) {
      if (el.scrollHeight > el.clientHeight + 1 && ['auto', 'scroll'].includes(getComputedStyle(el).overflowY)) {
        span = el.clientHeight;
        break;
      }
    }
    return {x: spot.x, y: spot.y, span};
  }
  /** Put the cursor into a field with everything selected, and look where the cursor really is. */
  async function field(view, n, empty) {
    const found = element(view, n);
    if (found.problem) return found;
    const {el} = found;
    if (isProtected(el)) return problem('PROTECTED_FIELD', 'Only the person types a password, a code or card data.');
    if (!takesText(el) || el.readOnly || found.now.state.includes('disabled')) return problem('WRONG_ELEMENT', 'Element ' + n + ' takes no text.');
    const spot = await place(view, n);
    if (spot.problem) return spot;
    el.focus({preventScroll: true});
    await new Promise(resolve => setTimeout(resolve, 50));  // pages move the cursor when a field gets it
    const now = focused();
    if (isFrame(now)) return problem('COVERED', 'A frame has the focus.');
    if (now && isProtected(now)) return problem('PROTECTED_FIELD', 'The page moved the focus to a password, a code or card data.');
    if (!now || !within(now, el)) return problem('PAGE_CHANGED', 'The page moved the focus away from element ' + n + '.');
    if (isEditor(el)) getSelection().selectAllChildren(el);
    else el.select();
    if (empty) document.execCommand('delete');
    return {};
  }
  function keys(view) {
    const moved = changed(view);
    if (moved) return moved;
    return isFrame(focused()) ? problem('COVERED', 'A frame has the focus.') : {};
  }
  /** The file field that an element is, holds or labels; without one a click may still ask for a file. */
  function upload(view, n) {
    const found = element(view, n);
    if (found.problem) return found;
    const {el} = found;
    const fields = isFile(el) ? [el] : Array.from(el.querySelectorAll('input[type="file"]'));
    if (!fields.length && el.localName === 'label' && el.control && isFile(el.control)) fields.push(el.control);
    if (fields.length > 1) return problem('WRONG_ELEMENT', 'Element ' + n + ' holds ' + fields.length + ' file fields. Name one of them.');
    if (fields[0]?.matches(':disabled')) return problem('WRONG_ELEMENT', 'Element ' + n + ' takes no file now.');
    seen.field = fields[0] ?? null;
    return {field: Boolean(seen.field)};
  }

  return {show, still, same, place, point, choose, wheel, field, keys, upload,
    fileField: () => seen.field,
    /** Differs while the page is still being built. */
    pulse: () => {
      const text = document.body?.innerText.trim().length ?? 0;
      return {text, mark: [location.href, document.getElementsByTagName('*').length, text].join(' ')};
    }};
}

module.exports = {pageTools};
