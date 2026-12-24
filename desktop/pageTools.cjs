'use strict';

/**
 * Runs inside a page, in a JavaScript world of its own that the site cannot see. It says what is on the page and, before
 * anything is used, whether that is still what the last view showed. `providerBrowserUse.cjs` sends the source of this
 * function with every call; what it remembers lives as long as the document, so another document knows no view.
 *
 * It must stay free of outside references, and of anything that only one site has.
 */
function pageTools() {
  const MAX_ELEMENTS = 140, MAX_NAME = 120, MAX_VALUE = 100, MAX_TEXT = 1800, MAX_PIECE = 200;
  const ROLES = {a: 'link', button: 'button', summary: 'button', textarea: 'textbox', option: 'option', img: 'img'};
  const INPUTS = {file: 'file', checkbox: 'checkbox', radio: 'radio', range: 'slider', number: 'spinbutton', search: 'searchbox',
    button: 'button', submit: 'button', reset: 'button', image: 'button'};
  // The ARIA roles that stand for something to use.
  const WIDGETS = new Set(['button', 'checkbox', 'combobox', 'link', 'menuitem', 'menuitemcheckbox', 'menuitemradio', 'option',
    'radio', 'searchbox', 'slider', 'spinbutton', 'switch', 'tab', 'textbox', 'treeitem']);
  const FRAMES = new Set(['iframe', 'frame', 'object', 'embed', 'fencedframe']);
  const [FIRST, FIELD, USABLE, PART, COVERED] = [0, 1, 2, 3, 4];  // what is kept first when a page has too many elements
  const BY_POINT = 'If it keeps changing, use a point of the picture (x, y) instead.';
  const PROTECTED = /^(?:current-password|new-password|one-time-code|cc-.+)$/;

  let seen = null;  // the last view: {view, url, width, height, elements, scrolled, content}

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
  function focused(root = document) {
    let el = root.activeElement;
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
  /** What a click has to reach: the entries of a list of the system have no place of their own. */
  const holderOf = el => el.localName === 'option' ? el.closest('select') ?? el : el;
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
  /** Without `hint` the example text of a field does not count: pages type it out or turn it while nobody touches the field. */
  function nameOf(el, hint = true) {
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
      !holds ? wordsOf(el) : hint ? el.getAttribute('placeholder') ?? el.getAttribute('aria-placeholder') ?? el.getAttribute('data-placeholder') : null,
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
  /** What makes it the same element to whoever saw the view. */
  const identityOf = el => JSON.stringify([roleOf(el), nameOf(el, false), stateOf(el)]);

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
        const box = Array.from(range.getClientRects()).find(inWindow);
        if (!box) return;
        texts.push({holder, box, data: (holder === lastHolder ? '' : ' ') + node.data.replace(/\s+/g, ' ')});  // "63" and "%" of one element belong together
        lastHolder = holder;
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const style = getComputedStyle(node);
      const unseen = hidden || style.display === 'none' || Number(style.opacity) === 0;
      const drawn = !unseen && style.visibility === 'visible';
      if (node.scrollTop || node.scrollLeft) scrolled.set(node, [node.scrollLeft, node.scrollTop]);
      let inside = widget, around = null;
      if (isFile(node)) found.push({el: node, rank: FIRST});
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
          found.push({el: node, rank: !onTop ? COVERED : takesText(node) ? FIELD : part ? PART : USABLE});
          if (node.localName === 'select') for (const option of node.options) found.push({el: option, rank: onTop ? PART : COVERED});
        }
        inside ||= natural;
      }
      if (['select', 'textarea', 'script', 'style', 'noscript', 'template', 'svg'].includes(node.localName)) return;
      const given = node.localName === 'slot' ? node.assignedNodes() : [];
      const children = given.length ? given : (node.shadowRoot ?? node).childNodes;
      for (const child of children) travel(child, node, around, unseen || (child.nodeType === Node.TEXT_NODE && !drawn), inside);
    }
    if (document.documentElement) travel(document.documentElement, null, null, false, false);  // a page can empty itself
    return {found, texts, scrolled};
  }
  /** When there is too much text, long pieces are shortened, and what lies under something else goes first: a question over the page
   *  is what counts now. */
  function readable(texts) {
    const words = clean(texts.map(({data}) => data).join(''), Infinity);
    if (words.length <= MAX_TEXT) return {text: words, cut: false};
    const covered = ({holder, box}) => {
      const {x, y} = middleOf(box);
      const hit = topAt(Math.min(Math.max(x, 0), innerWidth - 1), Math.min(Math.max(y, 0), innerHeight - 1));
      return Boolean(hit) && !within(hit, holder) && !within(holder, hit);
    };
    const under = new Set(texts.filter(covered)), kept = new Map();
    let room = MAX_TEXT;
    for (const piece of [...texts.filter(one => !under.has(one)), ...under]) {
      const short = piece.data.length > MAX_PIECE ? piece.data.slice(0, MAX_PIECE) + '…' : piece.data;
      kept.set(piece, short.slice(0, room));
      room -= kept.get(piece).length;
    }
    return {text: clean(texts.map(piece => kept.get(piece)).join(''), MAX_TEXT), cut: true};
  }
  /** What the page says and how much is on it, without numbers, dots and dashes: a percentage or a clock that moves on is no news. */
  function content() {
    const {body} = document;
    if (!body) return '';
    return [body.getElementsByTagName('*').length, body.querySelectorAll(':disabled, [aria-disabled="true"]').length,
      body.innerText.replace(/[^\p{L}]+/gu, ' ')].join(' ');
  }
  /** When there are too many elements, those that lie under others go first, then the parts of others. */
  function keep(found) {
    const order = Array.from(found.keys());
    const chosen = found.length <= MAX_ELEMENTS ? order
      : order.sort((a, b) => found[a].rank - found[b].rank || a - b).slice(0, MAX_ELEMENTS).sort((a, b) => a - b);
    // File fields come first: a page usually hides them, so nothing in the picture stands for them.
    return chosen.map(index => found[index]).sort((a, b) => Number(b.rank === FIRST) - Number(a.rank === FIRST)).map(({el}) => el);
  }
  function show(view) {
    const {found, texts, scrolled} = survey();
    const shown = keep(found), {text, cut} = readable(texts);
    seen = {view, url: location.href, width: innerWidth, height: innerHeight, scrolled, content: content(),
      elements: shown.map(el => ({el, identity: identityOf(el), value: valueOf(el), box: boxOf(holderOf(el))}))};
    return {url: location.href, title: document.title, text, width: innerWidth, height: innerHeight,
      cut: [...(cut ? ['text'] : []), ...(shown.length < found.length ? ['elements'] : [])],
      elements: shown.map((el, index) => ({n: index + 1, ...describe(el)}))};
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
  const isThere = el => el.isConnected && (isFile(el) || isVisible(holderOf(el)));
  /** Many pages build parts of themselves anew all the time. What is at the same place now and is called the same is the same to
   *  whoever saw the view. A file field has no place, so there must be only one. */
  function successor({el, identity, box}) {
    const alike = other => identityOf(other) === identity;
    if (isFile(el)) {
      const fields = Array.from(document.querySelectorAll('input[type="file"]')).filter(alike);
      return fields.length === 1 ? fields[0] : null;
    }
    const near = other => other && ['left', 'top', 'width', 'height'].every(side => Math.abs(other[side] - box[side]) <= 2);
    const {x, y} = middleOf(box);
    for (let node = topAt(x, y); node; node = parentOf(node)) {
      if (!near(boxOf(node))) continue;
      const found = el.localName === 'option' ? Array.from(node.options ?? []).find(alike) : alike(node) ? node : null;
      if (found) return found;
    }
    return null;
  }
  function element(view, n) {
    const moved = changed(view);
    if (moved) return moved;
    const shown = seen.elements[n - 1];
    if (!shown) return problem('NOT_IN_VIEW', 'This view has ' + seen.elements.length + ' elements.');
    if (!isThere(shown.el)) {
      const next = successor(shown);
      if (!next) return problem('PAGE_CHANGED', 'Element ' + n + ' is gone. ' + BY_POINT);
      shown.el = next;
    }
    const {el} = shown;
    if (identityOf(el) !== shown.identity) {
      const now = describe(el);
      return problem('PAGE_CHANGED', 'Element ' + n + ' is now: ' + [now.role, JSON.stringify(now.name), ...now.state].join(' ') + '. ' + BY_POINT);
    }
    return {el, shown};
  }
  /** For waiting: whether the element is as that view showed it, or without one, whether the page still says the same. */
  function same(view, n) {
    if (seen?.view !== view) return {same: false, url: location.href, title: document.title};
    const found = n ? element(view, n) : null;
    return {same: found ? !found.problem && String(valueOf(found.el)) === String(found.shown.value) : content() === seen.content,
      url: location.href, title: document.title};
  }

  // ---------------------------------------------------------------- where to act
  // Frames, and what lies in a closed shadow tree, are checked from outside the page (providerBrowserUse.cjs).
  /** The middle of an element, scrolled to when it cannot be reached where it is. */
  async function place(view, n) {
    const found = element(view, n);
    if (found.problem) return found;
    let el = holderOf(found.el);
    let spot = boxOf(el) && middleOf(boxOf(el));
    if (!spot || !reaches(topAt(spot.x, spot.y), el)) {
      el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
      found.shown.box = boxOf(el);
      await new Promise(resolve => setTimeout(resolve, 100));  // headers that slide in or out, lists that draw as they scroll
      const again = element(view, n);
      if (again.problem) return again;
      el = holderOf(again.el);
      if (!boxOf(el)) return problem('COVERED', 'Element ' + n + ' cannot be brought into view.');
      spot = middleOf(boxOf(el));
    }
    const hit = topAt(spot.x, spot.y);
    if (!hit) return problem('COVERED', 'Element ' + n + ' cannot be brought into view.');
    if (!reaches(hit, el)) return problem('COVERED', 'Something else lies over element ' + n + '.');
    return {...spot, list: el.localName === 'select' && el.size < 2 && !el.multiple, option: seen.elements[n - 1].el.localName === 'option'};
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
    return {x, y, list: hit?.localName === 'select' && hit.size < 2 && !hit.multiple, option: false};
  }
  const outside = el => isFrame(el) ? problem('COVERED', 'There is a frame.') : {};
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
  /** Where to turn the wheel, and how far what lies there shows at once. Without a spot it is the middle of the page. */
  function wheel(spot) {
    const {x, y} = spot ?? {x: innerWidth / 2, y: innerHeight / 2};
    let span = innerHeight;
    for (let el = topAt(x, y); el; el = parentOf(el)) {
      if (el.scrollHeight > el.clientHeight + 1 && ['auto', 'scroll'].includes(getComputedStyle(el).overflowY)) {
        span = el.clientHeight;
        break;
      }
    }
    return {x, y, span};
  }
  const refusesText = el => isProtected(el) ? problem('PROTECTED_FIELD', 'Only the person types a password, a code or card data.')
    : !takesText(el) || el.readOnly || stateOf(el).includes('disabled') ? problem('WRONG_ELEMENT', 'This takes no text.') : null;
  /** Put the cursor into a field. `write` looks where it really is. */
  async function enter(view, n) {
    const found = element(view, n);
    if (found.problem) return found;
    const wrong = refusesText(found.el);
    if (wrong) return wrong;
    const spot = await place(view, n);
    if (spot.problem) return spot;
    seen.elements[n - 1].el.focus({preventScroll: true});
    await new Promise(resolve => setTimeout(resolve, 50));  // pages move the cursor when a field gets it
    return {};
  }
  /** Get `el`, which has the focus, ready for a text that replaces what it holds. With `n` it has to be that element of the view. */
  function write(el, n, empty) {
    if (isProtected(el)) return refusesText(el);
    if (n && !within(el, seen.elements[n - 1].el)) return problem('PAGE_CHANGED', 'The page moved the focus away from element ' + n + '.');
    const wrong = refusesText(el);
    if (wrong) return wrong;
    if (isEditor(el)) getSelection().selectAllChildren(el);
    else el.select();
    if (empty) document.execCommand('delete');
    return {};
  }
  const keys = view => changed(view) ?? {};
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

  return {show, still, same, place, point, outside, choose, wheel, enter, focused, write, keys, upload,
    fileField: () => seen.field,
    /** Differs while the page is still being built. */
    pulse: () => {
      const text = document.body?.innerText.trim().length ?? 0;
      return {text, mark: [location.href, document.getElementsByTagName('*').length, text].join(' ')};
    }};
}

module.exports = {pageTools};
