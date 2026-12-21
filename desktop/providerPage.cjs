'use strict';

// Serialized into an isolated JavaScript world. Only the DOM and the explicitly
// supplied rules/payload cross this boundary.
function pageAction(rules, action, payload = {}) {
  const miss = reason => ({ ok: false, reason });
  const norm = value => String(value ?? '').normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim();
  const query = (root, selector) => Array.from(root.querySelectorAll(selector));
  const byRule = (rule, root = document) => [...new Set(rule.selectors.flatMap(s => query(root, s)))];
  const visible = el => !!el && el.isConnected && !el.closest('[hidden], [inert], [aria-hidden="true"]')
    && !!el.getClientRects().length && getComputedStyle(el).visibility === 'visible';
  const enabled = el => !el.matches(':disabled') && !el.closest('[disabled], [aria-disabled="true"], [inert]');
  const reachable = el => {
    if (!visible(el) || !enabled(el)) return false;
    el.scrollIntoView({ block: 'nearest', inline: 'nearest', behavior: 'instant' });
    const rect = el.getBoundingClientRect();
    const left = Math.max(0, rect.left);
    const right = Math.min(innerWidth, rect.right);
    const top = Math.max(0, rect.top);
    const bottom = Math.min(innerHeight, rect.bottom);
    return left < right && top < bottom && el.contains(document.elementFromPoint((left + right) / 2, (top + bottom) / 2));
  };
  const activate = el => {
    if (!reachable(el)) return miss('control_unavailable');
    const link = el.closest('a[href]');
    if (link) {
      if (!URL.canParse(link.href)) return miss('invalid_link');
      const destination = new URL(link.href);
      if (loginRoute(destination)) return { auth: true, reason: 'login_link' };
      const download = ['export', 'confirm'].includes(action) && (link.hasAttribute('download') || /\.glb$/i.test(destination.pathname));
      if (!['https:', 'http:', 'blob:'].includes(destination.protocol)
        || (destination.origin !== location.origin && !download)) return miss('external_navigation');
    }
    el.click();
    return { ok: true };
  };
  const labels = el => [
    el.getAttribute('aria-label'), el.getAttribute('title'), el.getAttribute('placeholder'),
    el.getAttribute('data-placeholder'), el.getAttribute('alt'),
    el.matches('input[type="button"], input[type="submit"]') ? el.value : '',
    el.getAttribute('aria-labelledby')?.split(/\s+/).map(id => document.getElementById(id)?.textContent || '').join(' '),
    el.labels ? Array.from(el.labels, label => label.innerText).join(' ') : '',
    el.innerText || el.textContent,
  ].filter(Boolean).map(norm);
  const anyTerm = (s, terms) => terms.some(term => s.includes(norm(term)));
  const clickable = 'button, [role="button"], a[href], [role="tab"], [role="menuitem"], input[type="button"], input[type="submit"]';
  const matchesLabel = (el, rule, withPrice = false) => labels(el).some(label => {
    const text = withPrice ? label.replace(/\s*[（(]?\s*(?:(?:costs?|credits?|积分|点数)\s*)?\d+\s*(?:credits?|积分|点数)?\s*[）)]?$/i, '').trim() : label;
    return rule.keywords.some(term => text === norm(term));
  });
  const choices = (rule, root = document, selector = clickable, withPrice = false) => {
    const specific = byRule(rule, root);
    const semantic = query(root, selector).filter(el => matchesLabel(el, rule, withPrice));
    return [...new Set([...specific, ...semantic])].filter(visible);
  };

  const wall = rules.authWall;
  if (!wall || !rules.origin) return miss('invalid_provider_rules');
  // Redirect destinations and unrelated query keys can contain "login" even on
  // an authenticated workspace. Check actual routes and explicit modal values.
  const loginRoute = url => {
    const routes = [url.origin + url.pathname, url.hash.split('?')[0]];
    for (const params of [url.searchParams, new URLSearchParams(url.hash.split('?')[1])]) {
      for (const key of ['open', 'mode', 'view', 'screen', 'action', 'page', 'flow', 'tab']) {
        if (params.has(key)) routes.push(params.get(key));
      }
    }
    return wall.urlPatterns.some(pattern => routes.some(route => new RegExp(pattern, 'i').test(route)));
  };
  if (loginRoute(new URL(location.href))) return { auth: true, reason: 'login_url' };
  if (location.origin !== (payload.trustedOrigin || rules.origin)) return { blocked: true, reason: 'untrusted_origin' };
  if (wall.widgetSelectors.some(selector => document.querySelector(selector))) return { auth: true, reason: 'human_verification' };
  if (query(document, 'iframe[src]').some(el => URL.canParse(el.src) && loginRoute(new URL(el.src)))) {
    return { auth: true, reason: 'login_frame' };
  }
  if (byRule(wall).some(visible)) return { auth: true, reason: 'login_form' };
  const wallElements = query(document, clickable + ', h1, h2, h3, [role="heading"], [role="alert"], [role="dialog"], dialog');
  if (wallElements.some(el => visible(el) && (matchesLabel(el, wall) || labels(el).some(label => anyTerm(label, wall.messages))))) {
    return { auth: true, reason: 'sign_in_required' };
  }
  // Some challenge pages only render a short line of plain text.
  const pageText = norm(document.body?.innerText);
  if (pageText.length < 500 && anyTerm(pageText, wall.messages)) return { auth: true, reason: 'human_verification' };
  if (anyTerm(pageText, wall.keywords)) {
    const signIn = query(document, 'span, div').some(el => !el.childElementCount && visible(el) && matchesLabel(el, wall)
      && !el.closest('[contenteditable], ' + rules.modelCards.selectors.join(', '))
      && (pageText.length < 150 || el.closest('form, dialog, [role="dialog"], [tabindex], [onclick]')
        || getComputedStyle(el).cursor === 'pointer'));
    if (signIn) return { auth: true, reason: 'sign_in_required' };
  }

  // Per-document state in the isolated world supplies identities for unlabelled
  // canvases and remembers file selection when an SPA removes its file input.
  const state = globalThis.__assetStudioProviderPage ||= {
    id: 0, nodes: new WeakMap(), fileWatch: new WeakSet(), fileName: '', glbScope: null,
  };
  if (state.jobId !== payload.jobId) {
    state.jobId = payload.jobId;
    state.fileName = '';
    state.glbScope = null;
    state.openedItem = null;
  }
  const selected = el => !!el && (el.checked || el.control?.checked || el.getAttribute('aria-selected') === 'true'
    || el.getAttribute('aria-checked') === 'true' || el.getAttribute('aria-pressed') === 'true'
    || ['active', 'checked', 'selected', 'on'].includes(el.getAttribute('data-state')));
  const editorSelector = 'textarea, input:not([type]), input[type="text"], [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]';
  const promptEditor = () => {
    const eligible = el => el.matches(editorSelector) && visible(el) && enabled(el) && !el.readOnly
      && !el.closest('[role="search"], [role="searchbox"]')
      && !/search|find anything|搜索|搜尋/i.test([el.name, el.id, el.getAttribute('aria-label'), el.getAttribute('placeholder')].join(' '));
    const configured = byRule(rules.promptInput).find(eligible);
    if (configured) return configured;
    const candidates = query(document, editorSelector).filter(eligible);
    const semantic = candidates.filter(el => labels(el).some(s => anyTerm(s, rules.promptInput.keywords)));
    if (semantic.length === 1) return semantic[0];
    const multiline = candidates.filter(el => el.matches('textarea, [contenteditable]'));
    return multiline.length === 1 ? multiline[0] : null;
  };
  const readPrompt = el => el ? (el.isContentEditable ? el.innerText : el.value).replace(/\r\n/g, '\n') : null;
  const promptMatches = el => !!el && readPrompt(el) === String(payload.prompt ?? '').replace(/\r\n/g, '\n');
  const fileInput = () => {
    const modal = query(document, 'dialog:modal, [aria-modal="true"]').filter(visible).at(-1);
    for (const selector of rules.fileInput.selectors) {
      const candidates = query(document, selector).filter(el => el.matches('input[type="file"]') && enabled(el)
        && (!modal || modal.contains(el))
        && (!el.accept || /image|\.png|\.jpe?g|\.webp/i.test(el.accept)));
      if (candidates.length === 1) return candidates[0];
      const described = candidates.filter(el => labels(el).some(s => anyTerm(s, rules.fileInput.keywords)));
      if (described.length === 1) return described[0];
    }
    return null;
  };
  const fileAttached = () => {
    const current = fileInput()?.files;
    const expected = payload.imageName;
    if (current?.length) return !expected || Array.from(current).some(f => f.name === expected);
    return !!state.fileName && (!expected || state.fileName === expected);
  };
  const modeTab = () => choices(payload.image ? rules.imageModeTab : rules.textModeTab).find(el => {
    const generic = ['image', 'text', '图片', '图像', '文字', '文本'];
    const paired = el.parentElement && query(el.parentElement, 'button').some(sibling =>
      sibling !== el && visible(sibling) && matchesLabel(sibling, payload.image ? rules.textModeTab : rules.imageModeTab));
    return !labels(el).every(label => generic.includes(label))
      || paired || el.matches('[role="tab"], [aria-pressed], [data-mode], [data-testid*="mode"]') || el.closest('[role="tablist"]');
  });
  const modeReady = tab => tab ? !!selected(tab) : (payload.image ? !!fileInput() : !!promptEditor());
  const generate = () => {
    const controls = choices(rules.generateButton, document, 'button, [role="button"], input[type="submit"]', true).filter(enabled);
    const field = (payload.image ? fileInput() : promptEditor()) || fileInput();
    let scope = field?.parentElement;
    while (scope && !controls.some(el => scope.contains(el))) scope = scope.parentElement;
    const local = scope ? controls.filter(el => scope.contains(el)) : controls;
    const explicit = byRule(rules.generateButton).filter(el => local.includes(el));
    const candidates = explicit.length ? explicit : local;
    return candidates.length === 1 ? candidates[0] : null;
  };

  if (action === 'mode') {
    // The Tripo landing page has an upload field and a "Generate" link that
    // navigates to the workspace without creating a task. Open the workspace first.
    const landing = rules.workspacePath && /^\/(?:[a-z]{2}(?:-[a-z]{2})?\/?)?$/i.test(location.pathname)
      && location.origin === rules.origin;
    if (landing) {
      const link = query(document, 'a[href]').find(el => {
        const dest = new URL(el.href, location.href);
        return dest.origin === location.origin && dest.pathname.endsWith(rules.workspacePath);
      });
      if (state.workspaceJob !== payload.jobId) {
        state.workspaceJob = payload.jobId;
        location.assign(link?.href || rules.workspacePath);
      }
      return {ok: false, workspaceOpened: true, reason: 'opening_workspace'};
    }
    const tab = modeTab();
    if (modeReady(tab)) return { ok: true };
    if (tab) return activate(tab);
    const job = payload.jobId ?? 'current-job';
    if (rules.workspaceLink && !payload.workspaceAttempted && state.workspaceJob !== job) {
      const link = choices(rules.workspaceLink, document, clickable).find(el => {
        if (el.matches('a[href]')) {
          if (!URL.canParse(el.href)) return false;
          const destination = new URL(el.href);
          return destination.origin === location.origin && destination.href !== location.href && !loginRoute(destination);
        }
        return enabled(el);
      });
      if (reachable(link)) {
        state.workspaceJob = job;
        // Keep links that normally open a new tab in this provider's managed view.
        if (link.matches('a[href]') && link.target && link.target !== '_self') location.assign(link.href);
        else link.click();
        return { ok: false, workspaceOpened: true, reason: 'opening_workspace' };
      }
    }
    return miss('mode_unavailable');
  }
  if (action === 'file') {
    const input = fileInput();
    if (!input) return miss('file_input_missing');
    if (state.fileJob !== payload.jobId || !state.fileWatch.has(input)) state.fileName = '';
    state.fileJob = payload.jobId;
    if (!state.fileWatch.has(input)) {
      input.addEventListener('change', () => { state.fileName = input.files?.[0]?.name || ''; }, true);
      state.fileWatch.add(input);
    }
    const attribute = 'data-asset-studio-upload-target';
    const marker = String(++state.id);
    input.setAttribute(attribute, marker);
    return { ok: true, selector: '[' + attribute + '="' + marker + '"]' };
  }
  if (action === 'fill') {
    const el = promptEditor();
    if (!el || typeof payload.prompt !== 'string') return miss('prompt_missing');
    if (!promptMatches(el)) {
      if (!reachable(el)) return miss('prompt_unavailable');
      el.focus();
      if (el.isContentEditable) {
        const range = document.createRange();
        range.selectNodeContents(el);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        if (!document.execCommand('insertText', false, payload.prompt)) {
          el.textContent = payload.prompt;
          el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: payload.prompt }));
        }
      } else {
        const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
        Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, payload.prompt);
        el.dispatchEvent(new Event('input', { bubbles: true }));
      }
      el.dispatchEvent(new Event('change', { bubbles: true }));
    }
    return promptMatches(promptEditor()) ? { ok: true } : miss('prompt_changed');
  }
  if (action === 'submit') {
    if (payload.prompt && !promptMatches(promptEditor())) return miss('prompt_changed');
    if (payload.image && !fileAttached()) return miss('image_missing');
    state.glbScope = null;
    return activate(generate());
  }

  const cardSelector = rules.modelCards.selectors.join(', ');
  // A blank viewer, an advertisement or a refreshed WebGL canvas isn't a result.
  const cards = byRule(rules.modelCards).filter(el => visible(el)
    && !el.parentElement?.closest(cardSelector));
  const itemKey = el => {
    for (const attr of ['data-model-id', 'data-asset-id', 'data-task-id', 'src', 'id']) {
      if (el.getAttribute(attr)) return attr + '=' + el.getAttribute(attr);
    }
    const href = el.querySelector('a[href*="/model/"], a[href*="/asset/"], a[href*="/task/"]')?.getAttribute('href');
    if (href) return 'href=' + href;
    if (!state.nodes.has(el)) state.nodes.set(el, ++state.id);
    return el.localName + '#' + state.nodes.get(el);
  };
  const items = cards.map(itemKey);
  const baseline = new Set(payload.baseline || []);
  const newItems = items.filter(key => !baseline.has(key));
  const owningCard = el => cards.find(card => card.contains(el));
  const existingCard = el => {
    const card = owningCard(el);
    return card && baseline.has(itemKey(card));
  };
  const panels = byRule(rules.exportPanel).filter(el => visible(el) && !existingCard(el));
  const glbMatches = el => {
    const terms = rules.glbOption.keywords.map(norm);
    return [el.getAttribute('value'), ...labels(el)].filter(Boolean).some(label => {
      const value = norm(label);
      return terms.includes(value) || /^(?:\.?glb|gltf binary)\s*[（(\-·]/i.test(value);
    });
  };
  const hasNativeFormat = root => query(root, 'select').find(el => visible(el) && !existingCard(el) &&
    Array.from(el.options).some(glbMatches));
  const glbControls = root => choices(rules.glbOption, root, clickable + ', [role="radio"], [role="option"], label')
    .filter(el => enabled(el) && !existingCard(el));
  // The provider may use a native dialog, a portal, or an inline export panel.
  const panel = panels.slice().reverse().find(el => hasNativeFormat(el) || glbControls(el).length
    || anyTerm(norm(el.innerText), [...rules.exportButton.keywords, 'format', '格式']));
  const formatRoot = panel || document;
  const formatSelect = hasNativeFormat(formatRoot);
  const glbControl = glbControls(formatRoot)[0] || (panel && query(document, '[role="listbox"] [role="option"]').find(el => visible(el) && glbMatches(el)));
  const formatOpener = panel && query(panel, '[role="combobox"], [aria-haspopup="listbox"]').find(visible);
  const explicitSelection = glbControl && (glbControl.control || glbControl.matches('input[type="radio"], [aria-selected], [aria-checked], [aria-pressed], [data-state]'));
  const nativeGlb = formatSelect && Array.from(formatSelect.options).find(glbMatches);
  const displayedGlb = formatOpener && glbMatches(formatOpener);
  const glbAvailable = !!(nativeGlb || glbControl || displayedGlb);
  const glbSelected = formatSelect ? !!nativeGlb?.selected
    : !!(displayedGlb || selected(glbControl) || (!explicitSelection && !formatOpener && state.glbScope === formatRoot));
  const confirmChoices = choices(rules.confirmExportButton, formatRoot).filter(el => enabled(el) && (panel || !owningCard(el)));
  const confirm = (panel || glbAvailable || state.glbScope === formatRoot) && confirmChoices.length === 1 ? confirmChoices[0] : null;
  const exports = choices(rules.exportButton).filter(el => enabled(el) && !panels.some(p => p.contains(el)));
  const freshCards = cards.filter(el => !baseline.has(itemKey(el)));
  const matchingTask = payload.taskId && freshCards.find(el => ['data-model-id', 'data-task-id', 'data-asset-id']
    .some(attr => el.getAttribute(attr) === payload.taskId));
  const single = freshCards.length === 1 ? freshCards[0] : null;
  const targetCard = matchingTask || (single && (!payload.taskId || !single.hasAttribute('data-task-id')) ? single : null);
  const freshExports = exports.filter(el => targetCard && owningCard(el) === targetCard);
  const globalExports = exports.filter(el => !owningCard(el));
  // When several cards appear together the driver cannot infer which one belongs to this job.
  const freshCard = freshExports[0] && owningCard(freshExports[0]);
  const activeOldCard = cards.some(el => baseline.has(itemKey(el)) && selected(el));
  const exporter = freshCard && freshExports.every(el => owningCard(el) === freshCard) ? freshExports[0]
    : !freshExports.length && !activeOldCard && (!freshCards.length || targetCard) && globalExports.length === 1 ? globalExports[0] : null;
  if (action === 'export') {
    if (panel) return { ok: true };
    state.glbScope = null;
    if (!exporter && targetCard && state.openedItem !== itemKey(targetCard)) {
      // Some galleries expose export only after opening the new model's viewer.
      // Choose the identified model detail link or the card itself.
      const detail = targetCard.querySelector('a[href*="/model/"], a[href*="/asset/"], a[href*="/task/"]');
      const target = detail || (targetCard.matches('a, button, [role="button"], [tabindex], [data-model-id], [data-asset-id]') && targetCard);
      if (target) {
        const result = activate(target);
        if (result.auth) return result;
        if (result.ok) state.openedItem = itemKey(targetCard);
      }
      return miss('awaiting_model_viewer');
    }
    return activate(exporter);
  }
  if (action === 'glb') {
    if (glbSelected) return { ok: true };
    if (nativeGlb && reachable(formatSelect) && !nativeGlb.disabled) {
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set.call(formatSelect, nativeGlb.value);
      formatSelect.dispatchEvent(new Event('input', { bubbles: true }));
      formatSelect.dispatchEvent(new Event('change', { bubbles: true }));
      return nativeGlb.selected ? { ok: true } : miss('format_changed');
    }
    if (glbControl) {
      const result = activate(glbControl);
      if (result.ok) state.glbScope = formatRoot;
      return result;
    }
    if (formatOpener && formatOpener.getAttribute('aria-expanded') !== 'true') activate(formatOpener);
    return miss('glb_option_missing');
  }
  if (action === 'confirm') return glbSelected ? activate(confirm) : miss('glb_not_selected');

  const exportState = { exportReady: !!exporter, cardReady: !!targetCard && !!freshExports.length,
    matchedTask: !!matchingTask, glbAvailable, glbSelected, confirmReady: !!confirm && glbSelected };
  if (action === 'inspect') return {
    ok: true, url: location.origin + location.pathname, modeReady: modeReady(modeTab()), promptMatches: promptMatches(promptEditor()),
    fileAttached: fileAttached(), generateReady: !!generate(), ...exportState,
  };
  if (action !== 'snapshot') return miss('unknown_action');

  const indicators = rules.progressIndicators;
  const progressNodes = [...byRule(indicators), ...query(document, 'button:disabled')].filter(el => visible(el) && !existingCard(el));
  let percent = null;
  let progress = '';
  let queued = false;
  let failed = false;
  let busy = false;
  for (const el of progressNodes) {
    const content = norm([el.getAttribute('aria-valuetext'), el.getAttribute('aria-label'),
      el.getAttribute('data-status'), el.getAttribute('data-task-status'), el.innerText].filter(Boolean).join(' '));
    if (content.length > 250) continue;
    const isGauge = el.matches('progress, [role="progressbar"], [aria-valuenow]:not([role="slider"], [role="spinbutton"])');
    const numeric = el.getAttribute('aria-valuenow') ?? (el.matches('progress') ? el.getAttribute('value') : null);
    const maximum = Number(el.getAttribute('aria-valuemax') ?? (el.matches('progress') ? el.max : 100));
    const match = content.match(/(\d{1,3}(?:\.\d+)?)\s*%/);
    let value = isGauge && numeric !== null && maximum > 0 ? Number(numeric) * 100 / maximum : match ? Number(match[1]) : null;
    if (anyTerm(content, indicators.completeKeywords)) value = 100;
    if (Number.isFinite(value) && value >= 0 && value <= 100) percent = value;
    const waiting = anyTerm(content, indicators.queueKeywords);
    const failure = anyTerm(content, indicators.failureKeywords);
    const active = waiting || anyTerm(content, indicators.keywords) || (isGauge && value !== 100);
    queued ||= waiting;
    failed ||= failure;
    busy ||= active;
    if (content && (active || failure || value !== null)) progress = content;
  }
  return { ok: true, items, newItems, progress, percent, queued, busy, failed, ...(failed && { reason: progress }), ...exportState };
}

module.exports = { pageAction };
