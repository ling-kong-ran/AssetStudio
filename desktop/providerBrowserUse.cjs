'use strict';

const fs = require('node:fs/promises');
const path = require('node:path');
const {setTimeout: delay} = require('node:timers/promises');

const WORLD_ID = 1002;
const MAX_ELEMENTS = 140;
const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;

// Runs inside the provider WebContentsView in an isolated world so it can read
// and tag interactive DOM elements without colliding with site globals.
function indexDomInPage(maxElements) {
  const norm = v => String(v ?? '').replace(/\s+/g, ' ').trim();
  const isVisible = el => {
    if (!el || !el.isConnected) return false;
    const style = getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) return false;
    const rect = el.getBoundingClientRect();
    return rect.width >= 4 && rect.height >= 4;
  };
  const isInViewport = rect => rect.bottom > -40 && rect.top < innerHeight + 40 && rect.right > -40 && rect.left < innerWidth + 40;

  // Clear stale tags from prior snapshots.
  for (const prev of document.querySelectorAll('[data-agy-bu-idx]')) {
    prev.removeAttribute('data-agy-bu-idx');
  }

  const interactiveSelector = [
    'a[href]', 'button', 'input', 'textarea', 'select',
    '[role="button"]', '[role="tab"]', '[role="menuitem"]', '[role="option"]',
    '[role="combobox"]', '[role="switch"]', '[role="checkbox"]', '[role="radio"]',
    '[contenteditable=""]', '[contenteditable="true"]', '[contenteditable="plaintext-only"]',
    '[tabindex]:not([tabindex="-1"])',
  ].join(', ');

  const seen = new Set();
  const elements = [];

  function pushElement(el, forceInclude = false) {
    if (seen.has(el) || elements.length >= maxElements) return;
    const tag = el.tagName.toLowerCase();
    const isFile = tag === 'input' && String(el.type || '').toLowerCase() === 'file';
    const rect = el.getBoundingClientRect();
    if (!isFile && !forceInclude) {
      if (!isVisible(el) || !isInViewport(rect)) return;
    }
    const text = norm(el.innerText || el.textContent || '').slice(0, 120);
    const ariaLabel = norm(el.getAttribute('aria-label') || el.getAttribute('title') || '').slice(0, 120);
    const placeholder = norm(el.getAttribute('placeholder') || el.getAttribute('data-placeholder') || '').slice(0, 120);
    const role = norm(el.getAttribute('role') || '');
    const type = tag === 'input' ? norm(el.type || 'text') : '';
    const href = tag === 'a' ? (el.getAttribute('href') || '').slice(0, 160) : '';
    const accept = isFile ? norm(el.getAttribute('accept') || '') : '';
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    const selected = Boolean(
      el.checked ||
      el.getAttribute('aria-selected') === 'true' ||
      el.getAttribute('aria-pressed') === 'true' ||
      el.getAttribute('aria-checked') === 'true' ||
      ['active', 'selected', 'checked', 'on'].includes(String(el.getAttribute('data-state') || ''))
    );
    const value = (tag === 'input' && !isFile && type !== 'password') || tag === 'textarea' || tag === 'select'
      ? norm(el.value || '').slice(0, 100)
      : '';

    // Skip empty generic tabindex containers that carry no label/input semantics.
    if (!isFile && !text && !ariaLabel && !placeholder && !href && tag === 'div' && !role) return;

    const index = elements.length;
    el.setAttribute('data-agy-bu-idx', String(index));
    seen.add(el);
    elements.push({
      index,
      tag,
      ...(role ? {role} : {}),
      ...(type ? {type} : {}),
      ...(text ? {text} : {}),
      ...(ariaLabel && ariaLabel !== text ? {ariaLabel} : {}),
      ...(placeholder ? {placeholder} : {}),
      ...(value ? {value} : {}),
      ...(href ? {href} : {}),
      ...(accept ? {accept} : {}),
      ...(disabled ? {disabled: true} : {}),
      ...(selected ? {selected: true} : {}),
      rect: {
        x: Math.round(rect.left),
        y: Math.round(rect.top),
        w: Math.round(rect.width),
        h: Math.round(rect.height),
        cx: Math.round(rect.left + rect.width / 2),
        cy: Math.round(rect.top + rect.height / 2),
      },
    });
  }

  // Always include file inputs first (many modern upload dropzones hide the native <input type="file">).
  for (const input of document.querySelectorAll('input[type="file"]')) {
    if (!input.disabled) pushElement(input, true);
  }
  for (const el of document.querySelectorAll(interactiveSelector)) {
    pushElement(el, false);
  }

  // Also capture visible cursor:pointer leaf cards/upload dropzones that aren't semantic buttons.
  if (elements.length < maxElements) {
    for (const el of document.querySelectorAll('div, span, label')) {
      if (elements.length >= maxElements) break;
      if (seen.has(el) || el.closest('[data-agy-bu-idx]')) continue;
      if (el.childElementCount > 3) continue;
      const text = norm(el.innerText || '');
      if (!text || text.length > 60) continue;
      if (!isVisible(el)) continue;
      const rect = el.getBoundingClientRect();
      if (!isInViewport(rect)) continue;
      const cursor = getComputedStyle(el).cursor;
      if (cursor === 'pointer' || el.tagName === 'LABEL') {
        pushElement(el, false);
      }
    }
  }

  return {
    url: location.href,
    title: document.title || '',
    viewport: {width: innerWidth, height: innerHeight},
    scroll: {
      x: Math.round(scrollX),
      y: Math.round(scrollY),
      maxY: Math.max(0, Math.round((document.documentElement?.scrollHeight || 0) - innerHeight)),
    },
    textSummary: norm(document.body?.innerText || '').slice(0, 1800),
    elements,
  };
}

function locateElementInPage(index) {
  const el = document.querySelector(`[data-agy-bu-idx="${index}"]`);
  if (!el || !el.isConnected) return {ok: false, error: `未找到索引为 ${index} 的页面元素，请先刷新 snapshot`};
  el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
  const rect = el.getBoundingClientRect();
  return {
    ok: true,
    tag: el.tagName.toLowerCase(),
    type: el.tagName === 'INPUT' ? String(el.type || '').toLowerCase() : '',
    isContentEditable: Boolean(el.isContentEditable),
    rect: {
      x: Math.round(rect.left),
      y: Math.round(rect.top),
      w: Math.round(rect.width),
      h: Math.round(rect.height),
      cx: Math.round(rect.left + rect.width / 2),
      cy: Math.round(rect.top + rect.height / 2),
    },
  };
}

function focusAndClearInPage(index, clear) {
  const el = document.querySelector(`[data-agy-bu-idx="${index}"]`);
  if (!el || !el.isConnected) return {ok: false, error: `未找到索引为 ${index} 的输入元素`};
  el.scrollIntoView({block: 'center', inline: 'center', behavior: 'instant'});
  el.focus();
  if (clear) {
    if (el.isContentEditable) {
      const range = document.createRange();
      range.selectNodeContents(el);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      document.execCommand('delete', false);
    } else if ('value' in el) {
      const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
      const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
      if (setter) setter.call(el, '');
      else el.value = '';
      el.dispatchEvent(new Event('input', {bubbles: true}));
    }
  }
  const rect = el.getBoundingClientRect();
  return {
    ok: true,
    cx: Math.round(rect.left + rect.width / 2),
    cy: Math.round(rect.top + rect.height / 2),
  };
}

function resolveFileInputInPage(index) {
  let el = null;
  if (Number.isInteger(index)) {
    const tagged = document.querySelector(`[data-agy-bu-idx="${index}"]`);
    if (tagged?.matches('input[type="file"]')) el = tagged;
    else if (tagged) el = tagged.querySelector('input[type="file"]');
  }
  if (!el) {
    const inputs = Array.from(document.querySelectorAll('input[type="file"]')).filter(node => !node.disabled);
    el = inputs.find(node => !node.accept || /image|\.png|\.jpe?g|\.webp/i.test(node.accept)) || inputs[0] || null;
  }
  if (!el) return {ok: false, error: '当前页面未找到可上传的 <input type="file"> 控件'};
  const marker = 'agy-upload-' + Date.now();
  el.setAttribute('data-agy-upload-target', marker);
  return {ok: true, selector: `[data-agy-upload-target="${marker}"]`, accept: el.getAttribute('accept') || ''};
}

function createProviderBrowserUse({getProviderView, showProviderWindow, capture, allowed, providers}) {
  const recentAssets = [];
  const recentDownloads = [];
  const downloadWaiters = new Set();

  function recordDownload(info) {
    recentDownloads.unshift(info);
    if (recentDownloads.length > 10) recentDownloads.length = 10;
  }

  function recordAsset(detail) {
    if (!detail?.asset?.id) return;
    const entry = {
      ...detail.asset,
      capturedAt: Date.now(),
    };
    recentAssets.unshift(entry);
    if (recentAssets.length > 20) recentAssets.length = 20;
    for (const waiter of Array.from(downloadWaiters)) {
      if (!waiter.provider || !entry.source || entry.source === waiter.provider) {
        downloadWaiters.delete(waiter);
        waiter.resolve(entry);
      }
    }
  }

  function resolveProvider(provider) {
    const key = String(provider || 'tripo').toLowerCase();
    if (!providers.has(key)) throw Object.assign(new Error('未知模型供应商: ' + key), {code: 'INVALID_PROVIDER'});
    return key;
  }

  async function ensureView(provider, show = true) {
    const key = resolveProvider(provider);
    const view = getProviderView(key);
    showProviderWindow(key, {asked: show});
    const wc = view.webContents;
    if (wc.isDestroyed()) throw Object.assign(new Error('供应商窗口已关闭'), {code: 'VIEW_CLOSED'});
    // Give initial navigation a brief chance to settle.
    for (let i = 0; i < 30 && wc.isLoadingMainFrame(); i++) {
      await delay(200);
    }
    return {key, view, wc};
  }

  async function runIsolated(wc, fn, args = []) {
    const code = `(${fn.toString()})(...${JSON.stringify(args)})`;
    return wc.executeJavaScriptInIsolatedWorld(WORLD_ID, [{code}]);
  }

  async function clickAt(wc, x, y, clickCount = 1) {
    const px = Math.max(1, Math.round(x));
    const py = Math.max(1, Math.round(y));
    wc.sendInputEvent({type: 'mouseMove', x: px, y: py});
    await delay(40);
    wc.sendInputEvent({type: 'mouseDown', x: px, y: py, button: 'left', clickCount});
    await delay(45);
    wc.sendInputEvent({type: 'mouseUp', x: px, y: py, button: 'left', clickCount});
  }

  async function uploadWithCdp(wc, selector, filePath) {
    const stat = await fs.stat(filePath).catch(() => null);
    if (!stat || !stat.isFile()) throw new Error('找不到要上传的本地文件: ' + filePath);
    if (stat.size <= 0 || stat.size > MAX_UPLOAD_BYTES) throw new Error('上传文件大小超出限制 (0 - 64 MiB)');
    const absPath = path.resolve(filePath);
    const dbg = wc.debugger;
    const owned = !dbg.isAttached();
    if (owned) dbg.attach('1.3');
    try {
      const {root} = await dbg.sendCommand('DOM.getDocument', {depth: -1});
      const {nodeId} = await dbg.sendCommand('DOM.querySelector', {nodeId: root.nodeId, selector});
      if (!nodeId) throw new Error('CDP 未定位到文件上传控件: ' + selector);
      await dbg.sendCommand('DOM.setFileInputFiles', {nodeId, files: [absPath]});
      // Notify reactive frameworks explicitly in case the site listens on bubbled change/input.
      await wc.executeJavaScriptInIsolatedWorld(WORLD_ID, [{
        code: `(() => {
          const el = document.querySelector(${JSON.stringify(selector)});
          if (!el) return false;
          el.dispatchEvent(new Event('input', {bubbles: true}));
          el.dispatchEvent(new Event('change', {bubbles: true}));
          return Boolean(el.files && el.files.length);
        })()`,
      }]);
    } finally {
      if (owned && dbg.isAttached()) {
        try { dbg.detach(); } catch { /* ignore */ }
      }
    }
    return absPath;
  }

  async function takeSnapshot(wc, {includeScreenshot = true, maxWidth = 1280} = {}) {
    const dom = await runIsolated(wc, indexDomInPage, [MAX_ELEMENTS]);
    let screenshotBase64 = null;
    let screenshotMime = null;
    let imageSize = null;
    if (includeScreenshot) {
      let image = await capture(wc);
      const clampedMax = Math.max(480, Math.min(Number(maxWidth) || 1280, 1920));
      if (image?.getSize().width > clampedMax) {
        image = image.resize({width: clampedMax, quality: 'good'});
      }
      if (image?.getSize().width) {  // without a picture the list of elements is still useful
        imageSize = image.getSize();
        screenshotBase64 = image.toJPEG(86).toString('base64');
        screenshotMime = 'image/jpeg';
      }
    }
    return {
      ok: true,
      ...dom,
      ...(screenshotBase64 ? {screenshotBase64, screenshotMime, imageSize} : {}),
      recentAssets: recentAssets.slice(0, 8),
      recentDownloads: recentDownloads.slice(0, 6),
    };
  }

  async function execute(command) {
    const provider = resolveProvider(command.provider);
    const action = String(command.action || '').trim().toLowerCase();
    if (!action) {
      throw Object.assign(new Error('Missing required browser-use action'), {code: 'INVALID_ACTION'});
    }
    const show = command.showWindow !== false;
    const {wc} = await ensureView(provider, show);

    if (action === 'open') {
      if (command.url) {
        const config = providers.get(provider);
        if (!allowed(command.url, config.domain)) {
          throw Object.assign(new Error('禁止导航至供应商域名之外的地址'), {code: 'UNTRUSTED_URL'});
        }
        await wc.loadURL(command.url);
      }
      await delay(Math.min(Math.max(Number(command.waitMs) || 600, 100), 8000));
      return {
        ok: true,
        provider,
        url: wc.getURL(),
        title: wc.getTitle(),
        recentAssets: recentAssets.slice(0, 8),
      };
    }

    if (action === 'snapshot') {
      return takeSnapshot(wc, {
        includeScreenshot: command.includeScreenshot !== false,
        maxWidth: command.maxWidth ?? 1280,
      });
    }

    if (action === 'navigate') {
      const targetUrl = String(command.url || '').trim();
      const config = providers.get(provider);
      if (!targetUrl || !allowed(targetUrl, config.domain)) {
        throw Object.assign(new Error('仅允许在供应商官方域名内导航: ' + config.domain), {code: 'UNTRUSTED_URL'});
      }
      await wc.loadURL(targetUrl);
      await delay(Math.min(Math.max(Number(command.waitMs) || 800, 100), 8000));
      return {ok: true, action, url: wc.getURL(), title: wc.getTitle(), recentAssets: recentAssets.slice(0, 8)};
    }

    if (action === 'click' || action === 'double_click' || action === 'hover') {
      let cx = command.x;
      let cy = command.y;
      let targetMeta = null;
      if (Number.isInteger(command.index)) {
        const loc = await runIsolated(wc, locateElementInPage, [command.index]);
        if (!loc.ok) throw new Error(loc.error);
        cx = loc.rect.cx;
        cy = loc.rect.cy;
        targetMeta = loc;
      }
      if (!Number.isFinite(cx) || !Number.isFinite(cy)) {
        throw new Error('click/hover 需要提供有效的 index 或 (x, y) 坐标');
      }
      if (action === 'hover') {
        wc.sendInputEvent({type: 'mouseMove', x: Math.round(cx), y: Math.round(cy)});
      } else {
        await clickAt(wc, cx, cy, action === 'double_click' ? 2 : 1);
      }
      await delay(Math.min(Math.max(Number(command.waitMs) || 650, 100), 8000));
      return {
        ok: true,
        action,
        point: {x: Math.round(cx), y: Math.round(cy)},
        target: targetMeta,
        url: wc.getURL(),
        title: wc.getTitle(),
        recentAssets: recentAssets.slice(0, 8),
      };
    }

    if (action === 'type' || action === 'fill') {
      const text = String(command.text ?? '');
      if (Number.isInteger(command.index)) {
        const focused = await runIsolated(wc, focusAndClearInPage, [command.index, command.clear !== false]);
        if (!focused.ok) throw new Error(focused.error);
        await clickAt(wc, focused.cx, focused.cy, 1);
        if (command.clear !== false) {
          await runIsolated(wc, focusAndClearInPage, [command.index, true]);
        }
      } else if (Number.isFinite(command.x) && Number.isFinite(command.y)) {
        await clickAt(wc, command.x, command.y, 1);
      }
      if (text) await wc.insertText(text);
      await delay(Math.min(Math.max(Number(command.waitMs) || 400, 100), 5000));
      return {ok: true, action, typedLength: text.length, url: wc.getURL()};
    }

    if (action === 'upload') {
      const filePath = String(command.filePath || '').trim();
      if (!filePath) throw new Error('upload 操作需要提供本地 filePath');
      const target = await runIsolated(wc, resolveFileInputInPage, [
        Number.isInteger(command.index) ? command.index : null,
      ]);
      if (!target.ok) throw new Error(target.error);
      const uploadedPath = await uploadWithCdp(wc, target.selector, filePath);
      await delay(Math.min(Math.max(Number(command.waitMs) || 1000, 200), 8000));
      return {
        ok: true,
        action,
        uploadedPath,
        selector: target.selector,
        url: wc.getURL(),
      };
    }

    if (action === 'press_key') {
      const keyCode = String(command.key || 'Enter');
      wc.sendInputEvent({type: 'keyDown', keyCode});
      await delay(35);
      wc.sendInputEvent({type: 'keyUp', keyCode});
      await delay(Math.min(Math.max(Number(command.waitMs) || 400, 100), 5000));
      return {ok: true, action, key: keyCode, url: wc.getURL()};
    }

    if (action === 'scroll') {
      const x = Number.isFinite(command.x) ? Math.round(command.x) : 600;
      const y = Number.isFinite(command.y) ? Math.round(command.y) : 400;
      const deltaY = Number.isFinite(command.deltaY) ? Math.round(command.deltaY) : 500;
      wc.sendInputEvent({type: 'mouseWheel', x, y, deltaX: 0, deltaY: -deltaY, canScroll: true});
      await delay(Math.min(Math.max(Number(command.waitMs) || 450, 100), 5000));
      return {ok: true, action, deltaY, url: wc.getURL()};
    }

    if (action === 'wait') {
      const ms = Math.min(Math.max(Number(command.waitMs) || 1500, 100), 15000);
      await delay(ms);
      return {ok: true, action, waitedMs: ms, url: wc.getURL(), title: wc.getTitle(), recentAssets: recentAssets.slice(0, 8)};
    }

    if (action === 'wait_download') {
      const since = Number(command.sinceMs) || (Date.now() - 4000);
      const existing = recentAssets.find(a => a.capturedAt >= since && (!a.source || a.source === provider));
      if (existing) return {ok: true, action, asset: existing, recentAssets: recentAssets.slice(0, 8)};
      const timeoutMs = Math.min(Math.max(Number(command.timeoutMs) || 25000, 1000), 90000);
      const asset = await new Promise((resolve, reject) => {
        const waiter = {provider, resolve};
        downloadWaiters.add(waiter);
        const timer = setTimeout(() => {
          downloadWaiters.delete(waiter);
          reject(Object.assign(new Error(`在 ${Math.round(timeoutMs / 1000)} 秒内未捕获到 GLB 下载`), {code: 'DOWNLOAD_TIMEOUT'}));
        }, timeoutMs);
        waiter.resolve = item => {
          clearTimeout(timer);
          resolve(item);
        };
      });
      return {ok: true, action, asset, recentAssets: recentAssets.slice(0, 8)};
    }

    throw Object.assign(new Error('不支持的 browser-use 操作: ' + action), {code: 'INVALID_ACTION'});
  }

  return {execute, recordAsset, recordDownload};
}

module.exports = {createProviderBrowserUse};
