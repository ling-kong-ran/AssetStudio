'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {t} = require('./i18n.cjs');

const maxDownloadBytes = 128 * 1024 * 1024;

function createProviderDownloads({gateway, tempRoot, onAsset = () => {}, onDownload = () => {}}) {
  const pending = new Map();

  function registerDownloadCapture(provider, jobId, operation) {
    if (pending.has(provider)) throw Error(t('该供应商正在捕获另一个下载'));
    const capture = {jobId, operation, started: false, abort: new AbortController()};
    const promise = new Promise((resolve, reject) => Object.assign(capture, {resolve, reject}));
    // A download can fail while the driver is still awaiting the export control.
    promise.catch(() => {});
    pending.set(provider, capture);
    return {
      promise,
      get started() { return capture.started; },
      dispose() {
        if (pending.get(provider) !== capture) return;
        pending.delete(provider);
        capture.abort.abort();
        capture.reject(Object.assign(Error(t('已取消捕获下载')), {code: 'CANCELED'}));
        try { capture.item?.cancel(); } catch { /* The provider view may have closed. */ }
      },
    };
  }

  function attach(provider, providerSession, getViewContents) {
    providerSession.on('will-download', (event, item, sourceContents) => {
      const filename = path.basename(item.getFilename());
      onDownload({provider, filename, url: String(item.getURL() || '').slice(0, 220), totalBytes: item.getTotalBytes(), at: Date.now()});
      if (!/\.glb$/i.test(filename)) return;
      // Leave query-string room for provenance even with percent-encoded names.
      const stem = filename.slice(0, -4).slice(0, 156).replace(/[\uD800-\uDBFF]$/, '');
      const name = stem + filename.slice(-4);
      const candidate = pending.get(provider);
      const capture = candidate && !candidate.started && (!getViewContents || (sourceContents && getViewContents() === sourceContents))
        ? candidate : null;
      if (capture) capture.started = true;
      function finish(error, asset) {
        if (capture && pending.get(provider) !== capture) return;
        if (capture) {
          pending.delete(provider);
          if (error) capture.reject(error);
          else capture.resolve(asset);
        }
        onAsset(error ? {error: error.message} : {asset});
        if (error) onDownload({provider, filename, error: error.message, at: Date.now()});
      }

      let folder;
      try {
        if (item.getTotalBytes() > maxDownloadBytes) throw Error(t('文件超过 128 MiB'));
        folder = fs.mkdtempSync(path.join(tempRoot, 'assetstudio-model-'));
        const file = path.join(folder, 'model.glb');
        item.setSavePath(file);
        if (capture) capture.item = item;
        item.on('updated', () => { if (item.getReceivedBytes() > maxDownloadBytes) item.cancel(); });
        item.once('done', async (_event, state) => {
          if (capture) capture.item = null;
          try {
            if (state !== 'completed') {
              if (capture) throw Error(t('GLB 下载未完成'));
              return;
            }
            if ((await fs.promises.stat(file)).size > maxDownloadBytes) throw Error(t('文件超过 128 MiB'));
            const bytes = await fs.promises.readFile(file);
            if (capture?.abort.signal.aborted) return;
            const search = new URLSearchParams({source: provider, name});
            if (capture) search.set('operation', JSON.stringify(capture.operation));
            const response = await gateway.request('/assets?' + search, 'POST', bytes, 'model/gltf-binary', capture?.abort.signal);
            const asset = await response.json();
            if (!response.ok || typeof asset?.id !== 'string' || !asset.id) throw Error(asset?.detail || t('模型导入失败'));
            finish(null, asset);
          } catch (error) {
            finish(error);
          } finally {
            await fs.promises.unlink(file).catch(() => {});
            await fs.promises.rmdir(folder).catch(() => {});
          }
        });
      } catch (error) {
        event.preventDefault();
        if (folder) fs.promises.rmdir(folder).catch(() => {});
        finish(error);
      }
    });
  }

  return {registerDownloadCapture, attach};
}

module.exports = {createProviderDownloads};
