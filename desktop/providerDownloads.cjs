'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {t} = require('./i18n.cjs');

const maxDownloadBytes = 128 * 1024 * 1024;

/**
 * Whatever a website hands over goes into the library when it is a GLB file. Only its content decides, not its name or
 * where it comes from. `owner(site)` is the task that has the page of the site, {task, held, filed, refused, running}, or
 * null: then the person downloads it, and the library is told only the site.
 */
function createProviderDownloads({gateway, tempRoot, owner, onAsset}) {
  function attach(provider, partition) {
    partition.on('will-download', (event, item) => {
      const mine = owner(provider);
      const given = path.basename(item.getFilename()) || 'download';
      // Leave query-string room for provenance even with percent-encoded names.
      const name = given.replace(/\.glb$/i, '').slice(0, 156).replace(/[\uD800-\uDBFF]$/, '') + '.glb';
      if (mine) mine.running++;
      let large = item.getTotalBytes() > maxDownloadBytes;

      function filed(asset) {
        if (mine) {
          mine.running--;
          mine.filed.push({assetId: asset.id, name, at: Date.now() / 1000});
        }
        onAsset({asset});
      }
      /** `reason` is for the agent, `message` for the person. While a task has the page, its agent deals with it. */
      function refused(reason, message) {
        if (mine) {
          mine.running--;
          mine.refused.push({name: given, reason, at: Date.now() / 1000});
        }
        if (!mine?.held) onAsset({error: message});
      }
      const tooLarge = () => refused('larger than 128 MiB', t('文件超过 128 MiB'));

      if (large) {
        event.preventDefault();
        tooLarge();
        return;
      }
      let folder;
      try {
        folder = fs.mkdtempSync(path.join(tempRoot, 'assetstudio-model-'));
      } catch (error) {
        event.preventDefault();
        refused('it could not be stored: ' + error.message, error.message);
        return;
      }
      const file = path.join(folder, 'model.glb');
      item.setSavePath(file);
      item.on('updated', () => {
        if (item.getReceivedBytes() <= maxDownloadBytes) return;
        large = true;
        item.cancel();
      });
      item.once('done', async (_event, state) => {
        try {
          if (large) return tooLarge();
          if (state !== 'completed') return refused('the download did not finish', t('{name} 没有下载完成', {name: given}));
          const bytes = await fs.promises.readFile(file);
          if (bytes.length > maxDownloadBytes) return tooLarge();
          if (bytes.toString('latin1', 0, 4) !== 'glTF') {
            return refused('not a GLB file', t('{name} 不是 GLB 模型，没有加入资产库', {name: given}));
          }
          const search = new URLSearchParams({source: provider, name, ...(mine ? {task: mine.task} : {})});
          const response = await gateway.request('/assets?' + search, 'POST', bytes, 'model/gltf-binary');
          const asset = await response.json();
          if (!response.ok || typeof asset?.id !== 'string' || !asset.id) throw Error(asset?.detail || t('模型导入失败'));
          filed(asset);
        } catch (error) {
          refused('the library did not take it: ' + error.message, error.message);
        } finally {
          await fs.promises.rm(folder, {recursive: true, force: true}).catch(() => {});
        }
      });
    });
  }

  return {attach};
}

module.exports = {createProviderDownloads};
