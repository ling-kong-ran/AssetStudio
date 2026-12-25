'use strict';

const fs = require('node:fs');
const path = require('node:path');
const {Readable} = require('node:stream');
const {t} = require('./i18n.cjs');

async function isGlb(file) {
  const handle = await fs.promises.open(file);
  try {
    const {buffer} = await handle.read(Buffer.alloc(4), 0, 4, 0);
    return buffer.toString('latin1') === 'glTF';
  } finally {
    await handle.close();
  }
}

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
      const name = given.replace(/\.glb$/i, '') + '.glb';
      if (mine) mine.running++;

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
      item.once('done', async (_event, state) => {
        try {
          if (state !== 'completed') return refused('the download did not finish', t('{name} 没有下载完成', {name: given}));
          if (!await isGlb(file)) {
            return refused('not a GLB file', t('{name} 不是 GLB 模型，没有加入资产库', {name: given}));
          }
          const search = new URLSearchParams({source: provider, name, ...(mine ? {task: mine.task} : {})});
          const model = {stream: Readable.toWeb(fs.createReadStream(file)), size: (await fs.promises.stat(file)).size};
          const response = await gateway.request('/assets?' + search, 'POST', model, 'model/gltf-binary');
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
