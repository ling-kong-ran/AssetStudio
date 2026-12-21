import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { createGateway, validRoute } = require('./desktop/service.cjs');

function configure(server, watchBackend = false) {
  const root = process.cwd();
  // Maintainers check the closed cloud out as private/; its dev cloud serves accounts and presets locally.
  const devCloudPath = path.join(root, 'private', 'desktop', 'dev-cloud.cjs');
  const devCloud = watchBackend && fs.existsSync(devCloudPath)
    ? require(devCloudPath).createDevCloud({ root, onUrlChange: () => gateway.restart() })
    : null;
  const gateway = createGateway({ root, beforeStart: devCloud ? () => devCloud.ready() : undefined });
  devCloud?.start();
  let watcher;
  let timer;
  if (watchBackend) {
    const coreDir = path.join(root, 'core_daemon');
    if (fs.existsSync(coreDir)) {
      const mtimes = new Map();
      const snapshot = (dir) => {
        for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
          if (entry.name === '__pycache__') continue;
          const full = path.join(dir, entry.name);
          if (entry.isDirectory()) {
            snapshot(full);
          } else if (entry.name.endsWith('.py')) {
            try {
              const st = fs.statSync(full);
              mtimes.set(full, `${st.mtimeMs}:${st.size}`);
            } catch {}
          }
        }
      };
      try {
        snapshot(coreDir);
        watcher = fs.watch(coreDir, { recursive: true }, (_evt, filename) => {
          if (!filename || !filename.endsWith('.py')) return;
          const full = path.join(coreDir, filename);
          let nextSig = null;
          try {
            const st = fs.statSync(full);
            nextSig = `${st.mtimeMs}:${st.size}`;
          } catch {}
          if (mtimes.get(full) === nextSig) return;
          if (nextSig === null) mtimes.delete(full);
          else mtimes.set(full, nextSig);
          clearTimeout(timer);
          timer = setTimeout(() => {
            console.log(`[assetstudio-dev] Reloading core_daemon after ${filename} changed...`);
            gateway.restart();
          }, 350);
        });
      } catch {}
    }
  }
  const cleanup = () => {
    clearTimeout(timer);
    watcher?.close();
    gateway.close();
    devCloud?.close();
  };
  process.once('exit', cleanup);
  server.httpServer?.once('close', () => {
    process.off('exit', cleanup);
    cleanup();
  });
  server.middlewares.use('/__studio/api', async (req, res) => {
    try {
      const route = req.url ?? '/';
      const method = req.method ?? 'GET';
      const host = req.headers.host ?? '';
      const isReadOnlyMedia =
        method === 'GET' &&
        /^\/(?:public\/licence-terms|production\/master3d\/media\/|production\/motion\/audit-file\/|production\/sfx\/file\/|production\/presets\/[^/]+\/thumbnail|vfx\/textures\/|assets\/[^/]+\/thumbnail)/.test(
          route,
        );
      if (
        !/^(127\.0\.0\.1|localhost)(:\d+)?$/.test(host) ||
        (req.headers.origin && req.headers.origin !== 'http://' + host) ||
        (!isReadOnlyMedia && req.headers['x-studio-client'] !== 'workspace') ||
        !validRoute(route, method)
      ) {
        res.writeHead(403);
        res.end();
        return;
      }
      const chunks = [];
      let size = 0;
      for await (const b of req) {
        size += b.length;
        if (size > 134217728) {
          res.writeHead(413);
          res.end();
          return;
        }
        chunks.push(b);
      }
      const response = await gateway.request(
        route,
        method,
        chunks.length ? Buffer.concat(chunks) : undefined,
        req.headers['content-type'],
        undefined,
        req.headers['x-ops-token'],
        req.headers['x-studio-locale'],
        req.headers['x-studio-project'],
      );
      res.writeHead(response.status, {
        'content-type': response.headers.get('content-type') ?? 'application/json',
        'cache-control': 'no-store',
      });
      if (response.body) for await (const chunk of response.body) res.write(chunk);
      res.end();
    } catch (e) {
      if (!res.headersSent) res.writeHead(503, { 'content-type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ detail: e.message }));
    }
  });
}

export default {
  name: 'local-asset-service',
  configureServer: (server) => configure(server, true),
  configurePreviewServer: (server) => configure(server, false),
};
