'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const {randomUUID} = require('node:crypto');

const MAX_BYTES = 128 * 1024 * 1024;
const signature = Buffer.from('89504e470d0a1a0a', 'hex');
function valid(bytes) {
  return bytes.length >= 33 && bytes.length <= MAX_BYTES && bytes.subarray(0, 8).equals(signature)
    && bytes.toString('ascii', 12, 16) === 'IHDR' && bytes.readUInt32BE(16) <= 8192 && bytes.readUInt32BE(20) <= 8192;
}

// Only the main process knows the path selected in the native dialog.
function createTextureEditor({choose, open}) {
  const sessions = new Map();
  return {
    async start(data) {
      if (!(data instanceof Uint8Array) || !valid(Buffer.from(data))) throw Error('INVALID_PNG');
      const file = await choose();
      if (!file) return null;
      if (path.extname(file).toLowerCase() !== '.png') throw Error('INVALID_PNG');
      await fs.writeFile(file, data);
      const stamp = await fs.stat(file);
      const error = await open(file);
      if (error) throw Error(error);
      const id = randomUUID();
      sessions.set(id, {file, stamp: stamp.mtimeMs + ':' + stamp.size});
      return id;
    },
    async read(id) {
      const session = sessions.get(id);
      if (!session) return null;
      // Some editors replace the file on save. Read only once a new version has settled.
      const info = await fs.lstat(session.file);
      const stamp = info.mtimeMs + ':' + info.size;
      if (stamp === session.stamp || !info.isFile() || info.size > MAX_BYTES || Date.now() - info.mtimeMs < 350) return null;
      const bytes = await fs.readFile(session.file);
      if (!valid(bytes) || !bytes.subarray(-8, -4).equals(Buffer.from('IEND'))) return null;
      return {stamp, bytes};
    },
    accept(id, stamp) {
      const session = sessions.get(id);
      if (session) session.stamp = stamp;
    },
    stop(id) { sessions.delete(id); },
    clear() { sessions.clear(); },
  };
}
module.exports = {createTextureEditor};
