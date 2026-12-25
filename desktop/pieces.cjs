'use strict';
const {randomUUID} = require('node:crypto');

// A message between the window and the app is held in memory several times over, so a large file goes through in pieces.
const PIECE = 8 * 1024 * 1024; // bytes

function createPieces() {
  const sending = new Map(), answering = new Map();
  return {
    /** A body the window is going to write, `size` bytes long. */
    open(size) {
      const id = randomUUID(), {readable, writable} = new TransformStream();
      sending.set(id, {body: {stream: readable, size}, writer: writable.getWriter()});
      return id;
    },
    body(id) {
      const one = sending.get(id);
      if (!one) throw Error('The body of this request was closed');
      return one.body;
    },
    /** Waits until the service has taken the piece. False once nobody reads any more: the answer is there already, or the request failed. */
    async write(id, piece) {
      const one = sending.get(id);
      if (!one) return false;
      try { await one.writer.write(piece); return true; } catch { sending.delete(id); return false; }
    },
    async end(id) {
      const one = sending.get(id);
      sending.delete(id);
      await one?.writer.close().catch(() => {});
    },
    /** For a request that is over: a write that still waits comes back. */
    drop(id) {
      const one = sending.get(id);
      sending.delete(id);
      one?.writer.abort().catch(() => {});
    },
    /** The first bytes of an answer and, when there are more, the id to ask `next` with. */
    async answer(response) {
      const reader = response.body?.getReader();
      const first = reader ? await take(reader, []) : {bytes: new Uint8Array(0), rest: null};
      if (!first.rest) return {body: first.bytes};
      const id = randomUUID();
      answering.set(id, {reader, rest: first.rest});
      return {body: first.bytes, more: id};
    },
    /** The next bytes of an answer, null after the last ones. */
    async next(id) {
      const one = answering.get(id);
      if (!one) return null;
      try {
        const {bytes, rest} = await take(one.reader, one.rest);
        if (rest) one.rest = rest; else answering.delete(id);
        return bytes;
      } catch (error) { answering.delete(id); throw error; }
    },
    cancel(id) {
      const one = answering.get(id);
      answering.delete(id);
      one?.reader.cancel().catch(() => {});
    },
    /** The window is gone, or shows another page. */
    clear() {
      for (const id of sending.keys()) this.drop(id);
      for (const id of answering.keys()) this.cancel(id);
    },
  };
}

/** About a piece from `reader`, beginning with the chunks `held`. `rest` are the chunks after it, null when the body has ended. */
async function take(reader, held) {
  const chunks = [...held];
  let size = chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0);
  for (;;) {
    const {done, value} = await reader.read();
    if (done || size >= PIECE) {
      const bytes = new Uint8Array(size);
      let at = 0;
      for (const chunk of chunks) { bytes.set(chunk, at); at += chunk.byteLength; }
      return {bytes, rest: done ? null : [value]};
    }
    chunks.push(value);
    size += value.byteLength;
  }
}

module.exports = {createPieces, PIECE};
