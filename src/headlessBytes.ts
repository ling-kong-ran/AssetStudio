// A Playwright response crosses the Python / Node / browser pipes encoded in full.
// Read consecutive ranges into the final buffer, without keeping an array of all the pieces.
const PIECE = 8 * 1024 * 1024;

export async function bytes(path: string): Promise<ArrayBuffer> {
  let buffer: ArrayBuffer | undefined;
  let at = 0;
  do {
    const end = Math.min(at + PIECE, buffer?.byteLength ?? Infinity) - 1;
    const reply = await fetch(path, { headers: { Range: `bytes=${at}-${end}` } });
    if (reply.status === 200 && at === 0) return reply.arrayBuffer();
    if (reply.status !== 206) throw Error(`${path}: unexpected status ${reply.status} at byte ${at}`);
    const range = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(reply.headers.get("Content-Range") ?? "");
    if (!range) throw Error(`${path}: missing or invalid Content-Range`);
    const total = Number(range[3]), last = Math.min(total - 1, end);
    if (!Number.isSafeInteger(total) || total <= at || (buffer && total !== buffer.byteLength)
        || Number(range[1]) !== at || Number(range[2]) !== last) {
      throw Error(`${path}: unexpected range ${range[0]} at byte ${at}`);
    }
    const data = await reply.arrayBuffer();
    if (data.byteLength !== last + 1 - at) throw Error(`${path}: truncated range ${range[0]}`);
    if (at === 0 && total === data.byteLength) return data;
    buffer ??= new ArrayBuffer(total);
    new Uint8Array(buffer, at, data.byteLength).set(new Uint8Array(data));
    at += data.byteLength;
  } while (at < buffer.byteLength);
  return buffer;
}
