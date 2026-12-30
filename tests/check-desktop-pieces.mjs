// node --test tests/check-desktop-pieces.mjs
// Files of any size go between the window and the service in pieces, here against a stand-in for the service.
import "./test-temp.mjs";
import assert from "node:assert/strict";
import { once } from "node:events";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import test from "node:test";

const require = createRequire(import.meta.url);
const { createPieces, PIECE } = require("../desktop/pieces.cjs");
const { createGateway } = require("../desktop/service.cjs");

const data = fs.mkdtempSync(path.join(os.tmpdir(), "as-pieces-"));
fs.writeFileSync(path.join(data, "token"), "t");
const received = [];
const server = http.createServer((req, res) => {
  if (req.method === "GET" && req.url === "/assets") return res.end("[]");
  if (req.url === "/assets/large") {
    let left = 40;
    const write = () => { while (left--) if (!res.write(Buffer.alloc(1024 * 1024, left))) return res.once("drain", write); res.end("the end"); };
    return write();
  }
  if (req.url === "/assets/refused") {
    res.statusCode = 507;
    res.end('{"detail":"no room"}');
    return req.resume();
  }
  let size = 0, last;
  req.on("data", (chunk) => { size += chunk.length; last = chunk.at(-1); });
  req.on("end", () => { received.push({ size, last, said: Number(req.headers["content-length"]) }); res.end("{}"); });
});
server.keepAliveTimeout = 1000; // ms; a write that nobody reads comes back when the connection closes
server.listen(0, "127.0.0.1");
await once(server, "listening");
process.env.ASSET_STUDIO_CORE_PORT = String(server.address().port);
const gateway = createGateway({ root: data, dataDir: data }), pieces = createPieces();
test.after(() => { server.closeAllConnections(); server.close(); fs.rmSync(data, { recursive: true, force: true }); });

async function send(route, size) {
  const id = pieces.open(size);
  const answer = gateway.request(route, "POST", pieces.body(id)).finally(() => pieces.drop(id));
  for (let at = 0; at < size; at += PIECE) {
    const piece = new Uint8Array(Math.min(PIECE, size - at)).fill(1);
    if (at + PIECE >= size) piece[piece.length - 1] = 9;
    if (!await pieces.write(id, piece)) break;
  }
  await pieces.end(id);
  return answer;
}

for (const size of [1, PIECE, 300 * 1024 * 1024 + 5]) {
  test(`${size} bytes arrive whole, and the service knows beforehand how many come`, async () => {
    assert.equal((await send("/assets", size)).status, 200);
    assert.deepEqual(received.at(-1), { size, last: 9, said: size });
  });
}

test("the service's refusal of a large file reaches the window", async () => {
  const answer = await send("/assets/refused", 5 * PIECE);
  assert.equal(answer.status, 507);
  assert.deepEqual(await answer.json(), { detail: "no room" });
});

test("a large answer comes back whole, and one that nobody wants any more is let go", async () => {
  const first = await pieces.answer(await gateway.request("/assets/large", "GET"));
  const parts = [first.body];
  while (first.more) {
    const next = await pieces.next(first.more);
    if (!next) break;
    parts.push(next);
  }
  const whole = Buffer.concat(parts);
  assert.equal(whole.length, 40 * 1024 * 1024 + 7);
  assert.equal(whole.subarray(-7).toString(), "the end");
  assert.ok(parts.length > 3);

  const left = await pieces.answer(await gateway.request("/assets/large", "GET"));
  pieces.cancel(left.more);
  assert.equal(await pieces.next(left.more), null);
});
