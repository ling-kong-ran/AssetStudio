import test from "node:test";
import assert from "node:assert/strict";
import { bytes } from "../src/headlessBytes.ts";

test("render pages assemble a large file without duplicating or truncating its last range", async t => {
  const source = new Uint8Array(18 * 1024 * 1024 + 27);
  for (let i = 0; i < source.length; i++) source[i] = (i * 47) % 239;
  let next = 0;
  const calls = t.mock.method(globalThis, "fetch", async (path, { headers }) => {
    assert.equal(path, "/asset");
    const [, a, b] = /^bytes=(\d+)-(\d+)$/.exec(headers.Range);
    assert.equal(Number(a), next);
    const last = Math.min(Number(b), source.length - 1);
    next = last + 1;
    return new Response(source.slice(Number(a), next), { status: 206, headers: {
      "Content-Range": `bytes ${a}-${last}/${source.length}`,
    } });
  });
  const data = await bytes("/asset");
  assert.ok(data instanceof ArrayBuffer);
  assert.deepEqual(new Uint8Array(data), source);
  assert.ok(calls.mock.callCount() > 1);
});

test("empty, complete and rejected responses", async t => {
  let status = 200, data = "";
  t.mock.method(globalThis, "fetch", async () => new Response(data, { status }));
  assert.equal((await bytes("/empty")).byteLength, 0);
  data = "ok";
  assert.equal(new TextDecoder().decode(await bytes("/asset")), "ok");
  status = 404;
  await assert.rejects(bytes("/absent"), /404/);
});

test("render pages reject a missing, shifted, truncated or inconsistent second range", async t => {
  const first = 8 * 1024 * 1024;
  const total = first + 3;
  let response;
  t.mock.method(globalThis, "fetch", async (_, { headers }) => headers.Range.startsWith("bytes=0-")
    ? new Response(new Uint8Array(first), {status: 206, headers: {"Content-Range": `bytes 0-${first - 1}/${total}`}})
    : response);
  for (const part of [null, `bytes 0-2/${total}`, `bytes ${first}-${total - 1}/${total + 1}`, `bytes ${first}-${total - 1}/${total}`]) {
    response = new Response("xy", {status: 206, headers: part ? {"Content-Range": part} : {}});
    await assert.rejects(bytes("/changed"), /range/i);
  }
  response = new Response("whole", {status: 200});
  await assert.rejects(bytes("/changed"), /unexpected status/);
});
