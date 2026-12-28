// node --import ./tests/ts-resolve.mjs --test tests/check-motion-sequence.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { sequencePlan } from "../src/motion/sequence.ts";

const entries = new Map([
  ["pair", { fps: 30, clips: [{ name: "one", duration: 1 }, { name: "one", duration: 2 }, { name: "x", error: "unreadable" }] }],
  ["only", { fps: 30, clips: [{ name: "one", duration: 0.25 }] }],
  ["bad", { error: "unavailable" }],
]);
const only = { assetId: "only", name: "?", speed: 1, blendFrames: 0 };
const pair = { assetId: "pair", name: "two", speed: 0.5, blendFrames: 8 };

test("a single clip can be selected and retimed without a second item", () => {
  const one = sequencePlan([{ ...pair, clipIndex: 1 }], entries);
  assert.equal(one.frames, 121);
  assert.deepEqual(one.clips, [{ assetId: "pair", clipIndex: 1, speed: 0.5, blendFrames: 8 }]);
  assert.equal(sequencePlan([only], entries).clips[0].clipIndex, 0);
});

test("a multi-clip source needs a choice, even if names are identical", () => {
  const waiting = sequencePlan([only, pair], entries);
  assert.equal(waiting.rows[0].count, 9); // 7.5 frames rounds up, plus the first frame
  assert.equal(waiting.rows[1].selected, undefined);
  assert.equal(waiting.clips, null);
  const chosen = sequencePlan([{ ...pair, clipIndex: 1 }, { ...pair, clipIndex: 0, speed: 2, blendFrames: 12 }], entries);
  assert.equal(chosen.frames, 121 + 16 - 12);
  assert.deepEqual(chosen.clips, [
    { assetId: "pair", clipIndex: 1, speed: 0.5, blendFrames: 8 },
    { assetId: "pair", clipIndex: 0, speed: 2, blendFrames: 12 },
  ]);
});

test("overlap uses the accumulated frames and changes when rows move", () => {
  const a = { ...pair, clipIndex: 1, blendFrames: 0 };
  const b = { ...pair, clipIndex: 0, blendFrames: 60 };
  assert.equal(sequencePlan([a, only, b], entries).frames, 121 + 9 + 61 - 60);
  const blocked = sequencePlan([only, b, a], entries);
  assert.equal(blocked.rows[1].overlap, 9);
  assert.equal(blocked.rows[1].tooLong, true);
  assert.equal(blocked.frames, null);
  assert.equal(blocked.clips, null);
  assert.equal(sequencePlan([only, { ...b, blendFrames: 9 }], entries).frames, 61);
});

test("nothing is submitted for missing data, invalid speeds or an unreadable clip", () => {
  for (const item of [{ ...pair, assetId: "gone" }, { ...pair, assetId: "bad" }, { ...pair, clipIndex: 2 },
    { ...pair, clipIndex: 7 }, { ...pair, clipIndex: "1" },
    ...[-1, 0.25, null].map((blendFrames) => ({ ...only, blendFrames })),
    ...[Infinity, 0, -1, Number.MIN_VALUE].map((speed) => ({ ...only, speed }))]) {
    const found = sequencePlan([only, item], entries);
    assert.equal(found.frames, null);
    assert.equal(found.clips, null);
  }
  assert.equal(sequencePlan([{ ...pair, clipIndex: 2 }], entries).rows[0].error, "unreadable");
  assert.equal(sequencePlan([{ ...pair, clipIndex: 8 }], entries).rows[0].missing, true);
});
