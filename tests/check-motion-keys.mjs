// node --import ./tests/ts-resolve.mjs --test tests/check-motion-keys.mjs
// The stage and the daemon (tests/backend/motion/test_motion_keys.py) lay pose keys on a motion by the same table.
import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { JOINT_SLOTS, jointLabel } from "../src/jointSlots.ts";
import { corrected, correction, influence, product } from "../src/motion/poseKeys.ts";

const table = JSON.parse(fs.readFileSync(new URL("./motion-keys.json", import.meta.url), "utf8"));
const near = (a, b, tolerance = 1e-9) => Math.abs(a - b) < tolerance;
const turn = (steps) => steps.reduce((q, [axis, degrees]) => {
  const half = (degrees * Math.PI) / 360;
  return product(q, [..."xyz"].map((name) => (name === axis ? Math.sin(half) : 0)).concat(Math.cos(half)));
}, [0, 0, 0, 1]);

test("both languages know the same joints by the same names", () =>
  assert.deepEqual(Object.fromEntries(JOINT_SLOTS.map((slot) => [slot, jointLabel(slot)])), table.slots));

for (const row of table.influence) {
  test(`what acts at a frame: ${row.about}`, () => {
    for (const [frame, expected] of Object.entries(row.at)) {
      const found = influence(row.marks, row.last, row.loop ?? false, Number(frame));
      assert.deepEqual(found.map(([index]) => index), expected.map(([index]) => index), `frame ${frame}`);
      found.forEach(([, weight], i) => assert.ok(near(weight, expected[i][1]), `frame ${frame}: ${weight}`));
    }
  });
}

const laid = (motion, keys, pose, loop = false) => {
  const corrections = keys.map((key) => correction(motion[key.frame], pose(key.pose)));
  return motion.map((row, frame) => corrected(row, corrections, keys, motion.length - 1, loop, frame));
};

for (const row of table.turns) {
  for (const sign of [1, -1]) {
    test(`a key turns the motion: ${row.about} (${sign})`, () => {
      laid(row.motion.map(turn), row.keys, (pose) => turn(pose).map((v) => sign * v), row.loop).forEach((q, frame) => {
        const expected = turn(row.expected[frame]);
        assert.ok(near(Math.abs(q.reduce((sum, v, i) => sum + v * expected[i], 0)), 1), `frame ${frame}`);
      });
    });
  }
}

for (const row of table.places) {
  test(`a key moves the motion: ${row.about}`, () => {
    laid(row.motion, row.keys, (pose) => pose).forEach((at, frame) => at.forEach((v, i) => assert.ok(near(v, row.expected[frame][i]), `frame ${frame}`)));
  });
}
