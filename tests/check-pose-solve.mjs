// node --import ./tests/ts-resolve.mjs --test tests/check-pose-solve.mjs
// Dragging a hand or a foot, on a body of any size whose bones do not point where one would guess.
import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import { bendLimb, leanToReach, limbLength, placeInWorld, turnInWorld } from "../src/motion/poseSolve.ts";

/** chest - upper - mid - end, in a scene of its own scale and turn. `bend` in degrees at the elbow. */
function arm({ scale = 1, bend = 30 } = {}) {
  const scene = new THREE.Group();
  scene.scale.setScalar(scale);
  scene.rotation.y = 0.7;
  const [chest, upper, mid, end] = Array.from({ length: 4 }, () => new THREE.Bone());
  scene.add(chest);
  chest.add(upper);
  upper.add(mid);
  mid.add(end);
  chest.position.set(0, 1.2, 0);
  upper.position.set(0.2, 0.15, 0);
  upper.quaternion.setFromEuler(new THREE.Euler(0.4, 1.1, -0.6));
  mid.position.set(0, 0.28, 0);
  mid.quaternion.setFromEuler(new THREE.Euler((bend * Math.PI) / 180, 0, 0));
  end.position.set(0, 0.25, 0);
  scene.updateMatrixWorld(true);
  return { chest, limb: { upper, mid, end } };
}
const at = (node) => node.getWorldPosition(new THREE.Vector3());
const BACK = new THREE.Vector3(0, -0.5, -1).normalize();

for (const scale of [0.01, 1, 3]) {
  test(`the hand comes to the target and the arm keeps its length, scale ${scale}`, () => {
    const { chest, limb } = arm({ scale });
    const before = chest.quaternion.clone(), length = limbLength(limb), elbow = at(limb.mid);
    const target = at(limb.end).add(new THREE.Vector3(0.03, -0.1, 0.05).multiplyScalar(scale));
    assert.equal(leanToReach(chest, limb, target), false);
    bendLimb(limb, target, BACK);
    assert.ok(at(limb.end).distanceTo(target) < 1e-5 * scale);
    assert.ok(Math.abs(limbLength(limb) - length) < 1e-6 * scale);
    assert.ok(at(limb.mid).distanceTo(elbow) < 0.2 * scale);
    assert.ok(chest.quaternion.angleTo(before) === 0);
  });
}

test("a small step of the hand is a small step of the elbow, also of an arm raised overhead", () => {
  const { limb } = arm({ bend: 50 });
  turnInWorld(limb.upper, new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), 2.2));
  const elbow = at(limb.mid);
  bendLimb(limb, at(limb.end).add(new THREE.Vector3(0.002, 0.001, 0)), BACK);
  assert.ok(at(limb.mid).distanceTo(elbow) < 0.01, String(at(limb.mid).distanceTo(elbow)));
});

test("a straight arm bends to the side it is told", () => {
  const { limb } = arm({ bend: 0 });
  const shoulder = at(limb.upper), hand = at(limb.end);
  const straight = new THREE.Vector3(0.3, 0.1, -1).normalize();
  bendLimb(limb, shoulder.clone().lerp(hand, 0.7), straight);
  const line = hand.clone().sub(shoulder).normalize(), out = at(limb.mid).sub(shoulder);
  out.addScaledVector(line, -out.dot(line));
  assert.ok(out.dot(straight) > 0.05);
});

test("out of reach the body leans just far enough, and the same way each time", () => {
  const { chest, limb } = arm();
  const start = [chest, limb.upper, limb.mid].map((node) => node.quaternion.clone());
  const shoulder = at(limb.upper), from = at(chest);
  // Beyond the straight arm, to a side the chest can turn the shoulder to.
  const across = new THREE.Vector3().crossVectors(shoulder.clone().sub(from), new THREE.Vector3(0, 0, 1)).normalize();
  const target = shoulder.clone().addScaledVector(across, limbLength(limb) + 0.04);
  const results = [0, 1].map(() => {
    [chest, limb.upper, limb.mid].forEach((node, i) => node.quaternion.copy(start[i]));
    chest.updateMatrixWorld(true);
    assert.equal(leanToReach(chest, limb, target), true);
    bendLimb(limb, target, BACK);
    assert.ok(at(limb.end).distanceTo(target) < 2e-3, String(at(limb.end).distanceTo(target)));
    return chest.quaternion.clone();
  });
  assert.ok(results[0].angleTo(start[0]) > 0.01 && results[0].angleTo(start[0]) < 0.45);
  assert.ok(results[0].angleTo(results[1]) < 1e-6);
});

test("a joint is put at a place in the world whatever it hangs from", () => {
  const { limb } = arm({ scale: 2 });
  placeInWorld(limb.mid, new THREE.Vector3(1, 2, 3));
  assert.ok(at(limb.mid).distanceTo(new THREE.Vector3(1, 2, 3)) < 1e-9);
});
