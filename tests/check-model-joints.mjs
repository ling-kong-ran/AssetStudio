// node --import ./tests/ts-resolve.mjs --test tests/check-model-joints.mjs
import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";
import {
  clampJointValue, createJointPoser, formatJointValue, hitsAt, jointMotion, solveJointPose, sweepPhase,
  sweepValue, trackSegments,
} from "../src/modelJoints.ts";
import { setLocale } from "../src/i18n.ts";

const near = (actual, expected, message) => {
  for (let i = 0; i < 3; i++) assert.ok(Math.abs(actual[i] - expected[i]) < 1e-9, `${message}: ${actual} vs ${expected}`);
};
const moved = (pose, name, point) => new THREE.Vector3(...point).applyMatrix4(pose.get(name)).toArray();

test("hinge turns about its own line by the right-hand rule", () => {
  const lid = {name: "Lid", type: "hinge", axis: [1, 0, 0], origin: [0, 0.42, -0.2], declaredRange: [0, 100], range: [0, 100]};
  const pose = solveJointPose([lid], {Lid: 90});
  // Front edge 0.5 m ahead of the hinge line: +90 deg about +X takes +Y to +Z and +Z to -Y,
  // so (0, 0, 0.5) relative to the hinge becomes (0, -0.5, 0).
  near(moved(pose, "Lid", [0, 0.42, 0.3]), [0, -0.08, -0.2], "front edge");
  near(moved(pose, "Lid", [0.3, 0.42, -0.2]), [0.3, 0.42, -0.2], "point on the hinge line stays");
  // A lid that opens upwards about +X needs negative values: (0, 0, 0.5) -> (0, +0.5, 0).
  const up = {...lid, declaredRange: [-100, 0], range: [-100, 0]};
  near(moved(solveJointPose([up], {Lid: -90}), "Lid", [0, 0.42, 0.3]), [0, 0.92, -0.2], "negative value");
  // Outside the declared range the pose stops at the end.
  near(moved(solveJointPose([lid], {Lid: -90}), "Lid", [0, 0.42, 0.3]), [0, 0.42, 0.3], "clamped at 0");
});

test("two-level chain composes parent motion with the child's rest axis", () => {
  const joints = [
    {name: "Arm", type: "hinge", axis: [0, 0, 1], origin: [0, 0, 0], declaredRange: [-180, 180]},
    {name: "Hand", type: "hinge", axis: [0, 0, 2], origin: [1, 0, 0], declaredRange: [-180, 180], parent: "Arm"},
    {name: "Pin", type: "fixed", parent: "Hand"},
    {name: "Drawer", type: "slide", axis: [1, 0, 0], declaredRange: [0, 0.5], parent: "Arm"},
  ];
  const pose = solveJointPose(joints, {Arm: 90, Hand: 90, Drawer: 0.25});
  // Hand alone: (2,0,0) about (1,0,0) by 90 -> (1,1,0). Then Arm about the origin by 90 -> (-1,1,0).
  near(moved(pose, "Hand", [2, 0, 0]), [-1, 1, 0], "hand tip");
  // The hand's hinge point rides on the arm: (1,0,0) -> (0,1,0).
  near(moved(pose, "Hand", [1, 0, 0]), [0, 1, 0], "hand pivot");
  near(moved(pose, "Pin", [2, 0, 0]), [-1, 1, 0], "fixed part follows its parent");
  // Slide 0.25 along rest +X, then carried by the arm's 90 deg turn: (0.25,0,0) -> (0,0.25,0).
  near(moved(pose, "Drawer", [0, 0, 0]), [0, 0.25, 0], "slide on a turned parent");
  // Parent at rest: the child moves alone.
  near(moved(solveJointPose(joints, {Hand: 90}), "Hand", [2, 0, 0]), [1, 1, 0], "child alone");
});

test("undeclared parents stay at rest and cycles do not hang", () => {
  const pose = solveJointPose([
    {name: "A", type: "slide", axis: [0, 1, 0], declaredRange: [0, 1], parent: "B"},
    {name: "B", type: "slide", axis: [0, 1, 0], declaredRange: [0, 1], parent: "A"},
    {name: "C", type: "slide", axis: [0, 1, 0], declaredRange: [0, 1], parent: "Body"},
  ], {A: 0.5, B: 0.25, C: 1});
  near(moved(pose, "C", [0, 0, 0]), [0, 1, 0], "undeclared parent");
  assert.ok(pose.has("A") && pose.has("B"));
});

test("values clamp to the declared range and spin wraps", () => {
  const hinge = {name: "Lid", type: "hinge", axis: [1, 0, 0], declaredRange: [0, 100]};
  const slide = {name: "Drawer", type: "slide", axis: [0, 0, 1], declaredRange: [-0.25, 0]};
  const spin = {name: "Wheel", type: "spin", axis: [1, 0, 0], declaredRange: [0, 360]};
  assert.equal(clampJointValue(hinge, 130), 100);
  assert.equal(clampJointValue(hinge, -5), 0);
  assert.equal(clampJointValue(slide, -1), -0.25);
  assert.equal(clampJointValue(spin, 370), 10);
  assert.equal(clampJointValue(spin, -90), 270);
  assert.equal(clampJointValue(spin, 360), 360);
  assert.equal(clampJointValue({name: "Latch", type: "fixed"}, 5), 0);
  // The pose uses the clamped value.
  near(moved(solveJointPose([slide], {Drawer: -3}), "Drawer", [0, 0, 0]), [0, 0, -0.25], "clamped slide");
  assert.ok(jointMotion(spin, 360).equals(jointMotion(spin, 0).makeRotationAxis(new THREE.Vector3(1, 0, 0), 2 * Math.PI)));
});

test("joint values are formatted for the interface language", async () => {
  const slide = {name: "Drawer", type: "slide", axis: [0, 0, 1], declaredRange: [-0.25, 0]};
  const hinge = {name: "Lid", type: "hinge", axis: [1, 0, 0], declaredRange: [0, 100]};
  await setLocale("en");
  assert.equal(formatJointValue(slide, -0.125), "-12.5 cm");
  assert.equal(formatJointValue(hinge, -0.01), "0.0°");
  await setLocale("de");
  assert.equal(formatJointValue(slide, -0.125), "-12,5 cm");
  assert.equal(formatJointValue(hinge, 42.25), "42,3°");
  await setLocale("zh-CN");
});

test("collision intervals and the slider track", () => {
  const lid = {name: "Lid", type: "hinge", axis: [1, 0, 0], declaredRange: [-10, 100], range: [-10, 62.5], verified: true,
    hits: [{with: "Body", from: 62.5, to: 80, peakPct: 3.2, at: 75}, {with: "Lock", from: 75, to: 90, peakPct: 1, at: 85}]};
  assert.deepEqual(hitsAt(lid, 50), []);
  assert.deepEqual(hitsAt(lid, 77).map(h => h.with), ["Body", "Lock"]);
  assert.deepEqual(trackSegments(lid), [
    {from: -10, to: 62.5, state: "clear"}, {from: 62.5, to: 90, state: "hit"}, {from: 90, to: 100, state: "clear"},
  ]);
  const unknown = {...lid, verified: false};
  assert.deepEqual(trackSegments(unknown), [{from: -10, to: 100, state: "unknown"}]);
  assert.deepEqual(hitsAt(unknown, 77), []);
});

test("demo sweep starts where the slider is and stays inside the clear range", () => {
  const lid = {name: "Lid", type: "hinge", axis: [1, 0, 0], declaredRange: [-20, 100], range: [-20, 62.5]};
  const start = sweepPhase(lid, 0);
  assert.ok(Math.abs(sweepValue(lid, start)) < 1e-9);
  assert.ok(sweepValue(lid, start + 0.01) > 0, "heads towards the upper end");
  let previous = sweepValue(lid, start);
  for (let i = 1; i <= 2000; i++) {
    const v = sweepValue(lid, start + i * 0.01);
    assert.ok(v >= -20 - 1e-9 && v <= 62.5 + 1e-9);
    assert.ok(Math.abs(v - previous) < 0.5, "no jumps");
    previous = v;
  }
  const wheel = {name: "Wheel", type: "spin", axis: [1, 0, 0], declaredRange: [0, 360], range: [0, 360]};
  assert.ok(Math.abs(sweepValue(wheel, sweepPhase(wheel, 90)) - 90) < 1e-9);
  assert.ok(Math.abs(sweepValue(wheel, Math.PI) - 180) < 1e-9);
});

test("poser moves flat part nodes in the scene frame and restores rest exactly", () => {
  const scene = new THREE.Group();
  scene.scale.setScalar(3); // Viewer-side scaling must not matter.
  scene.position.set(5, 0, 0);
  const body = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial());
  body.name = "Body";
  const lid = new THREE.Object3D();
  lid.name = "Lid";
  lid.position.set(0.1, 0.2, 0.3);
  lid.quaternion.setFromAxisAngle(new THREE.Vector3(0, 1, 0), 0.3);
  lid.scale.set(1, 2, 1);
  const latch = new THREE.Object3D();
  latch.name = "Latch_Front"; // GLTFLoader turns "Latch Front" into this.
  scene.add(body, lid, latch);
  const saved = [lid, latch].map(n => [n.position.toArray(), n.quaternion.toArray(), n.scale.toArray()]);
  const joints = [
    {name: "Lid", type: "hinge", axis: [1, 0, 0], origin: [0, 0.2, -0.2], declaredRange: [0, 100], parent: "Body"},
    {name: "Latch Front", type: "fixed", parent: "Lid"},
  ];
  const poser = createJointPoser(scene);
  const probe = new THREE.Vector3(0.4, -0.1, 0.25); // a point in the lid's local frame
  scene.updateMatrixWorld(true);
  const restInScene = probe.clone().applyMatrix4(new THREE.Matrix4().copy(scene.matrixWorld).invert().multiply(lid.matrixWorld));
  poser.apply(joints, {Lid: 90});
  const posedInScene = probe.clone().applyMatrix4(new THREE.Matrix4().copy(scene.matrixWorld).invert().multiply(lid.matrixWorld));
  const expected = restInScene.clone().applyMatrix4(jointMotion(joints[0], 90));
  near(posedInScene.toArray(), expected.toArray(), "lid in scene frame");
  const latchInScene = new THREE.Vector3().applyMatrix4(new THREE.Matrix4().copy(scene.matrixWorld).invert().multiply(latch.matrixWorld));
  near(latchInScene.toArray(), new THREE.Vector3().applyMatrix4(jointMotion(joints[0], 90)).toArray(), "latch follows by sanitised name");
  poser.apply(joints, {Lid: 0});
  assert.deepEqual([lid.position.toArray(), lid.quaternion.toArray(), lid.scale.toArray()], saved[0]);
  poser.apply(joints, {Lid: 45});
  poser.reset();
  assert.deepEqual([lid, latch].map(n => [n.position.toArray(), n.quaternion.toArray(), n.scale.toArray()]), saved);
  poser.apply(joints, {Lid: 45});
  poser.apply([], {});
  assert.deepEqual([lid.position.toArray(), lid.quaternion.toArray(), lid.scale.toArray()], saved[0], "dropped joints restore");
});


test("a nested bearing follows its parent exactly once across repeated posing and reset", () => {
  const root = new THREE.Group();
  const base = new THREE.Group();
  const pivot = new THREE.Group();
  const arm = new THREE.Group();
  root.add(base); base.add(pivot); pivot.add(arm);
  base.name = "Base";
  base.position.set(3, 0, 0);
  pivot.position.set(1, 0, 0);
  arm.name = "Arm";
  arm.position.set(0, 1, 0);
  const joints = [
    {name: "Base", type: "spin", axis: [0, 1, 0], origin: [3, 0, 0]},
    {name: "Arm", type: "slide", parent: "Base", axis: [1, 0, 0], declaredRange: [0, 2]},
  ];
  const poser = createJointPoser(root);
  poser.apply(joints.slice(0, 1), {Base: 60});
  for (const angle of [90, -90, 180, 0]) {
    poser.apply([...joints].reverse(), {Base: angle, Arm: 1.5});
    const expected = new THREE.Vector3(5.5, 1, 0).applyMatrix4(jointMotion(joints[0], angle));
    near(arm.getWorldPosition(new THREE.Vector3()).toArray(), expected.toArray(), "world-space tip");
  }
  poser.reset();
  near(arm.getWorldPosition(new THREE.Vector3()).toArray(), [4, 1, 0], "rest");
});
