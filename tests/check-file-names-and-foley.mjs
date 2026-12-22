// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-file-names-and-foley.mjs
import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";

import { fileNodeName } from "../src/gltfNames.ts";
import { foleyActor } from "../src/sceneFoley.ts";

test("a node is known by its name in the file, which three.js shortens", () => {
  const bone = new THREE.Bone();
  bone.name = "rigHips";                 // what GLTFLoader leaves of "rig:Hips"
  bone.userData.name = "rig:Hips";
  assert.equal(fileNodeName(bone), "rig:Hips");
  const plain = new THREE.Object3D();
  plain.name = "Lid";
  assert.equal(fileNodeName(plain), "Lid");
});

const actor = (id, assetId) => ({ id, assetId, name: id, role: "prop", visible: true, clipIndex: 0, startFrame: 10, speed: 1, loop: false });

test("a model without animations is not analysed, one with a clip gets its steps, a failed analysis is an error", async () => {
  const asked = [];
  const before = globalThis.fetch;
  globalThis.window = {};   // where coreApi.ts looks for the desktop bridge
  globalThis.fetch = async (url) => {
    asked.push(String(url));
    if (String(url).includes("broken")) return new Response(JSON.stringify({ detail: "no rig map" }), { status: 422, headers: { "Content-Type": "application/json" } });
    return new Response(JSON.stringify({ duration: 1, fps: 30, contacts: [
      { effector: "left_foot", startFrame: 6, endFrame: 12 }, { effector: "left_hand", startFrame: 8, endFrame: 9 },
    ] }), { status: 200, headers: { "Content-Type": "application/json" } });
  };
  try {
    const crate = await foleyActor(actor("crate", "crate-model"), []);
    assert.equal(asked.length, 0);
    assert.equal(crate.contactFrames, undefined);
    const walker = await foleyActor(actor("walker", "walk-model"), ["Walk"]);
    assert.deepEqual(walker.contactFrames, [16]);
    assert.equal(walker.clipName, "Walk");
    await assert.rejects(foleyActor(actor("other", "broken-model"), ["Walk"]), /no rig map/);
  } finally {
    globalThis.fetch = before;
    delete globalThis.window;
  }
});
