// node --import ./tests/ts-resolve.mjs --test tests/check-file-names-and-sounds.mjs
import assert from "node:assert/strict";
import test from "node:test";
import * as THREE from "three";

import { sceneAudioEngine } from "../src/audioEngine.ts";
import { fileNodeName } from "../src/gltfNames.ts";

test("a node is known by its name in the file, which three.js shortens", () => {
  const bone = new THREE.Bone();
  bone.name = "rigHips";                 // what GLTFLoader leaves of "rig:Hips"
  bone.userData.name = "rig:Hips";
  assert.equal(fileNodeName(bone), "rig:Hips");
  const plain = new THREE.Object3D();
  plain.name = "Lid";
  assert.equal(fileNodeName(plain), "Lid");
});

test("a sound that cannot be loaded is an error wherever it is asked for", async () => {
  const origWindow = globalThis.window;
  const origFetch = globalThis.fetch;
  class FakeAudioContext {
    state = "running";
    currentTime = 0;
    destination = {};
    async resume() {}
    async decodeAudioData() { return { duration: 1 }; }
    createBufferSource() { return { connect() {}, start() {}, stop() {}, disconnect() {}, onended: null, buffer: null }; }
    createGain() { return { gain: { value: 1 }, connect() {} }; }
  }
  globalThis.window = { AudioContext: FakeAudioContext };
  globalThis.fetch = async () => new Response("missing", { status: 404 });
  try {
    await assert.rejects(() => sceneAudioEngine.loadBuffer("/__studio/api/audio/missing.wav"), /404/);
    await assert.rejects(() => sceneAudioEngine.audition("/__studio/api/audio/missing2.wav"), /404/);
    const errors = [];
    sceneAudioEngine.scheduleFromFrame(
      0,
      30,
      [{ id: "c1", audioId: "a1", name: "hit", url: "/__studio/api/audio/missing3.wav", startFrame: 0, durationSec: 1, volume: 1, muted: false, waveform: [] }],
      (err) => errors.push(err),
    );
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));
    assert.equal(errors.length, 1);
    assert.match(errors[0].message, /404/);
  } finally {
    globalThis.window = origWindow;
    globalThis.fetch = origFetch;
  }
});
