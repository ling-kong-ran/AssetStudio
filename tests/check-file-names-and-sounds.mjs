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

let started = 0;
class FakeAudioContext {
  state = "running";
  currentTime = 0;
  destination = {};
  async resume() {}
  async decodeAudioData() { return { duration: 1 }; }
  createBufferSource() { return { connect() {}, start() { started++; }, stop() {}, disconnect() {}, onended: null, buffer: null }; }
  createGain() { return { gain: { value: 1 }, connect() {} }; }
}

test("a sound that cannot be loaded is an error wherever it is asked for", async () => {
  const origWindow = globalThis.window;
  const origFetch = globalThis.fetch;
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

test("a sound that arrives after the play was stopped stays silent, and the installed app plays sounds without a server", async () => {
  const origWindow = globalThis.window, asked = [];
  let answer;
  // The installed app: its page is a file, everything goes through its own bridge.
  const request = (r) => new Promise((done) => { asked.push(r.route); answer = () => done({ status: 200, type: "audio/wav", body: new Uint8Array(8) }); });
  globalThis.window = { AudioContext: FakeAudioContext, assetStudio: { request } };
  started = 0;
  const settled = () => new Promise((r) => setTimeout(r, 5));
  const clip = (n) => [{ id: "c", audioId: "a", name: "wind", url: `/__studio/api/production/sfx/file/a${n}`, startFrame: 0, durationSec: 1, volume: 1, muted: false }];
  try {
    for (const [n, stops, plays] of [[1, false, 1], [2, true, 1]]) {
      sceneAudioEngine.scheduleFromFrame(0, 30, clip(n));
      await settled();
      if (stops) sceneAudioEngine.stopTimeline();
      answer();
      await settled();
      assert.equal(started, plays);
    }
    assert.deepEqual(asked, ["/production/sfx/file/a1", "/production/sfx/file/a2"]);
  } finally {
    globalThis.window = origWindow;
  }
});

test("a sound ends where its row of the scene ends, from wherever it is played", async () => {
  const origWindow = globalThis.window, given = [];
  class Heard extends FakeAudioContext {
    createBufferSource() { return { ...super.createBufferSource(), start(...how) { given.push(how.map((n) => Math.round(n * 1000) / 1000)); } }; }
  }
  globalThis.window = { AudioContext: Heard, assetStudio: { request: async () => ({ status: 200, type: "audio/wav", body: new Uint8Array(8) }) } };
  sceneAudioEngine.ctx = null;
  const clip = [{ id: "c", audioId: "a", name: "wind", url: "/__studio/api/production/sfx/file/a9", startFrame: 3, durationSec: 0.4, volume: 1, muted: false }];
  try {
    for (const frame of [0, 6, 20]) {
      sceneAudioEngine.scheduleFromFrame(frame, 30, clip);
      await new Promise((r) => setTimeout(r, 5));
    }
    assert.deepEqual(given, [[0.1, 0, 0.4], [0, 0.1, 0.3]]);
  } finally {
    globalThis.window = origWindow;
    sceneAudioEngine.ctx = null;
  }
});
