// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-scene-names.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { DRAFT_KEY, WorkspaceBus, sceneTitle } from "../src/commandBus.ts";

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  setItem(key, value) { this.values.set(key, value); }
}
const view = (bus) => bus.getSnapshot();
const title = (bus) => sceneTitle({ name: view(bus).sceneName, defaultName: view(bus).sceneDefaultName });
const run = (bus, command) => {
  const result = bus.dispatchCommand(command);
  assert.equal(result.error, undefined);
  return result;
};

test("new scenes carry an explicit defaultName flag that survives reload, undo, and redo", () => {
  const storage = new MemoryStorage();
  const bus = new WorkspaceBus(storage);
  assert.equal(view(bus).sceneDefaultName, "starter");
  run(bus, { type: "scene.new" });
  assert.equal(view(bus).sceneDefaultName, "untitled");
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "untitled");
  run(bus, { type: "scene.rename", name: "Boss arena" });
  assert.equal(view(bus).sceneDefaultName, null);
  assert.equal(title(bus), "Boss arena");
  run(bus, { type: "history.undo" });
  assert.equal(view(bus).sceneDefaultName, "untitled");
  const reloaded = new WorkspaceBus(storage);
  assert.equal(view(reloaded).sceneDefaultName, "untitled");
  run(reloaded, { type: "history.redo" });
  assert.equal(view(reloaded).sceneDefaultName, null);
});

test("drafts without explicit defaultName treat any non-empty name literally (no legacy name guessing)", () => {
  const storage = new MemoryStorage();
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "星环试验场", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, null);
  assert.equal(view(new WorkspaceBus(storage)).sceneName, "星环试验场");
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "未命名场景", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, null);
  assert.equal(view(new WorkspaceBus(storage)).sceneName, "未命名场景");
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "untitled");
});

test("renaming a scene to any literal name clears defaultName", () => {
  const bus = new WorkspaceBus(null);
  run(bus, { type: "scene.rename", name: "未命名场景" });
  assert.equal(view(bus).sceneDefaultName, null);
  assert.equal(view(bus).sceneName, "未命名场景");
});

test("custom VFX drafts require an explicit valid category (no legacy category fallback)", () => {
  const storage = new MemoryStorage();
  const bus = new WorkspaceBus(storage);
  const badRes = bus.dispatchCommand({
    type: "scene.restore",
    draft: {
      name: "Test",
      items: [],
      customAssets: [
        {
          id: "legacy_fx_1",
          name: "Legacy FX",
          kind: "portal",
          color: "#ff8800",
          category: "法阵光环",
          graph: { version: 1, layers: [] },
        },
      ],
    },
  });
  assert.ok(badRes.error, "legacy category should be rejected");
});
