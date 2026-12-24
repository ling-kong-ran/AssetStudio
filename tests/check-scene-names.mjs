// node --import ./tests/ts-resolve.mjs --test tests/check-scene-names.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { DRAFT_KEY, WorkspaceBus, sceneTitle } from "../src/commandBus.ts";
import { blank } from "../src/scene/format.ts";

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
  storage.setItem(DRAFT_KEY, JSON.stringify(blank("星环试验场")));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, null);
  assert.equal(view(new WorkspaceBus(storage)).sceneName, "星环试验场");
  storage.setItem(DRAFT_KEY, JSON.stringify(blank("未命名场景")));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, null);
  assert.equal(view(new WorkspaceBus(storage)).sceneName, "未命名场景");
  storage.setItem(DRAFT_KEY, JSON.stringify(blank("")));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "untitled");
});

test("renaming a scene to any literal name clears defaultName", () => {
  const bus = new WorkspaceBus(null);
  run(bus, { type: "scene.rename", name: "未命名场景" });
  assert.equal(view(bus).sceneDefaultName, null);
  assert.equal(view(bus).sceneName, "未命名场景");
});

test("a scene leaves out an own effect without a valid category and says so (no category is guessed)", () => {
  const bus = new WorkspaceBus(new MemoryStorage());
  const own = { id: "fx-1", name: "Own", color: "#ff8800", vfx: { version: 1, layers: [] } };
  const { data } = run(bus, { type: "scene.load", name: "Test", scene: { ...blank("Test"), customAssets: [{ ...own, category: "法阵光环" }] } });
  assert.deepEqual(data.skippedRows.map((row) => [row.list, row.name]), [["customAssets", "Own"]]);
  assert.equal(view(bus).customAssets.length, 0);
});
