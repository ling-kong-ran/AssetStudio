// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-scene-names.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { DRAFT_KEY, WorkspaceBus, isLegacyDefaultSceneName, sceneTitle } from "../src/commandBus.ts";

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

test("new scenes carry a default-name flag that survives a reload and clears on rename", () => {
  const storage = new MemoryStorage();
  const bus = new WorkspaceBus(storage);
  assert.equal(view(bus).sceneDefaultName, "starter");
  run(bus, { type: "scene.new" });
  assert.equal(view(bus).sceneDefaultName, "untitled");
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "untitled");
  run(bus, { type: "scene.rename", name: "Boss arena" });
  assert.equal(view(bus).sceneDefaultName, null);
  assert.equal(title(bus), "Boss arena");
  // Undo walks back through the stored deltas, flag included.
  run(bus, { type: "history.undo" });
  assert.equal(view(bus).sceneDefaultName, "untitled");
  const reloaded = new WorkspaceBus(storage);
  assert.equal(view(reloaded).sceneDefaultName, "untitled");
  run(reloaded, { type: "history.redo" });
  assert.equal(view(reloaded).sceneDefaultName, null);
});

test("drafts saved with the Chinese default names are still recognised", () => {
  const storage = new MemoryStorage();
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "星环试验场", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "starter");
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "未命名场景", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, "untitled");
  storage.setItem(DRAFT_KEY, JSON.stringify({ version: 1, name: "旧项目", items: [], selectedId: null }));
  assert.equal(view(new WorkspaceBus(storage)).sceneDefaultName, null);
});

test("revision history saved before the flag replays old name deltas", () => {
  const storage = new MemoryStorage();
  const bus = new WorkspaceBus(storage);
  run(bus, { type: "scene.rename", name: "Arena" });
  run(bus, { type: "scene.new" });
  // Rewrite the saved history the way older versions wrote it: names only, no flag.
  const saved = JSON.parse(storage.getItem(DRAFT_KEY));
  delete saved.defaultName;
  saved.name = "未命名场景";
  for (const row of saved.history.revisions) {
    if (row.initial) { delete row.initial.defaultName; row.initial.name = "星环试验场"; }
    if (row.delta?.name !== undefined) {
      delete row.delta.defaultName;
      if (row.delta.name !== "Arena") row.delta.name = "未命名场景";
    }
  }
  storage.setItem(DRAFT_KEY, JSON.stringify(saved));
  const old = new WorkspaceBus(storage);
  assert.equal(view(old).sceneDefaultName, "untitled");
  run(old, { type: "history.undo" });
  assert.equal(view(old).sceneDefaultName, null);
  assert.equal(view(old).sceneName, "Arena");
  run(old, { type: "history.undo" });
  assert.equal(view(old).sceneDefaultName, "starter");
});

test("an agent rename to the old default text gives the default back", () => {
  const bus = new WorkspaceBus(null);
  run(bus, { type: "scene.rename", name: "未命名场景" });
  assert.equal(view(bus).sceneDefaultName, "untitled");
});

test("asset names made from the old default names", () => {
  assert.ok(isLegacyDefaultSceneName("星环试验场"));
  assert.ok(isLegacyDefaultSceneName("未命名场景 2"));
  assert.ok(!isLegacyDefaultSceneName("未命名关卡舞台"));
  assert.ok(!isLegacyDefaultSceneName("Untitled scene"));
});
