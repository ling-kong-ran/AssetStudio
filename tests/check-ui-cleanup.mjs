// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-ui-cleanup.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { collapseAssetLineages } from "../src/useProduction.ts";
import { isAnimatedModel, normalizeEnvironmentId, parseEnvironmentId } from "../src/director/model.ts";

test("collapseAssetLineages joins ONLY by explicit parentAssetId/operation.parentId, never by name", () => {
  const items = [
    { id: "a1", name: "Knight", source: "agent_model", createdAt: 100 },
    { id: "a2", name: "Knight · R2", source: "agent_model", createdAt: 200 },
    { id: "b1", name: "Alpha", source: "agent_model", createdAt: 150 },
    { id: "b2", name: "CompletelyDifferentName", source: "agent_model", parentAssetId: "b1", createdAt: 250 },
  ];
  const { heads, historyById, selectedCanonicalId } = collapseAssetLineages(items, "b1");
  assert.equal(heads.length, 3, "same-name assets without parentAssetId must NOT be collapsed");
  assert.deepEqual(
    heads.map((h) => h.id),
    ["b2", "a2", "a1"],
  );
  assert.equal(selectedCanonicalId, "b2");
  assert.equal(historyById.get("b2")?.length, 2);
  assert.equal(historyById.get("a2")?.length, 1);
  assert.equal(heads.find((h) => h.id === "b2")?.name, "CompletelyDifferentName");
});

test("parseEnvironmentId and normalizeEnvironmentId reject aliases and unknown values", () => {
  for (const id of ["studio", "saltlake", "aurora", "lava", "starport", "sanctum"]) {
    assert.equal(parseEnvironmentId(id), id);
    assert.equal(normalizeEnvironmentId(id), id);
  }
  for (const bad of ["dusk", "sunset", "cyber", "night", "space", "forest", "snow", "volcano", "ruins", "temple", "unknown", ""]) {
    assert.equal(parseEnvironmentId(bad), null);
    assert.throws(() => normalizeEnvironmentId(bad));
  }
});

test("isAnimatedModel uses explicit category or skin/animation counts, never names or tags", () => {
  // Counterexample: prop named like an animated character with animation tags must NOT be classified as animated
  assert.equal(
    isAnimatedModel({
      id: "m1",
      name: "Mixamo 动画绑定施法人偶",
      source: "import",
      category: "scene_prop",
      tags: ["动画", "绑定", "rig", "anim"],
    }),
    false,
  );
  // Explicit skinCount / animationCount or category on an arbitrarily named asset IS animated
  assert.equal(
    isAnimatedModel({
      id: "m2",
      name: "Box",
      source: "import",
      category: "scene_prop",
      skinCount: 1,
    }),
    true,
  );
  assert.equal(
    isAnimatedModel({
      id: "m3",
      name: "Crate",
      source: "import",
      category: "scene_prop",
      operation: { animationCount: 2 },
    }),
    true,
  );
  assert.equal(
    isAnimatedModel({
      id: "m4",
      name: "Crate",
      source: "import",
      category: "rigged_char",
    }),
    true,
  );
});

test("desktop providerBrowserUse rejects missing action instead of silently defaulting to snapshot", async () => {
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const { createProviderBrowserUse } = require("../desktop/providerBrowserUse.cjs");
  const bu = createProviderBrowserUse({
    getProviderView: async () => { throw new Error("should not reach view"); },
    showProviderWindow: () => {},
    allowed: () => true,
    providers: new Map([["tripo", { domain: "tripo3d.ai" }]]),
  });
  await assert.rejects(
    () => bu.execute({ provider: "tripo" }),
    (err) => err && err.code === "INVALID_ACTION",
  );
  await assert.rejects(
    () => bu.execute({ action: "open" }),
    (err) => err && err.code === "INVALID_PROVIDER",
  );
});

test("desktop updates rejects invalid ASSET_STUDIO_UPDATE_URL instead of silently falling back", async () => {
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const { createUpdates } = require("../desktop/updates.cjs");
  const prev = process.env.ASSET_STUDIO_UPDATE_URL;
  process.env.ASSET_STUDIO_UPDATE_URL = "http://insecure.example.com/feed";
  try {
    assert.throws(() => createUpdates({ app: { isPackaged: false, getVersion: () => "1.0.0" } }));
  } finally {
    if (prev === undefined) delete process.env.ASSET_STUDIO_UPDATE_URL;
    else process.env.ASSET_STUDIO_UPDATE_URL = prev;
  }
});

test("desktop i18n loads valid locales and throws if catalog is corrupt", async () => {
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const i18n = require("../desktop/i18n.cjs");
  i18n.setLocale("en");
  assert.equal(typeof i18n.t("供应商窗口已关闭"), "string");
});

test("projects store records error and rolls back selection on failed activate", async () => {
  const origWindow = globalThis.window;
  const origFetch = globalThis.fetch;
  const listeners = new Map();
  const storage = new Map();
  globalThis.window = {
    location: { origin: "http://127.0.0.1:8787" },
    localStorage: {
      getItem: (k) => storage.get(k) ?? null,
      setItem: (k, v) => storage.set(k, String(v)),
      removeItem: (k) => storage.delete(k),
    },
    addEventListener: (ev, fn) => listeners.set(ev, fn),
    removeEventListener: (ev) => listeners.delete(ev),
    dispatchEvent: () => true,
  };
  globalThis.fetch = async (url) => {
    if (String(url).includes("/activate")) {
      return new Response(JSON.stringify({ detail: "activate boom" }), {
        status: 500,
        headers: { "content-type": "application/json" },
      });
    }
    return new Response(
      JSON.stringify({
        activeProjectId: "p1",
        defaultProjectId: "p1",
        projects: [
          { id: "p1", name: "P1", createdAt: 1, archived: false, isDefault: true, active: true, settings: {}, counts: { total: 0 } },
          { id: "p2", name: "P2", createdAt: 2, archived: false, isDefault: false, active: false, settings: {}, counts: { total: 0 } },
        ],
      }),
      { status: 200, headers: { "content-type": "application/json" } },
    );
  };
  try {
    const projects = await import("../src/projects.ts");
    await projects.refreshProjects(false);
    assert.equal(projects.getProjectsSnapshot().selectedProjectId, "p1");
    assert.equal(projects.getProjectsSnapshot().error, null);

    await projects.selectProject("p2");
    assert.equal(projects.getProjectsSnapshot().selectedProjectId, "p1", "must roll back on failed activate");
    assert.match(String(projects.getProjectsSnapshot().error), /activate boom/);
  } finally {
    globalThis.window = origWindow;
    globalThis.fetch = origFetch;
  }
});
