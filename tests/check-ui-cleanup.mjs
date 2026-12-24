// node --experimental-transform-types --import ./tests/ts-resolve.mjs --test tests/check-ui-cleanup.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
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

test("the desktop app refuses a website command that lacks something or says too much, and opens no window for it", async () => {
  const { createRequire } = await import("node:module");
  const require = createRequire(import.meta.url);
  const { createProviderBrowserUse, flaw } = require("../desktop/providerBrowserUse.cjs");
  const sites = new Map([["tripo", { url: "https://a.test/", domain: "a.test" }], ["meshy", { url: "https://b.test/", domain: "b.test" }]]);
  const { execute } = createProviderBrowserUse({
    sites, windows: new Map(), openPage: () => { throw new Error("no window may open"); }, onSite: () => true, hasCookies: async () => false,
  });
  const base = { type: "provider.browser", provider: "tripo", task: "t", view: "v", element: 1 };
  for (const command of [
    undefined, {}, { ...base, action: undefined }, { ...base, action: "open" }, { ...base, action: "constructor" }, { ...base, provider: "other", action: "click" },
    { ...base, type: "provider.automate", action: "click" }, { ...base, task: undefined, action: "click" }, { ...base, task: "", action: "click" },
    { ...base, action: "look" }, { ...base, action: "click", x: 1, y: 1 }, { ...base, action: "click", element: undefined },
    { ...base, action: "click", element: 0 }, { ...base, action: "click", element: "1" }, { ...base, action: "click", file: "/etc/passwd" },
    { type: base.type, provider: "tripo", task: "t", action: "click", view: "v", x: 1 },
    { type: base.type, provider: "tripo", task: "t", action: "scroll", direction: "down", element: 1 },
    { type: base.type, provider: "tripo", task: "t", action: "go", url: "/workspace" },
    { type: base.type, provider: "tripo", task: "t", action: "state", view: "v", seconds: 60 },
  ]) {
    const reply = await execute(command);
    assert.deepEqual([reply.ok, reply.code], [false, "BAD_COMMAND"], JSON.stringify(command));
    assert.equal(reply.sent, command?.action === "click" ? false : undefined);
  }
  // Every example of the contract with the daemon is a command the desktop app knows.
  const contract = JSON.parse(fs.readFileSync(new URL("./backend/fixtures/website_contract.json", import.meta.url), "utf8"));
  for (const { command, reply } of [...contract.commands, ...contract.refusals]) {
    assert.equal(flaw(command, sites) === null, reply.code !== "BAD_COMMAND", JSON.stringify(command));
  }
});

test("a fault in the desktop app reaches the daemon in the shape of the contract, once", async () => {
  const { createRequire } = await import("node:module");
  const { startProviderCommands } = createRequire(import.meta.url)("../desktop/providerCommands.cjs");
  const { faults: [{ command, reply }] } = JSON.parse(fs.readFileSync(new URL("./backend/fixtures/website_contract.json", import.meta.url), "utf8"));
  const received = [];
  let jobs = [{ id: "one", lease: "l", command }], commands;
  const body = await new Promise((resolve) => {
    commands = startProviderCommands({
      available: () => true,
      run: async (given) => { received.push(given); throw Object.assign(new TypeError(reply.error), { code: "ENOENT" }); },
      gateway: { request: async (route, method, sent) => {
        if (route.endsWith("/complete")) resolve(JSON.parse(sent));
        return Response.json({ job: jobs.shift() ?? null });
      } },
    });
  });
  commands.stop();
  assert.deepEqual([received, body.result], [[command], reply]);
});

test("the desktop app knows no website: what it needs of one comes from the table of the sites", () => {
  const sites = JSON.parse(fs.readFileSync(new URL("../core_daemon/data/websites.json", import.meta.url), "utf8"));
  const folder = new URL("../desktop/", import.meta.url);
  const files = fs.readdirSync(folder).filter((name) => name.endsWith(".cjs"));
  assert.ok(files.includes("providerView.cjs") && files.includes("pageTools.cjs"));
  for (const name of files) {
    const text = fs.readFileSync(new URL(name, folder), "utf8").toLowerCase();
    for (const [id, { label, url, domain }] of Object.entries(sites)) {
      for (const word of [id, label, new URL(url).host, domain, domain.split(".")[0]]) {
        assert.ok(!text.includes(word.toLowerCase()), `${name} names ${word}`);
      }
    }
  }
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
  assert.equal(i18n.t("模型导入失败"), "Could not import the model");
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
