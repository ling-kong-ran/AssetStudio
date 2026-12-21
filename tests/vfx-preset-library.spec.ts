import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { design, fields } from "./fixtures/vfxDesigns";

// The workshop side of a cloud VFX preset (src/vfxPresets.ts, src/useStudio.ts, src/commandBus.ts): the library list from
// the daemon, fetching a design, and placing it so that the scene item carries the design. The daemon is mocked, unless
// E2E_DAEMON_URL and E2E_DAEMON_TOKEN point at a real one (a client daemon signed in to a local cloud): then the routes
// are forwarded to it and E2E_PRESET names the preset and E2E_EXPECT a JSON file with the design it must deliver.

const daemon = process.env.E2E_DAEMON_URL;

function preset(slug: string, state: string, extra: Record<string, unknown> = {}) {
  const f = fields("shield");
  return {
    id: slug, assetId: "vfx." + slug, name: "中文名", description: "说明", i18n: { en: { name: "Name", description: "About" } },
    kind: f.kind, color: f.color, category: f.category, tags: f.tags, loop: true, frames: 60, volumes: [],
    tier: "free", price: 0, yourPrice: 0, planFree: false, thumb: true, access: "granted", state, ...extra,
  };
}

async function serve(page: Page, delivered: unknown) {
  await page.route("**/volume-preset-test", (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><html></html>" }),
  );
  await page.route("**/__studio/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (daemon) {
      const body = request.postDataBuffer();
      const res = await fetch(daemon + url.pathname.replace("/__studio/api", "") + url.search, {
        method: request.method(),
        headers: { Authorization: "Bearer " + process.env.E2E_DAEMON_TOKEN, "Content-Type": "application/json" },
        ...(body ? { body } : {}),
      });
      return route.fulfill({ status: res.status, contentType: res.headers.get("content-type") ?? "application/json", body: Buffer.from(await res.arrayBuffer()) });
    }
    const path = url.pathname.replace("/__studio/api", "");
    if (path === "/production/vfx/presets")
      return route.fulfill({
        json: {
          presets: [preset("free_shield", "download"), preset("paid_shield", "locked", { tier: "credits", price: 10, yourPrice: 10, access: "credits" })],
          store: { loggedIn: true, online: true, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1 },
        },
      });
    if (path === "/production/vfx/presets/free_shield/design")
      return route.fulfill({ json: { preset: preset("free_shield", "ready"), graph: delivered } });
    if (path.startsWith("/production/vfx/presets/"))
      return route.fulfill({ status: 403, json: { detail: "这个预设需要 10 点解锁", code: "NOT_ENTITLED", price: 10 } });
    return route.fulfill({ status: 404, json: { detail: "mock" } });
  });
}

test("库按云端目录列出预设，取到设计后放进场景：实例带着设计，保存重开仍是这份设计", async ({ page }) => {
  const expected = process.env.E2E_EXPECT ? JSON.parse(readFileSync(process.env.E2E_EXPECT, "utf8")) : design("shield");
  const slug = process.env.E2E_PRESET ?? "free_shield";
  await serve(page, expected);
  await page.goto("/volume-preset-test");
  const result = await page.evaluate(async (slug) => {
    const { loadPresetDesign, presetFields } = await import("/src/vfxPresets.ts");
    const { apiJson } = await import("/src/coreApi.ts");
    const { WorkspaceBus } = await import("/src/commandBus.ts");
    const list = await apiJson<{ presets: Array<{ id: string; state: string; access?: string; price?: number }>; store?: { loggedIn: boolean } }>(
      "/production/vfx/presets",
    );
    const refused: string[] = [];
    for (const p of list.presets)
      if (p.state === "locked")
        await loadPresetDesign(p.id).catch((e: { code?: string }) => refused.push(String(e.code)));
    const storage = new Map<string, string>();
    const memory = { getItem: (k: string) => storage.get(k) ?? null, setItem: (k: string, v: string) => void storage.set(k, v) };
    const bus = new WorkspaceBus(memory as never);
    const found = await loadPresetDesign(slug);
    const added = bus.dispatchCommand({
      type: "item.add", assetId: found.preset.assetId, vfx: found.graph, preset: presetFields(found.preset),
    } as never);
    const placed = bus.readWorkspace().items;
    const reopened = new WorkspaceBus(memory as never).readWorkspace().items;
    return {
      list: list.presets.map((p) => [p.id, p.state, p.access, p.price]), refused, ok: added.ok, empty: placed.length,
      item: placed[0] && { assetId: placed[0].assetId, kind: placed[0].kind, color: placed[0].color, vfx: placed[0].vfx },
      reopened: reopened[0] && { assetId: reopened[0].assetId, vfx: reopened[0].vfx },
    };
  }, slug);
  expect(result.ok).toBe(true);
  expect(result.empty).toBe(1);
  expect(result.item!.assetId).toBe("vfx." + slug);
  expect(result.item!.vfx).toEqual(expected);
  expect(result.reopened!.vfx).toEqual(expected);
  expect(result.list.length).toBeGreaterThan(0);
  if (!daemon) {
    expect(result.list).toEqual([["free_shield", "download", "granted", 0], ["paid_shield", "locked", "credits", 10]]);
    expect(result.refused).toEqual(["NOT_ENTITLED"]);
  }
  if (daemon) console.log(JSON.stringify(result.list), JSON.stringify(result.refused));
});


test("付费预设按引用到达应用：设计由应用用自己的会话取，取不到的在场景里标出原因", async ({ page }) => {
  test.skip(Boolean(daemon), "mocked daemon only");
  const delivered = design("shield");
  await serve(page, delivered);
  await page.goto("/volume-preset-test");
  const result = await page.evaluate(async () => {
    const { withPresetDesigns } = await import("/src/vfxPresets.ts");
    const byReference = { type: "item.add", assetId: "vfx.free_shield", originPreset: "vfx.free_shield", preset: { name: "n" }, x: 1 };
    const added = (await withPresetDesigns(byReference)) as { vfx?: unknown; x?: number; originPreset?: string };
    const own = { type: "item.add", assetId: "fx-own", vfx: { version: 1, layers: [] }, preset: { name: "own" } };
    const kept = await withPresetDesigns(own);
    let refused = "";
    await withPresetDesigns({ ...byReference, originPreset: "vfx.paid_shield" }).catch((e: { code?: string }) => (refused = String(e.code)));
    const loaded = (await withPresetDesigns({
      type: "scene.load", name: "s",
      scene: { name: "s", items: [
        { id: "a", assetId: "vfx.free_shield", originPreset: "vfx.free_shield" },
        { id: "b", assetId: "vfx.paid_shield", originPreset: "vfx.paid_shield" },
        { id: "c", assetId: "fx-own", vfx: { version: 1, layers: [] } },
        { id: "d", assetId: "vfx.paid_shield", originPreset: "vfx.paid_shield", vfx: null, unavailable: { code: "ONLINE_REQUIRED", detail: "x", assetId: "vfx.paid_shield" } },
      ] },
    })) as { scene: { items: Array<Record<string, unknown>> } };
    return { added, kept, refused, items: loaded.scene.items };
  });
  expect(result.added.vfx).toEqual(delivered);
  expect(result.added.x).toBe(1);
  expect(result.kept).toEqual({ type: "item.add", assetId: "fx-own", vfx: { version: 1, layers: [] }, preset: { name: "own" } });
  expect(result.refused).toBe("NOT_ENTITLED");
  const [a, b, c, d] = result.items;
  expect(a.vfx).toEqual(delivered);
  expect(b.vfx).toBeNull();
  expect(b.unavailable).toMatchObject({ code: "NOT_ENTITLED", assetId: "vfx.paid_shield", price: 10 });
  expect(c.vfx).toEqual({ version: 1, layers: [] });
  expect(d.unavailable).toMatchObject({ code: "ONLINE_REQUIRED" });
});
