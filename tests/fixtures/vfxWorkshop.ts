import { expect as baseExpect, type Page } from "@playwright/test";
import { deflateSync } from "node:zlib";
import { design, fields, type DesignName } from "./vfxDesigns";

// What every browser spec of the VFX workshop does first. The app opens on the 3D model workshop; the VFX workshop is a
// separately loaded chunk (the first visit is slow on a cold dev server), so the waits here are for conditions, with a
// generous limit instead of the default one.

export const SLOW = 60_000;

/** `expect` with room for a busy machine: the browser draws WebGL in software and the workshop is a lazily loaded chunk. */
export const expect = baseExpect.configure({ timeout: 15_000 });

/** Opens the app and switches to the VFX workshop (nav entry: text 特效, accessible name 特效工坊). */
export async function openWorkshop(page: Page) {
  await page.goto("/");
  const nav = page.getByRole("button", { name: "特效工坊", exact: true });
  // The navigation is redrawn while the app loads (the language file, the lazy workshop): click until it took.
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
  }).toPass({ timeout: SLOW * 2 });
  await expect(page.getByRole("heading", { name: "特效预览" })).toBeVisible({ timeout: SLOW });
  await expect(composer(page)).toBeVisible({ timeout: SLOW });
}

/** The agent bar under the preview: the one place an effect is asked for. */
export const composer = (page: Page) => page.getByRole("textbox", { name: "特效 AI 指令栏" });

/** Runs one workspace command the way the daemon's MCP tools do (`/commands`) and returns its result. */
export async function runCommand(page: Page, command: Record<string, unknown>) {
  const job = await page.evaluate(async (command) => {
    const headers = { "Content-Type": "application/json", "X-Studio-Client": "workspace" };
    const id = "cmd-" + Math.random().toString(36).slice(2);
    await fetch("/__studio/api/commands", { method: "POST", headers, body: JSON.stringify({ id, command }) });
    for (let i = 0; i < 300; i++) {
      await new Promise((r) => setTimeout(r, 200));
      const job = await (await fetch("/__studio/api/commands/" + id, { headers })).json();
      if (job.status === "succeeded" || job.status === "failed") return job;
    }
    return null;
  }, command);
  expect(job?.status, JSON.stringify(job)).toBe("succeeded");
  return job.result as { data: Record<string, string> };
}

/** Opens a synthetic design (tests/fixtures/vfx) as a user does: from a source file. */
export async function openDesign(page: Page, name: DesignName, title?: string) {
  const f = fields(name);
  const reply = page.waitForResponse("**/production/vfx/source", { timeout: SLOW });
  await page.locator(".asset-library-heading input[type=file]").setInputFiles({
    name: "source.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify({ name: title ?? f.name, color: f.color, category: f.category, tags: f.tags, graph: design(name) })),
  });
  expect((await reply).status()).toBe(200);
}

// ---- the cloud catalogue, served by the test --------------------------------------------------------------------

/** A plain RGB picture (the daemon serves a preset's public thumbnail as a PNG). */
export function png(width: number, height: number, [r, g, b]: [number, number, number]): Buffer {
  const rows = Buffer.alloc((width * 3 + 1) * height);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const at = y * (width * 3 + 1) + 1 + x * 3;
      rows[at] = Math.min(255, r + x);
      rows[at + 1] = Math.min(255, g + y);
      rows[at + 2] = b;
    }
  const table = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (bytes: Buffer) => {
    let c = 0xffffffff;
    for (const byte of bytes) c = table[(c ^ byte) & 255] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type: string, data: Buffer) => {
    const length = Buffer.alloc(4);
    length.writeUInt32BE(data.length);
    const body = Buffer.concat([Buffer.from(type), data]);
    const sum = Buffer.alloc(4);
    sum.writeUInt32BE(crc(body));
    return Buffer.concat([length, body, sum]);
  };
  const head = Buffer.alloc(13);
  head.writeUInt32BE(width, 0);
  head.writeUInt32BE(height, 4);
  head[8] = 8;
  head[9] = 2;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", head),
    chunk("IDAT", deflateSync(rows)),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

export type PresetState = "ready" | "download" | "locked" | "offline" | "login" | "expired" | "online_required";
export interface CataloguePreset {
  slug: string;
  name: string;
  state: PresetState;
  tier?: "free" | "plan" | "credits";
  price?: number;
  /** The licence the account holds (the daemon's `access`); by default what the state and tier imply. */
  access?: "granted" | "plan" | "credits";
  /** The account paid for it before (a credit preset that stays usable while the commercial licence lasts). */
  unlocked?: boolean;
  tags?: string[];
}

export interface Catalogue {
  presets: CataloguePreset[];
  /** Bodies of the unlock requests, in order. */
  unlocks: Array<{ assetId: string; body: unknown }>;
  /** Slugs whose design was asked for, in order. */
  designs: string[];
}

/**
 * Serves `/production/vfx/presets[...]` the way the daemon's cloud catalogue does (docs/PRESET_DELIVERY.md): the list
 * with what each preset is for this account, the thumbnails, the design (refused with the preset store's codes when
 * the account cannot use it) and the credit unlock, which makes the preset usable. Page requests only; nothing here
 * touches a real account.
 */
export async function serveCatalogue(
  page: Page,
  { signedIn, online = true, presets }: { signedIn: boolean; online?: boolean; presets: CataloguePreset[] },
): Promise<Catalogue> {
  const state: Catalogue = { presets: presets.map((p) => ({ ...p })), unlocks: [], designs: [] };
  const item = (p: CataloguePreset) => {
    const f = fields("shield");
    const tier = p.tier ?? "free";
    const open = p.state === "ready" || p.state === "download";
    return {
      id: p.slug, assetId: "vfx." + p.slug, name: p.name, description: "说明：" + p.name,
      i18n: { en: { name: p.name, description: "About" } },
      color: f.color, category: f.category, tags: p.tags ?? f.tags,
      phases: [{ id: "hold", frames: 60, loop: true }], markers: [],
      tier, price: p.price ?? 0, yourPrice: p.price ?? 0, planFree: false, thumb: true,
      access: p.access ?? (open ? "granted" : tier === "plan" ? "plan" : tier === "credits" ? "credits" : "granted"),
      state: p.state,
      ...(p.unlocked ? { unlocked: true } : {}),
    };
  };
  await page.route("**/__studio/api/production/commercial/status", (route) =>
    route.fulfill({
      json: {
        account: signedIn
          ? { signedIn: true, accountId: "acc_test", userId: "acc_test", username: "tester", displayName: "tester" }
          : { signedIn: false },
        plan: signedIn ? "commercial" : "free",
        commercial: signedIn,
        credits: signedIn ? 100 : 0,
      },
    }),
  );
  await page.route("**/__studio/api/production/vfx/presets", (route) =>
    route.fulfill({
      json: {
        presets: state.presets.map(item),
        store: { loggedIn: signedIn, online: signedIn ? online : null, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1 },
      },
    }),
  );
  await page.route("**/__studio/api/production/presets/*/thumbnail", (route) =>
    route.fulfill({ contentType: "image/png", body: png(96, 96, [40, 80, 120]) }),
  );
  await page.route(/\/__studio\/api\/production\/vfx\/presets\/([^/]+)\/preview$/, (route) => {
    const slug = /presets\/([^/]+)\/preview/.exec(route.request().url())![1];
    state.designs.push(slug);
    const found = state.presets.find((p) => p.slug === slug);
    if (!found) return route.fulfill({ status: 404, json: { detail: "unknown preset" } });
    if (found.state === "offline") return route.fulfill({ status: 409, json: { detail: "offline", code: "OFFLINE_NOT_CACHED" } });
    const previewOnly = found.state === "login" || found.state === "locked" || found.state === "expired";
    return route.fulfill({
      json: {
        preset: { ...item(found), state: previewOnly ? found.state : "ready" },
        graph: design("shield"),
        previewOnly,
      },
    });
  });
  await page.route(/\/__studio\/api\/production\/vfx\/presets\/([^/]+)\/design$/, (route) => {
    const slug = /presets\/([^/]+)\/design/.exec(route.request().url())![1];
    state.designs.push(slug);
    const found = state.presets.find((p) => p.slug === slug);
    if (!found) return route.fulfill({ status: 404, json: { detail: "unknown preset" } });
    if (found.state === "login") return route.fulfill({ status: 401, json: { detail: "login", code: "AUTH_REQUIRED" } });
    if (found.state === "offline") return route.fulfill({ status: 409, json: { detail: "offline", code: "OFFLINE_NOT_CACHED" } });
    if (found.state === "locked")
      return route.fulfill({ status: 403, json: { detail: "没有权限", code: "NOT_ENTITLED", price: found.price ?? 0 } });
    return route.fulfill({ json: { preset: { ...item(found), state: "ready" }, graph: design("shield") } });
  });
  await page.route("**/__studio/api/production/presets/*/unlock", (route) => {
    const assetId = /presets\/([^/]+)\/unlock/.exec(route.request().url())![1];
    state.unlocks.push({ assetId, body: route.request().postDataJSON() });
    const found = state.presets.find((p) => "vfx." + p.slug === assetId);
    if (found) found.state = "download";
    return route.fulfill({ json: { ok: true } });
  });
  return state;
}

// ---- runs started from the input box ----------------------------------------------------------------------------

export interface StartedRun { workflow: string; title?: string; input: Record<string, unknown> }

/**
 * Stands in for the runs of the effect workshop: one started from the box goes on until the test calls `finish`.
 * `started` holds what the box sent, in order. Nothing reaches the daemon, which would start the real agent CLI of
 * whoever runs the tests.
 */
export async function serveRuns(page: Page) {
  const started: StartedRun[] = [];
  const runs: Array<Record<string, unknown> & { id: string }> = [];
  let seq = 0;
  await page.route(/\/__studio\/api\/workflow\/runs(\/.*|\?.*)?$/, async (route) => {
    const req = route.request();
    const [, id, what] = /\/workflow\/runs(?:\/([^/?]+))?(?:\/([^/?]+))?/.exec(req.url())!;
    if (!id && req.method() === "POST") {
      const body = req.postDataJSON() as StartedRun;
      started.push(body);
      const now = Date.now() / 1000;
      const run = {
        id: "run-test-" + started.length, domain: body.workflow.split(".")[0], workflow: body.workflow, workflowVersion: 1,
        workflowLabel: "测试工作流", fits: true, title: body.title ?? "", status: "running", currentNode: "make", currentLabel: "Agent 制作",
        assetId: null, error: null, createdAt: now, updatedAt: now, mode: "auto", recoverable: false, pending: 0, passed: null,
        input: body.input, stages: [{ id: "make", label: "制作" }],
        nodes: [{ id: "make", label: "Agent 制作", stage: "make", by: "ai", saves: "", redo: "", stops: false, status: "running", startedAt: 1, seconds: null, times: 0, progress: null }],
        children: [], interrupts: [], history: [], doubts: [], spent: {}, policy: { mode: "auto", stops: {}, maxRework: 2, spendCap: {} }, digest: null, lastSeq: seq,
      };
      runs.unshift(run);
      return route.fulfill({ json: { run } });
    }
    if (!id) return route.fulfill({ json: { runs } });
    const run = runs.find((r) => r.id === id);
    if (!run) return route.fulfill({ status: 404, json: { detail: "none" } });
    if (what === "events") {
      const after = Number(new URL(req.url()).searchParams.get("after"));
      for (let i = 0; i < 20 && seq <= after; i++) await new Promise((r) => setTimeout(r, 50));
      return route.fulfill({ json: { events: seq > after ? [{ seq, kind: "log", node_id: "make", payload: { text: "测试" }, ts: Date.now() / 1000 }] : [], lastSeq: seq } });
    }
    return route.fulfill({ json: { run } });
  });
  return {
    started,
    /** The newest run ends: with what it made, or with why it failed. */
    finish(end: { digest: Record<string, unknown> } | { error: string }) {
      seq += 1;
      Object.assign(runs[0], "error" in end
        ? { status: "failed", error: end.error, recoverable: true, lastSeq: seq }
        : { status: "completed", passed: end.digest.passed, digest: end.digest, lastSeq: seq });
    },
  };
}
