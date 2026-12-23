import { expect as baseExpect, test, type Page } from "@playwright/test";
import { deflateSync } from "node:zlib";
import { presetRow, servePresets, type State } from "./presets";
import { design, fields, type DesignName } from "./vfxDesigns";

// What every browser spec of the VFX workshop does first. The app opens on the 3D model workshop; the VFX workshop is a
// separately loaded chunk (the first visit is slow on a cold dev server), so the waits here are for conditions, with a
// generous limit instead of the default one.

export const SLOW = 60_000;

/** `expect` with room for a busy machine. The browser draws WebGL in software and the page stands still meanwhile: with the
 *  eight cores at twice their load, reading one value from it took 17 s and one click 28 s. */
export const expect = baseExpect.configure({ timeout: SLOW });

/** Switches to one of the places of the app. The navigation is redrawn while the app loads (the language file, the lazy
 *  workshop), so this clicks until it took. */
async function openPlace(page: Page, name: string) {
  test.info().setTimeout(Math.max(test.info().timeout, SLOW * 5));
  const nav = page.getByRole("button", { name, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
  }).toPass({ timeout: SLOW * 2 });
}

/** Switches to the director, and opens the app first when it is not open yet. */
export async function openDirector(page: Page) {
  if (page.url() === "about:blank") await page.goto("/");
  await openPlace(page, "场景导演台");
  await expect(page.locator(".dr.sd .timeline")).toBeVisible({ timeout: SLOW * 2 });
}

/** Opens the app and switches to the VFX workshop (nav entry: text 特效, accessible name 特效工坊). */
export async function openWorkshop(page: Page) {
  await page.goto("/");
  await openPlace(page, "特效工坊");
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

export interface CataloguePreset {
  slug: string;
  name: string;
  state: State;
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
 * Serves the finished effects the way the daemon does (docs/PRESET_DELIVERY.md): the list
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
    return presetRow("vfx", p.slug, p.name, p.state, {
      i18n: { en: { name: p.name, description: "About" } },
      color: f.color, category: f.category, tags: p.tags ?? f.tags,
      phases: [{ id: "hold", frames: 60, loop: true }], markers: [], points: [],
      tier, price: p.price ?? 0, thumb: true, unlocked: Boolean(p.unlocked),
      ...(p.access ? { access: p.access } : {}),
    });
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
  await servePresets(page, () => ({ rows: { vfx: state.presets.map(item) }, signedIn, online: signedIn ? online : null }));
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
    if (!found) return route.fulfill({ status: 404, json: { detail: "unknown preset", code: "PRESET_NOT_FOUND" } });
    found.state = "download";
    return route.fulfill({ json: { ok: true, preset: item(found) } });
  });
  return state;
}

// ---- the workshop agent (the default way to ask for an effect) -------------------------------------------------

/**
 * Stands in for the user's coding agent behind `/production/agent-cli/turn`: the turn stays running until the test
 * calls `finish`. `asked` holds what the workshop sent, in order.
 */
export async function serveAgent(page: Page) {
  const asked: Array<Record<string, unknown>> = [];
  let outcome: "completed" | "failed" | undefined;
  const turn = (status: "running" | "completed" | "failed", prompt: string) => ({
    id: "turn-test", status, scope: "vfx", cli: "test-agent", label: "测试 Agent", prompt,
    startedAt: 1, updatedAt: 2, finishedAt: status === "running" ? null : 3, elapsedSec: 2,
    events: [{ seq: 1, ts: 1, kind: "message", text: status === "running" ? "正在设计图层" : "已放入场景" }],
    reply: status === "completed" ? "已放入场景：青色传送门" : "", toolLogs: [], assetId: null, createdNewAsset: false,
    error: status === "failed" ? "测试 Agent 没有响应" : null, canRetry: status === "failed",
  });
  await page.route("**/__studio/api/production/agent-cli/turns?*", (route) => route.fulfill({ json: { ok: true, turns: [] } }));
  await page.route("**/__studio/api/production/agent-cli/turn", (route) => {
    const body = route.request().postDataJSON() as Record<string, unknown>;
    asked.push(body);
    outcome = undefined;
    return route.fulfill({ json: { ok: true, turn: turn("running", String(body.prompt)) } });
  });
  await page.route("**/__studio/api/production/agent-cli/turns/turn-test", (route) =>
    route.fulfill({ json: { ok: true, turn: turn(outcome ?? "running", String(asked.at(-1)?.prompt ?? "")) } }),
  );
  return {
    asked,
    finish(result: "completed" | "failed") {
      outcome = result;
    },
  };
}
