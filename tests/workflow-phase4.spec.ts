import { expect, test, type Page, type Route } from "@playwright/test";
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import type { EditOp, InterruptRequest, WorkflowDomain, WorkflowNode, WorkflowRunDetail } from "../src/workflow/types";
import { png, touchupGlb } from "./fixtures/touchupGlb";
import { openDesign, openWorkshop } from "./fixtures/vfxWorkshop";

// The review stops of the VFX, motion, sound and scene workshops, as a person meets them, and the shape and bend tools
// of the hand touch-up. The daemon is a fake; only what the page sends back is checked.

test.describe.configure({ timeout: 180_000 });

const SHOTS = process.env.P4_SHOTS ?? "";
const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");

/** A real picture, so the screenshots show something where the daemon would send a frame. */
function swatch(hue: number): Buffer {
  const [r, g, b] = hslToRgb(hue / 360, 0.4, 0.32);
  const [r2, g2, b2] = hslToRgb(hue / 360, 0.6, 0.62);
  return png(160, (x, y) => (Math.hypot(x - 80, y - 80) < 38 ? [r2, g2, b2] : [r, g, b]));
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const f = (n: number) => { const k = (n + h * 12) % 12; return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [Math.round(f(0) * 255), Math.round(f(8) * 255), Math.round(f(4) * 255)];
}

interface Studio {
  tab: string;
  domain: WorkflowDomain;
  node: string;
  stages: Array<{ id: string; label: string }>;
  nodes: Array<[string, string, string]>;
  request: () => InterruptRequest;
}

function req(domain: WorkflowDomain, nodeId: string, kind: InterruptRequest["kind"], extra: Partial<InterruptRequest>): InterruptRequest {
  return {
    interruptId: "i1", runId: "r1", domain, nodeId, kind, title: "", summary: "", items: [], assetId: null,
    options: [], createdAt: 1, expiresAt: null, data: {}, ...extra,
  };
}

const frames = (n: number, prefix: string) => Array.from({ length: n }, (_, i) => ({
  id: `${prefix}${String(i).padStart(2, "0")}`, label: `第 ${i + 1} 帧`, imageUrl: `/workflow/runs/r1/files/${prefix}${i}.svg`, meta: {},
}));

const STUDIOS: Record<"vfx" | "motion" | "sfx" | "scene", Studio> = {
  vfx: {
    tab: "特效工坊", domain: "vfx", node: "confirm",
    stages: [{ id: "design", label: "方案" }, { id: "textures", label: "贴图" }, { id: "confirm", label: "确认" }],
    nodes: [["design", "方案规划", "design"], ["textures", "生成图层贴图", "textures"], ["confirm", "效果确认", "confirm"]],
    request: () => req("vfx", "confirm", "viewport_review", {
      title: "效果确认", summary: "四项评分 形 8 / 色 7 / 动 7 / 气 8",
      items: [
        { id: "motion", label: "动态预览", imageUrl: "/workflow/runs/r1/files/current.webp", status: "pending" },
        { id: "before", label: "修改前", imageUrl: "/workflow/runs/r1/files/before.webp", status: "pending" },
        { id: "contact-sheet", label: "三视角接触图", imageUrl: "/workflow/runs/r1/files/sheet.svg", status: "pending" },
        { id: "l1", label: "冰晶碎片", status: "pending", editableFields: { size: 1.2, opacity: 0.8, spin: 0.3, speed: 1, count: 24 } },
        { id: "l2", label: "寒气", status: "warning", editableFields: { size: 2, opacity: 0.5, speed: 0.6,
          start: 4, end: 52, heat: 0.23, height: 0.35 }, meta: { ranges: { start: [0,58], end: [2,60], heat: [.09,.48], height: [0,2.2] } } },
      ],
      options: [
        { action: "approve", label: "效果满意，烘焙", style: "primary" },
        { action: "revise", label: "按意见或调整的参数重做", style: "secondary" },
        { action: "abort", label: "放弃", style: "danger" },
      ],
      data: { color: "#7fd0ff" },
    }),
  },
  motion: {
    tab: "动作工坊", domain: "motion", node: "audit",
    stages: [{ id: "retarget", label: "绑骨" }, { id: "audit", label: "审阅" }, { id: "pack", label: "入库" }],
    nodes: [["retarget", "自动绑骨", "retarget"], ["audit", "穿模与脚步审阅", "audit"], ["pack", "多片段入库", "pack"]],
    request: () => req("motion", "audit", "gallery_review", {
      title: "审阅 12 帧姿态", summary: "看看有没有穿模或脚步打滑。",
      items: frames(12, "f"),
      options: [
        { action: "revise", label: "按批注修正", style: "primary", requiresNote: true },
        { action: "approve", label: "全部通过，入库", style: "primary" },
      ],
      data: { fields: [{ id: "fix", label: "修正方式", type: "segment", value: "feet", options: [{ id: "feet", label: "脚步" }, { id: "body", label: "身体" }] }] },
    }),
  },
  sfx: {
    tab: "音效工坊", domain: "sfx", node: "audition",
    stages: [{ id: "design", label: "设计" }, { id: "audition", label: "试听" }, { id: "master", label: "母带" }],
    nodes: [["design", "声类分层设计", "design"], ["audition", "试听挑版", "audition"], ["master", "母带导出", "master"]],
    request: () => req("sfx", "audition", "audio_review", {
      title: "挑一个听着最好的", summary: "3 个版本，评分仅供参考。",
      items: ["v1", "v2", "v3"].map((id, n) => ({
        id, label: `版本 ${n + 1}`, meta: { audioPath: `variants/${id}.wav`, scores: { usable: [6, 8.5, 4][n], failureCount: [0, 0, 2][n], gatePass: n !== 2, meetsBar: n !== 2 } },
      })),
      options: [
        { action: "revise", label: "按说明重做", style: "secondary" },
        { action: "approve", label: "就用这个，做母带", style: "primary" },
      ],
    }),
  },
  scene: {
    tab: "导演台", domain: "scene", node: "review",
    stages: [{ id: "compose", label: "摆放" }, { id: "frames", label: "抽帧" }, { id: "review", label: "批注" }, { id: "export", label: "导出" }],
    nodes: [["compose", "资产摆放", "compose"], ["frames", "抽帧渲染", "frames"], ["review", "抽帧批注修改", "review"], ["export", "导出场景包", "export"]],
    request: () => req("scene", "review", "gallery_review", {
      title: "看看这 6 个抽样帧", summary: "有问题的帧写一句话。",
      items: frames(6, "s").map((f, n) => ({ ...f, id: `frame-${n * 30}`, label: `第 ${n * 30} 帧` })),
      options: [
        { action: "revise", label: "按批注修改", style: "primary", requiresNote: true },
        { action: "approve", label: "没问题，导出", style: "primary" },
      ],
    }),
  },
};

class Daemon {
  run: WorkflowRunDetail;
  calls: Array<{ method: string; path: string; body: any }> = [];

  constructor(private s: Studio) {
    const at = s.nodes.findIndex((n) => n[0] === s.node);
    const nodes: WorkflowNode[] = s.nodes.map(([id, label, stage], i) => ({
      id, label, stage, by: "program", saves: "已保存的结果", redo: "重跑这一步", stops: id === s.node, times: i < at ? 1 : 0,
      status: i < at ? "done" : i === at ? "waiting" : "pending", startedAt: 1, seconds: i < at ? 4 : null, progress: null,
    }));
    this.run = {
      id: "r1", domain: s.domain, title: "测试", status: "waiting_human", currentNode: s.node, currentLabel: s.nodes[at][1], assetId: null,
      error: null, createdAt: Date.now() / 1000 - 60, updatedAt: Date.now() / 1000, mode: "key", recoverable: true, pending: 1, passed: null,
      input: {}, stages: s.stages, nodes, children: [], interrupts: [s.request()], history: [], doubts: [], spent: {},
      policy: { mode: "key", stops: {}, maxRework: 2, spendCap: {} }, digest: null, lastSeq: 0,
    } as WorkflowRunDetail;
  }

  async handle(route: Route) {
    const req_ = route.request();
    const url = new URL(req_.url());
    const path = url.pathname.replace("/__studio/api", "");
    const method = req_.method();
    let body: any = null;
    try { body = req_.postDataJSON(); } catch { body = null; }
    if (method !== "GET") this.calls.push({ method, path, body });
    const json = (j: unknown) => route.fulfill({ json: j as object });
    if (path === "/workflow/definitions") {
      return json({ definitions: [{ domain: this.s.domain, label: this.s.tab, stages: this.s.stages, keyStops: [this.s.node], everyStops: [this.s.node],
        nodes: this.s.nodes.map(([id, label, stage]) => ({ id, label, stage, by: "program", saves: "", redo: "", returnsTo: [] })) }] });
    }
    if (path === "/workflow/defaults") return json({ defaults: { mode: "auto", maxRework: 2, spendCap: {}, domains: {} } });
    if (path === "/workflow/channels") return json({ channels: { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null, includePaths: false } } });
    if (path === "/workflow/presence") return json({ ok: true });
    if (path === "/workflow/runs" && method === "GET") {
      const r = this.run;
      const mine = url.searchParams.get("domain") === this.s.domain;
      return json({ runs: mine ? [{ id: r.id, domain: r.domain, title: r.title, status: r.status, currentNode: r.currentNode, currentLabel: r.currentLabel, assetId: null, error: null, createdAt: r.createdAt, updatedAt: r.updatedAt, mode: r.mode, recoverable: true, pending: r.pending, passed: null }] : [] });
    }
    if (path === "/workflow/runs" && method === "POST") return json({ run: this.run });
    if (path.includes("/files/")) {
      return path.endsWith(".svg") ? route.fulfill({ body: swatch(path.length * 37 % 360), contentType: "image/png" }) : route.fulfill({ body: PNG, contentType: "image/png" });
    }
    const m = path.match(/^\/workflow\/runs\/([^/]+)(?:\/(\w+))?$/);
    if (!m) return route.fallback();
    if (!m[2]) return json({ run: this.run });
    if (m[2] === "events") {
      await new Promise((r) => setTimeout(r, 800));
      return json({ events: [], lastSeq: 0 });
    }
    if (m[2] === "resume") { this.run.interrupts = []; this.run.pending = 0; this.run.status = "running"; }
    return json({ run: this.run });
  }

  resume() { return [...this.calls].reverse().find((c) => c.path.endsWith("/resume"))?.body; }
}

async function openStudio(page: Page, key: keyof typeof STUDIOS, theme: "dark" | "light" = "dark"): Promise<Daemon> {
  const s = STUDIOS[key];
  const d = new Daemon(s);
  await page.addInitScript((th) => {
    localStorage.setItem("asset-studio.theme", th);
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  }, theme);
  await page.route("**/__studio/api/workflow/**", (r) => d.handle(r));
  await page.goto("/");
  if (key === "scene") await page.getByRole("button", { name: "场景导演台" }).click();
  else await page.getByRole("button", { name: s.tab, exact: true }).click();
  return d;
}

const shot = async (page: Page, name: string) => { if (SHOTS) { mkdirSync(SHOTS, { recursive: true }); await page.screenshot({ path: join(SHOTS, name + ".png") }); } };

const overlay = (page: Page, title: string) => page.getByRole("dialog", { name: title });

test("音效试听：没选之前不能通过，选一个再通过会带上选择", async ({ page }) => {
  const d = await openStudio(page, "sfx");
  const ov = overlay(page, "挑一个听着最好的");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.locator("audio")).toHaveCount(3);
  await expect(ov.locator(".wf-scores").nth(1)).toContainText("听感评分8.5 / 10");
  await expect(ov.locator(".wf-scores").nth(2)).toContainText("检查问题2");
  const approve = ov.getByRole("button", { name: "就用这个，做母带" });
  await expect(approve).toBeDisabled();
  await ov.getByRole("button", { name: "选这个" }).nth(1).click();
  await expect(ov.getByRole("button", { name: "已选这个" })).toHaveCount(1);
  await expect(approve).toBeEnabled();
  await approve.click();
  await expect.poll(() => d.resume()).toMatchObject({
    interruptId: "i1", action: "approve",
    itemDecisions: { v1: { accept: false }, v2: { accept: true, pick: true }, v3: { accept: false } },
  });
  expect(d.resume().itemDecisions.v1.pick).toBeUndefined();
});

test("音效试听：一个都不满意，写一句话就能重做", async ({ page }) => {
  const d = await openStudio(page, "sfx");
  const ov = overlay(page, "挑一个听着最好的");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.getByRole("button", { name: "按说明重做" })).toHaveCount(0);
  await ov.getByLabel("补充说明").fill("再脆一点，尾音短一些");
  await ov.getByRole("button", { name: "按说明重做" }).click();
  await expect.poll(() => d.resume()).toMatchObject({ action: "revise", note: "再脆一点，尾音短一些" });
  expect(Object.values(d.resume().itemDecisions as Record<string, { pick?: boolean }>).some((x) => x.pick)).toBe(false);
});

test("特效确认：改图层参数和颜色，重做时只带改过的", async ({ page }) => {
  const d = await openStudio(page, "vfx");
  const ov = overlay(page, "效果确认");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.locator(".wf-layers-sheet img")).toBeVisible();
  await expect(ov.locator(".wf-layer")).toHaveCount(2);
  await ov.getByLabel("冰晶碎片 大小").fill("2.5");
  await ov.getByLabel("寒气 不透明度").fill("0.9");
  await ov.getByLabel("整体颜色").fill("#ff8800");
  await ov.getByRole("button", { name: "更新预览" }).click();
  await expect.poll(() => d.resume()).toMatchObject({
    action: "revise", formValues: { layers: { l1: { size: 2.5 }, l2: { opacity: 0.9 } }, color: "#ff8800" },
  });
  expect(d.resume().formValues.layers.l1.opacity).toBeUndefined();
});

// The VFX and scene workshops give the workflow layer no onAsset; a finished run that made an asset once blanked the
// whole page ("onAsset is not a function") as soon as the workshop opened.
for (const key of ["vfx", "scene"] as const) {
  test(`${key === "vfx" ? "特效工坊" : "场景导演台"}：上次跑完并产出资产的工作流不会让页面崩掉`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    const s = STUDIOS[key];
    const d = new Daemon(s);
    Object.assign(d.run, { status: "completed", assetId: "asset-done", interrupts: [], pending: 0 });
    d.run.nodes = d.run.nodes.map((n) => ({ ...n, status: "done", stops: false }));
    await page.addInitScript(() => {
      localStorage.setItem("assetstudio.locale", "zh-CN");
      sessionStorage.removeItem("asset-studio.workflow.dismissed");
    });
    await page.route("**/__studio/api/workflow/**", (r) => d.handle(r));
    await page.goto("/");
    if (key === "scene") await page.getByRole("button", { name: "场景导演台" }).click();
    else await page.getByRole("button", { name: s.tab, exact: true }).click();
    await expect.poll(() => d.calls.length + (errors.length ? 1000 : 0), { timeout: 60_000 }).toBeGreaterThan(0);
    await page.waitForTimeout(3000);
    expect(errors).toEqual([]);
    await expect(page.locator("body *")).not.toHaveCount(0);
    expect(await page.locator("body *").count()).toBeGreaterThan(50);
  });
}

// A new effect is made by the user's coding agent (tests/vfx-product.spec.ts); the workflow takes an effect over only
// when asked, with the design as it is, so it starts at the layer check instead of planning again.
test("特效工坊：审核后烘焙把选中的特效原样交给工作流", async ({ page }) => {
  const d = new Daemon(STUDIOS.vfx);
  d.run = { ...d.run, status: "completed", interrupts: [], pending: 0 } as WorkflowRunDetail;
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.route("**/__studio/api/workflow/**", (r) => d.handle(r));
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await page.getByRole("button", { name: "审核后烘焙" }).click();
  await expect.poll(() => d.calls.find((c) => c.method === "POST" && c.path === "/workflow/runs")?.body).toMatchObject({
    domain: "vfx", input: { prompt: "测试护盾", name: "测试护盾", kind: expect.any(String), graph: { design: expect.anything() } },
  });
});

test("特效确认：切换版本只读，修改时间和比例复用图层素材", async ({ page }) => {
  const d = await openStudio(page, "vfx");
  const ov = overlay(page, "效果确认");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  const views = ov.getByRole("group", { name: "预览视角" });
  await views.getByRole("button", { name: "修改前" }).click();
  await expect(ov.locator(".wf-layers-sheet img")).toHaveAttribute("alt", "修改前");
  await views.getByRole("button", { name: "动态预览" }).click();
  expect(d.resume()).toBeUndefined();
  await ov.locator('[data-item="l2"] summary').click();
  const update = ov.getByRole("button", { name: "更新预览" });
  const end = ov.getByLabel("寒气 结束帧");
  await expect(end).toHaveValue("51");
  await end.fill("4");
  await expect(update).toBeDisabled();
  await end.fill("51");
  await expect(ov.getByRole("button", { name: "效果满意，烘焙" })).toBeVisible();
  await ov.getByLabel("寒气 余热时长").fill("81");
  await expect(update).toBeDisabled();
  await ov.getByLabel("寒气 余热时长").fill("16");
  await end.fill("38");
  await expect(update).toBeEnabled();
  await update.click();
  await expect.poll(() => d.resume()?.formValues).toEqual({ layers: { l2: { end: 39, heat: .16 } } });
});

test("特效确认：什么都不改直接通过", async ({ page }) => {
  const d = await openStudio(page, "vfx");
  const ov = overlay(page, "效果确认");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await ov.getByRole("button", { name: "效果满意，烘焙" }).click();
  await expect.poll(() => d.resume()).toMatchObject({ action: "approve" });
  expect(d.resume().formValues).toBeUndefined();
});

test("动作审阅：12 帧，打回一帧写批注，附带修正方式", async ({ page }) => {
  const d = await openStudio(page, "motion");
  const ov = overlay(page, "审阅 12 帧姿态");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.locator(".wf-card")).toHaveCount(12);
  await ov.getByRole("radio", { name: /打回重做/ }).nth(3).click();
  await ov.getByLabel("第 4 帧 的修改意见").fill("左脚陷进地面");
  await ov.getByRole("button", { name: /按批注修正/ }).click();
  await expect.poll(() => d.resume()).toMatchObject({
    action: "revise", itemDecisions: { f03: { accept: false, note: "左脚陷进地面" }, f00: { accept: true } }, formValues: { fix: "feet" },
  });
});

test("场景抽帧：给一帧写批注", async ({ page }) => {
  const d = await openStudio(page, "scene");
  const ov = overlay(page, "看看这 6 个抽样帧");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.locator(".wf-card")).toHaveCount(6);
  await ov.getByRole("radio", { name: /打回重做/ }).nth(2).click();
  await ov.getByLabel("第 60 帧 的修改意见").fill("灯光太暗");
  await ov.getByRole("button", { name: /按批注修改/ }).click();
  await expect.poll(() => d.resume()).toMatchObject({
    action: "revise", itemDecisions: { "frame-60": { accept: false, note: "灯光太暗" }, "frame-0": { accept: true } },
  });
});

for (const theme of ["dark", "light"] as const) {
  test(`各工坊的确认页截图（${theme}）`, async ({ page }) => {
    test.skip(!SHOTS, "set P4_SHOTS to take screenshots");
    for (const key of ["sfx", "vfx", "motion", "scene"] as const) {
      const p = await page.context().newPage();
      await openStudio(p, key, theme);
      await expect(p.getByRole("dialog")).toBeVisible({ timeout: 90_000 });
      if (key === "sfx") await p.getByRole("button", { name: "选这个" }).nth(1).click();
      await p.waitForTimeout(600);
      await shot(p, `${key}-stop-${theme}`);
      await p.close();
    }
  });
}

/* ---------- shape and bend ---------- */

interface Edits { edits: EditOp[]; saves: number }

const EDGES = [
  { id: "e1", part: "base", center: [0, 0.5, 0], points: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, 0.5, 0.5]], recommended: "bevel" },
  { id: "e2", part: "base", center: [0, 0, 0.5], points: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5]], recommended: "sharp" },
];
const JOINTS = [
  { joint: "elbow", flagged: true, worst: 3.4, worstAngle: 120, limit: 2.4 },
  { joint: "knee", flagged: false, worst: 1.6, worstAngle: 90, limit: 2.4 },
];
const FIXES = [
  { id: "wide", label: "更宽地抹开", stretch: 2.1, recommended: false, previewDataUrl: `data:image/png;base64,${swatch(200).toString("base64")}` },
  { id: "follow", label: "整块跟着一边走", stretch: 1.3, recommended: true, previewDataUrl: `data:image/png;base64,${swatch(30).toString("base64")}` },
];

async function openTouchUp(page: Page, opts: { skin: boolean; theme?: "dark" | "light" }): Promise<Edits> {
  const fake: Edits = { edits: [], saves: 0 };
  await page.addInitScript((th) => {
    localStorage.setItem("asset-studio.theme", th);
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  }, opts.theme ?? "dark");
  const glb = touchupGlb(256);
  await page.route("**/__studio/api/workflow/**", (r) => r.fulfill({ json: { runs: [], definitions: [] } }));
  await page.route("**/__studio/api/assets/hp/file", (r) => r.fulfill({ body: glb, contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/hp/joints", (r) => r.fulfill({ json: { joints: [] } }));
  await page.route("**/__studio/api/assets/hp/edits/inspect/edges**", (r) => r.fulfill({ json: { edges: EDGES } }));
  await page.route("**/__studio/api/assets/hp/edits/inspect/bend", (r) => r.fulfill({ json: { joints: opts.skin ? JOINTS : [] } }));
  await page.route("**/__studio/api/assets/hp/edits/inspect/bend/fixes", (r) => r.fulfill({ json: { fixes: FIXES } }));
  await page.route("**/__studio/api/assets/hp/edits", async (r) => {
    if (r.request().method() === "PUT") { fake.edits = JSON.parse(r.request().postData() ?? "{}").edits; fake.saves++; }
    await r.fulfill({ json: { edits: fake.edits, rerunFrom: null } });
  });
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [{ id: "hp", name: "Tower", source: "agent" }] } }));
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".ms-root")).toBeVisible({ timeout: 90_000 });
  await page.getByRole("button", { name: "微调", exact: true }).click({ timeout: 60_000 });
  await expect(page.locator(".tu-3d canvas")).toBeVisible({ timeout: 90_000 });
  await page.waitForFunction(() => Boolean((window as never as { __touchup?: unknown }).__touchup), undefined, { timeout: 60_000 });
  return fake;
}

const tool = (page: Page, name: string) => page.getByRole("tab", { name, exact: true }).click();
const ops = (page: Page) => page.evaluate(() => window.__touchup!.ops());

async function clickModel(page: Page, name: string) {
  const at = await page.evaluate((n) => {
    const v = window.__touchup!.viewer;
    const part = v.parts.find((p) => p.name === n)!;
    part.node.updateWorldMatrix(true, true);
    const bb = part.meshes[0].geometry.boundingBox ?? (part.meshes[0].geometry.computeBoundingBox(), part.meshes[0].geometry.boundingBox!);
    const box = bb.clone().applyMatrix4(part.meshes[0].matrixWorld);
    const p = box.getCenter(box.min.clone());
    p.z = box.max.z - 0.001;
    return v.project(p);
  }, name);
  await page.mouse.click(at.x, at.y);
}

test("形状：点一处、选方式和力度，记下后得到区域记录", async ({ page }) => {
  const fake = await openTouchUp(page, { skin: false });
  await tool(page, "形状");
  await expect(page.getByText("先在模型上点一下，选出要改的地方。")).toBeVisible();
  await clickModel(page, "base");
  await expect(page.getByText(/点「应用」之后才能看到新形状/)).toBeVisible();
  await page.getByRole("button", { name: "加粗", exact: true }).click();
  await page.getByLabel("力度").fill("0.8");
  await page.getByLabel("范围").fill("0.25");
  await page.getByRole("button", { name: "记下这处修改" }).click();
  const [op] = await ops(page);
  expect(op).toMatchObject({ tool: "shape", enabled: true, target: { part: "base" }, params: { mode: "thicken", amount: 0.8 } });
  expect(op.target.region!.center).toHaveLength(3);
  expect(op.target.region!.radius).toBeGreaterThan(0.05);
  await expect.poll(() => fake.edits.length).toBe(1);
  // Undo takes the record back out.
  await page.getByRole("button", { name: "撤销" }).click();
  expect(await ops(page)).toHaveLength(0);
});

test("棱角：亮线可选，推荐的样式预先选中，改成别的再记下", async ({ page }) => {
  await openTouchUp(page, { skin: false });
  await tool(page, "形状");
  await page.getByRole("button", { name: "棱角", exact: true }).click();
  await clickModel(page, "base");
  await expect.poll(() => page.evaluate(() => window.__touchup!.viewer.selected)).toBe("base");
  await expect(page.getByText("点一条亮线，选出要改的棱角。")).toBeVisible();
  const at = await page.evaluate(() => window.__touchup!.viewer.edgeAt("e1"));
  expect(at).not.toBeNull();
  await page.mouse.click(at!.x, at!.y);
  await expect(page.getByRole("button", { name: /小倒角/ })).toHaveAttribute("aria-pressed", "true");
  await expect(page.getByRole("button", { name: /小倒角/ })).toContainText("推荐");
  await page.getByRole("button", { name: "锋利", exact: true }).click();
  await page.getByRole("button", { name: "记下这处修改" }).click();
  const [op] = await ops(page);
  expect(op).toMatchObject({ tool: "shape", target: { part: "base" }, params: { mode: "edge", edge: "e1", style: "sharp" } });
  // The same edge again changes its record instead of adding one.
  await page.getByRole("button", { name: "圆滑", exact: true }).click();
  await page.getByRole("button", { name: "记下这处修改" }).click();
  const all = await ops(page);
  expect(all).toHaveLength(1);
  expect(all[0].params.style).toBe("round");
});

test("弯曲：没有骨架的模型不显示这个工具", async ({ page }) => {
  await openTouchUp(page, { skin: false });
  await expect(page.getByRole("tab", { name: "形状", exact: true })).toBeVisible();
  await expect(page.getByRole("tab", { name: "弯曲", exact: true })).toHaveCount(0);
});

test("弯曲：红色关节给出办法，选推荐、调程度、两侧一起改", async ({ page }) => {
  const fake = await openTouchUp(page, { skin: true });
  await tool(page, "弯曲");
  const elbow = page.getByRole("button", { name: /elbow/ });
  await expect(elbow).toHaveClass(/is-bad/);
  await expect(page.getByRole("button", { name: /knee/ })).not.toHaveClass(/is-bad/);
  await elbow.click();
  const fixes = page.getByRole("list", { name: "修复办法" });
  await expect(fixes.locator("img")).toHaveCount(2);
  await expect(fixes.getByRole("button", { name: /整块跟着一边走/ })).toHaveAttribute("aria-pressed", "true");
  await page.getByLabel("修的程度").fill("0.6");
  await page.getByRole("button", { name: "另一侧也改" }).click();
  await page.getByRole("button", { name: "记下这处修改" }).click();
  const [op] = await ops(page);
  expect(op).toMatchObject({ tool: "bend", enabled: true, target: { joint: "elbow" }, params: { fix: "follow", amount: 0.6, mirror: true } });
  await expect.poll(() => fake.edits.length).toBe(1);
  // Another way for the same joint replaces the record.
  await fixes.getByRole("button", { name: /更宽地抹开/ }).click();
  await page.getByRole("button", { name: "记下这处修改" }).click();
  const all = await ops(page);
  expect(all).toHaveLength(1);
  expect(all[0].params.fix).toBe("wide");
});

for (const theme of ["dark", "light"] as const) {
  test(`形状和弯曲截图（${theme}）`, async ({ page }) => {
    test.skip(!SHOTS, "set P4_SHOTS to take screenshots");
    await openTouchUp(page, { skin: true, theme });
    await tool(page, "形状");
    await clickModel(page, "base");
    await page.waitForTimeout(500);
    await shot(page, `shape-region-${theme}`);
    await page.getByRole("button", { name: "棱角", exact: true }).click();
    const at = await page.evaluate(() => window.__touchup!.viewer.edgeAt("e1"));
    if (at) await page.mouse.click(at.x, at.y);
    await page.waitForTimeout(500);
    await shot(page, `shape-edge-${theme}`);
    await tool(page, "弯曲");
    await page.getByRole("button", { name: /elbow/ }).click();
    await expect(page.getByRole("list", { name: "修复办法" }).locator("img")).toHaveCount(2);
    await page.waitForTimeout(400);
    await shot(page, `bend-${theme}`);
  });
}
