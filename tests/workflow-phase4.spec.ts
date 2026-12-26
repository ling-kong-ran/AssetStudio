import { expect, test, type Page, type Route } from "@playwright/test";
import type { InterruptRequest, WorkflowDomain, WorkflowNode, WorkflowRunDetail } from "../src/workflow/types";
import { composer } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";
import { png } from "./fixtures/touchupGlb";

// The review stops of the VFX, motion, sound and scene workshops, as a person meets them. The daemon is a fake; only what
// the page sends back is checked.

const PNG = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64");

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
  id: `${prefix}${String(i).padStart(2, "0")}`, label: `第 ${i + 1} 帧`, imageUrl: `/workflow/runs/r1/files/${prefix}${i}.png`, meta: {},
}));

const STUDIOS: Record<"vfx" | "motion" | "sfx" | "scene" | "ui", Studio> = {
  vfx: {
    tab: "特效工坊", domain: "vfx", node: "confirm",
    stages: [{ id: "design", label: "方案" }, { id: "textures", label: "贴图" }, { id: "confirm", label: "预览与确认" }],
    nodes: [["design", "方案规划", "design"], ["textures", "生成图层贴图", "textures"], ["confirm", "效果确认", "confirm"]],
    request: () => req("vfx", "confirm", "viewport_review", {
      title: "效果确认", summary: "检查时发现 1 处疑点",
      items: [
        { id: "motion", label: "动态预览", imageUrl: "/workflow/runs/r1/files/current.webp" },
        { id: "previous", label: "修改前", imageUrl: "/workflow/runs/r1/files/before.webp" },
        { id: "moments", label: "关键时刻", imageUrl: "/workflow/runs/r1/files/sheet.png" },
      ],
      options: [
        { action: "approve", label: "效果满意，完成", style: "primary" },
        { action: "review", label: "对照参考再改一轮", style: "secondary" },
        { action: "revise", label: "按意见修改", style: "secondary", requiresNote: true },
        { action: "retain", label: "保留草稿，结束本次制作", style: "secondary" },
        { action: "abort", label: "放弃", style: "danger" },
      ],
      data: { effect: fields("shield"), graph: design("shield"), issues: [{ code: "LAYER_UNSEEN", layerId: "foot", what: "图层「底环」在采样的时刻看不见", from: "preview" }], notes: ["选中的部分之外还改了 layers.foot：它盖住了选中的图层"] },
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
    tab: "音效工坊", domain: "sfx", node: "confirm",
    stages: [{ id: "design", label: "设计" }, { id: "listen", label: "试听" }, { id: "deliver", label: "入库" }],
    nodes: [["design", "设计声音", "design"], ["confirm", "试听确认", "listen"], ["deliver", "入库", "deliver"]],
    request: () => req("sfx", "confirm", "audio_review", {
      title: "试听确认", summary: "0.8 秒 · 播放一次 · 1 条检查没通过",
      items: ["1", "2", "3"].map((id, n) => ({
        id, label: `第 ${id} 条`, imageUrl: `/workflow/runs/r1/files/take${id}.png`, status: n === 2 ? "warning" : "pending",
        meta: { audioPath: `takes/${id}.wav`, durationSec: 0.8, loudness: -21.4, issues: n === 2 ? ["结尾突然断掉"] : [] },
      })),
      options: [
        { action: "approve", label: "保留选中的，入库", style: "primary" },
        { action: "review", label: "让模型对照画面再改一轮", style: "secondary" },
        { action: "revise", label: "按意见修改", style: "secondary", requiresNote: true },
        { action: "replan", label: "同一方案换一组随机", style: "secondary", refusesNote: true },
        { action: "abort", label: "放弃", style: "danger" },
      ],
      data: { marks: [{ t: 0.05, name: "撞上" }], notes: [], before: { audioPath: "before.wav", seconds: 1.1 } },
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

STUDIOS.ui = {
  tab: "UI 矢量", domain: "ui", node: "confirm",
  stages: [{ id: "layout", label: "结构" }, { id: "draw", label: "绘制" }, { id: "look", label: "预览与确认" }, { id: "deliver", label: "入库" }],
  nodes: [["layout", "规划界面结构", "layout"], ["draw", "绘制画板", "draw"], ["confirm", "界面确认", "look"], ["deliver", "放进工程", "deliver"]],
  request: () => req("ui", "confirm", "gallery_review", {
    title: "界面确认", summary: "3 个画板 · 1 个没有完成 · 1 个有影响使用的问题",
    items: [
      { id: "tides", label: "潮汐表", imageUrl: "/workflow/runs/r1/files/tides.png", status: "pending", meta: { audit: "检查通过", size: "1920×1080", issues: [],
        views: [{ label: "画面 1920×1080", path: "s/tides.png" }, { label: "全部控件的焦点样子", path: "s/focus.png" }, { label: "画面 1280×800", path: "s/small.png" }] } },
      { id: "locks", label: "船闸", imageUrl: "/workflow/runs/r1/files/locks.png", status: "warning", meta: { audit: "1 处会影响使用：“开闸”被截断了", size: "1920×1080", views: [{ label: "画面 1920×1080", path: "s/locks.png" }],
        issues: [{ what: "“开闸”被截断了", level: "failed", at: ["1280×800", "1920×1080 de"] }, { what: "还缺图片：a harbour at dawn", level: "said" }] } },
      { id: "crew", label: "船员", status: "error", meta: { audit: "没有画出来：模型没有回答", issues: [], views: [] } },
    ],
    options: [
      { action: "approve", label: "放进工程", style: "primary" },
      { action: "revise", label: "按意见修改", style: "secondary", requiresNote: true },
      { action: "review", label: "重画失败的，并让模型再改一轮", style: "secondary" },
      { action: "replan", label: "改结构", style: "secondary", requiresNote: true },
      { action: "abort", label: "放弃", style: "danger" },
    ],
    data: { notes: ["选中的部分之外还改了 tides：两处要对齐"] },
  }),
};

class Daemon {
  run: WorkflowRunDetail;
  calls: Array<{ method: string; path: string; body: any }> = [];
  /** The run comes back to the same stop after that many answers, with these changes to what it asks. */
  rounds: Array<Partial<InterruptRequest>> = [];
  /** What the run is after the last answer, where that is not that it goes on. */
  ends: Partial<WorkflowRunDetail> = {};
  /** Why the next answer is not taken. */
  refuse = "";

  /** `picture`: what every file of the run shows. */
  constructor(private s: Studio, private picture: Buffer) {
    const at = s.nodes.findIndex((n) => n[0] === s.node);
    const nodes: WorkflowNode[] = s.nodes.map(([id, label, stage], i) => ({
      id, label, stage, by: "program", when: ["new", "change", "deliver"], saves: "已保存的结果", redo: "重跑这一步", stops: id === s.node, times: i < at ? 1 : 0,
      status: i < at ? "done" : i === at ? "waiting" : "pending", startedAt: 1, seconds: i < at ? 4 : null, progress: null, canRedo: false, hears: [], exports: false, entries: [],
    }));
    this.run = {
      id: "r1", domain: s.domain, workflow: `${s.domain}.standard`, workflowVersion: 1, workflowLabel: s.tab, fits: true, unfit: null, title: "测试", status: "waiting_human", currentNode: s.node, currentLabel: s.nodes[at][1], assetId: null,
      error: null, createdAt: Date.now() / 1000 - 60, updatedAt: Date.now() / 1000, mode: "key", recoverable: true, restartable: true, pending: 1, passed: null,
      stopping: false, paid: false, ended: false, closed: false, refundUntil: [], touchUp: false, deliveries: [],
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
      return json({ definitions: [{ id: `${this.s.domain}.standard`, version: 1, summary: "", domain: this.s.domain, label: this.s.tab, stages: this.s.stages, keyStops: [this.s.node], everyStops: [this.s.node],
        nodes: this.s.nodes.map(([id, label, stage]) => ({ id, label, stage, by: "program", saves: "", redo: "", when: ["new", "change", "deliver"], canReview: true, skills: [], returnsTo: [], hears: [], exports: false })) }] });
    }
    if (path === "/workflow/defaults") return json({ defaults: { mode: "auto", maxRework: 2, spendCap: {}, workflows: {}, stops: {} } });
    if (path === "/workflow/channels") return json({ channels: { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null, includePaths: false } } });
    if (path === "/workflow/presence") return json({ ok: true });
    if (path === "/workflow/runs" && method === "GET") {
      const r = this.run;
      const mine = url.searchParams.get("domain") === this.s.domain;
      return json({ runs: mine ? [{ id: r.id, domain: r.domain, workflow: r.workflow, workflowVersion: r.workflowVersion, workflowLabel: r.workflowLabel, fits: r.fits, title: r.title, status: r.status, currentNode: r.currentNode, currentLabel: r.currentLabel, assetId: null, error: null, createdAt: r.createdAt, updatedAt: r.updatedAt, mode: r.mode, recoverable: true, restartable: true, pending: r.pending, passed: null }] : [] });
    }
    if (path === "/workflow/runs" && method === "POST") return json({ run: this.run });
    if (path.includes("/files/")) return route.fulfill({ body: this.picture, contentType: "image/png" });
    const m = path.match(/^\/workflow\/runs\/([^/]+)(?:\/(\w+))?$/);
    if (!m) return route.fallback();
    if (!m[2]) return json({ run: this.run });
    if (m[2] === "events") {
      await new Promise((r) => setTimeout(r, 800));
      return json({ events: [], lastSeq: 0 });
    }
    if (m[2] === "resume" && this.refuse) return route.fulfill({ status: 422, json: { detail: this.refuse } });
    if (m[2] === "resume") {
      const next = this.rounds.shift();
      Object.assign(this.run, next ? { interrupts: [{ ...this.s.request(), interruptId: body.interruptId + "~", ...next }] } : { interrupts: [], pending: 0, status: "running", ...this.ends });
    }
    return json({ run: this.run });
  }

  resume() { return [...this.calls].reverse().find((c) => c.path.endsWith("/resume"))?.body; }
}

async function openStudio(page: Page, key: keyof typeof STUDIOS, run: Partial<WorkflowRunDetail> = {}, picture = PNG): Promise<Daemon> {
  const s = STUDIOS[key];
  const d = new Daemon(s, picture);
  Object.assign(d.run, run);
  if (d.run.status === "completed") for (const n of d.run.nodes) Object.assign(n, { status: "done", stops: false });
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  });
  await page.route("**/__studio/api/workflow/**", (r) => d.handle(r));
  await page.goto("/");
  if (key === "scene") await page.getByRole("button", { name: "场景导演台" }).click();
  else await page.getByRole("button", { name: s.tab, exact: true }).click();
  return d;
}

/** The box of the open workshop. */
const box = (page: Page) => page.getByRole("textbox", { name: /AI 指令栏$/ });
const overlay = (page: Page, title: string) => page.getByRole("dialog", { name: title });

for (const key of ["vfx", "motion", "sfx", "scene", "ui"] as const) {
  test(`${STUDIOS[key].tab}：结果等着时，输入框里写的就是对它的意见；不被接受或用不上时字还在；点掉它就能提新的要求`, async ({ page }) => {
    const d = await openStudio(page, key);
    d.rounds = [{ problem: "这里不能再亮了" }, {}];
    d.refuse = "模型现在不在线";
    const row = page.getByRole("group", { name: "这次要做什么" }), state = row.getByRole("status"), { title, options } = STUDIOS[key].request();
    await expect(state).toHaveText("答复", { timeout: 90_000 });
    await expect(row).toContainText(title);
    // Of several things it is said which of them the words are about. The effect is one.
    if (key === "vfx") await expect(row).not.toContainText("说的是");
    else await expect(row).toContainText(`说的是全部 ${STUDIOS[key].request().items.length} 项`);
    await expect(row.getByRole("button", { name: /^不修改它/ })).toHaveCount(0);
    await box(page).fill("整体再亮一些");
    await box(page).press("Enter");
    const refused = page.getByRole("alert").filter({ hasText: "模型现在不在线" });
    await expect(refused).toBeVisible();
    // However far down the person has looked through the pictures.
    for (const pictures of await overlay(page, title).locator(".wf-ov-body").all()) await pictures.evaluate((el) => el.scrollTo(0, el.scrollHeight));
    await expect(refused).toBeInViewport();
    await expect(box(page)).toHaveValue("整体再亮一些");
    const answers = () => d.calls.filter((c) => c.path.endsWith("/resume"));
    expect(answers()).toHaveLength(1);
    d.refuse = "";
    const send = page.getByRole("button", { name: "答复", exact: true });
    await send.click();
    // Taken, and then of no use to the step: it asks again, says why, and the words are there to be corrected.
    await expect(page.getByRole("alert").filter({ hasText: "这里不能再亮了" }).first()).toBeVisible();
    await expect(box(page)).toHaveValue("整体再亮一些");
    expect(d.resume()).toMatchObject({ interruptId: "i1", action: options.find((o) => o.action === "revise")!.action, note: "整体再亮一些" });
    await box(page).fill("边缘再亮一些");
    await send.click();
    await expect(box(page)).toHaveValue("");
    expect(answers()).toHaveLength(3);
    expect(d.resume()).toMatchObject({ interruptId: "i1~", note: "边缘再亮一些" });

    // The next round waits at the same place. Put aside, it still waits while something else is asked for.
    await expect(page.getByText("这里不能再亮了")).toHaveCount(0);
    await expect(state).toHaveText("答复");
    await row.getByRole("button", { name: "不答复它，改为提新的要求" }).click();
    await expect(state).not.toHaveText("答复");
    await expect(row.getByRole("button", { name: `答复「${title}」` })).toBeVisible();
    await box(page).fill("另做一个");
    await box(page).press("Enter");
    await expect.poll(() => d.calls.filter((c) => c.path === "/workflow/runs").map((c) => c.body)).toEqual([expect.objectContaining({ workflow: `${key}.standard`, input: expect.objectContaining({ prompt: "另做一个" }) })]);
    expect(answers()).toHaveLength(3);
  });
}

for (const [key, title, back] of [["ui", "界面确认", "船闸"], ["scene", "看看这 6 个抽样帧", "第 30 帧"], ["motion", "审阅 12 帧姿态", "第 4 帧"]] as const) {
  test(`${STUDIOS[key].tab}：输入框里的话在发送前就写明说的是打回的几项还是全部，收起再打开也不变`, async ({ page }) => {
    const d = await openStudio(page, key), ov = overlay(page, title), row = page.getByRole("group", { name: "这次要做什么" });
    const { items } = STUDIOS[key].request();
    d.rounds = [{}];
    await expect(row).toContainText(`说的是全部 ${items.length} 项`, { timeout: 90_000 });
    await box(page).fill("整体再亮一些");
    await box(page).press("Enter");
    await expect.poll(() => d.resume()).toMatchObject({ interruptId: "i1", action: "revise", note: "整体再亮一些" });
    expect(Object.values(d.resume().itemDecisions as Record<string, { accept: boolean }>).filter((one) => !one.accept)).toEqual([]);

    const n = items.findIndex((item) => item.label === back);
    await ov.getByRole("radio", { name: /打回重做/ }).nth(n).click();
    await expect(row).toContainText("说的是打回的 1 项");
    await ov.getByRole("button", { name: "收起，先看视口" }).click();
    await expect(row).toContainText("说的是打回的 1 项");
    await page.getByRole("button", { name: "打开确认" }).click();
    await expect(ov.getByRole("radio", { name: /打回重做/ }).nth(n)).toBeChecked();
    // What the line says is what is sent, also while the cards are out of sight.
    await ov.getByRole("button", { name: "收起，先看视口" }).click();
    await box(page).fill("往左一点");
    await box(page).press("Enter");
    await expect.poll(() => d.resume()).toMatchObject({ interruptId: "i1~", action: "revise", note: "往左一点", itemDecisions: { [items[n].id]: { accept: false } } });
    expect(d.resume().itemDecisions[items[n].id]).not.toHaveProperty("note");
  });
}

test("场景：看过抽帧再导出，也写明场景包在哪里、和直接导出一样", async ({ page }) => {
  const d = await openStudio(page, "scene");
  d.ends = { status: "completed", passed: true, digest: {
    summary: "祭坛：已导出 godot 场景包", target: "godot", path: "/tmp/altar", open: "/tmp/altar/project.godot", notes: ["雾比这里淡一些"],
    counts: { models: 2, vfx: 1, audio: 3, interfaces: 0, shots: 4 },
  } };
  await overlay(page, "看看这 6 个抽样帧").getByRole("button", { name: "没问题，导出" }).click({ timeout: 90_000 });
  await page.getByRole("tab", { name: "导出" }).click();
  const made = page.locator(".export-result");
  await expect(made).toContainText("/tmp/altar/project.godot", { timeout: 30_000 });
  await expect(made).toContainText("模型 2 · 特效 1 · 音频 3 · 界面 0 · 镜头 4");
  await expect(made).toContainText("雾比这里淡一些");
  await expect(made.getByRole("button", { name: "复制路径" })).toBeVisible();
});

test("音效试听：没有问题的几条先留着，可以多留也可以不要，修改前的能放来比较", async ({ page }) => {
  const d = await openStudio(page, "sfx");
  const ov = overlay(page, "试听确认");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  const take = (n: number) => ov.locator(`[data-item="${n}"]`), keep = (n: number) => take(n).getByRole("button", { name: "留下这条" });
  for (const [n, kept] of [[1, "true"], [2, "true"], [3, "false"]] as const) await expect(keep(n)).toHaveAttribute("aria-pressed", kept);
  await expect(take(3)).toContainText("结尾突然断掉");
  await expect(ov.getByRole("button", { name: "播放「修改前」" })).toBeEnabled();
  await expect(ov).toContainText("撞上");

  const approve = ov.getByRole("button", { name: /^保留选中的，入库/ });
  await keep(1).click();
  await keep(2).click();
  await expect(approve).toBeDisabled();
  await keep(2).click();
  await keep(3).click();
  await expect(approve).toContainText("2");
  await approve.click();
  await expect.poll(() => d.resume()).toMatchObject({ interruptId: "i1", action: "approve", itemDecisions: { 1: { accept: false }, 2: { accept: true }, 3: { accept: true } } });
});

test("音效试听：写了意见就按意见修改，不能同时入库", async ({ page }) => {
  const d = await openStudio(page, "sfx");
  const ov = overlay(page, "试听确认");
  const revise = ov.getByRole("button", { name: "按意见修改" });
  await expect(revise).toBeDisabled({ timeout: 90_000 });
  await box(page).fill("再脆一点，尾音短一些");
  await expect(ov.getByRole("button", { name: /^保留选中的，入库/ })).toBeDisabled();
  await revise.click();
  await expect.poll(() => d.resume()).toMatchObject({ action: "revise", note: "再脆一点，尾音短一些" });
});

test("音效试听：换一组随机用不上文字，写好的意见留在输入框里", async ({ page }) => {
  const d = await openStudio(page, "sfx");
  const another = overlay(page, "试听确认").getByRole("button", { name: "同一方案换一组随机" });
  await expect(another).toBeEnabled({ timeout: 90_000 });
  await box(page).fill("尾音短一些");
  await another.click();
  await expect.poll(() => d.resume()).toEqual({ interruptId: "i1", action: "replan", itemDecisions: { 1: { accept: true }, 2: { accept: true }, 3: { accept: false } } });
  await expect(box(page)).toHaveValue("尾音短一些");
});

test("音效试听：批注写在哪一条就跟着哪一条发出去，不用再写意见；要求独立重设计时不能同时入库", async ({ page }) => {
  const usual = STUDIOS.sfx.request;
  STUDIOS.sfx.request = () => {
    const asked = usual();
    return { ...asked, items: asked.items.map((it) => ({ ...it, meta: { ...it.meta, sha256: it.id.repeat(64) } })), data: { ...asked.data, requested: 3 } };
  };
  try {
    const d = await openStudio(page, "sfx");
    const ov = overlay(page, "试听确认"), take = ov.locator('[data-item="2"]');
    const revise = ov.getByRole("button", { name: "按意见修改" }), approve = ov.getByRole("button", { name: /^保留选中的，入库/ });
    await expect(revise).toBeDisabled({ timeout: 90_000 });
    await take.getByText("听感批注", { exact: true }).click();
    // Where it is says nothing yet about what is wrong there.
    await take.getByRole("spinbutton", { name: /^开始/ }).fill("0.4");
    await expect(revise).toBeDisabled();
    await take.getByRole("textbox", { name: "第 2 条 的修改意见" }).fill("尾巴太长");
    await expect(revise).toBeEnabled();
    const redesign = ov.getByRole("checkbox", { name: "独立重设计" });
    await redesign.check();
    await expect(approve).toBeDisabled();
    for (const other of ["让模型对照画面再改一轮", "同一方案换一组随机"]) await expect(ov.getByRole("button", { name: other })).toBeDisabled();
    await redesign.uncheck();
    await expect(approve).toBeEnabled();
    await revise.click();
    await expect.poll(() => d.resume()).toEqual({
      interruptId: "i1", action: "revise", itemDecisions: { 1: { accept: true }, 2: { accept: true }, 3: { accept: false } },
      formValues: { listening: { 2: { start: 0.4, end: 0.8, note: "尾巴太长", reject: false, sha256: "2".repeat(64) } } },
    });
  } finally {
    STUDIOS.sfx.request = usual;
  }
});

test("特效确认：检查图和疑点列在确认条里，写了意见才能按意见修改", async ({ page }) => {
  const d = await openStudio(page, "vfx");
  const evidence = page.locator(".wf-evidence");
  await expect(evidence).toBeVisible({ timeout: 90_000 });
  await expect(evidence.getByRole("button")).toHaveCount(3);
  await expect(evidence.getByRole("listitem")).toHaveText([/图层「底环」在采样的时刻看不见/, /选中的部分之外还改了 layers.foot/]);
  await evidence.getByRole("button", { name: "放大 关键时刻" }).click();
  await expect(page.getByRole("dialog", { name: "关键时刻" })).toBeVisible();
  await page.keyboard.press("Escape");
  const revise = page.getByRole("button", { name: "按意见修改" });
  await expect(revise).toBeDisabled();
  await composer(page).fill("底环再亮一些");
  await revise.click();
  await expect.poll(() => d.resume()).toMatchObject({ action: "revise", note: "底环再亮一些" });
});

test("特效确认：检查图很多时一张不少，问题文字不被挤掉；长图可以按原始大小看", async ({ page }) => {
  const usual = STUDIOS.vfx.request;
  STUDIOS.vfx.request = () => {
    const asked = usual();
    return { ...asked, items: Array.from({ length: 8 }, (_, i) => ({ id: `p${i}`, label: `检查图 ${i + 1}`, imageUrl: `/workflow/runs/r1/files/p${i}.png` })) as InterruptRequest["items"] };
  };
  try {
    await openStudio(page, "vfx", {}, png(1200, undefined, 2400)); // sheets far larger than the window
    const evidence = page.locator(".wf-evidence");
    await expect(evidence.getByRole("button")).toHaveCount(8, { timeout: 90_000 });
    await expect(evidence.getByRole("button", { name: "放大 检查图 8" })).toBeInViewport({ ratio: 1 });
    await expect(evidence.getByText("图层「底环」在采样的时刻看不见")).toBeInViewport({ ratio: 1 });
    await evidence.getByRole("button", { name: "放大 检查图 8" }).click();
    const dialog = page.getByRole("dialog", { name: "检查图 8" });
    const picture = dialog.locator("figure img");
    const height = async () => (await picture.boundingBox())!.height;
    await expect.poll(async () => { const now = await height(); return now > 300 && now < 600; }).toBe(true);
    await dialog.getByRole("button", { name: "放大 检查图 8" }).click();
    await expect.poll(height).toBe(2400);
    await dialog.getByRole("button", { name: "放大 检查图 8" }).click();
    await expect.poll(height).toBeLessThan(600);
  } finally {
    STUDIOS.vfx.request = usual;
  }
});

test("特效确认：对照参考再改一轮和直接通过都不用写意见，写了意见就只能按意见修改", async ({ page }) => {
  const d = await openStudio(page, "vfx");
  d.rounds = [{}];
  const again = page.getByRole("button", { name: "对照参考再改一轮" });
  await expect(again).toBeEnabled({ timeout: 90_000 });
  await composer(page).fill("底环再亮一些");
  await expect(again).toBeDisabled();
  await composer(page).fill("");
  await again.click();
  await expect.poll(() => d.resume()).toMatchObject({ interruptId: "i1", action: "review" });
  expect(d.resume().note).toBeFalsy();
  // The next round stops at the same place.
  await page.getByRole("button", { name: "效果满意，完成" }).click();
  await expect.poll(() => d.resume()).toMatchObject({ interruptId: "i1~", action: "approve" });
  expect(d.resume().note).toBeFalsy();
});

// The VFX and scene workshops give the workflow layer no onAsset; a finished run that made an asset once blanked the
// whole page ("onAsset is not a function") as soon as the workshop opened.
for (const key of ["vfx", "scene"] as const) {
  test(`${key === "vfx" ? "特效工坊" : "场景导演台"}：上次跑完并产出资产的工作流不会让页面崩掉`, async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await openStudio(page, key, { status: "completed", assetId: "asset-done", interrupts: [], pending: 0 });
    await page.getByRole("list", { name: "工作流进度" }).locator(".wf-step").first().click({ timeout: 90_000 });
    await expect(page.getByRole("dialog", { name: STUDIOS[key].stages[0].label })).toBeVisible();
    expect(errors).toEqual([]);
  });
}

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

test("试听确认：声音的图和它的按钮一起看得见，不超过面板", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await openStudio(page, "sfx");
  const ov = overlay(page, "试听确认");
  await expect(ov.locator(".wf-card img").first()).toBeVisible({ timeout: 90_000 });
  for (const part of [".wf-keep", ".wf-sheet"]) {
    await expect.poll(async () => {
      const [inner, at] = [(await ov.locator(".wf-ov-body").boundingBox())!, (await ov.locator(part).first().boundingBox())!];
      return at.y >= inner.y - 1 && at.y + at.height <= inner.y + inner.height + 1;
    }).toBe(true);
  }
});

test("动作审阅：小窗口里每一帧的图和按钮一起看得见，也能在大窗口里打回", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  await openStudio(page, "motion");
  const ov = overlay(page, "审阅 12 帧姿态");
  await expect(ov.locator(".wf-card img")).toHaveCount(12, { timeout: 90_000 });
  for (const part of [".wf-sheet", ".wf-verdict"]) {
    await expect.poll(async () => {
      const [inner, at] = [(await ov.locator(".wf-ov-body").boundingBox())!, (await ov.locator(part).first().boundingBox())!];
      return at.y >= inner.y - 1 && at.y + at.height <= inner.y + inner.height + 1;
    }).toBe(true);
  }
  await ov.getByRole("button", { name: "在大窗口里看" }).click();
  await ov.getByRole("radio", { name: /打回重做/ }).nth(3).click();
  await ov.getByLabel("第 4 帧 的修改意见").fill("左脚陷进地面");
  await ov.getByRole("button", { name: "关闭大窗口" }).click();
  await expect(ov.getByLabel("第 4 帧 的修改意见")).toHaveValue("左脚陷进地面");
});

test("界面确认：一张画板可以逐个尺寸看，检查出的问题写在旁边；只打回一张", async ({ page }) => {
  const d = await openStudio(page, "ui");
  const ov = overlay(page, "界面确认");
  await expect(ov).toBeVisible({ timeout: 90_000 });
  await expect(ov.locator(".wf-card")).toHaveCount(3);
  await expect(ov.getByText("选中的部分之外还改了 tides：两处要对齐")).toBeVisible();
  await expect(ov.locator(".wf-card").nth(1)).toContainText("“开闸”被截断了");
  await expect(ov.locator(".wf-card").nth(2)).toContainText("没有画出来：模型没有回答");
  await expect(ov.locator(".wf-card").nth(2)).toContainText("没有预览图");
  await expect(ov.locator(".wf-card").getByRole("radio", { checked: true })).toHaveText(["合格", "合格", "跳过"]);
  // The one that says no size stands in line with the others.
  const tops = await ov.locator(".wf-sheet").evaluateAll((all) => all.map((one) => Math.round(one.getBoundingClientRect().top)));
  expect(new Set(tops).size).toBe(1);

  await ov.getByRole("button", { name: "放大 潮汐表" }).click();
  let large = page.getByRole("dialog", { name: "潮汐表" });
  await expect(large.getByRole("group", { name: "画面" }).getByRole("button")).toHaveCount(3);
  await large.getByRole("button", { name: "画面 1280×800" }).click();
  await expect(large.getByRole("img", { name: "潮汐表 画面 1280×800" })).toBeVisible();
  await page.keyboard.press("Escape");
  await ov.getByRole("button", { name: "放大 船闸" }).click();
  large = page.getByRole("dialog", { name: "船闸" });
  await expect(large.getByRole("list", { name: "检查结果" }).getByRole("listitem")).toHaveText([/“开闸”被截断了\s*1280×800\s*1920×1080 de/, /还缺图片/]);
  await page.keyboard.press("Escape");

  await ov.getByRole("radio", { name: /打回重做/ }).nth(1).click();
  await ov.getByLabel("船闸 的修改意见").fill("按钮放宽，字要完整");
  await ov.getByRole("button", { name: /^按意见修改/ }).click();
  await expect.poll(() => d.resume()).toMatchObject({
    action: "revise", itemDecisions: { tides: { accept: true }, locks: { accept: false, note: "按钮放宽，字要完整" }, crew: { accept: true } },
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

test("通过时用不上的话留在输入框里，不会跟着消失", async ({ page }) => {
  const d = await openStudio(page, "ui");
  await expect(overlay(page, "界面确认")).toBeVisible({ timeout: 90_000 });
  await box(page).fill("再做一个设置页");
  await overlay(page, "界面确认").getByRole("button", { name: STUDIOS.ui.request().options.find((o) => o.action === "approve")!.label }).click();
  await expect.poll(() => d.resume()).toMatchObject({ action: "approve" });
  expect(d.resume()).not.toHaveProperty("note");
  await expect(box(page)).toHaveValue("再做一个设置页");
});
