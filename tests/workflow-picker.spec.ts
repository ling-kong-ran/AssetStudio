import { expect, test, type Page, type Route } from "@playwright/test";
import { presetRow, servePresets, type Row } from "./fixtures/presets";
import { boxesGlb } from "./fixtures/touchupGlb";

// A workshop can have several workflows. Its box and its make buttons let the person pick one, start that one by its
// id, and show nothing to pick while there is only one. The daemon's list is answered here; everything else is the app.

const SLOW = 90_000;

interface Def { id: string; domain: string; label: string; starts: "prompt" | "edit" | "action"; default: boolean }
const def = (id: string, label: string, starts: Def["starts"], isDefault: boolean): Def => ({ id, domain: id.split(".")[0], label, starts, default: isDefault });
const STANDARD = [
  def("model_3d.standard", "3D 建模", "prompt", true), def("vfx.standard", "特效制作", "prompt", true),
  def("motion.standard", "动作审核", "action", true), def("sfx.standard", "音效试听", "action", true), def("scene.standard", "场景审阅", "action", true),
  ...["motion", "sfx", "ui", "scene"].map((d) => def(d + ".make", "交给 Agent 做", "prompt", true)),
  ...["model_3d", "vfx", "motion", "sfx", "ui"].map((d) => def(d + ".edit", "修改", "edit", true)),
];

class Fake {
  started: Array<{ workflow: string; title?: string; input: Record<string, unknown> }> = [];
  runs: Array<Record<string, unknown>> = [];
  saved: unknown = null;
  refuse = "";
  paid: Row[] = [];
  /** What the catalogue answers instead of a list. */
  paidFails = false;
  opened: string[] = [];
  constructor(public defs: Def[]) {}

  run(id: string, workflow: string, extra: Record<string, unknown> = {}) {
    const d = this.defs.find((x) => x.id === workflow) ?? this.paid.filter((x) => x.id === workflow).map((x) => ({ label: x.name as string }))[0];
    return {
      id, domain: (this.paid.find((x) => x.id === workflow)?.domain as string) ?? workflow.split(".")[0], workflow, workflowVersion: 1, workflowLabel: d?.label ?? null, fits: !!d, title: "测试运行", status: "running",
      currentNode: null, currentLabel: null, assetId: null, error: null, createdAt: Date.now() / 1000, updatedAt: Date.now() / 1000, mode: "auto",
      recoverable: false, pending: 0, passed: null, input: { prompt: "原来的说明" }, stages: [{ id: "make", label: "制作" }],
      nodes: [{ id: "make", label: "制作", stage: "make", by: "ai", saves: "", redo: "", stops: false, status: "running", startedAt: 1, seconds: null, times: 0, progress: null }], children: [], interrupts: [], history: [], doubts: [],
      spent: {}, policy: { mode: "auto", stops: {}, maxRework: 2, spendCap: {} }, digest: null, lastSeq: 0, ...extra,
    };
  }

  async handle(route: Route) {
    const req = route.request();
    const url = new URL(req.url());
    const path = url.pathname.replace("/__studio/api", "");
    const json = (body: object, status = 200) => route.fulfill({ status, json: body });
    if (path === "/workflow/definitions") {
      return json({ definitions: this.defs.map((d) => ({ ...d, version: 1, summary: "", stages: [], nodes: [], keyStops: [], everyStops: [] })) });
    }
    if (path.startsWith("/workflow/definitions/")) {
      const id = decodeURIComponent(path.slice("/workflow/definitions/".length));
      this.opened.push(id);
      return json({ definition: { id, domain: "vfx", label: "像素爆炸", starts: "prompt", default: false, version: 1, summary: "", stages: [], keyStops: ["make"], everyStops: ["make"],
        nodes: [{ id: "make", label: "制作", stage: "make", by: "ai", saves: "", redo: "", returnsTo: [] }] } });
    }
    if (path === "/workflow/defaults") {
      if (req.method() === "PUT") this.saved = req.postDataJSON();
      return json({ defaults: { mode: "auto", maxRework: 2, spendCap: {}, workflows: {}, ...(this.saved as object ?? {}) } });
    }
    if (path === "/workflow/channels") return json({ channels: { desktop: { enabled: false, delaySeconds: 30, available: true }, webhook: { enabled: false, url: "", secretMasked: null, includePaths: false } } });
    if (path === "/workflow/providers") return json({ providers: [] });
    if (path === "/workflow/runs" && req.method() === "POST") {
      const body = req.postDataJSON();
      if (this.refuse) return json({ code: "BAD", detail: this.refuse }, 422);
      this.started.push(body);
      const run = this.run("run-" + this.started.length, body.workflow);
      this.runs.unshift(run);
      return json({ run });
    }
    if (path === "/workflow/runs") {
      const domain = url.searchParams.get("domain");
      return json({ runs: this.runs.filter((r) => !domain || r.domain === domain) });
    }
    const m = path.match(/^\/workflow\/runs\/([^/]+)(\/events)?$/);
    if (m) {
      if (m[2]) { await new Promise((r) => setTimeout(r, 800)); return json({ events: [], lastSeq: 0 }); }
      const run = this.runs.find((r) => r.id === m[1]);
      return run ? json({ run }) : json({ message: "none" }, 404);
    }
    if (path === "/workflow/presence") return json({ ok: true });
    return route.fallback();
  }
}

/** The queries of the requests for the paid workflows, in order. */
async function open(page: Page, fake: Fake, tab: string) {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.route("**/__studio/api/workflow/**", (r) => fake.handle(r));
  const asked = await servePresets(page, () => ({
    rows: { workflow: fake.paid },
    ...(fake.paidFails ? { fails: { status: 502, code: "BAD", detail: "目录打不开" } } : {}),
  }));
  await page.goto("/");
  const nav = page.getByRole("button", { name: tab, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
  }).toPass({ timeout: SLOW });
  return asked;
}

const pick = (page: Page) => page.getByRole("combobox", { name: "工作流", exact: true });

test("只有一个工作流时没有选择器；输入框启动这一个", async ({ page }) => {
  const fake = new Fake(STANDARD);
  await open(page, fake, "特效工坊");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await expect(pick(page)).toHaveCount(0);
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.standard"]);
});

test("特效有两个工作流：选中的那个被启动，刷新后还是它；它从客户端里消失后回到默认的", async ({ page }) => {
  const fake = new Fake([def("vfx.pixel", "像素特效", "prompt", false), ...STANDARD]);
  await open(page, fake, "特效工坊");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  expect(await pick(page).locator("option").allTextContents()).toEqual(["特效制作", "像素特效"]);
  await pick(page).selectOption("vfx.pixel");
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.pixel"]);
  // Another one can be started while the first goes on.
  await box.fill("一团水");
  await box.press("Enter");
  await expect.poll(() => fake.started.length).toBe(2);
  await page.getByRole("button", { name: "工作流任务" }).click();
  await expect(page.getByText(/特效 · 像素特效/)).toHaveCount(2);
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(pick(page)).toHaveValue("vfx.pixel", { timeout: SLOW });
  fake.defs = STANDARD;
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await box.fill("一阵风", { timeout: SLOW });
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.pixel", "vfx.pixel", "vfx.standard"]);
});

for (const [tab, name, domain] of [["动作工坊", "动作 AI 指令栏", "motion"], ["音效工坊", "音效 AI 指令栏", "sfx"], ["UI 矢量", "UI 矢量 AI 指令栏", "ui"], ["场景导演台", "场景导演 AI 指令栏", "scene"]] as const) {
  // What the request says besides its text: the stage tells which frame the playhead is at.
  const about = domain === "scene" ? { context: { frame: expect.any(Number) } } : {};
  test(`${tab}：输入框启动这个工坊默认的工作流，也可以选另一个`, async ({ page }) => {
    const id = domain + ".fresh";
    const fake = new Fake([...STANDARD, def(id, "从头做", "prompt", false)]);
    // Nothing made earlier: a workshop takes up its newest work when the library arrives, and a request then edits that.
    await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
    await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { unreadable: [], items: [] } }));
    await open(page, fake, tab);
    // The sample motion plays on its own. Drawn in software it leaves little time for input (13 s for one key press), and
    // nothing here is about it.
    if (domain === "motion") await page.getByRole("button", { name: "暂停", exact: true }).click({ timeout: SLOW });
    const box = page.getByRole("textbox", { name, exact: true });
    await expect(box).toBeVisible({ timeout: SLOW });
    const loose = page.getByRole("button", { name: "解除关联，改为全新创建" });
    // An asset of an earlier test is taken up as soon as the library has loaded, which may be after the box is there.
    await expect(async () => {
      if (await loose.isVisible()) await loose.click();
      await expect(pick(page)).toHaveValue(domain + ".make", { timeout: 1_000 });
    }).toPass({ timeout: SLOW });
    await pick(page).selectOption(id);
    // A refusal is shown and the text stays.
    fake.refuse = "这个说明太短了";
    await box.fill("做一个新的");
    await box.press("Enter");
    await expect(page.locator(".wa-composer").getByRole("alert")).toContainText("这个说明太短了");
    await expect(box).toHaveValue("做一个新的");
    fake.refuse = "";
    await box.press("Enter");
    await expect.poll(() => fake.started).toEqual([{ workflow: id, title: "做一个新的", input: { prompt: "做一个新的", attachments: [], ...about } }]);
    await expect(box).toHaveValue("");
    // The run is followed in its own workshop, on the same surface as everywhere else.
    await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
    if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/picker-${domain}.png` });
    await pick(page).selectOption(domain + ".make");
    await box.fill("再做一个");
    await box.press("Enter");
    await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([id, domain + ".make"]);
  });
}

test("建模工坊：新建和修改各选各的工作流", async ({ page }) => {
  await page.route("**/__studio/api/production/agent-model/capabilities", (r) => r.fulfill({ json: { available: true, activeCli: "codex" } }));
  // The workshop opens the newest model of the library, which is empty when no other test has run before.
  const made = await page.request.post("/__studio/api/assets?name=box.glb", {
    data: boxesGlb([{ name: "box", size: [1, 1, 1], at: [0, 0.5, 0] }], 64),
    headers: { "Content-Type": "model/gltf-binary", "X-Studio-Client": "workspace" },
  });
  expect(made.ok(), await made.text()).toBe(true);
  const fake = new Fake([...STANDARD, def("model_3d.other", "另一种建模", "prompt", false), def("model_3d.tidy", "另一种修改", "edit", false)]);
  await open(page, fake, "3D 模型");
  const box = page.getByRole("textbox", { name: "向 3D 建模 Agent 发送新建或修改指令" });
  await expect(page.getByRole("button", { name: "圈选局部修改" })).toBeEnabled({ timeout: SLOW });
  await expect(pick(page)).toHaveValue("model_3d.edit");
  await box.fill("加粗把手");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["model_3d.edit"]);
  expect((fake.started[0].input.context as { assetId?: string }).assetId).toBeTruthy();
  await expect(box).toHaveValue("");
  // A pasted picture asks for a new model.
  await box.evaluate((el) => {
    const clipboardData = new DataTransfer();
    clipboardData.items.add(new File([new Uint8Array([137, 80, 78, 71])], "chair.png", { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
  });
  await expect(pick(page)).toHaveValue("model_3d.standard");
  await pick(page).selectOption("model_3d.other");
  await page.getByRole("button", { name: "开始建模", exact: true }).click();
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["model_3d.edit", "model_3d.other"]);
});

test("从头重建用的是那次运行的工作流，不是现在选的；客户端没有它时只能查看", async ({ page }) => {
  const fake = new Fake([...STANDARD, def("vfx.pixel", "像素特效", "prompt", false)]);
  fake.runs = [fake.run("old", "vfx.pixel", { status: "failed", error: "出错了", workflowVersion: 1, fits: false })];
  await open(page, fake, "特效工坊");
  await expect(page.getByText("它是用另一个版本的工作流做的，不能接着做，可以从头重建")).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "重试", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "从头重建" }).click();
  await expect.poll(() => fake.started).toEqual([{ workflow: "vfx.pixel", title: "测试运行", input: { prompt: "原来的说明" } }]);

  fake.runs = [fake.run("gone", "vfx.gone", { status: "failed", error: "出错了" })];
  await page.evaluate(() => sessionStorage.clear());
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.getByText(/没有它用的工作流（vfx\.gone）/)).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "从头重建" })).toBeDisabled();
});

test("审批设置里每个工作流一行，按工作流保存", async ({ page }) => {
  const fake = new Fake([...STANDARD, def("vfx.pixel", "像素特效", "prompt", false)]);
  await open(page, fake, "特效工坊");
  await page.getByRole("button", { name: "设置", exact: true }).click();
  await page.getByRole("button", { name: "审批与通知", exact: true }).click();
  const win = page.locator('.sw-window[data-pane="approvals"]');
  await expect(win.getByLabel("特效 · 特效制作 的审批方式")).toHaveCount(1);
  for (const name of ["动作审核", "交给 Agent 做", "修改"]) await expect(win.getByLabel(`动作 · ${name} 的审批方式`)).toHaveCount(1);
  await win.getByLabel("特效 · 像素特效 的审批方式").selectOption("every");
  await win.getByRole("button", { name: "保存", exact: true }).click();
  await expect.poll(() => fake.saved).toMatchObject({ workflows: { "vfx.pixel": "every" } });
});

const PAID = presetRow("workflow", "workflow.pixel_blast", "像素爆炸", "download", {
  assetId: "workflow.pixel_blast", description: "一格一格地炸开，带像素风的烟", i18n: {}, tier: "plan",
  domain: "vfx", starts: "prompt", version: 1, fits: "ok", steps: "vfx.standard",
});
const paidPlate = (page: Page) => page.getByRole("dialog", { name: "像素爆炸" });

test("付费工作流是选择器里独立的一项：能用时直接选、直接启动，并读它自己的步骤", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [PAID, { ...PAID, id: "workflow.click", assetId: "workflow.click", name: "按钮用的", starts: "action" }, { ...PAID, id: "workflow.body", assetId: "workflow.body", name: "人体建模", domain: "model_3d" }];
  await open(page, fake, "特效工坊");
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  expect(await pick(page).locator("option").allTextContents()).toEqual(["特效制作", "像素爆炸 · 付费"]);
  await pick(page).selectOption(PAID.id);
  await page.getByRole("button", { name: "付费", exact: true }).click();
  await expect(paidPlate(page)).toContainText("一格一格地炸开");
  if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/paid-ready.png` });
  await page.keyboard.press("Escape");
  await expect(paidPlate(page)).toHaveCount(0);
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([PAID.id]);
  await expect.poll(() => fake.opened).toEqual([PAID.id]);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
});

test("没买的付费工作流能看介绍和购买入口，选不中也启动不了；订阅到期后，之前选的那个说明原因", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [{ ...PAID, access: "plan", state: "locked" }];
  await open(page, fake, "特效工坊");
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  await pick(page).selectOption({ label: "像素爆炸 · 付费 · 需要商业授权" });
  await expect(paidPlate(page)).toContainText("一格一格地炸开");
  await expect(paidPlate(page)).toContainText("需要商业授权");
  if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/paid-locked.png` });
  await expect(paidPlate(page).getByRole("button", { name: "查看方案" })).toBeVisible();
  await expect(pick(page)).toHaveValue("vfx.standard");
  await page.keyboard.press("Escape");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.standard"]);

  // Bought, picked, then lapsed: the pick stays and says why nothing starts.
  const change = async (state: Partial<Row>) => {
    fake.paid = [{ ...PAID, ...state }];
    await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-presets-changed")));
  };
  await change({});
  await expect(pick(page).locator("option", { hasText: "需要商业授权" })).toHaveCount(0);
  await pick(page).selectOption(PAID.id);
  await change({ access: "plan", state: "expired" });
  await expect(page.getByRole("button", { name: "订阅已到期" })).toBeVisible();
  await box.fill("一团水");
  await box.press("Enter");
  await expect(page.getByText("订阅已到期，续费商业授权后即可恢复使用").first()).toBeVisible();
  await expect(box).toHaveValue("一团水");
  expect(fake.started).toHaveLength(1);
});

test("按点解锁后直接选中它；客户端太旧时只说要更新，不给购买入口", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const priced: Row = { ...PAID, tier: "credits", price: 80, yourPrice: 60, access: "credits", state: "locked" };
  fake.paid = [priced, { ...priced, id: "workflow.next", assetId: "workflow.next", name: "下一代", fits: "client_outdated" }];
  const unlocks: unknown[] = [];
  await page.route("**/__studio/api/production/presets/workflow.pixel_blast/unlock", (r) => {
    unlocks.push(r.request().postDataJSON());
    fake.paid = [PAID];
    return r.fulfill({ json: { ok: true, preset: PAID } });
  });
  page.on("dialog", (d) => void d.accept());
  await open(page, fake, "特效工坊");
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  await pick(page).selectOption("workflow.next");
  const next = page.getByRole("dialog", { name: "下一代" });
  await expect(next).toContainText("这个工作流需要新版客户端，请先更新 AssetStudio");
  await expect(next.getByRole("button")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await pick(page).selectOption(PAID.id);
  await expect(paidPlate(page)).toContainText("60 点");
  await paidPlate(page).getByRole("button", { name: "解锁" }).click();
  await expect(pick(page)).toHaveValue(PAID.id);
  await expect(paidPlate(page)).toHaveCount(0);
  expect(unlocks).toEqual([{ expectedCredits: 60 }]);
});

test("付费目录读不到时说出来，其他工作流照常能用；没有上架时什么都不显示", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paidFails = true;
  const asked = await open(page, fake, "特效工坊");
  await expect(page.getByText("付费工作流没有读到")).toBeVisible({ timeout: SLOW });
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.standard"]);
  fake.paidFails = false;
  asked.length = 0;
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(box).toBeVisible({ timeout: SLOW });
  await expect.poll(() => asked.filter((q) => q.get("family") === "workflow").length).toBeGreaterThan(0);
  await expect(page.getByText("付费", { exact: false })).toHaveCount(0);
  await expect(pick(page)).toHaveCount(0);
});
