import { expect, test, type Page, type Route } from "@playwright/test";
import { presetRow, servePresets, type Row } from "./fixtures/presets";
import { boxesGlb } from "./fixtures/touchupGlb";

// A workshop can have several workflows. Its box and its make buttons let the person pick one, start that one by its
// id, and show nothing to pick while there is only one. The step bar and the flow chart over the stage show a workflow
// before it runs the way they show a run. The daemon's list is answered here; everything else is the app.

const SLOW = 90_000;

interface Def { id: string; domain: string; label: string; starts: "prompt" | "edit" | "action"; default: boolean }
const def = (id: string, label: string, starts: Def["starts"], isDefault: boolean): Def => ({ id, domain: id.split(".")[0], label, starts, default: isDefault });
const STANDARD = [
  def("model_3d.standard", "3D 建模", "prompt", true), def("vfx.standard", "特效制作", "prompt", true),
  def("motion.standard", "动作审核", "action", true), def("scene.standard", "场景审阅", "action", true),
  ...["motion", "sfx", "ui", "scene"].map((d) => def(d + ".make", "交给 Agent 做", "prompt", true)),
  ...["model_3d", "vfx", "motion", "sfx", "ui"].map((d) => def(d + ".edit", "修改", "edit", true)),
];

/** One step of a workflow as the daemon describes it. */
const step = (id: string, label: string, stage: string, by: string, extra: object = {}) =>
  ({ id, label, stage, by, saves: label + "的结果", redo: "重做" + label, canReview: true, skills: [], returnsTo: [], nextNodes: [], ...extra });

class Fake {
  started: Array<{ workflow: string; title?: string; input: Record<string, unknown> }> = [];
  runs: Array<Record<string, unknown>> = [];
  defaults = { mode: "auto", maxRework: 2, spendCap: {}, workflows: {} as Record<string, string>, stops: {} as Record<string, Record<string, boolean>> };
  refuse = "";
  paid: Row[] = [];
  /** What the catalogue answers instead of a list. */
  paidFails = false;
  opened: string[] = [];
  again: string[] = [];
  constructor(public defs: Def[]) {}

  run(id: string, workflow: string, extra: Record<string, unknown> = {}) {
    const d = this.defs.find((x) => x.id === workflow) ?? this.paid.filter((x) => x.id === workflow).map((x) => ({ label: x.name as string }))[0];
    return {
      id, domain: (this.paid.find((x) => x.id === workflow)?.domain as string) ?? workflow.split(".")[0], workflow, workflowVersion: 1, workflowLabel: d?.label ?? null, fits: !!d, title: "测试运行", status: "running",
      currentNode: null, currentLabel: null, assetId: null, error: null, createdAt: Date.now() / 1000, updatedAt: Date.now() / 1000, mode: "auto",
      recoverable: false, restartable: !!d, pending: 0, passed: null, input: { prompt: "原来的说明" }, stages: [{ id: "make", label: "制作" }],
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
      return json({ definitions: this.defs.map((d) => ({ version: 1, summary: "", stages: [], nodes: [], keyStops: [], everyStops: [], ...d })) });
    }
    if (path.startsWith("/workflow/definitions/")) {
      const id = decodeURIComponent(path.slice("/workflow/definitions/".length));
      this.opened.push(id);
      return json({ definition: { id, domain: "vfx", label: "像素爆炸", starts: "prompt", default: false, version: 1, summary: "", stages: [{ id: "make", label: "制作" }], keyStops: ["make"], everyStops: ["make"],
        nodes: [step("make", "制作", "make", "ai")] } });
    }
    if (path === "/workflow/defaults") {
      if (req.method() === "PUT") {
        const { workflows, stops, ...rest } = req.postDataJSON();
        this.defaults = { ...this.defaults, ...rest, workflows: { ...this.defaults.workflows, ...workflows }, stops: { ...this.defaults.stops, ...stops } };
      }
      return json({ defaults: this.defaults });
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
    const old = path.match(/^\/workflow\/runs\/([^/]+)\/again$/);
    if (old && req.method() === "POST") {
      this.again.push(old[1]);
      const run = this.run("again-" + this.again.length, this.runs.find((r) => r.id === old[1])!.workflow);
      this.runs.unshift(run);
      return json({ run });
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
    await expect(nav).toHaveAttribute("aria-current", "page");
  }).toPass({ timeout: SLOW });
  return asked;
}

const pick = (page: Page) => page.getByRole("combobox", { name: "工作流", exact: true });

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
  // What the request says besides its text: the stage tells which frame the playhead is at, the interface workshop which document is open.
  const about = domain === "scene" ? { context: { frame: expect.any(Number) } } : domain === "ui" ? { context: { projectId: expect.any(String) } } : {};
  test(`${tab}：输入框启动这个工坊默认的工作流，也可以选另一个`, async ({ page }) => {
    const id = domain + ".fresh";
    const fake = new Fake([...STANDARD, def(id, "从头做", "prompt", false)]);
    // Nothing made earlier: a workshop takes up its newest work when the library arrives, and a request then edits that.
    await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
    await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { unreadable: [], items: [] } }));
    // The interface workshop opens no document of its own: without one here, there is none to name.
    if (domain === "ui") {
      const made = await page.request.post("/__studio/api/ui/projects", { headers: { "X-Studio-Client": "workspace" }, data: { name: "选工作流", gameTag: "", width: 1920, height: 1080 } });
      expect(made.ok(), await made.text()).toBe(true);
    }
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
      await expect(pick(page)).toHaveValue(domain + ".make");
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

test("从头重建用的是那次运行的工作流，不是现在选的；不能重建时说明原因", async ({ page }) => {
  const fake = new Fake([...STANDARD, def("vfx.pixel", "像素特效", "prompt", false)]);
  fake.runs = [fake.run("old", "vfx.pixel", { status: "failed", error: "出错了", workflowVersion: 1, fits: false })];
  await open(page, fake, "特效工坊");
  await expect(page.getByText("它是用另一个版本的工作流做的，不能接着做，可以从头重建")).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "重试", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "从头重建" }).click();
  await expect.poll(() => fake.again).toEqual(["old"]);
  expect(fake.started).toEqual([]);

  for (const [run, reason] of [
    [fake.run("gone", "vfx.gone", { status: "failed", error: "出错了" }), /没有它用的工作流（vfx\.gone）/],
    [fake.run("ancient", "vfx.pixel", { status: "failed", error: "出错了", fits: false, restartable: false }), /不能接着做，也不能从头重建/],
  ] as const) {
    fake.runs = [run];
    await page.evaluate(() => sessionStorage.clear());
    await page.reload();
    await page.getByRole("button", { name: "特效工坊", exact: true }).click();
    await expect(page.getByText(reason)).toBeVisible({ timeout: SLOW });
    await expect(page.getByRole("button", { name: "从头重建" })).toBeDisabled();
  }
});

test("审批方式按工作流保存", async ({ page }) => {
  const fake = new Fake([...STANDARD, def("vfx.pixel", "像素特效", "prompt", false)]);
  await open(page, fake, "特效工坊");
  await page.getByRole("button", { name: "设置", exact: true }).click();
  await page.getByRole("button", { name: "审批与通知", exact: true }).click();
  const win = page.locator('.sw-window[data-pane="approvals"]');
  await win.getByLabel("特效 · 像素特效 的审批方式").selectOption("every");
  await win.getByRole("button", { name: "保存", exact: true }).click();
  await expect.poll(() => fake.defaults.workflows["vfx.pixel"]).toBe("every");
});

const PAID = presetRow("workflow", "workflow.pixel_blast", "像素爆炸", "download", {
  assetId: "workflow.pixel_blast", description: "一格一格地炸开，带像素风的烟", i18n: {}, tier: "paid", price: 60,
  domain: "vfx", starts: "prompt", version: 1, fits: "ok", steps: "vfx.standard",
});
const bar = (page: Page) => page.locator(".wf-stepper");
const chart = (page: Page) => page.getByRole("region", { name: "流程图" });
/** The flow chart of the workshop, opened from the step bar over its stage. */
async function openChart(page: Page) {
  await bar(page).getByRole("button", { name: "流程图", exact: true }).click();
  await expect(chart(page)).toBeVisible();
  return chart(page);
}
const tab = (page: Page, name: RegExp) => chart(page).getByRole("navigation", { name: "这个工坊的工作流" }).getByRole("button", { name });

test("没有运行时，步骤条和流程图显示将要用的工作流；停在哪一步可以先设好，开始后同一张图变成进度", async ({ page }) => {
  const pixel = { ...def("vfx.pixel", "像素特效", "prompt", false), summary: "一格一格地画",
    stages: [{ id: "a", label: "设计" }, { id: "b", label: "检查" }], keyStops: ["look"], everyStops: ["look", "draw"],
    nodes: [step("draw", "画图层", "a", "ai", { skills: ["assetstudio-vfx/design#draw"], nextNodes: ["look"] }), step("look", "看效果", "b", "program", { returnsTo: ["draw"] })] };
  const fake = new Fake([...STANDARD, pixel]);
  fake.runs = [fake.run("old", "ui.make", { status: "completed", title: "血条" })];
  await open(page, fake, "动作工坊");
  // The top bar names the workflows of every workshop; picking one opens its chart there.
  await page.getByRole("button", { name: "工作流任务" }).click();
  await page.getByRole("menuitem", { name: /^特效.*像素特效/ }).click();
  await expect(page.getByRole("button", { name: "特效工坊", exact: true })).toHaveAttribute("aria-current", "page");
  await tab(page, /^像素特效/).click({ timeout: SLOW });
  await expect(chart(page)).toContainText("新做 · 一格一格地画");
  await expect(chart(page).locator(".wf-gnode")).toHaveText(["画图层", "看效果"]);
  await expect(chart(page).locator(".wf-gedges path.b")).toHaveCount(1);
  await expect(chart(page).locator(".wf-ginfo")).toContainText("画图层的结果");
  await expect(chart(page).getByRole("button", { name: /assetstudio-vfx · design|特效.* · design/ })).toBeVisible();
  // Looking at it does not choose it.
  await expect(pick(page)).toHaveValue("vfx.standard");
  await chart(page).getByRole("button", { name: "用这个工作流" }).click();
  await expect(pick(page)).toHaveValue("vfx.pixel");
  await expect(bar(page)).toContainText("像素特效");
  await expect(bar(page).getByRole("list", { name: "工作流步骤" }).getByRole("listitem")).toHaveText([/设计/, /检查/]);

  await expect(bar(page).getByLabel("无人托管", { exact: true })).toBeChecked();
  await chart(page).getByRole("radio", { name: "等你确认" }).click();
  await expect.poll(() => [fake.defaults.workflows, fake.defaults.stops]).toEqual([{ "vfx.pixel": "custom" }, { "vfx.pixel": { draw: true, look: false } }]);
  await expect(bar(page).getByLabel("无人托管", { exact: true })).not.toBeChecked();
  // Two clicks before the first is answered both count.
  await bar(page).getByRole("button", { name: /^在哪些步骤停/ }).click();
  const gates = page.getByRole("dialog", { name: "在哪些步骤停" });
  await expect(gates).toContainText("以后用这个工作流开始的都按这里停。");
  await gates.evaluate((el) => { for (const box of el.querySelectorAll<HTMLInputElement>(".wf-gate input")) box.click(); });
  await expect.poll(() => fake.defaults.stops).toEqual({ "vfx.pixel": { draw: false, look: true } });
  await page.keyboard.press("Escape");
  await bar(page).getByRole("button", { name: "第 1 步 设计" }).click();
  const ahead = page.getByRole("dialog", { name: "设计" });
  await expect(ahead).toContainText("画图层的结果");
  await expect(bar(page).getByRole("button", { name: "第 2 步 检查" }).getByLabel("会停下等你确认")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(ahead).toHaveCount(0);
  await expect(chart(page)).toBeVisible();
  expect(fake.started).toEqual([]);

  // The chart stays open and is the run's from now on; the other workflows can still be looked at.
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.pixel"]);
  await expect(bar(page).getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(tab(page, /像素特效/).getByLabel("进行中")).toBeVisible();
  await tab(page, /^特效制作/).click();
  await expect(chart(page)).toHaveClass(/is-plan/);
  await tab(page, /像素特效/).click();
  await expect(chart(page)).not.toHaveClass(/is-plan/);

  // A run picked in the menu opens its workshop, whichever that is.
  await page.getByRole("button", { name: "工作流任务" }).click();
  await page.getByRole("menuitem", { name: /血条/ }).click();
  await expect(page.getByRole("button", { name: "UI 矢量", exact: true })).toHaveAttribute("aria-current", "page");
});

test("账号能用的付费工作流和自带的一样选、一样启动，工坊里不写付费", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [PAID, { ...PAID, id: "workflow.click", assetId: "workflow.click", name: "按钮用的", starts: "action" }, { ...PAID, id: "workflow.body", assetId: "workflow.body", name: "人体建模", domain: "model_3d" }];
  await open(page, fake, "特效工坊");
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  expect(await pick(page).locator("option").allTextContents()).toEqual(["特效制作", "像素爆炸"]);
  await pick(page).selectOption(PAID.id);
  await expect(bar(page)).toContainText("像素爆炸");
  await openChart(page);
  await expect(chart(page)).toContainText("一格一格地炸开");
  await expect(chart(page).locator(".wf-gnode")).toHaveText(["制作"]);
  await expect(page.getByText("付费", { exact: false })).toHaveCount(0);
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([PAID.id]);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  expect([...new Set(fake.opened)]).toEqual([PAID.id]);
});

test("没买的付费工作流只在流程图里，写明要什么；订阅到期后，之前选的那个说明原因、不换成别的", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [{ ...PAID, access: "plan", state: "locked" }];
  await open(page, fake, "特效工坊");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await expect(box).toBeVisible({ timeout: SLOW });
  await openChart(page);
  await tab(page, /^像素爆炸/).click();
  await expect(chart(page)).toContainText("一格一格地炸开");
  await expect(chart(page).locator(".wf-get")).toContainText("需要商业授权");
  await expect(chart(page).getByRole("button", { name: "查看方案" })).toBeVisible();
  await expect(chart(page).getByRole("button", { name: "用这个工作流" })).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(chart(page)).toHaveCount(0);
  await expect(pick(page)).toHaveCount(0);

  const change = async (state: Partial<Row>) => {
    fake.paid = [{ ...PAID, ...state }];
    await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-presets-changed")));
  };
  await change({});
  await pick(page).selectOption(PAID.id);
  await expect.poll(() => fake.opened.length).toBeGreaterThan(0);
  fake.opened = [];
  await change({ access: "plan", state: "expired" });
  await expect(pick(page)).toHaveValue(PAID.id);
  await box.fill("一团水");
  await box.press("Enter");
  await expect(page.getByText("订阅已到期，续费商业授权后即可恢复使用").first()).toBeVisible();
  await expect(box).toHaveValue("一团水");
  expect(fake.started).toHaveLength(0);
  await page.locator(".wf-flow").getByRole("button", { name: "订阅已到期", exact: true }).click();
  await expect(chart(page).locator(".wf-get")).toContainText("续费商业授权后即可恢复使用");
  expect(fake.opened).toEqual([]);
});

test("在流程图里按点解锁后就能用；客户端太旧时只说要更新，不给购买入口", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const priced: Row = { ...PAID, access: "credits", state: "locked" };
  fake.paid = [priced, { ...priced, id: "workflow.next", assetId: "workflow.next", name: "下一代", fits: "client_outdated" }];
  const unlocks: unknown[] = [];
  await page.route("**/__studio/api/production/presets/workflow.pixel_blast/unlock", (r) => {
    unlocks.push(r.request().postDataJSON());
    fake.paid = [PAID];
    return r.fulfill({ json: { ok: true, preset: PAID } });
  });
  page.on("dialog", (d) => void d.accept());
  await open(page, fake, "特效工坊");
  await expect(page.getByRole("textbox", { name: "特效 AI 指令栏" })).toBeVisible({ timeout: SLOW });
  const about = (await openChart(page)).locator(".wf-get");
  await tab(page, /^下一代/).click();
  await expect(about).toContainText("这个工作流需要新版客户端，请先更新 AssetStudio");
  await expect(about.getByRole("button")).toHaveCount(0);
  await tab(page, /^像素爆炸/).click();
  await expect(about).toContainText("60 点");
  await about.getByRole("button", { name: "解锁" }).click();
  await chart(page).getByRole("button", { name: "用这个工作流" }).click();
  await expect(pick(page)).toHaveValue(PAID.id);
  expect(unlocks).toEqual([{ expectedCredits: 60 }]);
});

test("按次收费的付费工作流只说还不能使用：登录与否、客户端新旧都一样，不给登录、价格、解锁和更新", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const perUse: Row = { ...PAID, access: "per_use" };
  await open(page, fake, "特效工坊");
  await expect(page.getByRole("textbox", { name: "特效 AI 指令栏" })).toBeVisible({ timeout: SLOW });
  // What the daemon says of it signed in, signed out, and of one made for another version of the app.
  for (const now of [{ state: "locked" }, { state: "login" }, { state: "locked", fits: "client_outdated" }] as Partial<Row>[]) {
    fake.paid = [{ ...perUse, ...now }];
    await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-presets-changed")));
    await openChart(page);
    await expect(tab(page, /^像素爆炸/).locator(".tag")).toHaveText("还不能使用");
    await tab(page, /^像素爆炸/).click();
    const about = chart(page).locator(".wf-get");
    await expect(about).toHaveText("现在还不能使用");
    await expect(about.getByRole("button")).toHaveCount(0);
    await expect(chart(page).getByRole("button", { name: "用这个工作流" })).toHaveCount(0);
    if (process.env.PAID_SHOTS && now.state === "login") await page.screenshot({ path: `${process.env.PAID_SHOTS}/per-use-chart.png` });
    await page.keyboard.press("Escape");
    await expect(pick(page)).toHaveCount(0);
  }
  // Picked while it could be used: the picker says the same and starts nothing.
  await page.evaluate((id) => localStorage.setItem("asset-studio.workflow.choice.vfx.prompt", id), PAID.id);
  await page.reload();
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.locator(".wf-flow").getByRole("button", { name: "还不能使用", exact: true })).toBeVisible({ timeout: SLOW });
  if (process.env.PAID_SHOTS) await page.screenshot({ path: `${process.env.PAID_SHOTS}/per-use-picker.png` });
  await box.fill("一团水");
  await box.press("Enter");
  await expect(page.getByText("现在还不能使用").first()).toBeVisible();
  expect([fake.started, fake.opened]).toEqual([[], []]);
});

test("账号的工作流读不到时工坊照常能用，流程图里说明原因；已经选了它们中的一个时不换成别的", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paidFails = true;
  await open(page, fake, "特效工坊");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await expect(box).toBeVisible({ timeout: SLOW });
  await openChart(page);
  await expect(chart(page).getByRole("alert")).toHaveText("账号里的工作流没有读到：目录打不开");
  await page.keyboard.press("Escape");
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.standard"]);
  await expect(page.locator(".wf-flow")).toHaveCount(0);
  await expect(page.getByText("付费", { exact: false })).toHaveCount(0);

  fake.runs = [];
  await page.evaluate((id) => localStorage.setItem("asset-studio.workflow.choice.vfx.prompt", id), PAID.id);
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.locator(".wf-flow").getByRole("alert")).toHaveText("工作流没有读到", { timeout: SLOW });
  await expect(bar(page)).toHaveCount(0);
  await box.fill("一团水");
  await box.press("Enter");
  await expect(page.locator(".wa-composer").getByText("目录打不开")).toBeVisible();
  expect(fake.started).toHaveLength(1);
});
