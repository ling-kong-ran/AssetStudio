import { expect, test, type Page } from "@playwright/test";
import { FRONT, paidRow } from "./fixtures/paidWorkflow";
import { Fake, openWith as open, SLOW, STANDARD, step } from "./fixtures/workflows";

// A workshop has one workflow, and further ones of the account. Its box lets the person pick one of them, starts it by its
// id, and shows nothing to pick while there is only one. The step bar and the flow chart over the stage show a workflow
// before it runs the way they show a run. The daemon's list is answered here; everything else is the app.

/** A paid workflow whose form asks for nothing but words. */
const PAID = paidRow({ id: "workflow.pixel_blast", assetId: "workflow.pixel_blast", name: "像素爆炸", description: "一格一格地炸开，带像素风的烟", i18n: {},
  front: { ...FRONT, input: { request: FRONT.input.request } } });
const words = (page: Page) => page.getByRole("textbox", { name: "这本图鉴讲什么" });
const pick = (page: Page) => page.getByRole("combobox", { name: "工作流", exact: true });

test("只有一个工作流时没有可选的；有两个时启动选中的那个，刷新后还是它；它不在账号里了就用自带的", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [PAID];
  await open(page, fake, "特效工坊");
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  expect(await pick(page).locator("option").allTextContents()).toEqual(["自带的", "像素爆炸 · 40 点"]);
  await pick(page).selectOption(PAID.id);
  await words(page).fill("一团火");
  await words(page).press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([PAID.id]);
  // Another one can be started while the first goes on.
  await expect(words(page)).toHaveValue("");
  await words(page).fill("一团水");
  await words(page).press("Enter");
  await expect.poll(() => fake.started.length).toBe(2);
  await page.getByRole("button", { name: "工作流任务" }).click();
  await expect(page.getByText(/特效 · 像素爆炸/)).toHaveCount(2);
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(pick(page)).toHaveValue(PAID.id, { timeout: SLOW });
  fake.paid = [];
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await box.fill("一阵风", { timeout: SLOW });
  await expect(pick(page)).toHaveCount(0);
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([PAID.id, PAID.id, "vfx.standard"]);
});

test("免费任务重建前说明后果，取消或收起不会启动任务", async ({page}) => {
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("draft", "vfx.standard", {status: "failed", currentNode: "make", error: "详细记录".repeat(600)})];
  await open(page, fake, "特效工坊");
  const bar = page.getByRole("group", {name: "没有做完，出了问题"});
  await expect(bar.getByText("查看详情")).toBeVisible({timeout: SLOW});
  await expect(bar.locator("details")).not.toHaveAttribute("open", "");
  await expect(page.locator(".wf-stepper .is-spinning")).toHaveCount(0);
  await bar.getByRole("button", {name: "从头重建"}).click();
  const question = page.getByRole("dialog", {name: "从头重建"});
  await expect(question).toContainText("原任务和进度会保留");
  await question.getByRole("button", {name: "取消"}).click();
  await expect(question).toHaveCount(0);
  await bar.getByRole("button", {name: "收起任务"}).click();
  await expect(bar).toHaveCount(0);
  expect(fake.again).toEqual([]);
  expect(fake.started).toEqual([]);
  expect(fake.runs).toHaveLength(1);
});

test("确认后才按原任务重建，动作工坊也遵循同一约定", async ({page}) => {
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("old", "motion.standard", {status: "cancelled"})];
  await open(page, fake, "动作工坊");
  await page.getByRole("button", { name: "从头重建" }).click({timeout: SLOW});
  const question = page.getByRole("dialog", {name: "从头重建"});
  await expect(question).toBeVisible();
  expect(fake.again).toEqual([]);
  await question.getByRole("button", { name: "确认重建" }).click();
  await expect.poll(() => fake.again).toEqual(["old"]);
});

test("从头重建用的是那次运行的工作流，不是现在选的；不能重建时说明原因", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [PAID];
  fake.runs = [fake.run("old", PAID.id, { status: "failed", error: "出错了", fits: false, unfit: "它是用另一个版本做的" })];
  await open(page, fake, "特效工坊");
  await expect(page.getByRole("group", { name: "这次任务不能接着做" })).toContainText("它是用另一个版本做的", { timeout: SLOW });
  await expect(page.getByRole("button", { name: "重试", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "从头重建" }).click();
  // It is paid for once more, so the price is shown first.
  await page.getByRole("dialog").getByRole("button", { name: "开始 · 40 点" }).click();
  await expect.poll(() => fake.again).toEqual(["old"]);
  expect(fake.started).toEqual([]);

  // What such a run still asks cannot be answered here: only the reason is shown.
  const asks = { interruptId: "i1", runId: "gone", domain: "vfx", nodeId: "make", kind: "gallery_review", title: "看看效果", summary: "", items: [], assetId: null,
    options: [{ action: "approve", label: "通过", style: "primary" }], createdAt: 1, expiresAt: null, data: {} };
  fake.runs = [fake.run("gone", "vfx.gone", { status: "waiting_human", unfit: "这个客户端没有它用的工作流", stages: [], nodes: [], interrupts: [asks], pending: 1 })];
  await page.evaluate(() => sessionStorage.clear());
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.getByRole("group", { name: "这次任务不能接着做" })).toContainText("这个客户端没有它用的工作流", { timeout: SLOW });
  await expect(page.getByRole("button", { name: "从头重建" })).toBeDisabled();
  await expect(page.getByRole("dialog", { name: "看看效果" })).toHaveCount(0);
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText("新建特效");
});

test("不能接着做的运行不算进行中：有别的在做就看别的，停掉以后就不再打开它", async ({ page }) => {
  const fake = new Fake(STANDARD), now = Date.now() / 1000;
  const gone = { fits: false, unfit: "这个客户端没有它用的工作流", stages: [], nodes: [], status: "waiting_human", pending: 1 };
  fake.runs = [fake.run("gone", "vfx.gone", { ...gone, title: "旧的", updatedAt: now }), fake.run("going", "vfx.standard", { title: "新的", updatedAt: now - 60 })];
  await open(page, fake, "特效工坊");
  const steps = page.getByRole("list", { name: "工作流进度" }), group = page.getByRole("group", { name: "这次任务不能接着做" });
  await expect(steps).toContainText("制作", { timeout: SLOW });
  const tasks = page.getByRole("button", { name: "工作流任务" });
  await expect(tasks).toContainText("1");
  await tasks.click();
  await page.getByRole("menuitem", { name: /旧的.*不能接着做/ }).click();
  await group.getByRole("button", { name: "停止" }).click();
  await expect.poll(() => fake.runs.find((run) => run.id === "gone")!.status).toBe("cancelled");
  await expect(group.getByRole("button", { name: "停止" })).toHaveCount(0);
  await page.getByRole("button", { name: "关闭进度条" }).click();
  await expect(group).toHaveCount(0);
  await expect(steps).toContainText("制作");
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

test("上次完成后，进度条保留记录，托管设置用于下次发送并等待保存", async ({page}) => {
  const fake = new Fake(STANDARD);
  fake.defaults.mode = "key";
  fake.runs = [fake.run("saved", "vfx.standard", {status: "completed", passed: true})];
  await open(page, fake, "特效工坊");
  const auto = bar(page).getByLabel("无人托管", {exact: true});
  await expect(bar(page).getByText("下次运行", {exact: false})).toBeVisible();
  await expect(auto).not.toBeChecked();
  await expect(bar(page).getByRole("button", {name: "关闭进度条"})).toBeVisible();
  let release!: () => void;
  const saved = new Promise<void>(resolve => {release = resolve;});
  const changes: string[] = [];
  await page.route("**/workflow/defaults", async route => {
    if (route.request().method() === "PUT") {
      changes.push("save");
      await saved;
    }
    await route.fallback();
  });
  page.on("request", req => {
    if (req.url().endsWith("/workflow/runs/saved/policy")) changes.push("history");
    if (req.url().endsWith("/workflow/runs") && req.method() === "POST")
      changes.push("start-" + fake.defaults.workflows["vfx.standard"]);
  });
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("新建一次");
  await auto.click({force: true});
  await expect.poll(() => changes).toEqual(["save"]);
  await box.press("Enter");
  expect(fake.started).toHaveLength(0);
  release();
  await expect.poll(() => fake.started.length).toBe(1);
  expect(changes).toEqual(["save", "start-auto"]);
  await expect(auto).toBeChecked();
  await expect(bar(page).getByText("下次运行", {exact: false})).toHaveCount(0);
});

test("没有运行时，步骤条和流程图显示将要用的工作流；停在哪一步可以先设好，开始后同一张图变成进度", async ({ page }) => {
  const own = { id: "vfx.standard", domain: "vfx", label: "自带的", summary: "一格一格地画",
    stages: [{ id: "a", label: "设计" }, { id: "b", label: "检查" }, { id: "c", label: "交付" }], keyStops: ["look"], everyStops: ["look", "draw"],
    nodes: [step("draw", "画图层", "a", "ai", { skills: ["assetstudio-vfx/design#draw"], nextNodes: ["look"] }), step("look", "看效果", "b", "program", { returnsTo: ["draw"] }), step("send", "只在交付时", "c", "program", { when: ["deliver"] })] };
  const fake = new Fake([...STANDARD.filter((d) => d.domain !== "vfx"), own]);
  fake.runs = [fake.run("old", "ui.standard", { status: "completed", title: "血条" })];
  await open(page, fake, "动作工坊");
  // The top bar lists the workshops; picking one opens its chart there.
  await page.getByRole("button", { name: "工作流任务" }).click();
  await page.getByRole("menuitem", { name: "特效", exact: true }).click();
  await expect(page.getByRole("button", { name: "特效工坊", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(chart(page)).toContainText("一格一格地画", { timeout: SLOW });
  // The only workflow of a workshop is no choice: no tabs, nothing to pick.
  await expect(tab(page, /./)).toHaveCount(0);
  await expect(pick(page)).toHaveCount(0);
  await expect(chart(page).locator(".wf-gnode")).toHaveText(["画图层", "看效果"]);
  await expect(chart(page).locator(".wf-gedges path.b")).toHaveCount(1);
  await expect(chart(page).locator(".wf-ginfo")).toContainText("画图层的结果");
  await expect(chart(page).getByRole("button", { name: /assetstudio-vfx · design|特效.* · design/ })).toBeVisible();
  await expect(bar(page).getByRole("list", { name: "工作流步骤" }).getByRole("listitem")).toHaveText([/设计/, /检查/]);

  await expect(bar(page).getByLabel("无人托管", { exact: true })).toBeChecked();
  await chart(page).getByRole("radio", { name: "等你确认" }).click();
  await expect.poll(() => [fake.defaults.workflows, fake.defaults.stops]).toEqual([{ "vfx.standard": "custom" }, { "vfx.standard": { draw: true, look: false, send: false } }]);
  await expect(bar(page).getByLabel("无人托管", { exact: true })).not.toBeChecked();
  // Two clicks before the first is answered both count.
  await bar(page).getByRole("button", { name: /^在哪些步骤停/ }).click();
  const gates = page.getByRole("dialog", { name: "在哪些步骤停" });
  await expect(gates).toContainText("以后用这个工作流开始的都按这里停。");
  await gates.evaluate((el) => { for (const box of el.querySelectorAll<HTMLInputElement>(".wf-gate input")) box.click(); });
  await expect.poll(() => fake.defaults.stops).toEqual({ "vfx.standard": { draw: false, look: true, send: false } });
  await page.keyboard.press("Escape");
  await bar(page).getByRole("button", { name: "第 1 步 设计" }).click();
  const ahead = page.getByRole("dialog", { name: "设计" });
  await expect(ahead).toContainText("画图层的结果");
  await expect(bar(page).getByRole("button", { name: "第 2 步 检查" }).getByLabel("会停下等你确认")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(ahead).toHaveCount(0);
  await expect(chart(page)).toBeVisible();
  expect(fake.started).toEqual([]);

  // The chart stays open and is the run's from now on.
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual(["vfx.standard"]);
  await expect(bar(page).getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(chart(page)).not.toHaveClass(/is-plan/);

  // A run picked in the menu opens its workshop, whichever that is.
  await page.getByRole("button", { name: "工作流任务" }).click();
  // The run that has just begun comes into the list with the next look at it, above this one.
  await expect(page.getByRole("menuitem", { name: /进行中/ })).toBeVisible();
  await page.getByRole("menuitem", { name: /血条/ }).click();
  await expect(page.getByRole("button", { name: "UI 矢量", exact: true })).toHaveAttribute("aria-current", "page");
});

test("在流程图里看一个工作流不等于选它；选了它，步骤条、流程图和输入框一起换；运行中的那个有标记", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.paid = [PAID, { ...PAID, id: "workflow.body", assetId: "workflow.body", name: "人体建模", domain: "model_3d" }];
  await open(page, fake, "特效工坊");
  await expect(pick(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  await openChart(page);
  await expect(chart(page).getByText("没有列出")).toHaveCount(0);
  fake.paidSkipped = 2;
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-presets-changed")));
  await expect(chart(page)).toContainText("账号里有 2 个工作流的信息不完整，没有列出");
  await tab(page, /^像素爆炸/).click();
  await expect(pick(page)).toHaveValue("vfx.standard");
  await expect(words(page)).toHaveCount(0);
  await chart(page).getByRole("button", { name: "用这个工作流" }).click();
  await expect(pick(page)).toHaveValue(PAID.id);
  await expect(bar(page)).toContainText("像素爆炸");
  await expect(chart(page)).toContainText("一格一格地炸开");
  await expect(chart(page).locator(".wf-gnode")).toHaveText(["制作"]);
  await words(page).fill("一团火");
  await words(page).press("Enter");
  await expect.poll(() => fake.started.map((s) => s.workflow)).toEqual([PAID.id]);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(tab(page, /像素爆炸/).getByLabel("进行中")).toBeVisible();
  await tab(page, /^自带的/).click();
  await expect(chart(page)).toHaveClass(/is-plan/);
  await tab(page, /像素爆炸/).click();
  await expect(chart(page)).not.toHaveClass(/is-plan/);
  expect([...new Set(fake.opened)]).toEqual([PAID.id]);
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
  await page.evaluate((id) => localStorage.setItem("asset-studio.workflow.choice.vfx", id), PAID.id);
  await page.reload();
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.locator(".wf-flow").getByRole("alert")).toHaveText("工作流没有读到", { timeout: SLOW });
  await expect(bar(page)).toHaveCount(0);
  await box.fill("一团水");
  await box.press("Enter");
  await expect(page.locator(".wa-composer").getByText("目录打不开")).toBeVisible();
  expect(fake.started).toHaveLength(1);
});
