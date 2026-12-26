import { expect, test, type Locator, type Page } from "@playwright/test";
import type { InterruptRequest, PackageFront } from "../src/workflow/types";
import { EVERY_TYPE, FRONT, PaidDaemon, paidRow } from "./fixtures/paidWorkflow";

// A paid workflow on the page, from its line in the picker to its delivery and to its credits coming back. The daemon is
// tests/fixtures/paidWorkflow.ts with the sample package of the backend tests; everything else is the app.

const SLOW = 90_000;
const PNG = { name: "cup.png", mimeType: "image/png", buffer: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==", "base64") };
const NAME = "图鉴 · 40 点", START = "开始 · 40 点", RULE = "每次制作 40 点，到导出为止；中途重试、重画不另收。「计算版面」开始之前结束会退回点数，之后不退。";

async function open(page: Page, daemon: PaidDaemon, tab = "特效工坊") {
  await page.addInitScript((locale) => localStorage.setItem("assetstudio.locale", locale), daemon.locale);
  await daemon.serve(page);
  await page.goto("/");
  await go(page, tab);
}
async function go(page: Page, tab: string) {
  const nav = page.getByRole("button", { name: tab, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page");
  }).toPass({ timeout: SLOW });
}
const picker = (page: Page) => page.getByRole("combobox", { name: "工作流", exact: true });
const tray = (page: Page) => page.getByRole("region", { name: "「图鉴」的表单" });
const field = (page: Page, id: string) => page.locator(`.wf-start [data-field="${id}"]`);
const start = (page: Page) => page.getByRole("button", { name: START });
const chip = (page: Page) => page.locator(".wf-use");
const asked = (page: Page) => page.getByRole("dialog");
/** The box of the workshop: what is written there answers a question that waits. */
const words = (page: Page) => page.getByRole("textbox", { name: "特效 AI 指令栏" });
const line = (page: Page) => page.getByRole("group", { name: "这次要做什么" });
async function choose(page: Page, name = NAME) {
  await expect(picker(page)).toBeVisible({ timeout: SLOW });
  await picker(page).selectOption({ label: name });
}
/** Fills in what the sample asks for. */
async function fill(page: Page, request = "厨房里的东西") {
  await page.getByRole("textbox", { name: "这本图鉴讲什么" }).fill(request);
  await field(page, "binding").getByRole("combobox").selectOption({ label: "活页" });
  await field(page, "spoken").getByRole("radio", { name: "是" }).click();
}
const starts = (daemon: PaidDaemon) => daemon.posts(/^\/workflow\/runs$/);

// ---------------------------------------------------------------- what is not on offer is not there

test("没有付费工作流时，工坊里没有任何价格、点数和表单，输入框照旧", async ({ page }) => {
  const daemon = new PaidDaemon("vfx", []);
  await open(page, daemon);
  const box = page.getByRole("textbox", { name: "特效 AI 指令栏" });
  await expect(box).toBeVisible({ timeout: SLOW });
  await expect.poll(() => daemon.catalogue.length).toBeGreaterThan(0);
  await expect(picker(page)).toHaveCount(0);
  await expect(page.locator(".wf-start, .wf-use")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "附加文件" })).toBeVisible();
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  const chart = page.getByRole("region", { name: "流程图" });
  await expect(chart).toContainText("制作");
  for (const place of [chart, page.locator(".wa-composer"), page.locator(".wf-stepper")]) await expect(place).not.toContainText(/付费|\d 点|退回|余额/);
  await page.keyboard.press("Escape");
  await box.fill("一团火");
  await box.press("Enter");
  await expect.poll(() => starts(daemon).map((one) => one.body)).toEqual([{ workflow: "vfx.standard", title: "一团火", input: { prompt: "一团火", attachments: [], context: expect.anything() } }].map((one) => {
    const { context: _, ...input } = one.input;
    return { ...one, input: expect.objectContaining(input) };
  }));
  await expect(chip(page)).toHaveCount(0);
});

// ---------------------------------------------------------------- the form

test("选中付费工作流后出现它的表单；开始之前看得到价格、余额、退回规则和发送的内容；一次发送交出全部字段和价格", async ({ page }) => {
  // One of another workshop is on sale as well: it is not in this one.
  const daemon = new PaidDaemon("vfx", [paidRow(), paidRow({ id: "workflow.elsewhere", assetId: "workflow.elsewhere", name: "别处的", domain: "sfx" })]);
  await open(page, daemon);
  await expect(picker(page)).toHaveValue("vfx.standard", { timeout: SLOW });
  expect(await picker(page).locator("option").allTextContents()).toEqual(["自带的", NAME]);
  await expect(tray(page)).toHaveCount(0);
  await choose(page);
  await expect(tray(page)).toContainText("按条目画出一本小图鉴");
  await expect(tray(page)).toContainText("余额 120 点");
  await expect(tray(page)).toContainText(RULE);
  // What only the free ones take is not there, and what stands in the row does not stand in the tray as well.
  await expect(page.getByRole("button", { name: "附加文件" })).toHaveCount(0);
  await expect(page.locator(".wf-start [data-field]")).toHaveCount(5);
  await expect(field(page, "request")).toHaveCount(0);

  await tray(page).getByRole("button", { name: "发送到服务器的内容" }).click();
  const sent = page.getByRole("dialog", { name: "发送到服务器的内容" });
  await expect(sent).toContainText("每个条目的分量和编号、纸张颜色、装订方式");
  await expect(sent.locator("dl > div", { hasText: "binding" })).toContainText("来自：装订方式");
  await expect(sent.locator("dl > div", { hasText: "weights" })).toContainText("来自：核对方案");
  await page.keyboard.press("Escape");
  await expect(sent).toHaveCount(0);

  await fill(page);
  await page.locator(".wf-start input[type=file]").first().setInputFiles(PNG);
  await expect(page.locator(".wf-start .wa-attach-tray")).toContainText("cup.png");
  await field(page, "entries").getByRole("spinbutton").fill("3");
  // Pressed twice before the first is answered: still one run and one payment.
  await start(page).evaluate((el) => { (el as HTMLButtonElement).click(); (el as HTMLButtonElement).click(); });
  await expect.poll(() => starts(daemon).length).toBe(1);
  expect(starts(daemon)[0].body).toEqual({
    workflow: "workflow.guide", title: "厨房里的东西",
    input: { request: "厨房里的东西", references: [{ type: "picture", path: expect.stringMatching(/\.png$/) }], binding: "ring", entries: 3, paper: null, stand: null, spoken: true, expectedCredits: 40 },
  });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  // The choices stay for the next one, what was written is gone; the form makes room.
  await expect(tray(page).getByRole("button", { name: "展开表单" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "这本图鉴讲什么" })).toHaveValue("");
  await tray(page).getByRole("button", { name: "展开表单" }).click();
  await expect(field(page, "binding").getByRole("combobox")).toHaveValue("ring");
  await expect(field(page, "entries").getByRole("spinbutton")).toHaveValue("2");
  await expect(page.locator(".wf-start .wa-attach-tray")).toHaveCount(0);
  await expect(tray(page)).toContainText("余额 80 点");
  expect(starts(daemon)).toHaveLength(1);
});

test("收起表单时写明还有几项要填；收起、换工作流、换工坊之后填的内容都在；没填完按开始只标出那些字段", async ({ page }) => {
  const daemon = new PaidDaemon();
  await open(page, daemon);
  await choose(page);
  await tray(page).getByRole("button", { name: "收起表单" }).click();
  await expect(tray(page).getByRole("button", { name: "展开表单，还有 2 项要填" })).toContainText("还有 2 项要填");
  await expect(tray(page)).toContainText(RULE);
  await expect(field(page, "binding")).toHaveCount(0);
  await start(page).click();
  await expect(field(page, "binding")).toContainText("需要填写");
  await expect(field(page, "spoken")).toContainText("需要填写");
  await expect(field(page, "paper")).not.toContainText("需要填写");
  await expect(page.getByRole("alert").filter({ hasText: "这本图鉴讲什么：需要填写" })).toBeVisible();
  expect(starts(daemon)).toEqual([]);

  await fill(page);
  await field(page, "entries").getByRole("spinbutton").fill("9");
  await field(page, "entries").getByRole("spinbutton").blur();
  await expect(field(page, "entries")).toContainText("要在这个范围里：1–4");
  await picker(page).selectOption({ label: "自带的" });
  await expect(tray(page)).toHaveCount(0);
  await go(page, "动作工坊");
  await go(page, "特效工坊");
  await choose(page);
  await expect(field(page, "entries").getByRole("spinbutton")).toHaveValue("9");
  await expect(field(page, "binding").getByRole("combobox")).toHaveValue("ring");
  await expect(page.getByRole("textbox", { name: "这本图鉴讲什么" })).toHaveValue("厨房里的东西");
  await field(page, "entries").getByRole("spinbutton").fill("4");
  await start(page).click();
  await expect.poll(() => starts(daemon).map((one) => one.body.input.entries)).toEqual([4]);
});

test("每种字段都有自己的控件；可空的能清空；不认识的类型写明名称，不给文本框", async ({ page }) => {
  const front = { ...FRONT, promptField: null, input: { ...EVERY_TYPE, paper: FRONT.input.paper, stand: FRONT.input.stand } } as PackageFront;
  const daemon = new PaidDaemon("vfx", [paidRow({ front })]);
  await open(page, daemon);
  await choose(page);
  // No field is the text box, and none takes pictures: neither is there.
  await expect(page.locator(".wf-start .wa-composer-row").getByRole("textbox")).toHaveCount(0);
  await expect(page.locator(".wf-start .wa-composer-row").getByRole("button", { name: /选择文件/ })).toHaveCount(0);

  await field(page, "words").getByRole("textbox").fill("短的");
  await field(page, "story").locator("textarea").fill("一\n二");
  await field(page, "size").getByRole("spinbutton").fill("2.5");
  await field(page, "loop").getByRole("radio", { name: "是" }).click();
  for (const name of ["结尾", "开头"]) await field(page, "parts").getByRole("button", { name }).or(field(page, "parts").getByRole("checkbox", { name })).click();
  await field(page, "tone").locator("input[type=file]").setInputFiles({ name: "bell.wav", mimeType: "audio/wav", buffer: Buffer.from("RIFF") });
  await expect(field(page, "tone")).toContainText("bell.wav");
  await field(page, "paperwork").locator("input[type=file]").setInputFiles([{ name: "a.txt", mimeType: "text/plain", buffer: Buffer.from("a") }, { name: "b.txt", mimeType: "text/plain", buffer: Buffer.from("b") }]);
  await expect(field(page, "paperwork")).toContainText("b.txt");
  await field(page, "tone").getByRole("button", { name: /移除/ }).click();
  await expect(field(page, "tone")).not.toContainText("bell.wav");
  await start(page).click();
  await expect.poll(() => starts(daemon).length).toBe(1);
  const { input } = starts(daemon)[0].body;
  expect(input).toEqual({
    words: "短的", story: "一\n二", size: 2.5, loop: true, parts: expect.arrayContaining(["head", "tail"]), colours: [], tone: null, clip: null,
    paperwork: [{ type: "file", path: expect.stringMatching(/a\.txt$/) }, { type: "file", path: expect.stringMatching(/b\.txt$/) }], paper: null, stand: null, expectedCredits: 40,
  });
  expect(starts(daemon)[0].body.title).toBe("图鉴");
});

test("表单里有页面不认识的类型时，在它的位置写明类型名称", async ({ page }) => {
  const front = { ...FRONT, input: { ...FRONT.input, odd: { type: "string", format: "hologram", label: { "zh-CN": "全息图", en: "Hologram" } } } } as unknown as PackageFront;
  await open(page, new PaidDaemon("vfx", [paidRow({ front })]));
  await choose(page);
  await expect(field(page, "odd")).toContainText("hologram");
  await expect(field(page, "odd").getByRole("textbox")).toHaveCount(0);
  await expect(field(page, "binding").getByRole("combobox")).toBeVisible();
});

for (const [domain, tab] of [["model_3d", "3D 模型"], ["scene", "场景导演台"]] as const) {
  test(`${tab}：付费工作流用同一张表单`, async ({ page }) => {
    const daemon = new PaidDaemon(domain);
    await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
    await open(page, daemon, tab);
    await choose(page);
    await expect(tray(page)).toContainText(RULE);
    await fill(page);
    await start(page).click();
    await expect.poll(() => starts(daemon).map((one) => [one.body.workflow, one.body.input.expectedCredits])).toEqual([["workflow.guide", 40]]);
  });
}

// ---------------------------------------------------------------- what stands in the way of a start

test("没登录、没有方案、点数不够，一次只说一件事，代替开始按钮", async ({ page }) => {
  const daemon = new PaidDaemon("vfx", [paidRow({ access: "login" })]);
  daemon.signedIn = false;
  await open(page, daemon);
  await choose(page);
  const row = page.locator(".wf-start .wa-composer-row"), change = async (more: Parameters<typeof paidRow>[0]) => {
    daemon.rows = [paidRow(more)];
    await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-presets-changed")));
  };
  await expect(row.getByRole("button", { name: "登录", exact: true })).toBeEnabled();
  await expect(start(page)).toHaveCount(0);
  await expect(tray(page)).not.toContainText("余额");
  await expect(tray(page)).toContainText(RULE);

  daemon.signedIn = true;
  daemon.credits = 25;
  await change({ access: "plan" });
  await expect(row.getByRole("button", { name: "查看方案" })).toBeEnabled();
  await expect(row.getByRole("button", { name: "登录", exact: true })).toHaveCount(0);
  await expect(row).not.toContainText("还差");

  await change({});
  await expect(row).toContainText("还差 15 点");
  await expect(start(page)).toBeDisabled();
  await expect(row.getByRole("button", { name: "获取点数" })).toBeEnabled();
  await page.getByRole("textbox", { name: "这本图鉴讲什么" }).press("Enter");
  // Bought in the browser: coming back to the window is enough.
  daemon.credits = 40;
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await expect(start(page)).toBeEnabled();
  await expect(row).not.toContainText("还差");
  expect(starts(daemon)).toEqual([]);
});

test("被拒绝的开始在原处说明原因，填的内容不丢，改好以后要再点一次", async ({ page }) => {
  const daemon = new PaidDaemon();
  await open(page, daemon);
  await choose(page);
  await fill(page);
  const alert = page.locator(".wf-start .banner");

  daemon.refuses = { status: 422, code: "WORKFLOW_FORM", detail: "表单里有字段不对", fields: { entries: "最多只有 2 个条目可用" } };
  await start(page).click();
  await expect(field(page, "entries")).toContainText("最多只有 2 个条目可用");
  await expect(alert).toHaveCount(0);
  await field(page, "entries").getByRole("spinbutton").fill("1");
  await expect(field(page, "entries")).not.toContainText("最多只有 2 个条目可用");

  daemon.refuses = { status: 409, code: "WORKFLOW_NOT_READY", detail: "还没有准备好", missing: [{ needs: "imageChannel", anyOf: ["imageChannel"], detail: "no channel" }, { needs: "dialogueModel or agentCli", anyOf: ["dialogueModel", "agentCli"], detail: "none" }] };
  await start(page).click();
  await expect(alert).toContainText("开始之前还要准备好");
  await expect(alert.getByRole("listitem")).toHaveText([/^生图渠道去设置$/, /^对话模型或一个 Agent 程序去设置$/]);
  await alert.getByRole("button", { name: "去设置" }).first().click();
  await expect(page.locator(".sw-window")).toBeVisible();
  await page.keyboard.press("Escape");

  // A new price: both are named, the button shows the new one, and nothing starts by itself.
  daemon.rows = [paidRow({ price: 55 })];
  daemon.refuses = { status: 409, code: "PRICE_CHANGED", detail: "价格变了", cost: 55 };
  await start(page).click();
  await expect(alert).toContainText("价格从 40 点变成了 55 点");
  await expect(page.getByRole("button", { name: "开始 · 55 点" })).toBeEnabled();
  await expect(picker(page).locator("option:checked")).toHaveText("图鉴 · 55 点");

  const reads = daemon.catalogue.length;
  daemon.rows = [paidRow({ price: 55, version: 2, versionId: "v2" })];
  daemon.refuses = { status: 409, code: "VERSION_CHANGED", detail: "换了版本" };
  await page.getByRole("button", { name: "开始 · 55 点" }).click();
  await expect(alert).toContainText("这个工作流刚更新过，列表已经重新读取");
  expect(daemon.catalogue.slice(reads).some((query) => query.get("refresh") === "true")).toBe(true);

  daemon.refuses = { status: 503, code: "CLOUD_UNREACHABLE", detail: "连不上服务器，请稍后再试" };
  await page.getByRole("button", { name: "开始 · 55 点" }).click();
  await expect(alert).toContainText("连不上服务器，请稍后再试");

  expect(starts(daemon).map((one) => one.body.input.expectedCredits)).toEqual([40, 40, 40, 55, 55]);
  await expect(page.getByRole("textbox", { name: "这本图鉴讲什么" })).toHaveValue("厨房里的东西");
  await expect(field(page, "binding").getByRole("combobox")).toHaveValue("ring");
  daemon.refuses = null;
  await page.getByRole("button", { name: "开始 · 55 点" }).click();
  await expect(alert).toHaveCount(0);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  expect(starts(daemon).at(-1)!.body.input).toMatchObject({ entries: 1, binding: "ring", expectedCredits: 55 });
});

test("流程图里先看清楚：步骤、价格和规则、发送的内容、要准备什么、脚本会做什么、支持的电脑", async ({ page }) => {
  await open(page, new PaidDaemon());
  await choose(page);
  await tray(page).getByRole("button", { name: "流程图" }).click();
  const chart = page.getByRole("region", { name: "流程图" }), facts = chart.getByRole("region", { name: "价格和说明" });
  await expect(chart.locator(".wf-gnode")).toHaveCount(18);
  // Price and rule are the first thing read; the form gives its room to them.
  await expect(facts.getByText("40 点", { exact: true })).toBeInViewport({ ratio: 1 });
  await expect(tray(page).getByRole("button", { name: /展开表单/ })).toBeVisible();
  await expect(chart).toContainText("按条目画出一本小图鉴");
  await expect(facts).toContainText("40 点");
  await expect(facts).toContainText(RULE);
  await expect(facts.locator("dl > div", { hasText: "需要准备" })).toContainText("Blender");
  // One thing that does for two needs is named once.
  await expect(facts).toContainText("对话模型");
  await expect(facts).not.toContainText("对话模型或一个 Agent 程序");
  await expect(facts.locator("dl > div", { hasText: "按表单的选择还需要" })).toContainText("一个 Agent 程序");
  await expect(facts.locator("dl > div", { hasText: "它的脚本会" })).toContainText("启动程序");
  await expect(facts.locator("dl > div", { hasText: "支持的电脑" })).toContainText("Windows x64");
  await facts.getByRole("button", { name: "发送到服务器的内容" }).click();
  await expect(page.getByRole("dialog", { name: "发送到服务器的内容" })).toContainText("每个条目的分量和编号");
});

// ---------------------------------------------------------------- the credits of a run

test("运行时写明点数能不能退回；结束并退回之前问一次，退回后只能重新开始，重新开始先写明价格", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("running", "plan");
  await open(page, daemon);
  await expect(chip(page)).toHaveText("40 点 · 可退回", { timeout: SLOW });
  await chip(page).click();
  const box = page.getByRole("dialog", { name: "40 点 · 可退回" });
  await expect(box).toContainText("「计算版面」开始之前结束会退回点数，之后不退。");
  await expect(box).toContainText(/到 \d{4}年\d+月\d+日 还没有接着做/);
  await expect(box).toContainText("中途重试、重画不另收。");
  await box.getByRole("button", { name: "结束并退回点数" }).click();
  await expect(box).toContainText("这次制作不能再接着做");
  expect(daemon.posts(/\/end$/)).toEqual([]);
  // Refused: the reason stands there, and the run is as it was.
  daemon.keeps = { status: 409, code: "KEY_STEP_DONE", detail: "服务器已经算出了结果，点数不再退回" };
  await box.getByRole("button", { name: "结束这次制作" }).click();
  await expect(box.getByRole("alert")).toContainText("服务器已经算出了结果，点数不再退回");
  daemon.keeps = null;
  await box.getByRole("button", { name: "结束这次制作" }).click();
  await expect(chip(page)).toHaveText("点数已退回");
  const bar = page.locator(".wf-bar");
  await expect(bar).toContainText("已结束，点数已退回");
  await expect(bar.getByRole("button")).toHaveText(["重新开始"]);
  await page.keyboard.press("Escape");

  await bar.getByRole("button", { name: "重新开始" }).click();
  const again = page.getByRole("dialog", { name: "重新开始" });
  await expect(again).toContainText(RULE);
  await expect(again).toContainText("余额 160 点");
  daemon.refuses = { status: 409, code: "PRICE_CHANGED", detail: "价格变了", cost: 55 };
  daemon.rows = [paidRow({ price: 55 })];
  await again.getByRole("button", { name: START }).click();
  await expect(again.getByRole("alert")).toContainText("价格从 40 点变成了 55 点");
  daemon.refuses = null;
  await again.getByRole("button", { name: "开始 · 55 点" }).click();
  await expect.poll(() => daemon.posts(/\/again$/).map((one) => one.body)).toEqual([{ input: { expectedCredits: 40 } }, { input: { expectedCredits: 55 } }]);
  await expect(again).toHaveCount(0);
});

test("停下的付费制作：接着做不提价格；还能退回时旁边有退回的按钮，用掉以后没有；状态读不到时能再读", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("failed", "order", { error: "出错了" });
  await open(page, daemon);
  const bar = page.locator(".wf-bar");
  await expect(bar.getByRole("button", { name: "结束并退回点数" })).toBeVisible({ timeout: SLOW });
  await bar.getByRole("button", { name: "结束并退回点数" }).click();
  const box = page.getByRole("dialog", { name: "结束并退回点数" });
  await expect(box).toContainText("40 点会回到账号");
  await box.getByRole("button", { name: "不结束" }).click();
  await expect(box).toHaveCount(0);
  // Too late by now: the reason stands where it was asked for, also when there is nothing to end any more.
  await bar.getByRole("button", { name: "结束并退回点数" }).click();
  daemon.keeps = { status: 409, code: "KEY_STEP_DONE", detail: "服务器已经算出了结果，点数不再退回" };
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await box.getByRole("button", { name: "结束这次制作" }).click();
  await expect(chip(page)).toHaveText("40 点 · 已使用");
  await expect(box.getByRole("alert")).toContainText("服务器已经算出了结果，点数不再退回");
  await page.keyboard.press("Escape");
  await expect(bar.getByRole("button", { name: "结束并退回点数" })).toHaveCount(0);

  daemon.useFails = true;
  daemon.begin("running", "looks");
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await bar.getByRole("button", { name: "重试", exact: true }).click();
  await expect.poll(() => daemon.posts(/\/recover$/).map((one) => one.body)).toEqual([{}]);
  // What was read last stays, and says that it could not be read again.
  await chip(page).click();
  await expect(page.getByRole("dialog", { name: "40 点 · 已使用" }).getByRole("alert")).toContainText("连不上服务器");
  await page.reload();
  await go(page, "特效工坊");
  await expect(page.getByRole("button", { name: "点数状态没有读到" })).toBeVisible({ timeout: SLOW });
  daemon.useFails = false;
  await page.getByRole("button", { name: "点数状态没有读到" }).click();
  await expect(chip(page)).toHaveText("40 点 · 已使用");
  await chip(page).click();
  const used = page.getByRole("dialog", { name: "40 点 · 已使用" });
  await expect(used).toContainText("点数不再退回");
  await expect(used.getByRole("button")).toHaveCount(0);
});

const EXPORTED = "已导出，这次制作结束。导出的文件可以用别的工具修改；要重新做请再开始一次", LAST = "导出后这次制作就结束，不能再重做";
const EXPORTED_AT = new Date(2026, 11, 24, 9, 30).getTime() / 1000;
const handed = { deliveries: [{ name: "图鉴", archive: "hand/图鉴.zip", files: [{ src: "hand/图鉴/cup.png", name: "cup.png", kind: "picture" as const }] }] };
const jug = [{ id: "c1", graph: "page", componentId: null, title: "水壶", status: "completed", currentNode: null, currentLabel: null, error: null, updatedAt: "2026-12-25T00:00:00Z", stopping: false, recoverable: false,
  steps: [{ id: "pages", label: "制作书页", status: "done", canRedo: true }] }] as never;

test("导出结束这次制作：原来能重做的地方只有一行说明，交付的文件还能再保存；免费的照旧可以重做", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("completed", null, { ...handed, children: jug });
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: EXPORTED_AT };
  await open(page, daemon);
  await expect(chip(page)).toHaveText("40 点 · 已导出", { timeout: SLOW });
  await chip(page).click();
  const box = page.getByRole("dialog", { name: "40 点 · 已导出" });
  await expect(box).toContainText("结果在 2026年12月24日 09:30 导出，点数不再退回。");
  await expect(box).toContainText(EXPORTED);
  await expect(box.getByRole("button")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(page.locator(".wf-bar", { hasText: "已交付：图鉴" }).getByRole("button", { name: "保存压缩包" })).toBeEnabled();

  // A step, a stage and a part: none of them is done again.
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  const chart = page.getByRole("region", { name: "流程图" });
  for (const step of ["arrange", "pages", "hand"]) {
    await chart.locator(`.wf-gnode[data-node="${step}"]`).click();
    await expect(chart.locator(".wf-ginfo dd:empty")).toHaveCount(0);
    await expect(chart.getByRole("note")).toHaveText([EXPORTED]);
    await expect(chart.getByRole("button", { name: /重新运行|重做/ })).toHaveCount(0);
  }
  await page.keyboard.press("Escape");
  await page.locator(".wf-stepper").getByRole("button", { name: /书页/ }).click();
  const stage = page.getByRole("dialog", { name: "书页" });
  await expect(stage.getByRole("note")).toHaveText([EXPORTED]);
  await expect(stage).toContainText("水壶");
  await expect(stage.getByRole("button", { name: "查看产出" })).toBeEnabled();
  await expect(stage.getByRole("button", { name: /重新运行|重做/ })).toHaveCount(0);

  // What costs nothing is done again after it was handed over as before.
  daemon.begin("completed", null, { ...handed, workflow: "vfx.standard" });
  await page.reload();
  await go(page, "特效工坊");
  await expect(page.locator(".wf-bar", { hasText: "已交付：图鉴" })).toBeVisible({ timeout: SLOW });
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  await chart.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(() => daemon.posts(/\/rollback$/).map((one) => one.body)).toEqual([{ nodeId: "make" }]);
  await expect(chart.getByRole("note")).toHaveCount(0);
  await expect(chip(page)).toHaveCount(0);
});

test("页面还不知道已经导出时，被拒绝的重做写出原因，然后换成说明", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("failed", "build", { error: "出错了" });
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await open(page, daemon);
  await expect(chip(page)).toHaveText("40 点 · 已使用", { timeout: SLOW });
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  const chart = page.getByRole("region", { name: "流程图" });
  // Said at the step that hands over, before it does.
  for (const step of ["keep", "hand"]) {
    await chart.locator(`.wf-gnode[data-node="${step}"]`).click();
    await expect(chart.getByRole("note")).toHaveText([LAST]);
  }
  await chart.locator('.wf-gnode[data-node="arrange"]').click();
  await expect(chart.getByRole("note")).toHaveCount(0);
  const why = "这次制作已经导出，不能再重做；导出的文件可以用别的工具修改，要重新做请再开始一次";
  daemon.declines = { status: 409, code: "WORKFLOW_EXPORTED", detail: why };
  daemon.use = { ...daemon.use, exportedAt: EXPORTED_AT } as typeof daemon.use;
  await chart.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect(page.getByRole("alert").filter({ hasText: why })).toBeVisible();
  await expect(chip(page)).toHaveText("40 点 · 已导出");
  await expect(chart.getByRole("note")).toHaveText([EXPORTED]);
  await expect(chart.getByRole("button", { name: "从这一步重新运行" })).toHaveCount(0);
});

test("服务器没有回答导出时什么都没交付，接着做就行；导出过又停下的只能做完，不能重做也不能退回", async ({ page }) => {
  const daemon = new PaidDaemon();
  const why = "我们的服务器没有回答，所以还没有交付任何东西。已经做好的都保留着，联网后可以接着做，不再扣点数";
  daemon.begin("failed", "hand", { error: why });
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await open(page, daemon);
  const bar = page.locator(".wf-bar");
  await expect(bar).toContainText(why, { timeout: SLOW });
  await expect(chip(page)).toHaveText("40 点 · 已使用");
  await expect(page.getByText("已交付")).toHaveCount(0);
  await expect(page.getByRole("note")).toHaveCount(0);
  await bar.getByRole("button", { name: "重试", exact: true }).click();
  await expect.poll(() => daemon.posts(/\/recover$/).map((one) => one.body)).toEqual([{}]);

  // The library has got something already, and the step after that did not come to its end. The run says so itself: the
  // cloud need not be reached for it.
  daemon.begin("failed", "also", { error: "没有空间了", closed: true, children: jug });
  daemon.useFails = true;
  await page.reload();
  await go(page, "特效工坊");
  await expect(page.getByRole("button", { name: "点数状态没有读到" })).toBeVisible({ timeout: SLOW });
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  const chart = page.getByRole("region", { name: "流程图" });
  await chart.locator('.wf-gnode[data-node="arrange"]').click();
  await expect(chart.getByRole("note")).toHaveText([EXPORTED]);
  await expect(chart.getByRole("button", { name: /重新运行|重做/ })).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(bar.getByRole("button", { name: "结束并退回点数" })).toHaveCount(0);
  await bar.getByRole("button", { name: "重试", exact: true }).click();
  await expect.poll(() => daemon.posts(/\/recover$/)).toHaveLength(2);
});

test("结束时才知道已经导出：写出原因，点数不退，之后不再提供结束", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("failed", "hand", { error: "出错了" });
  await open(page, daemon);
  const bar = page.locator(".wf-bar"), end = bar.getByRole("button", { name: "结束并退回点数" });
  await end.click({ timeout: SLOW });
  daemon.keeps = { status: 409, code: "RUN_EXPORTED", detail: "结果已经导出，点数不再退回" };
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: EXPORTED_AT };
  const box = page.getByRole("dialog", { name: "结束并退回点数" });
  await box.getByRole("button", { name: "结束这次制作" }).click();
  await expect(box.getByRole("alert")).toContainText("结果已经导出，点数不再退回");
  await expect(chip(page)).toHaveText("40 点 · 已导出");
  await page.keyboard.press("Escape");
  await expect(end).toHaveCount(0);
  await expect(bar.getByRole("button", { name: "重试", exact: true })).toBeEnabled();
});

// ---------------------------------------------------------------- the questions

const question = (nodeId: string, more: Partial<InterruptRequest>): InterruptRequest => ({
  interruptId: "q-" + nodeId, runId: "p1", domain: "vfx", nodeId, kind: "gallery_review", title: "问题", summary: "", items: [], assetId: null, options: [], createdAt: 1, expiresAt: null, data: {}, ...more,
}) as InterruptRequest;
/** Twice as wide as high. */
const WIDE = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAASwAAACWCAIAAADrOSKFAAABTUlEQVR42u3TQQ0AMAgAsTFdCEMislBB+LQSLrnoygfc+RKACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhIAJwYSACcGEgAnBhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYELAhGBCwIRgQsCEYEIwIWBCMCFgQjAhYEIwIWBCMCFgQjAhYEIwIWBCMCFgQjAhYEIwIbBlAEhnAqhyfVZGAAAAAElFTkSuQmCC", "base64");
const entries = (names: string[]) => names.map((name, n) => ({ id: String(n + 1), label: name, status: n === 1 ? "warning" : "pending", imageUrl: `looks/${n + 1}.png`, meta: n === 1 ? { audit: "边缘有点糊" } : {} }));

test("确认：给出内容、要填的字段和按意见修改；没填完不能通过", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("waiting_human", "agree", { pending: 1, interrupts: [question("agree", {
    kind: "form_confirm", title: "就做这些条目吗", items: [{ id: "cup", label: "杯子", status: "pending", imageUrl: null, meta: {} }] as never,
    options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "replan", label: "按意见修改", style: "secondary", requiresNote: true }, { action: "approve", label: "确认", style: "primary" }],
    data: { ask: "confirm", whole: [[{ name: "杯子", weight: 1 }, { name: "锅", weight: 2 }]], fields: [
      { id: "title", label: "书名", type: "text", value: "Guide", optional: false, box: "text", least: 1, most: 60 },
      { id: "lead", label: "放在封面的条目", type: "select", value: null, optional: false, options: [{ id: "cup", label: "杯子" }, { id: "pan", label: "锅" }] },
      { id: "copies", label: "印几份", type: "number", value: 1, optional: false, min: 1, max: 9, step: 1 }] },
  })] });
  await open(page, daemon);
  const box = asked(page);
  await expect(box).toContainText("就做这些条目吗", { timeout: SLOW });
  await expect(box.getByRole("group", { name: "整体" }).getByRole("row")).toHaveCount(3);
  await expect(box.locator("[data-item=cup]")).toContainText("杯子");
  await expect(box.locator("[data-item=cup]").getByRole("radio")).toHaveCount(0);
  await expect(box).not.toContainText("没有预览图"); // none of these entries is to have one
  await expect(box.getByText("还有 1 项要填")).toBeVisible();
  const approve = box.getByRole("button", { name: "确认", exact: true });
  await expect(approve).toBeDisabled();
  await box.locator('[data-field="lead"]').getByRole("combobox").selectOption({ label: "锅" });
  await box.locator('[data-field="copies"]').getByRole("spinbutton").fill("12");
  await expect(box.locator('[data-field="copies"]')).toContainText("要在这个范围里：1–9");
  await expect(approve).toBeDisabled();
  await box.locator('[data-field="copies"]').getByRole("spinbutton").fill("3");
  await approve.click();
  await expect.poll(() => daemon.posts(/\/resume$/).map((one) => one.body)).toEqual([expect.objectContaining({ interruptId: "q-agree", action: "approve", formValues: { title: "Guide", lead: "pan", copies: 3 } })]);
  expect(daemon.posts(/\/resume$/)[0].body).not.toHaveProperty("itemDecisions");
});

test("选一个：选定之前不能通过，只交出选中的那一个；都不用时可以写想要什么", async ({ page }) => {
  const daemon = new PaidDaemon();
  const ask = question("look", {
    title: "所有书页都照哪一张画", items: entries(["一", "二", "三"]) as never, data: { ask: "pick", whole: [], fields: [] },
    options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "replan", label: "都不用，重新做", style: "secondary" }, { action: "approve", label: "用选中的", style: "primary" }],
  });
  daemon.begin("waiting_human", "look", { pending: 1, interrupts: [ask] });
  for (const n of [1, 2, 3]) daemon.files[`looks/${n}.png`] = { body: WIDE, type: "image/png" };
  await open(page, daemon);
  const box = asked(page), approve = box.getByRole("button", { name: "用选中的" });
  await expect(box.locator("[data-item]")).toHaveCount(3, { timeout: SLOW });
  // In the order of the workflow, with what is wrong with one on it.
  await expect(box.locator("[data-item]").nth(1)).toContainText("边缘有点糊");
  // Nothing of a picture is cut away.
  await expect(box.locator(".wf-sheet img").first()).toHaveCSS("object-fit", "contain");
  await expect(approve).toBeDisabled();
  await expect(box).toContainText("先选一个");
  await box.getByRole("radio", { name: "选「一」" }).click();
  await box.getByRole("radio", { name: "选「三」" }).click();
  await expect(box.getByRole("radio", { checked: true })).toHaveCount(1);
  await expect(box.getByRole("radio", { name: "选「三」" })).toContainText("已选");
  await approve.click();
  await expect.poll(() => daemon.posts(/\/resume$/).map((one) => one.body)).toEqual([expect.objectContaining({ action: "approve", itemDecisions: { "3": { accept: true, pick: true } } })]);

  daemon.sent = [];
  daemon.begin("waiting_human", "look", { pending: 1, interrupts: [{ ...ask, interruptId: "q-2" }] });
  await page.reload();
  await go(page, "特效工坊");
  await words(page).fill("要水彩的");
  await box.getByRole("button", { name: "都不用，重新做" }).click();
  await expect.poll(() => daemon.posts(/\/resume$/).map((one) => one.body)).toEqual([expect.objectContaining({ action: "replan", note: "要水彩的" })]);
  expect(daemon.posts(/\/resume$/)[0].body).not.toHaveProperty("itemDecisions");
});

test("逐个通过或打回：打回一个以后不能全部通过，意见跟着那一个；整体按类型显示在同一行的最前面", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("waiting_human", "accept", { pending: 1, interrupts: [question("accept", {
    title: "哪些页要重做", items: entries(["杯子", "锅"]) as never,
    data: { ask: "accept", whole: [{ type: "picture", path: "arrange/sheet.png" }, { type: "sound", path: "arrange/title.wav" }, "一共 2 页"], fields: [{ id: "copies", label: "印几份", type: "number", value: 1, optional: false, min: 1, max: 9, step: 1 }] },
    options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "revise", label: "重做打回的", style: "primary" }, { action: "approve", label: "全部通过", style: "primary" }],
  })] });
  await open(page, daemon);
  const box = asked(page), whole = box.getByRole("group", { name: "整体" });
  await expect(box.locator("[data-item]")).toHaveCount(2, { timeout: SLOW });
  await expect(whole.locator("img")).toHaveCount(1);
  // Wide enough to be played.
  await expect.poll(async () => (await whole.locator("audio").boundingBox())?.width ?? 0).toBeGreaterThan(200);
  await expect(whole).toContainText("一共 2 页");
  await expect(box.getByRole("button", { name: "全部通过" })).toBeEnabled();
  await box.locator('[data-item="2"]').getByRole("radio", { name: "打回重做" }).click();
  await expect(box.getByRole("button", { name: "全部通过" })).toHaveCount(0);
  await box.locator('[data-item="2"]').getByRole("textbox").fill("把手画圆");
  await box.getByRole("button", { name: "重做打回的" }).click();
  await expect.poll(() => daemon.posts(/\/resume$/).map((one) => one.body)).toEqual([expect.objectContaining({
    action: "revise", itemDecisions: { "1": expect.objectContaining({ accept: true }), "2": expect.objectContaining({ accept: false, note: "把手画圆" }) } })]);
});

test("有结果等着答复时，选着付费工作流，输入框写的也是答复，没有表单和价格；点掉它，表单和写的话都在", async ({ page }) => {
  const daemon = new PaidDaemon();
  await open(page, daemon);
  await choose(page);
  daemon.begin("waiting_human", "look", { pending: 1, interrupts: [PICK()] });
  await page.reload();
  await go(page, "特效工坊");
  await expect(line(page).getByRole("status")).toHaveText("答复", { timeout: SLOW });
  await expect(line(page)).toContainText("所有书页都照哪一张画");
  await expect(page.locator(".wf-start")).toHaveCount(0);
  await expect(picker(page)).toHaveCount(0);
  await expect(start(page)).toHaveCount(0);
  await words(page).fill("要水彩的");
  daemon.declines = { status: 422, code: "BAD", detail: "模型现在不在线" };
  await words(page).press("Enter");
  await expect(asked(page).getByRole("alert")).toContainText("模型现在不在线");
  await expect(words(page)).toHaveValue("要水彩的");
  daemon.declines = null;
  const answers = () => daemon.posts(/\/resume$/).map((one) => one.body);
  expect(answers()).toEqual([expect.objectContaining({ interruptId: "q-look", action: "replan", note: "要水彩的" })]);

  await line(page).getByRole("button", { name: "不答复它，改为提新的要求" }).click();
  await expect(line(page).getByRole("status")).not.toHaveText("答复");
  await expect(tray(page)).toContainText(RULE);
  await tray(page).getByRole("button", { name: /展开表单/ }).click();
  await expect(page.getByRole("textbox", { name: "这本图鉴讲什么" })).toHaveValue("要水彩的");
  await fill(page);
  await start(page).click();
  await expect.poll(() => starts(daemon).map((one) => one.body.input.request)).toEqual(["厨房里的东西"]);
  expect(answers()).toHaveLength(1);
});

/** The part of the panel the cards are in. */
const within = async (page: Page, what: Locator) => {
  const [inner, at] = [await page.locator(".wf-ov-body").boundingBox(), await what.boundingBox()];
  return !!inner && !!at && at.height > 0 && at.y >= inner.y - 1 && at.y + at.height <= inner.y + inner.height + 1;
};
const PICK = (names = ["杯子", "锅", "水壶"]) => question("look", {
  title: "所有书页都照哪一张画", items: entries(names) as never, data: { ask: "pick", whole: [], fields: [] },
  options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "replan", label: "都不用，重新做", style: "secondary" }, { action: "approve", label: "用选中的", style: "primary" }],
});
const ACCEPT = () => question("accept", {
  title: "哪些页要重做", items: entries(["杯子", "锅", "水壶"]) as never, data: { ask: "accept", whole: [{ type: "picture", path: "arrange/sheet.png" }], fields: [] },
  options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "revise", label: "重做打回的", style: "primary" }, { action: "approve", label: "全部通过", style: "primary" }],
});

for (const [width, height, locale, tab] of [[1100, 720, "zh-CN", "特效工坊"], [1100, 720, "de", "VFX-Studio"], [1440, 900, "zh-CN", "特效工坊"]] as const) {
  test(`一张卡片的图和按钮一起看得见：${width}×${height} ${locale}`, async ({ page }) => {
    await page.setViewportSize({ width, height });
    const daemon = new PaidDaemon();
    daemon.locale = locale;
    for (const name of ["looks/1.png", "looks/2.png", "looks/3.png", "arrange/sheet.png"]) daemon.files[name] = { body: WIDE, type: "image/png" };
    daemon.begin("waiting_human", "look", { pending: 1, interrupts: [PICK()] });
    await open(page, daemon, tab);
    const box = asked(page), foot = box.locator(".wf-ov-foot");
    await expect(box.locator("[data-item] img")).toHaveCount(3, { timeout: SLOW });
    for (const n of [0, 1, 2]) {
      await expect.poll(() => within(page, box.locator(".wf-sheet").nth(n))).toBe(true);
      await expect.poll(() => within(page, box.getByRole("radio").nth(n))).toBe(true);
      expect((await box.locator(".wf-sheet").nth(n).boundingBox())!.height).toBeGreaterThan(60);
    }
    // One line of buttons below them.
    expect((await foot.boundingBox())!.height).toBeLessThan(50);

    daemon.begin("waiting_human", "accept", { pending: 1, interrupts: [ACCEPT()] });
    await page.reload();
    await go(page, tab);
    await expect(box.locator("[data-item] img")).toHaveCount(3, { timeout: SLOW });
    // What the pages make together stands in the row with the first of them.
    const whole = box.getByRole("group", { name: locale === "de" ? "Im Ganzen" : "整体" }), first = box.locator("[data-item]").first();
    await expect.poll(() => within(page, whole.locator("img"))).toBe(true);
    await expect.poll(() => within(page, first.locator(".wf-sheet"))).toBe(true);
    await expect.poll(() => within(page, first.getByRole("radiogroup"))).toBe(true);
    expect((await whole.boundingBox())!.y).toBeCloseTo((await first.boundingBox())!.y, 0);
    // Sent back, what is to be changed is written in the same view.
    await first.getByRole("radio").nth(1).click();
    await expect(first.getByRole("textbox")).toBeFocused();
    await expect.poll(() => within(page, first.locator(".wf-note"))).toBe(true);
  });
}

test("提问可以在大窗口里看：选好的、写好的、打回的两边都在，在那里也能回答；不会自己弹出来", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  const daemon = new PaidDaemon();
  for (const name of ["looks/1.png", "looks/2.png", "looks/3.png", "arrange/sheet.png"]) daemon.files[name] = { body: WIDE, type: "image/png" };
  daemon.begin("waiting_human", "look", { pending: 1, interrupts: [PICK()] });
  await open(page, daemon);
  const box = asked(page), large = page.locator('[role=dialog][aria-modal="true"]'), widen = page.getByRole("button", { name: "在大窗口里看" });
  await expect(box.locator("[data-item]")).toHaveCount(3, { timeout: SLOW });
  await expect(large).toHaveCount(0);
  await box.getByRole("radio", { name: "选「水壶」" }).click();
  const small = (await box.locator(".wf-sheet").first().boundingBox())!;
  await widen.click();
  await expect(large).toHaveAccessibleName("所有书页都照哪一张画");
  await expect(box).toHaveCount(1); // the question is there once
  await expect(large.getByRole("radio", { name: "选「水壶」" })).toBeChecked();
  expect((await large.locator(".wf-sheet").first().boundingBox())!.height).toBeGreaterThan(2 * small.height);
  await large.getByRole("radio", { name: "选「锅」" }).click();
  await large.getByPlaceholder("都不用的话，说明想要什么（可不写）").fill("要水彩的");
  // Escape closes the enlarged picture first, then the window; the question stays open.
  await large.getByRole("button", { name: "放大 锅" }).click();
  await expect(page.getByRole("dialog", { name: "锅" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog", { name: "锅" })).toHaveCount(0);
  await expect(large).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(large).toHaveCount(0);
  await expect(box.getByRole("radio", { name: "选「锅」" })).toBeChecked();
  await expect(words(page)).toHaveValue("要水彩的");

  daemon.begin("waiting_human", "accept", { pending: 1, interrupts: [ACCEPT()] });
  await page.reload();
  await go(page, "特效工坊");
  await expect(box.locator("[data-item]")).toHaveCount(3, { timeout: SLOW });
  await expect(large).toHaveCount(0);
  await box.locator('[data-item="2"]').getByRole("radio", { name: "打回重做" }).click();
  const why = box.locator('[data-item="2"]').getByRole("textbox");
  await expect(why).toBeFocused();
  await expect.poll(() => within(page, box.locator('[data-item="2"] .wf-note'))).toBe(true); // with its frame
  // It takes no more of the low panel than it needs, and never cuts a line in half.
  const lines = () => why.evaluate((el) => { const css = getComputedStyle(el); return Math.round((el.clientHeight - parseFloat(css.paddingTop) - parseFloat(css.paddingBottom)) / parseFloat(css.lineHeight) * 100) / 100; });
  await expect.poll(lines).toBe(1);
  await why.fill("把手画圆，杯口再宽一点，底座不要变，颜色也不要动，影子淡一些");
  await expect.poll(lines).toBe(2);
  await why.fill("把手画圆");
  await widen.click();
  await expect(large.locator('[data-item="2"]').getByRole("textbox")).toHaveValue("把手画圆");
  await expect(large.locator('[data-item="2"]').getByRole("radio", { name: "打回重做" })).toBeChecked();
  await large.getByRole("button", { name: "重做打回的" }).click();
  await expect.poll(() => daemon.posts(/\/resume$/).map((one) => one.body)).toEqual([expect.objectContaining({
    action: "revise", itemDecisions: expect.objectContaining({ "2": expect.objectContaining({ accept: false, note: "把手画圆" }) }) })]);
});

test("提问回答完就收起，电脑忙的时候也不报错", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  // A busy computer: what React puts off until after the picture comes some pictures later.
  await page.addInitScript(() => {
    const send = MessagePort.prototype.postMessage;
    MessagePort.prototype.postMessage = function (this: MessagePort, ...told: unknown[]) { setTimeout(() => send.apply(this, told as Parameters<typeof send>), 60); } as typeof send;
  });
  const daemon = new PaidDaemon();
  daemon.begin("waiting_human", "look", { pending: 1, interrupts: [PICK()] });
  await open(page, daemon);
  await expect(asked(page).locator("[data-item]")).toHaveCount(3, { timeout: SLOW });
  daemon.begin("running", "pages");
  daemon.tell();
  await expect(asked(page)).toHaveCount(0, { timeout: SLOW });
  await page.waitForTimeout(500);
  expect(errors).toEqual([]);
});

test("步骤没通过时，窗口再小也看得到它的名称；状态放不下就由图标和悬停提示说明", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  const daemon = new PaidDaemon();
  daemon.locale = "de";
  for (const [node, stage] of [["order", "plan"], ["build", "result"]] as const) {
    daemon.begin("failed", node, { error: "x" });
    if (node === "order") await open(page, daemon, "VFX-Studio"); else { await page.reload(); await go(page, "VFX-Studio"); }
    const step = page.locator(`.wf-step[data-step="${stage}"]`);
    await expect(step).toHaveClass(/is-fail/, { timeout: SLOW });
    const cut = () => step.locator(".wf-lbl").evaluate((el) => el.scrollWidth - el.clientWidth);
    await expect.poll(cut).toBeLessThanOrEqual(0);
    // Either all of the word is there or nothing of it.
    const word = await step.locator(".wf-say").evaluate((el) => { const [at, line] = [el.getBoundingClientRect(), el.parentElement!.getBoundingClientRect()]; return at.top >= line.bottom - 1 || at.right <= line.right + 1; });
    expect(word).toBe(true);
    await expect(step.locator(".wf-said")).toHaveAttribute("title", /· Fehlgeschlagen$/);
  }
});

test("做完的步骤没有文件时说明没有产出文件；没做的步骤才说还没有产出", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.begin("failed", "build", { error: "出错了" });
  await open(page, daemon);
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click({ timeout: SLOW });
  const chart = page.getByRole("region", { name: "流程图" });
  await chart.locator('.wf-gnode[data-node="pages"]').click();
  await expect(chart.locator(".wf-outs")).toContainText("这一步没有产出文件");
  await chart.locator('.wf-gnode[data-node="build"]').click();
  await expect(chart.locator(".wf-outs")).toContainText("这一步还没有产出");
});

test("导出之前的最后一次提问写明导出后不能再重做；导出以后的提问不能再打回", async ({ page }) => {
  const daemon = new PaidDaemon();
  const ask = (nodeId: string) => question(nodeId, {
    title: "哪些页要重做", items: entries(["杯子", "锅"]) as never, data: { ask: "accept", whole: [], fields: [] },
    options: [{ action: "abort", label: "结束", style: "secondary" }, { action: "revise", label: "重做打回的", style: "primary" }, { action: "approve", label: "全部通过", style: "primary" }],
  });
  // Another question comes before the export.
  daemon.begin("waiting_human", "agree", { pending: 1, interrupts: [ask("agree")] });
  await open(page, daemon);
  const box = asked(page);
  await expect(box.locator("[data-item]")).toHaveCount(2, { timeout: SLOW });
  await expect(box.getByRole("note")).toHaveCount(0);

  daemon.begin("waiting_human", "accept", { pending: 1, interrupts: [ask("accept")] });
  await page.reload();
  await go(page, "特效工坊");
  await expect(box.getByRole("note")).toHaveText([LAST], { timeout: SLOW });
  await expect(box.getByRole("radio", { name: "打回重做" })).toHaveCount(2);

  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: EXPORTED_AT };
  await page.reload();
  await go(page, "特效工坊");
  await expect(chip(page)).toHaveText("40 点 · 已导出", { timeout: SLOW });
  await expect(box.locator("[data-item]")).toHaveCount(2);
  await expect(box.getByRole("note")).toHaveCount(0);
  await expect(box.getByRole("radio", { name: "打回重做" })).toHaveCount(0);
  await expect(box.getByRole("button", { name: "全部通过" })).toBeEnabled();
  daemon.declines = { status: 409, code: "WORKFLOW_EXPORTED", detail: "这次制作已经导出，不能再重做" };
  await box.getByRole("button", { name: "全部通过" }).click();
  await expect(box.getByRole("alert")).toContainText("这次制作已经导出，不能再重做");
});

// ---------------------------------------------------------------- going back

test("从某一步重做：会听意见的先问；能点名的可以只重做几项；都不听的一次点击就回去", async ({ page }) => {
  const daemon = new PaidDaemon(), run = daemon.begin("failed", "build");
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  run.nodes = run.nodes.map((node) => (node.id === "pages" ? { ...node, entries: [{ key: "cup", title: "杯子" }, { key: "jug", title: "水壶" }] } : node));
  await open(page, daemon);
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click({ timeout: SLOW });
  const chart = page.getByRole("region", { name: "流程图" }), back = chart.getByRole("button", { name: "从这一步重新运行" });
  const said = () => daemon.posts(/\/rollback$/).map((one) => one.body);

  await chart.locator('.wf-gnode[data-node="pages"]').or(chart.locator(".wf-gnode", { hasText: "制作书页" })).first().click();
  await back.click();
  let box = page.getByRole("dialog", { name: "从这一步重新运行" });
  await expect(box.getByRole("button", { name: "从这一步重新运行" })).toBeEnabled();
  await box.getByText("水壶", { exact: true }).click();
  await box.getByRole("textbox", { name: "水壶 的修改意见" }).fill("画圆一点");
  await expect(box.getByRole("textbox", { name: "这次要有什么不同" })).toHaveCount(0);
  await box.getByRole("button", { name: "重做选中的 1 项" }).click();
  await expect.poll(said).toEqual([{ nodeId: "pages", said: { items: [{ key: "jug", note: "画圆一点" }] } }]);
  await expect(box).toHaveCount(0);

  await chart.locator(".wf-gnode", { hasText: "画三种画风" }).first().click();
  await back.click();
  box = page.getByRole("dialog", { name: "从这一步重新运行" });
  await box.getByRole("textbox", { name: "这次要有什么不同" }).fill("暗一点");
  await box.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(said).toHaveLength(2);
  expect(said()[1]).toEqual({ nodeId: "looks", said: { note: "暗一点" } });

  await chart.locator(".wf-gnode", { hasText: "排版" }).first().click();
  await back.click();
  await expect.poll(said).toHaveLength(3);
  expect(said()[2]).toEqual({ nodeId: "arrange" });
  // None of it costs anything or asks about it.
  expect(starts(daemon)).toEqual([]);

  // The same from the stage of the step bar.
  await page.keyboard.press("Escape");
  await page.locator(".wf-stepper").getByRole("button", { name: "第 1 步 方案" }).click();
  const stage = page.getByRole("dialog", { name: "方案" });
  await stage.getByRole("button", { name: /从这一步重新运行|重新运行/ }).click();
  await stage.getByRole("textbox", { name: "这次要有什么不同" }).fill("换个主题");
  await stage.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(said).toHaveLength(4);
  expect(said()[3]).toEqual({ nodeId: "plan", said: { note: "换个主题" } });

  // One part of it: what is asked opens from the panel of the stage, which stays open behind it.
  run.children = [{ id: "c1", graph: "page", componentId: null, title: "水壶", status: "completed", currentNode: null, currentLabel: null, error: null, updatedAt: "2026-12-25T00:00:00Z", stopping: false, recoverable: false,
    steps: [{ id: "looks", label: "画三种画风", status: "done", canRedo: true }] }] as never;
  daemon.run = run;
  await page.reload();
  await go(page, "特效工坊");
  await page.locator(".wf-stepper").getByRole("button", { name: /书页/ }).click({ timeout: SLOW });
  await page.getByRole("dialog", { name: "书页" }).getByRole("button", { name: "重做「水壶」" }).click();
  const part = page.getByRole("dialog", { name: "重做「水壶」" });
  await part.getByRole("textbox", { name: "这次要有什么不同" }).click();
  await part.getByRole("textbox", { name: "这次要有什么不同" }).fill("壶嘴短一点");
  // Also after the panel behind it was drawn again, because something went on in the run.
  run.children.push({ ...run.children[0], id: "c2", title: "茶匙" });
  daemon.tell();
  await expect(page.getByRole("dialog", { name: "书页" })).toContainText("茶匙");
  await page.keyboard.press("Escape");
  await expect(part).toHaveCount(0);
  await expect(page.getByRole("dialog", { name: "书页" })).toBeVisible();
  await page.getByRole("button", { name: "重做「水壶」" }).click();
  await part.getByRole("textbox", { name: "这次要有什么不同" }).fill("壶嘴短一点");
  await part.getByRole("button", { name: "从这一步重新运行" }).click();
  await expect.poll(() => daemon.posts(/\/c1\/rollback$/).map((one) => one.body)).toEqual([{ nodeId: "looks", said: { note: "壶嘴短一点" } }]);
});

// ---------------------------------------------------------------- results

test("结果按类型显示；交付的文件和压缩包单独一张卡，可以保存", async ({ page }) => {
  const daemon = new PaidDaemon();
  daemon.files = { "arrange/table.csv": { body: "名称,分量\n杯子,1\n锅,2\n", type: "text/csv" }, "hand/图鉴.zip": { body: "zip", type: "application/zip" } };
  daemon.outputs.arrange = {
    values: { table: { pages: 2, even: true }, remarks: [{ key: "cup", note: "偏左" }, { key: "pan", note: "很好" }] },
    files: [{ src: "arrange/sheet.png", name: "sheet.png", kind: "picture", key: "sheet.path" }, { src: "arrange/title.wav", name: "title.wav", kind: "sound", key: "sound.path" }, { src: "arrange/table.csv", name: "table.csv", kind: "table", key: "table.path" }],
  };
  daemon.begin("completed", null, { deliveries: [{ name: "图鉴", archive: "hand/图鉴.zip", files: [
    { src: "hand/图鉴/cup.png", name: "cup.png", kind: "picture" }, { src: "hand/图鉴/reading.wav", name: "reading.wav", kind: "sound" }, { src: "hand/图鉴/table.json", name: "table.json", kind: "file" }] }] });
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await open(page, daemon);
  const card = page.locator(".wf-bar", { hasText: "已交付：图鉴" });
  await expect(card).toContainText("3 个文件", { timeout: SLOW });
  // The pictures of it are small ones in a row, each with its name on it.
  const small = page.locator(".wf-evidence").getByRole("button", { name: "放大 cup.png" });
  await expect.poll(async () => {
    const [picture, name] = [await small.locator("img").boundingBox(), await small.getByText("cup.png").boundingBox()];
    return !!picture && !!name && picture.height < 100 && name.y >= picture.y && name.y + name.height <= picture.y + picture.height + 1;
  }).toBe(true);
  const saved = page.waitForEvent("download");
  await card.getByRole("button", { name: "保存压缩包" }).click();
  expect((await saved).suggestedFilename()).toBe("图鉴.zip");
  await card.getByRole("button", { name: "查看全部文件" }).click();
  const gallery = asked(page);
  await expect(gallery).toContainText("reading.wav");
  await expect(gallery).toContainText("table.json");
  // One result alone has the whole sheet, and its pictures are not cut.
  const [sheet, alone] = [await gallery.locator(".wf-out-items").boundingBox(), await gallery.locator(".wf-out-item").boundingBox()];
  expect(alone!.width).toBeGreaterThan(sheet!.width - 2);
  await expect(gallery.locator(".wf-out-pic img")).toHaveCSS("object-fit", "contain");
  await page.keyboard.press("Escape");
  await expect(gallery).toHaveCount(0);

  await page.locator(".wf-stepper").getByRole("button", { name: "第 3 步 成品" }).click();
  await page.getByRole("dialog", { name: "成品" }).getByRole("button", { name: /结果|产出/ }).first().click();
  const made = page.getByRole("dialog").last();
  await expect(made.getByRole("table").filter({ hasText: "分量" }).getByRole("row")).toHaveCount(3);
  await made.getByText("数据", { exact: true }).click();
  await expect(made.getByRole("table").filter({ hasText: "偏左" }).getByRole("row")).toHaveCount(3);
  await expect(made.locator("audio, .wf-out-play")).not.toHaveCount(0);
  await expect(made.locator("pre")).toHaveCount(0);

  // Beside the chart the pictures stand in a row of their own, whatever is counted above them.
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.reload();
  await go(page, "特效工坊");
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click({ timeout: SLOW });
  const chart = page.getByRole("region", { name: "流程图" });
  await chart.locator('.wf-gnode[data-node="arrange"]').click();
  const all = await chart.getByRole("button", { name: "查看全部产出" }).boundingBox();
  const strip = await chart.locator(".wf-outs-strip").boundingBox();
  expect(strip!.y).toBeGreaterThanOrEqual(all!.y + all!.height);
  expect(strip!.x).toBeLessThan(all!.x);
});

test("步骤的编号没有特别的意思：叫 join、qa、retopo 的步骤和别的一样", async ({ page }) => {
  const names = { plan: "join", order: "qa", looks: "retopo" } as Record<string, string>;
  const renamed = JSON.parse(JSON.stringify(FRONT), (key, value) => (["id", "first"].includes(key) || typeof value === "string" ? names[value as string] ?? value : value)) as PackageFront;
  const daemon = new PaidDaemon("model_3d", [paidRow({ domain: "model_3d", front: renamed })]);
  daemon.begin("completed", null, {
    history: [{ nodeId: "join" }] as never,
    doubts: [{ nodeId: "agree", what: "第一条" }, { nodeId: "qa", what: "第二条" }, { nodeId: "retopo", what: "第三条" }] as never,
  });
  daemon.use = { state: "used", price: 40, credits: 80, closesAt: null, exportedAt: null };
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
  await open(page, daemon, "3D 模型");
  await expect(chip(page)).toHaveText("40 点 · 已使用", { timeout: SLOW });
  await expect(page.getByRole("button", { name: /微调/ })).toHaveCount(0);
  await expect(page.locator(".wf-doubts li")).toHaveText(["第一条", "第二条", "第三条"]);
});

// ---------------------------------------------------------------- little room

test("刷新页面以后表单是收起的，等人回答的提问有地方显示；没填完就开始会展开它", async ({ page }) => {
  const daemon = new PaidDaemon();
  await open(page, daemon);
  await choose(page);
  await expect(page.locator(".wf-start-fields")).toBeVisible();
  daemon.begin("waiting_human", "agree", { pending: 1, interrupts: [question("agree", { title: "就做这些条目吗", items: entries(["杯子", "锅"]) as never, options: [{ action: "approve", label: "确认", style: "primary" }] })] });
  await page.reload();
  await go(page, "特效工坊");
  await expect(asked(page)).toContainText("就做这些条目吗", { timeout: SLOW });
  await expect(tray(page).getByRole("button", { name: "展开表单，还有 2 项要填" })).toBeVisible();
  await expect(tray(page)).toContainText(RULE);
  await expect(page.locator(".wf-start-fields")).toHaveCount(0);
  await start(page).click();
  await expect(field(page, "binding")).toContainText("需要填写");
  expect(starts(daemon)).toHaveLength(0);
});

test("窗口小、文字长时，开始按钮仍在画面里，步骤和点数状态不互相盖住", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  const daemon = new PaidDaemon();
  daemon.locale = "de";
  await open(page, daemon, "VFX-Studio");
  await expect(page.locator(".wa-composer select").first()).toBeVisible({ timeout: SLOW });
  await page.locator(".wa-composer select").first().selectOption("workflow.guide");
  await expect(page.locator(".wf-start-fields")).toBeVisible();
  const go = page.locator(".wf-start form button.btn-primary"), row = page.locator(".wf-start form");
  // Its lower edge is what can be seen there, not the bar below or nothing at all.
  const seen = () => go.evaluate((el) => { const box = el.getBoundingClientRect(); return el.contains(document.elementFromPoint(box.left + box.width / 2, box.bottom - 3)); });
  await expect.poll(seen).toBe(true);
  const [button, line] = [await go.boundingBox(), await row.boundingBox()];
  expect(line!.x + line!.width - button!.x - button!.width).toBeLessThan(4);

  // What it costs is read in lines, not in a column of words, in the low chart as well.
  const chart = page.locator(".wf-graph"), charted = page.locator(".wf-stepper").getByRole("button", { name: "Ablaufdiagramm", exact: true });
  await charted.click();
  await expect.poll(async () => (await chart.locator(".wf-paid-price .fill").boundingBox())?.width).toBeGreaterThan(190);
  await charted.click();
  await expect(chart).toHaveCount(0);

  // Nor does the reason of a refused start push it out.
  await row.getByRole("textbox").fill("Dinge");
  await field(page, "binding").getByRole("combobox").selectOption("ring");
  await field(page, "spoken").getByRole("radio").first().click();
  daemon.refuses = { status: 409, code: "WORKFLOW_NOT_READY", detail: "x", missing: ["imageChannelClear", "agentCli"].map((need) => ({ needs: need, anyOf: [need], detail: "x" })) };
  await go.click();
  await expect(page.locator(".wf-start .banner").getByRole("listitem")).toHaveCount(2);
  await expect.poll(seen).toBe(true);

  await page.locator(".wf-start-fold").click();
  const [rule, head] = [await page.locator(".wf-start-rule").boundingBox(), await page.locator(".wf-start-head").boundingBox()];
  expect(rule!.width).toBeGreaterThan(head!.width * 0.9);

  for (const [status, at] of [["failed", "order"], ["waiting_human", "agree"], ["failed", "build"]] as const) {
    daemon.begin(status, at, status === "failed" ? { error: "x" } : {});
    daemon.use = { state: "paid", price: 40, credits: 80, closesAt: Date.now() / 1000 + 9e5, exportedAt: null };
    await page.reload();
    await expect(chip(page)).toBeVisible({ timeout: SLOW });
    const over = await page.locator(".wf-stepper").evaluate((bar) => {
      const boxes = [...bar.querySelectorAll(".wf-step > *, .wf-use, .wf-hands")].map((el) => ({ what: el.textContent, box: el.getBoundingClientRect() })).filter((one) => one.box.width > 0);
      return boxes.slice(1).flatMap((one, n) => (one.box.left < boxes[n].box.right - 1 ? [`${boxes[n].what} | ${one.what}`] : []));
    });
    expect(over).toEqual([]);
  }

  // On such a low stage the chart and what it says of a step stand beside each other, so that both can be read.
  await charted.click();
  const pane = chart.locator(".wf-ginfo");
  await chart.locator('.wf-gnode[data-node="pages"]').click();
  const [again, beside] = [await pane.getByRole("button", { name: "Ab diesem Schritt neu ausführen" }).boundingBox(), await pane.boundingBox()];
  expect(again!.x + again!.width).toBeLessThanOrEqual(beside!.x + beside!.width);
  await pane.evaluate((el) => el.scrollTo(0, el.scrollHeight));
  await chart.locator('.wf-gnode[data-node="hand"]').click();
  const [note, info] = [await chart.getByRole("note").boundingBox(), await pane.boundingBox()];
  expect(note!.y).toBeGreaterThanOrEqual(info!.y);
  expect(note!.y + note!.height).toBeLessThanOrEqual(info!.y + info!.height);
});

test("名称和说明没有长度上限：很长时换行，或者截断并在悬停时给出全文，不伸出画面", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  // One long sentence, and a word that has no place to break.
  const long = (text: string) => `${text}，它的名称把在哪里用、用什么做和怎样做都写了进去，所以比平常长得多 ${"Donaudampfschifffahrtsgesellschaft".repeat(3)}`;
  const stretch = (value: unknown, texts = false): unknown => typeof value === "string" ? (texts ? long(value) : value)
    : Array.isArray(value) ? value.map((one) => stretch(one, texts))
    : value && typeof value === "object" ? Object.fromEntries(Object.entries(value).map(([key, one]) => [key, stretch(one, texts || ["label", "names", "sends"].includes(key))])) : value;
  const front = stretch({ ...FRONT, input: { ...FRONT.input, ...EVERY_TYPE } }) as PackageFront;
  const name = long("图鉴"), about = long("按条目画出一本小图鉴");
  const daemon = new PaidDaemon("vfx", [paidRow({ name, description: about, i18n: { "zh-CN": { name, description: about } }, front })]);
  /** Texts that are cut without giving the whole one on hover, and texts that stand out of the window. */
  const lost = () => page.evaluate(() => {
    const found = new Set<string>();
    for (const root of document.querySelectorAll(".wf-stepper, .wf-start, .wf-flow, .wf-pop, .wf-overlay, .wf-bar, .wf-evidence, .wf-outputs, [role=dialog]")) {
      const walk = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      for (let node = walk.nextNode(); node; node = walk.nextNode()) {
        const el = node.parentElement!, text = node.textContent!.trim();
        if (!text || el.closest("option, script, style") || !el.checkVisibility()) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const right = Math.max(...[...range.getClientRects()].map((one) => one.right));
        let cut = false, scrolls = false;
        for (let up: HTMLElement | null = el; up && !scrolls; up = up.parentElement) {
          const how = getComputedStyle(up).overflowX, edge = up.getBoundingClientRect().right;
          if (right > edge + 1 && (how === "hidden" || how === "clip")) cut = true;
          else if (right > edge + 1 && (how === "auto" || how === "scroll")) scrolls = !up.matches(".wf-overlay, .wf-pop, .wf-start-fields, .wf-ov-body");
        }
        const told = (up: Element | null): boolean => !!up && ((up.getAttribute("title") ?? "").includes(text) || told(up.parentElement));
        if (scrolls || (cut ? told(el) : right <= root.getBoundingClientRect().right + 1)) continue;
        found.add(`${el.className || el.tagName} in ${root.className}: ${text.slice(0, 24)}`);
      }
    }
    return [...found];
  });
  const fine = (where: string) => expect.soft.poll(lost, { message: where, timeout: 5_000 }).toEqual([]);

  await open(page, daemon);
  await expect(picker(page)).toBeVisible({ timeout: SLOW });
  await picker(page).selectOption("workflow.guide");
  await expect(page.locator(".wf-start-fields")).toBeVisible();
  await expect(page.locator(".wf-start form button.btn-primary")).toBeInViewport({ ratio: 1 });
  await fine("the form");
  await page.locator("[data-sent]").first().click();
  await fine("what is sent");
  await page.keyboard.press("Escape");
  await page.locator(".wf-start form button.btn-primary").click();
  await fine("the form, refused");
  await page.locator(".wf-start-links").getByRole("button", { name: "流程图" }).click();
  await expect(page.locator(".wf-paid")).toBeVisible();
  await fine("the chart of the plan");
  await page.getByRole("button", { name: "关闭流程图" }).click();
  await expect(page.locator(".wf-graph")).toHaveCount(0);

  const shows = async (locator: string) => {
    await page.reload();
    await go(page, "特效工坊");
    await expect(page.locator(locator).first()).toBeVisible({ timeout: SLOW });
  };
  daemon.begin("failed", "build", { error: long("出错了"), children: [{ ...(jug as unknown as object[])[0], title: long("水壶") }] as never });
  await shows(".wf-bar");
  await fine("a run that failed");
  await page.locator('[data-step="pages"]').click();
  await fine("a stage");
  await page.keyboard.press("Escape");

  const options = [{ action: "abort", label: "结束", style: "secondary" }, { action: "replan", label: "都不用，重新做", style: "secondary" }, { action: "approve", label: "用选中的", style: "primary" }] as never;
  daemon.begin("waiting_human", "agree", { pending: 1, interrupts: [question("agree", { kind: "form_confirm", title: long("就做这些条目吗"), items: entries([long("杯子")]) as never, options, data: { ask: "confirm", whole: [], fields: [
    { id: "title", label: long("书名"), type: "text", value: "Guide", optional: false, box: "text", least: 1 },
    { id: "lead", label: long("放在封面的条目"), type: "select", value: "cup", optional: false, options: [{ id: "cup", label: long("杯子") }] }] } })] });
  await shows(".wf-overlay footer");
  await fine("a question with fields");
  daemon.begin("waiting_human", "accept", { pending: 1, interrupts: [question("accept", { title: long("哪些页要重做"), items: entries([long("杯子"), long("锅")]) as never, options, data: { ask: "accept", whole: [], fields: [] } })] });
  await shows(".wf-overlay footer");
  await fine("a question about entries");

  const files = [{ src: "p/1.png", name: "a".repeat(120) + ".png", kind: "picture" as const }];
  daemon.outputs.arrange = { values: { [long("remark")]: long("偏左") }, files: files.map((file) => ({ ...file, key: long("sheet") })) };
  daemon.begin("completed", null, { deliveries: [{ name, archive: "p/a.zip", files }] });
  await shows(".wf-bar");
  await fine("the delivery");
  await page.getByRole("button", { name: "查看全部文件" }).click();
  await fine("all files");
  await page.keyboard.press("Escape");
  await page.locator(".wf-stepper").getByRole("button", { name: "流程图", exact: true }).click();
  await page.locator('.wf-gnode[data-node="arrange"]').click();
  await fine("the chart of the run");
});
