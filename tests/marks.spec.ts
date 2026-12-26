import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import type { PackageFront, WorkflowDomain } from "../src/workflow/types";
import { unmappedClip } from "./fixtures/motionClip";
import { FRONT, MARKED, PaidDaemon, paidRow } from "./fixtures/paidWorkflow";
import { boxesGlb, png } from "./fixtures/touchupGlb";
import { design, fields, type DesignName } from "./fixtures/vfxDesigns";
import { Fake, openWith, SLOW, STANDARD } from "./fixtures/workflows";
import { forget, jobAsset, library, openMotion, posable, still } from "./motion-stage";

// One workflow per workshop: what is marked is changed, with nothing marked something new is made. The line over the box
// says which before sending, in every workshop at the same place. The items are the real daemon's; its workflows are a fake.

const API = "/__studio/api", HEADERS = { "X-Studio-Client": "workspace" };
const stamp = () => Date.now().toString(36);

let before: string[] = [];
test.beforeEach(async ({ page }) => { before = await library(page); });
test.afterEach(({ page }) => forget(page, before));

async function post(page: Page, route: string, data: unknown, type = "application/json") {
  const answer = await page.request.post(API + route, { data: data as object, headers: { ...HEADERS, "Content-Type": type } });
  expect(answer.ok(), await answer.text()).toBe(true);
  return answer.json();
}

/** Puts a stored scene there before the app opens, as it is left behind by an earlier visit. */
async function draft(page: Page, key: string, commands: WorkspaceCommand[]) {
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (k) => stored.get(k) ?? null, setItem: (k, value) => void stored.set(k, value) }, { draftKey: key });
  for (const command of commands) expect(bus.dispatchCommand(command).error).toBeUndefined();
  await page.addInitScript(([k, value]) => { if (!localStorage.getItem(k)) localStorage.setItem(k, value); }, [key, stored.get(key)!] as const);
}
const effect = (name: DesignName = "shield"): WorkspaceCommand => ({
  type: "item.add", assetId: "vfx.test_" + name, vfx: design(name),
  preset: { ...fields(name), category: fields(name).category as never, description: "" },
});

const PLATE = {
  seconds: 0.6, loop: false, loudness: -24,
  layers: [
    { name: "plate", gain: 0, source: { type: "hits", events: [{ t: 0 }], strike: 0.2, modes: [{ freq: 700, gain: 0, ring: 0.3 }] } },
    { name: "dust", start: 0.1, seconds: 0.4, gain: -6, source: { type: "noise", slope: -3 } },
  ],
};
const label = (id: string, words: string) => ({ id, type: "text", width: "hug", height: "hug", text: words, style: "plain" });
const DOCUMENT = {
  version: 2, name: "Gate", textStyles: { plain: { size: 18, weight: 400 } }, components: [],
  artboards: [{ id: "screen", name: "Screen", x: 0, y: 0, width: 800, height: 600,
    root: { id: "root", type: "box", width: "fill", height: "fill", layout: "column", padding: 24, gap: 16, ink: "#FFFFFF", fill: "#101418", children: [label("line", "Who goes there?"), label("more", "A friend")] } }],
};

/** Each makes sure the workshop has something to open by itself, and says how a request names it. */
const SHOPS = [
  { domain: "model_3d", tab: "3D 模型", box: "向 3D 建模 Agent 发送新建或修改指令", fresh: "新建模型", target: "assetId",
    put: (page: Page) => post(page, `/assets?name=box-${stamp()}.glb`, boxesGlb([{ name: "body", size: [1, 1 + Math.random(), 1], at: [0, 0.5, 0] }, { name: "lid", size: [1, 0.2, 1], at: [0, 2.2, 0] }], 64), "model/gltf-binary") },
  { domain: "motion", tab: "动作工坊", box: "动作 AI 指令栏", fresh: "新建动作", target: "assetId",
    put: (page: Page) => { const name = "clip_" + stamp(); return post(page, `/assets?name=${name}.glb&category=motion_clip`, unmappedClip(name), "application/octet-stream"); } },
  { domain: "vfx", tab: "特效工坊", box: "特效 AI 指令栏", fresh: "新建特效", target: "itemId",
    put: (page: Page) => draft(page, "asset-studio.v1.vfx-lab-draft", [effect()]) },
  { domain: "sfx", tab: "音效工坊", box: "音效 AI 指令栏", fresh: "新建音效", target: "assetId",
    put: (page: Page) => post(page, "/production/sfx/save", { name: "plate " + stamp(), category: "sfx", prompt: "", design: PLATE, clips: {}, seed: 1, takes: [0] }) },
  { domain: "ui", tab: "UI 矢量", box: "UI 矢量 AI 指令栏", fresh: "新建界面", target: "artboardId",
    put: (page: Page) => post(page, "/ui/documents", { document: DOCUMENT }) },
];
type Shop = (typeof SHOPS)[number];
const shopOf = (domain: string) => SHOPS.find((s) => s.domain === domain)!;

const row = (page: Page) => page.getByRole("group", { name: "这次要做什么" });
const state = (page: Page) => row(page).getByRole("status");
const back = (page: Page) => row(page).getByRole("button", { name: /^改为修改「/ });
const cross = (page: Page) => row(page).getByRole("button", { name: "不修改它，改为新建" });

/** Opens a workshop with its item on the stage, put there by the app and so not marked. */
async function openOn(page: Page, shop: Shop) {
  const fake = new Fake(STANDARD);
  await shop.put(page);
  await openWith(page, fake, shop.tab);
  await expect(back(page)).toBeVisible({ timeout: SLOW });
  await expect(state(page)).toHaveText(shop.fresh);
  const box = page.getByRole("textbox", { name: shop.box, exact: true });
  const say = async (text: string) => { await box.fill(text); await box.press("Enter"); };
  const context = () => (fake.started.at(-1)!.input.context ?? {}) as Record<string, unknown>;
  return { fake, box, say, context };
}

for (const shop of SHOPS) {
  test(`${shop.tab}：新建和修改启动同一个工作流，差别只在有没有标记；被拒绝时字还在`, async ({ page }) => {
    const { fake, box, say, context } = await openOn(page, shop);
    await expect(page.getByRole("combobox", { name: "工作流", exact: true })).toHaveCount(0);
    fake.refuse = "这个说明太短了";
    await say("做一个新的");
    await expect(page.getByText("这个说明太短了").first()).toBeVisible();
    await expect(box).toHaveValue("做一个新的");
    fake.refuse = "";
    await box.press("Enter");
    await expect.poll(() => fake.started.length).toBe(1);
    expect(context()).not.toHaveProperty(shop.target);
    await expect(box).toHaveValue("");
    // The run is followed in its own workshop, on the same surface as everywhere else.
    await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();

    await back(page).click();
    await expect(state(page)).toHaveText("修改");
    await say("改一改");
    await expect.poll(() => fake.started.length).toBe(2);
    expect(context()).toMatchObject({ [shop.target]: expect.stringMatching(/./) });
    expect(fake.started.map((s) => s.workflow)).toEqual([shop.domain + ".standard", shop.domain + ".standard"]);

    await cross(page).click();
    await expect(state(page)).toHaveText(shop.fresh);
  });
}

// ---------------------------------------------------------------- a paid workflow is picked

/** The sample package with nothing to fill in but words, and with a field for what is marked when one is given. */
function paidFor(domain: WorkflowDomain, marked: object | null): PackageFront {
  const source = { ...marked, label: { "zh-CN": "改哪一个", en: "What to change" }, box: "mark" };
  return { ...(marked ? MARKED : FRONT), domain, input: { request: MARKED.input.request, ...(marked ? { source } : {}) } } as unknown as PackageFront;
}
/** Opens a workshop with its item on the stage and the paid workflow picked. */
async function openPaid(page: Page, shop: Shop, marked: object | null) {
  const daemon = new PaidDaemon(shop.domain as WorkflowDomain, [paidRow({ domain: shop.domain, front: paidFor(shop.domain as WorkflowDomain, marked) })]);
  await shop.put(page);
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await daemon.serve(page);
  await page.goto("/");
  const nav = page.getByRole("button", { name: shop.tab, exact: true });
  await expect(async () => {
    await nav.click({ timeout: 20_000 });
    await expect(nav).toHaveAttribute("aria-current", "page");
  }).toPass({ timeout: SLOW });
  await expect(back(page)).toBeVisible({ timeout: SLOW });
  await page.getByRole("combobox", { name: "工作流", exact: true }).selectOption({ label: "图鉴 · 40 点" });
  const words = page.getByRole("textbox", { name: "这本图鉴讲什么" });
  const say = async (text: string) => { await words.fill(text); await words.press("Enter"); };
  return { daemon, words, say, inputs: () => daemon.posts(/^\/workflow\/runs$/).map((one) => one.body.input) };
}
const ONLY_NEW = "这个工作流只能新建，选中的内容不会用到", ONLY_CHANGES = "这个工作流只能修改，先选中要修改的内容";
const WHOLE = "这个工作流改的是整个内容，里面选中的部分不会用到";
const partOf = (page: Page, name: string) => page.getByRole("complementary", { name: "检查器" }).getByRole("button", { name, exact: true });

for (const [domain, format] of [["model_3d", "model-asset"], ["motion", "motion"]] as const) {
  test(`${shopOf(domain).tab}：付费工作流收标记时，标记决定新建还是修改；标记随 context 发出去，表单里没有这一项`, async ({ page }) => {
    const { say, inputs } = await openPaid(page, shopOf(domain), { type: ["string", "null"], format, default: null });
    await expect(state(page)).toHaveText(shopOf(domain).fresh);
    await expect(page.locator(".wf-start")).not.toContainText("改哪一个");
    await page.locator(".wf-start").getByRole("button", { name: "流程图" }).click();
    const steps = page.getByRole("region", { name: "流程图" }).locator(".wf-gnode"), all = MARKED.graphs.main.steps, both = all.filter((step) => step.when!.includes("new"));
    expect(both.length).toBeLessThan(all.length);
    await expect(steps).toHaveCount(both.length);
    await back(page).click();
    await expect(state(page)).toHaveText("修改");
    // Nor does the line name the frame that is shown, which only the app's own workflow is told.
    await expect(row(page)).not.toContainText(/F\d{3}/);
    await expect(steps).toHaveCount(all.length);
    await say("换成木头的");
    await expect.poll(inputs).toEqual([{ request: "换成木头的", context: { assetId: expect.stringMatching(/./) }, expectedCredits: 40 }]);
    await cross(page).click();
    await expect(state(page)).toHaveText(shopOf(domain).fresh);
    await say("做一个新的");
    await expect.poll(() => inputs().slice(1)).toEqual([{ request: "做一个新的", expectedCredits: 40 }]);
  });

  test(`${shopOf(domain).tab}：付费工作流必须有标记时，没有标记就不开始也不付费；标记以后才开始`, async ({ page }) => {
    const { words, say, inputs } = await openPaid(page, shopOf(domain), { type: "string", format });
    await expect(state(page)).toHaveText("修改");
    await expect(row(page)).toContainText(ONLY_CHANGES);
    await say("换成木头的");
    // The line over the box said it before; now it is the refusal, and it is still there once.
    await expect(row(page).getByRole("alert")).toHaveText(ONLY_CHANGES);
    await expect(page.getByText(ONLY_CHANGES)).toHaveCount(1);
    await expect(words).toHaveValue("换成木头的");
    expect(inputs()).toEqual([]);
    await back(page).click();
    await expect(page.getByText(ONLY_CHANGES)).toHaveCount(0);
    // There is nothing new to turn to: the cross only takes the mark away.
    await expect(cross(page)).toHaveCount(0);
    await words.press("Enter");
    await expect.poll(inputs).toEqual([{ request: "换成木头的", context: { assetId: expect.stringMatching(/./) }, expectedCredits: 40 }]);
  });
}

for (const domain of ["model_3d", "vfx"] as const) {
  test(`${shopOf(domain).tab}：付费工作流只能新建时，标记的东西不发出去，并在标记行写明`, async ({ page }) => {
    const { say, inputs } = await openPaid(page, shopOf(domain), null);
    const pick = page.getByRole("combobox", { name: "工作流", exact: true });
    await expect(state(page)).toHaveText(shopOf(domain).fresh);
    await expect(back(page)).toHaveCount(0);
    await pick.selectOption({ label: "自带的" });
    await back(page).click();
    await expect(state(page)).toHaveText("修改");
    await pick.selectOption({ label: "图鉴 · 40 点" });
    await expect(state(page)).toHaveText(shopOf(domain).fresh);
    await expect(row(page)).toContainText(ONLY_NEW);
    await say("厨房里的东西");
    await expect.poll(inputs).toEqual([{ request: "厨房里的东西", expectedCredits: 40 }]);
    // Going back to the app's own one, what was marked is still marked.
    await pick.selectOption({ label: "自带的" });
    await expect(state(page)).toHaveText("修改");
  });
}

test("建模：付费工作流改整个模型时，选中的部件不发出去，并在标记行写明", async ({ page }) => {
  const { say, inputs } = await openPaid(page, shopOf("model_3d"), { type: ["string", "null"], format: "model-asset", default: null });
  await partOf(page, "lid").click();
  await expect(state(page)).toHaveText("修改");
  await expect(row(page)).toContainText(WHOLE);
  await say("换成木头的");
  await expect.poll(inputs).toEqual([{ request: "换成木头的", context: { assetId: expect.stringMatching(/./) }, expectedCredits: 40 }]);
  await partOf(page, "lid").click();
  await expect(state(page)).toHaveText("修改");
  await expect(row(page)).not.toContainText(WHOLE);
});

test("建模：标记的模型没有名字可以显示时，付费的仍是修改它，不是新建", async ({ page }) => {
  const { say, inputs } = await openPaid(page, shopOf("model_3d"), { type: ["string", "null"], format: "model-asset", default: null });
  // What is left of this name without its version is nothing.
  await page.route("**/__studio/api/assets", async (route) => {
    const answer = await route.fetch(), body = await answer.json();
    await route.fulfill({ json: { ...body, assets: body.assets.map((one: object) => ({ ...one, name: " · R1" })) } });
  });
  await page.evaluate(() => window.dispatchEvent(new Event("studio-assets-changed")));
  await expect(back(page)).toHaveCount(0);
  await partOf(page, "lid").click();
  await expect(state(page)).toHaveText("修改");
  await say("换成木头的");
  await expect.poll(inputs).toEqual([{ request: "换成木头的", context: { assetId: expect.stringMatching(/./) }, expectedCredits: 40 }]);
});

// ---------------------------------------------------------------- what is marked, workshop by workshop

test("建模：贴进来的图片表示新建，点一下又变回修改；选中部件时图片只是参考，去掉部件时视图里也去掉", async ({ page }) => {
  const { fake, box, say, context } = await openOn(page, shopOf("model_3d"));
  const paste = (...names: string[]) => box.evaluate((el, given) => {
    const clipboardData = new DataTransfer();
    for (const name of given) clipboardData.items.add(new File([new Uint8Array([137, 80, 78, 71])], name, { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
  }, names.length ? names : ["chair.png"]);
  const send = page.getByRole("button", { name: "交给 Agent", exact: true });
  await back(page).click();
  await expect(send).toBeDisabled();
  await paste();
  await expect(state(page)).toHaveText("新建模型");
  await expect(send).toBeEnabled();
  await back(page).click();
  await expect(state(page)).toHaveText("修改");
  await say("照着图把盖子改圆");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(context()).toMatchObject({ assetId: expect.stringMatching(/./) });
  expect(fake.started[0].input.imageBase64).toMatch(/^data:image\/png/);

  await cross(page).click();
  const part = partOf(page, "lid");
  await part.click();
  await expect(state(page)).toHaveText("修改");
  await expect(row(page)).toContainText("lid");
  await paste();
  await expect(state(page)).toHaveText("修改");
  // Neither the part nor the picture says what to do.
  await expect(send).toBeDisabled();
  await say("换成木头的");
  await expect.poll(() => fake.started.length).toBe(2);
  expect(fake.started[1].input.parts).toEqual(["lid"]);

  await part.click();
  if ((await part.getAttribute("aria-pressed")) !== "true") await part.click();
  await row(page).getByRole("button", { name: "取消选中「lid」" }).click();
  await expect(part).toHaveAttribute("aria-pressed", "false");
  await expect(state(page)).toHaveText("修改");

  // A new model takes several pictures along.
  await cross(page).click();
  await paste("front.png", "side.png");
  await expect(page.locator(".wa-attach-tray")).toContainText("side.png");
  await expect(send).toBeEnabled();
  await say("一把椅子");
  await expect.poll(() => fake.started.length).toBe(3);
  expect(fake.started[2].input).toMatchObject({ prompt: "一把椅子", imageBase64: null, attachments: [{ name: "front.png" }, { name: "side.png" }] });
  expect(context()).not.toHaveProperty("assetId");
});

test("特效：没发送的话和附件不因去掉或加上标记而消失；别的特效有自己的草稿，回来时还在，只有发出去的才清掉", async ({ page }) => {
  const shop = shopOf("vfx"), fake = new Fake(STANDARD), [shield, bolt] = [fields("shield").name, fields("lightning").name];
  await draft(page, "asset-studio.v1.vfx-lab-draft", [effect(), effect("lightning")]);
  await openWith(page, fake, shop.tab);
  const box = page.getByRole("textbox", { name: shop.box, exact: true }), files = page.locator(".wa-attach-tray");
  const pick = (name: string) => page.getByRole("button", { name: `选中轨道 ${name}`, exact: true }).click();
  await pick(shield);
  await expect(state(page)).toHaveText("修改");
  await box.fill("外圈再亮些");
  await page.locator(".wa-composer input[type=file]").setInputFiles({ name: "glow.png", mimeType: "image/png", buffer: png(16) });
  await expect(files).toContainText("glow.png");
  const still = async () => {
    await expect(box).toHaveValue("外圈再亮些");
    await expect(files).toContainText("glow.png");
  };
  await cross(page).click();
  await expect(state(page)).toHaveText(shop.fresh);
  await still();
  await back(page).click();
  await expect(state(page)).toHaveText("修改");
  await still();

  await pick(bolt);
  await expect(row(page)).toContainText(bolt);
  await expect(box).toHaveValue("");
  await expect(files).toHaveCount(0);
  await box.fill("分叉少一些");
  await pick(shield);
  await still();
  await pick(bolt);
  await expect(box).toHaveValue("分叉少一些");
  await expect(files).toHaveCount(0);
  await pick(shield);
  await still();
  await box.press("Enter");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(fake.started[0].input).toMatchObject({ prompt: "外圈再亮些", attachments: [{ name: "glow.png" }], context: { itemName: shield } });
  await expect(box).toHaveValue("");
  await expect(files).toHaveCount(0);
});

/** Goes to another workshop. The one that was open is gone only when this one is there. */
async function leave(page: Page, to: string) {
  await page.getByRole("button", { name: shopOf(to).tab, exact: true }).click();
  await expect(page.getByRole("textbox", { name: shopOf(to).box, exact: true })).toBeVisible({ timeout: SLOW });
}

test("建模：话、参考图和附件跟着写的那个模型走；别的模型和新建各有自己的，离开工坊再回来也不变", async ({ page }) => {
  const shop = shopOf("model_3d"), fake = new Fake(STANDARD), [wheel, tower] = ["wheel", "tower"].map((name) => name + stamp());
  for (const name of [wheel, tower]) await post(page, `/assets?name=${name}.glb`, boxesGlb([{ name: "body", size: [1, 1 + Math.random(), 1], at: [0, 0.5, 0] }], 64), "model/gltf-binary");
  await openWith(page, fake, shop.tab);
  await expect(back(page)).toBeVisible({ timeout: SLOW });
  const box = page.getByRole("textbox", { name: shop.box, exact: true }), picture = page.locator(".composer-ref img"), tray = page.locator(".wa-attach-tray");
  const paste = (...names: string[]) => box.evaluate((el, given) => {
    const clipboardData = new DataTransfer();
    for (const name of given) clipboardData.items.add(new File([new Uint8Array([137, 80, 78, 71])], name, { type: "image/png" }));
    el.dispatchEvent(new ClipboardEvent("paste", { clipboardData, bubbles: true, cancelable: true }));
  }, names);
  const library = page.locator(".ms-drawer-pane:not([hidden])");
  const pick = async (name: string) => {
    if (!(await library.isVisible())) await page.getByRole("button", { name: /^模型库/ }).first().click();
    await library.getByText(name).first().click();
    await expect(row(page)).toContainText(name);
  };
  await pick(wheel);
  await box.fill("换成木头的");
  await paste("oak.png");
  await back(page).click();
  const written = async () => {
    await expect(state(page)).toHaveText("修改");
    await expect(box).toHaveValue("换成木头的");
    await expect(picture).toHaveAttribute("alt", "oak.png");
    await expect(tray).toHaveCount(0);
  };
  await written();

  await pick(tower);
  await expect(box).toHaveValue("");
  await expect(picture).toHaveCount(0);
  await cross(page).click();
  await box.fill("一把椅子");
  await paste("front.png", "side.png");
  await expect(tray).toContainText("side.png");

  await pick(wheel);
  await written();
  await leave(page, "sfx");
  await page.getByRole("button", { name: shop.tab, exact: true }).click();
  await written();
  await box.press("Enter");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(fake.started[0].input).toMatchObject({ prompt: "换成木头的", imageBase64: expect.stringMatching(/^data:image/), attachments: [], context: { assetId: expect.stringMatching(/./) } });
  await expect(box).toHaveValue("");
  await expect(picture).toHaveCount(0);

  // On a narrow stage there is still room to read what is written.
  await page.setViewportSize({ width: 390, height: 844 });
  await expect.poll(async () => (await box.boundingBox())!.width).toBeGreaterThan(100);
});

test("音效：离开工坊时话和附件一起留着，别处开始了运行也一样；发送后马上离开，回来时不再放着发过的话", async ({ page }) => {
  const shop = shopOf("sfx"), { fake, box } = await openOn(page, shop), tray = page.locator(".wa-attach-tray");
  const away = async (meanwhile = async () => {}) => {
    await leave(page, "ui");
    await meanwhile();
    await page.getByRole("button", { name: shop.tab, exact: true }).click();
    await expect(state(page)).toHaveText(shop.fresh, { timeout: SLOW });
  };
  await box.fill("敲一下铜盘");
  await page.locator(".wa-composer input[type=file]").setInputFiles({ name: "gong.png", mimeType: "image/png", buffer: png(16) });
  await expect(tray).toContainText("gong.png");
  await page.reload();
  await page.getByRole("button", { name: shop.tab, exact: true }).click();
  await expect(box).toHaveValue("敲一下铜盘", { timeout: SLOW });
  await expect(tray).toContainText("gong.png");
  await away(async () => { fake.runs.unshift(fake.run("elsewhere", "sfx.standard")); });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(box).toHaveValue("敲一下铜盘");
  await expect(tray).toContainText("gong.png");

  let answer = () => {};
  const slow = new Promise<void>((resolve) => { answer = resolve; });
  await page.route("**/__studio/api/workflow/runs", async (route) => { if (route.request().method() === "POST") await slow; return route.fallback(); });
  await box.press("Enter");
  await away(async () => { answer(); await expect.poll(() => fake.started.length).toBe(1); });
  expect(fake.started[0].input).toMatchObject({ prompt: "敲一下铜盘", attachments: [{ name: "gong.png" }] });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await expect(box).toHaveValue("");
  await expect(tray).toHaveCount(0);
});

test("音效：正写着新要求时有结果来等确认，写着的话不当成对它的答复；点一下才是", async ({ page }) => {
  const { fake, box, say } = await openOn(page, shopOf("sfx"));
  await say("敲一下铜盘");
  await expect.poll(() => fake.started.length).toBe(1);
  await expect(box).toHaveValue("");
  await box.fill("再做一段雨声");
  const question = { title: "试听确认", summary: "听一听", options: [{ action: "approve", label: "可以", style: "primary" }, { action: "revise", label: "按意见修改", style: "secondary", requiresNote: true }] };
  fake.ask(question);
  const turn = row(page).getByRole("button", { name: "答复「试听确认」" });
  await expect(turn).toBeVisible();
  await expect(state(page)).toHaveText("新建音效");
  await box.press("Enter");
  await expect.poll(() => fake.started.map((one) => one.input.prompt)).toEqual(["敲一下铜盘", "再做一段雨声"]);
  expect(fake.answers).toEqual([]);

  await expect(box).toHaveValue("");
  // A question that opens over the stage does not take the keys either.
  await box.fill("尾");
  fake.ask({ ...question, kind: "audio_review", interruptId: "q-2" });
  await expect(page.getByRole("dialog", { name: "试听确认" })).toBeVisible();
  await page.keyboard.type("音");
  await expect(box).toHaveValue("尾音");
  await turn.click();
  await expect(state(page)).toHaveText("答复");
  await say("尾音短一些");
  await expect.poll(() => fake.answers).toEqual([expect.objectContaining({ action: "revise", note: "尾音短一些", interruptId: "q-2" })]);
  // With nothing written the box is there for the answer.
  await expect(box).toHaveValue("");
  fake.ask({ ...question, kind: "gallery_review", interruptId: "q-3" });
  await expect(state(page)).toHaveText("答复");
  // Words that an answer could not take are still about the result of the next round.
  await box.fill("再短一些");
  await page.getByRole("dialog", { name: "试听确认" }).getByRole("button", { name: "可以" }).click();
  await expect.poll(() => fake.answers.length).toBe(2);
  await expect(box).toHaveValue("再短一些");
  fake.ask({ ...question, interruptId: "q-4" });
  await expect(page.getByText("听一听")).toBeVisible();
  await expect(state(page)).toHaveText("答复");
});

test("特效：分组件设计只在用自带的工作流新建时能选，也只在那时发出去", async ({ page }) => {
  const { fake, say } = await openOn(page, shopOf("vfx"));
  const parts = page.getByRole("checkbox", { name: "分组件设计（会增加模型调用）" });
  await expect(parts).not.toBeChecked();
  await say("一团火");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(fake.started[0].input).not.toHaveProperty("assembly");
  await page.getByText("分组件设计（会增加模型调用）", { exact: true }).click();
  await say("一场雷雨");
  await expect.poll(() => fake.started.length).toBe(2);
  expect(fake.started[1].input).toMatchObject({ prompt: "一场雷雨", assembly: "plan" });
  await back(page).click();
  await expect(parts).toHaveCount(0);
  await say("再亮些");
  await expect.poll(() => fake.started.length).toBe(3);
  expect(fake.started[2].input).not.toHaveProperty("assembly");
});

test("特效：选图层就标记它所在的特效，去掉时时间轴里也去掉；新建时不带上图层", async ({ page }) => {
  const { fake, say, context } = await openOn(page, shopOf("vfx"));
  const layers = page.locator(".vfx-layer-name"), first = layers.first(), name = design("shield").layers[0].name;
  await first.click();
  await expect(state(page)).toHaveText("修改");
  await expect(page.locator(".vfx-layer-body")).toBeVisible();
  await row(page).getByRole("button", { name: `取消选中「${name}」` }).click();
  await expect(page.locator(".vfx-layer-body")).toHaveCount(0);
  await expect(state(page)).toHaveText("修改");
  await first.click();
  await say("这一层再亮些");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(context()).toMatchObject({ layerId: design("shield").layers[0].id });
  await cross(page).click();
  await expect(page.locator(".vfx-layer-body")).toHaveCount(0);
  // Picked again after the mark was taken off, it counts again.
  await first.click();
  await expect(state(page)).toHaveText("修改");
  await expect(row(page)).toContainText(name);
});

test("特效：项目列表来得慢时先标记的特效，列表来了还标记着", async ({ page }) => {
  let answer = () => {};
  const held = new Promise<void>((done) => { answer = done; });
  await page.route("**/__studio/api/projects", async (route) => { await held; await route.continue(); });
  await openOn(page, shopOf("vfx"));
  await back(page).click();
  await expect(state(page)).toHaveText("修改");
  await page.getByRole("button", { name: "切换项目" }).click();
  const project = page.getByRole("menu", { name: "切换项目" }).getByRole("menuitemradio", { name: "默认项目" });
  await expect(project).toHaveCount(0);
  answer();
  await expect(project).toBeVisible();
  await expect(state(page)).toHaveText("修改");
});

test("特效：改完的特效就在原来的位置，不会再加一个", async ({ page }) => {
  const { fake, say, context } = await openOn(page, shopOf("vfx"));
  const items = page.getByText("1 个实例", { exact: true });
  await expect(items).toBeVisible();
  await back(page).click();
  await say("再亮些");
  await expect.poll(() => fake.started.length).toBe(1);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await page.route("**/__studio/api/workflow/runs/*/files/**", (route) => route.fulfill({ json: { ...fields("lightning"), graph: design("lightning") } }));
  fake.finish({ itemId: context().itemId, resultId: context().itemId, passed: true, summary: "护盾已改好", file: "runs/run-1/deliver/effect.json", notices: [] });
  await expect(page.getByText("护盾已改好").first()).toBeVisible();
  await expect(items).toBeVisible();
  await expect(state(page)).toHaveText("修改");
});

test("特效：新做的特效放进场景时用的是运行给的编号，外面的 Agent 用这个编号就能要求修改", async ({ page }) => {
  const { fake, say } = await openOn(page, shopOf("vfx"));
  await say("一道闪电");
  await expect.poll(() => fake.started.length).toBe(1);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  await page.route("**/__studio/api/workflow/runs/*/files/**", (route) => route.fulfill({ json: { ...fields("lightning"), graph: design("lightning") } }));
  fake.finish({ resultId: "fx-0123456789abcdef", passed: true, summary: "闪电做好了", file: "runs/run-1/deliver/effect.json", notices: [] });
  await expect(page.getByRole("button", { name: "落雷", exact: true })).toBeVisible();
  await expect.poll(() => page.evaluate(() => localStorage.getItem("asset-studio.v1.vfx-lab-draft"))).toContain("fx-0123456789abcdef");
});

test("特效：资产库里同一个特效的几个版本，点哪一个就打开哪一个，已经在场景里的不会再加", async ({ page }) => {
  const versions = { new: "lightning", old: "weather" } as const;
  await openOn(page, shopOf("vfx"));
  await page.route("**/__studio/api/workflow/vfx/finished", (route) => route.fulfill({ json: { missing: 0, items: Object.entries(versions).map(([id, name]) => ({
    id, runId: id, itemId: "fx-0123456789abcdef", projectId: "default", name: `${id} version`, brief: "", category: "战斗特效", file: "effect.json", preview: "preview", updatedAt: 1 })) } }));
  // What has been through the daemon has its keys in another order; it is the same version all the same.
  const turned = (v: unknown): unknown => Array.isArray(v) ? v.map(turned) : v && typeof v === "object"
    ? Object.fromEntries(Object.entries(v).reverse().map(([key, one]) => [key, turned(one)])) : v;
  for (const [id, name] of Object.entries(versions)) {
    let reads = 0;
    await page.route(`**/__studio/api/workflow/runs/${id}/files/**`, (route) =>
      route.fulfill({ json: { ...fields(name), graph: reads++ ? turned(design(name)) : design(name) } }));
  }
  await page.evaluate(() => window.dispatchEvent(new Event("studio-finished-vfx")));
  const placed = () => page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!).items.length);
  for (const [id, count] of [["new", 2], ["old", 3], ["new", 3], ["old", 3]] as const) {
    await page.getByRole("button", { name: `打开特效 ${id} version` }).click();
    await expect(page.getByText(`已打开分层特效 ${fields(versions[id]).name}`).first()).toBeVisible();
    await expect.poll(placed).toBe(count);
    await expect(state(page)).toHaveText("修改");
    await expect(row(page)).toContainText(fields(versions[id]).name);
  }
});

test("音效和界面：选中的图层和节点一起发出去，去掉时画面里也去掉", async ({ page }) => {
  const sound = await openOn(page, shopOf("sfx"));
  const lane = page.locator(".sfx-track").filter({ hasText: "dust" });
  await lane.getByRole("button", { name: /^dust/ }).click();
  await expect(state(page)).toHaveText("修改");
  await sound.say("轻一点");
  await expect.poll(() => sound.fake.started.length).toBe(1);
  expect(sound.context()).toMatchObject({ layer: "dust" });
  await row(page).getByRole("button", { name: "取消选中「dust」" }).click();
  await expect(page.locator(".sfx-track.is-selected")).toHaveCount(0);

  await page.unrouteAll({ behavior: "ignoreErrors" });
  const ui = await openOn(page, shopOf("ui"));
  await page.locator('.uiv-ab-frame [data-node="line"]').click();
  await expect(state(page)).toHaveText("修改");
  await page.locator('.uiv-ab-frame [data-node="more"]').click({ modifiers: ["Shift"] });
  await ui.say("字大一点");
  await expect.poll(() => ui.fake.started.length).toBe(1);
  expect(ui.context()).toMatchObject({ artboardId: "screen", nodeIds: ["line", "more"] });
  await row(page).getByRole("button", { name: /^取消选中「/ }).first().click();
  await ui.say("再大一点");
  await expect.poll(() => ui.fake.started.length).toBe(2);
  expect(ui.context()).toMatchObject({ nodeIds: ["more"] });
});

test("音效：库里第一个声音刚做好就标记着，接着说的话是改它", async ({ page }) => {
  const fake = new Fake(STANDARD), shop = shopOf("sfx");
  const made: string = (await shop.put(page)).audio[0].id;
  let there = false;
  await page.route("**/__studio/api/production/sfx/library", async (route) => {
    const answer = await route.fetch(), body = await answer.json();
    return route.fulfill({ response: answer, json: { ...body, items: there ? body.items.filter((one: { id: string }) => one.id === made) : [] } });
  });
  await openWith(page, fake, shop.tab);
  const box = page.getByRole("textbox", { name: shop.box, exact: true });
  await box.fill("敲一下铜盘");
  await box.press("Enter");
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  // Written while it is made, about what it makes: it is still there when the result is marked.
  await box.fill("更响一点");
  there = true;
  fake.finish({ assetId: made, audioIds: [made], passed: true, summary: "铜盘已做好", notices: [] });
  await expect(state(page)).toHaveText("修改");
  await expect(box).toHaveValue("更响一点");
  await box.press("Enter");
  await expect.poll(() => fake.started.at(-1)).toMatchObject({ input: { prompt: "更响一点", context: { assetId: made } } });
});

test("场景：要求总是改当前场景，选中的镜头和特效各有一个标记，去掉后不再发出去", async ({ page }) => {
  const fake = new Fake(STANDARD);
  await draft(page, "asset-studio.v1.scene-director-draft", [effect()]);
  await openWith(page, fake, "场景导演台");
  const box = page.getByRole("textbox", { name: "场景导演 AI 指令栏" });
  await expect(state(page)).toHaveText("修改当前场景", { timeout: SLOW });
  const shot = page.getByTestId("shot-lane").locator(".clip.shot").first();
  await shot.click();
  await box.fill("推近一些");
  await box.press("Enter");
  await expect.poll(() => fake.started.length).toBe(1);
  expect(fake.started[0]).toMatchObject({ workflow: "scene.standard", input: { context: { selectedShotId: expect.stringMatching(/./) } } });
  expect(fake.started[0].input.context).not.toHaveProperty("selectedItemId");
  await row(page).getByRole("button", { name: /^取消选中「镜头 · / }).click();
  await expect(shot).toHaveAttribute("aria-pressed", "false");
  await box.fill("整体暗一些");
  await box.press("Enter");
  await expect.poll(() => fake.started.length).toBe(2);
  expect(fake.started[1].input.context).toEqual({ frame: expect.any(Number) });
});

test("动作：点选的关节用映射里的槽位发出去，时间段用秒；去掉时视图和时间轴里也去掉，没存的关键帧先说明不会带上", async ({ page }) => {
  const fake = new Fake(STANDARD), old = await jobAsset(page, "/production/motion/preset", { presetId: "run_cycle", targetModelId: null });
  const knight = await post(page, `/assets?name=knight-${stamp()}.glb&category=rigged_char`, readFileSync("core_daemon/presets/bundled/motion/punch_jab/payload.glb"), "model/gltf-binary");
  fake.motions = (await (await page.request.get(API + "/production/presets?family=motion&bundledOnly=true", { headers: HEADERS })).json()).presets;
  await openMotion(page, () => openWith(page, fake, "动作工坊"));
  const rows = page.locator(".mo-lib-row").filter({ hasText: "敏捷慢跑循环" });
  await expect(rows.first()).toHaveClass(/is-selected/);
  await expect(state(page)).toHaveText("新建动作");
  await posable(page);
  await page.getByRole("button", { name: "暂停", exact: true }).click();
  const chosen = page.getByLabel("关节", { exact: true }), span = page.locator(".mo-span"), notice = row(page).getByText("未存的修改不会带上");
  const pick = async () => {
    const { x, y } = (await still(page)).left_hand;
    await page.mouse.click(x, y);
    await expect(chosen).toHaveValue("left_hand");
  };
  const drag = async (from: number, to: number) => {
    const ruler = (await page.locator(".mo-lanes .tl-ruler .mo-lane-in").boundingBox())!, y = ruler.y + 3;
    const x = (frame: number) => ruler.x + (ruler.width * frame) / frames;
    await page.keyboard.down("Shift");
    await page.mouse.move(x(from), y);
    await page.mouse.down();
    await page.mouse.move(x(to), y, { steps: 3 });
    await page.mouse.up();
    await page.keyboard.up("Shift");
  };
  const frames = Number((await page.locator(".timecode .d").innerText()).replace("/", ""));

  await pick();
  await expect(state(page)).toHaveText("修改");
  await row(page).getByRole("button", { name: "取消选中「左手腕」" }).click();
  await expect(chosen).toHaveValue("");
  await expect(state(page)).toHaveText("修改");
  await cross(page).click();
  await drag(6, 12);
  await expect(state(page)).toHaveText("修改");
  await expect(span).toBeVisible();
  await row(page).getByRole("button", { name: "取消选中「0.20–0.40 秒」" }).click();
  await expect(span).toHaveCount(0);

  // Keys that are not saved are on the figure and not in the library, where a change starts.
  await drag(6, 12);
  await pick();
  await expect(notice).toHaveCount(0);
  await page.getByLabel("Y°", { exact: true }).fill("25");
  await page.keyboard.press("Tab");
  await expect(notice).toBeVisible();
  const box = page.getByRole("textbox", { name: "动作 AI 指令栏" }), say = async (text: string) => { await box.fill(text); await box.press("Enter"); };
  await say("落脚重一点");
  await expect.poll(() => fake.started.length).toBe(1);
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible();
  // The result takes their place on the stage, marked before the library has it. They are still there for whoever goes back.
  const made = await jobAsset(page, "/production/motion/preset", { presetId: "punch_jab", targetModelId: null });
  let read = () => {};
  const library = new Promise<void>((done) => { read = done; });
  await page.route(/\/__studio\/api\/assets(\?|$)/, async (route) => { await library; await route.continue(); });
  fake.finish({ assetId: made, summary: "落脚已加重" });
  await expect(row(page)).not.toContainText("敏捷慢跑循环");
  await expect(state(page)).toHaveText("修改");
  read();
  await expect(page.locator(".mo-toast")).toContainText("落脚已加重 · 没有应用的姿态修改留在原来的版本上");
  await expect(row(page)).toContainText("快速刺拳突击");
  await expect(notice).toHaveCount(0);
  await rows.first().locator(".mo-lib-main").click();
  await expect(notice).toBeVisible();
  await posable(page);
  await page.getByRole("button", { name: "应用 · 1", exact: true }).click();
  await expect(notice).toHaveCount(0, { timeout: SLOW });
  await pick();
  await drag(6, 12);
  await say("抬高一点");
  await expect.poll(() => fake.started.length).toBe(2);
  const { assetId, ...picked } = fake.started[1].input.context as Record<string, unknown>;
  expect(picked).toMatchObject({ joints: ["left_hand"], span: { from: 0.2, to: 0.4 } });
  expect(assetId).toEqual(expect.stringMatching(/./));
  expect(assetId).not.toBe(old);

  // A built-in motion is not in the library, and stands on a mannequin: neither what is picked on it nor the character that
  // was there before is part of a new one.
  await page.getByRole("combobox", { name: "切换预览角色模型" }).selectOption(knight.id);
  await rows.last().locator(".mo-lib-main").click();
  await expect(rows.last()).toHaveClass(/is-selected/);
  await expect(state(page)).toHaveText("新建动作");
  await expect(row(page).getByRole("button")).toHaveCount(0);
  await posable(page);
  await chosen.selectOption("head");
  await say("一段慢跑");
  await expect.poll(() => fake.started.length).toBe(3);
  expect(fake.started[2].input).not.toHaveProperty("context");
});
