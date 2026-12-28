import { test, type Locator, type Page } from "@playwright/test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { composer, expect, openDesign, openWorkshop, runCommand, SLOW } from "./fixtures/vfxWorkshop";
import { png } from "./fixtures/touchupGlb";
import { design, fields } from "./fixtures/vfxDesigns";

// The VFX workshop as a user works in it: ask for an effect, edit its layers, phases and textures, export it, send it
// to the director, hand it to the workflow. The forms come from the daemon's description of the format and every change
// goes past the daemon's checker. Finished presets are cloud presets (tests/vfx-cloud-library.spec.ts). WebGL is
// software rendering here, hence the generous limits.

test.use({ locale: "zh-CN" });

const draft = (page: Page) => page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!));
const placed = async (page: Page) => (await draft(page)).items[0].vfx;
const track = (page: Page, name: string) => page.getByRole("button", { name: `选中轨道 ${name}`, exact: true });

/** Answers every request to start a workflow with a finished run, and keeps what was asked for. */
async function takeRuns(page: Page) {
  const started: Array<{ workflow: string; title?: string; input: Record<string, unknown> }> = [];
  await page.route("**/__studio/api/workflow/runs", (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    started.push(route.request().postDataJSON());
    return route.fulfill({ json: { run: { id: "run-vfx-composer", domain: "vfx", title: "", status: "completed", createdAt: 1, updatedAt: 1, steps: [], events: [] } } });
  });
  return started;
}

test("新建特效选用素材库模型，按明确编号提交并清空已用的选择", async ({ page }) => {
  const started = await takeRuns(page);
  await page.route("**/__studio/api/assets", route => route.fulfill({ json: { assets: [
    { id: "a", name: "物件甲", category: "scene_prop" },
    { id: "b", name: "物件乙", category: "weapon_prop" },
    { id: "clip", name: "动作", category: "motion_clip" },
  ] } }));
  await openWorkshop(page);
  const button = (name: string) => page.getByRole("button", { name, exact: true });
  const select = (n: number) => page.getByRole("combobox", { name: "模型 " + n, exact: true });
  await composer(page).fill("保留模型");
  await button("从素材库选模型").click();
  await expect(button("交给 Agent")).toBeDisabled();
  await expect(select(1).locator("option")).toHaveCount(3);
  await select(1).selectOption("b");
  await button("添加模型").click();
  await select(2).selectOption("b");
  await expect(page.getByText("同一模型只需选择一次")).toBeVisible();
  await expect(button("交给 Agent")).toBeDisabled();
  await select(2).selectOption("a");
  await button("添加模型").click();
  await button("移除 模型 3").click();
  await button("交给 Agent").click();
  await expect.poll(() => started.length).toBe(1);
  expect(started[0]).toMatchObject({ workflow: "vfx.standard", input: { prompt: "保留模型", modelIds: ["b", "a"] } });
  await expect(select(1)).toHaveCount(0);
  await expect(composer(page)).toHaveValue("");
});

test("要一个特效，改图层的数值和曲线，向引擎和导演台发送同一份设计，回到工坊还能继续改", async ({ page }) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const started = await takeRuns(page);
  await openWorkshop(page);

  // With nothing selected the request starts a workflow run and clears the bar.
  const prompt = "俯视角，青色治疗法阵，持续2秒，莲花从中心向外逐瓣打开";
  await composer(page).fill(prompt);
  await page.getByRole("button", { name: "交给 Agent" }).click();
  await expect.poll(() => started.length).toBe(1);
  expect(started[0]).toMatchObject({ workflow: "vfx.standard", input: { prompt } });
  await expect(composer(page)).toHaveValue("");

  // An agent places a design through the workspace commands (the path of the MCP tools).
  const before = design("melee_slash");
  const created = await runCommand(page, { type: "vfx.create", ...fields("melee_slash"), name: "测试斩击", description: prompt, graph: before });
  await runCommand(page, { type: "item.add", assetId: created.data.assetId });
  await expect(track(page, "测试斩击")).toBeVisible();
  const rows = page.locator(".vfx-layer-name");
  await expect(rows).toHaveCount(before.layers.length);

  // A number, then the same field as a curve over the life of the layer.
  await rows.first().click();
  const body = page.locator(".vfx-layer-body");
  const opacity = body.getByRole("textbox", { name: "不透明度", exact: true });
  await opacity.fill("0.6");
  await opacity.press("Enter");
  await expect.poll(async () => (await placed(page)).layers[0].look.opacity).toBe(0.6);
  // Given up, or no number: the value stays. Left empty it is missing, and the design waits for it.
  for (const [typed, key] of [["0.2", "Escape"], ["half", "Enter"]]) {
    await opacity.fill(typed);
    await opacity.press(key);
    await expect(opacity).toHaveValue("0.6");
  }
  await opacity.fill("");
  await opacity.press("Enter");
  await expect(page.locator(".vfx-problems")).toContainText("补齐后才会生效");
  await page.getByRole("button", { name: "放弃这次修改" }).click();
  await expect(opacity).toHaveValue("0.6");
  // Dragging shows the value on its way and hands it on when the handle is let go: three pixels are a tenth of its size.
  const scrub = body.locator(".nf", { has: page.getByRole("textbox", { name: "不透明度", exact: true }) }).locator(".scrub");
  await scrub.scrollIntoViewIfNeeded();
  const grip = (await scrub.boundingBox())!;
  await page.mouse.move(grip.x + 5, grip.y + 5);
  await page.mouse.down();
  await page.mouse.move(grip.x + 14, grip.y + 5, { steps: 3 });
  await expect(opacity).toHaveValue("0.63");
  expect((await placed(page)).layers[0].look.opacity).toBe(0.6);
  await page.mouse.up();
  await expect.poll(async () => (await placed(page)).layers[0].look.opacity).toBe(0.63);
  await opacity.press("ArrowDown");
  await opacity.press("ArrowDown");
  await opacity.press("ArrowDown");
  await expect.poll(async () => (await placed(page)).layers[0].look.opacity).toBe(0.6);
  await body.locator(".prop", { hasText: "不透明度" }).getByRole("button", { name: "改为随时间变化" }).click();
  await expect.poll(async () => (await placed(page)).layers[0].look.opacity).toEqual([[0, 0.6], [1, 0.6]]);
  // A new part starts empty: until it is complete the form says what is missing and the design stays as it was.
  await body.getByRole("combobox", { name: "添加属性" }).last().selectOption("repeat");
  await expect(page.locator(".vfx-problems")).toContainText("补齐后才会生效");
  expect((await placed(page)).layers[0]).not.toHaveProperty("repeat");
  await page.getByRole("button", { name: "放弃这次修改" }).click();
  await expect(page.locator(".vfx-problems")).toHaveCount(0);

  // Export: the editable source first, then the Godot package.
  await expect(page.getByLabel("特效交付格式")).toHaveValue("source");
  await expect(page.getByText("仅限非商业")).toHaveCount(0);
  const saved = page.waitForEvent("download");
  await page.getByRole("button", { name: "下载源文件", exact: true }).click();
  expect((await saved).suggestedFilename()).toMatch(/\.json$/);
  await page.getByLabel("特效交付格式").selectOption("godot");
  const request = page.waitForRequest("**/production/vfx/native/godot");
  const pack = page.waitForEvent("download", { timeout: SLOW });
  await page.locator(".vfx-quick-publish button").click();
  const { graph } = (await request).postDataJSON().item;
  expect((await pack).suggestedFilename()).toMatch(/\.zip$/);
  before.layers[0] = { ...before.layers[0], look: { ...(before.layers[0] as unknown as { look: object }).look, opacity: [[0, 0.6], [1, 0.6]] } } as typeof before.layers[0];
  expect(graph).toEqual(before);

  // The director gets the same design.
  await page.getByRole("button", { name: "发送到场景" }).click();
  const director = page.getByRole("button", { name: "场景导演台" });
  await expect(director).toHaveAttribute("aria-current", "page");
  const scene = await page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.scene-director-draft")!));
  expect(scene.items).toHaveLength(1);
  expect(scene.items[0].vfx).toEqual(graph);
  expect(scene.customAssets[0].id).toEqual(scene.items[0].assetId);
  await expect(page.getByText("0 角色 · 1 特效 · 0 音效").first()).toBeVisible();

  // Back in the workshop its own instance is still there.
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(track(page, "测试斩击")).toBeVisible();
  expect(await placed(page)).toEqual(graph);
  expect(errors).toEqual([]);
});

test("图层锁定、复制和删除，触发点和贴图的增删，源文件重开后一致", async ({ page }) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await openWorkshop(page);
  await openDesign(page, "melee_slash", "金色命中");
  await expect(track(page, "金色命中")).toBeVisible();
  const before = design("melee_slash"), name = before.layers[0].name;
  const rows = page.locator(".vfx-layer-name");

  // A locked layer cannot be edited by hand either.
  await rows.first().click();
  const body = page.locator(".vfx-layer-body");
  await page.getByRole("button", { name: `锁定图层「${name}」`, exact: true }).click();
  await expect(body.getByRole("textbox", { name: "不透明度", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: `解锁图层「${name}」`, exact: true }).click();
  await expect(body.getByRole("textbox", { name: "不透明度", exact: true })).toBeEnabled();

  await body.getByRole("button", { name: "复制图层", exact: true }).click();
  await expect(rows).toHaveCount(before.layers.length + 1);
  await expect.poll(async () => (await placed(page)).layers.length).toBe(before.layers.length + 1);
  await body.getByRole("button", { name: "删除图层", exact: true }).click();
  await expect(rows).toHaveCount(before.layers.length);

  // A named moment on the playhead.
  const editor = page.locator(".vfx-editor");
  await editor.getByRole("button", { name: /^阶段、触发点与外部内容/ }).click();
  await editor.getByRole("textbox", { name: "新触发点的名称" }).fill("impact");
  await editor.getByRole("button", { name: /^加在第 \d+ 帧$/ }).click();
  await expect.poll(async () => Object.keys((await placed(page)).design.markers)).toEqual(["impact"]);

  // A picture of the user's as a texture.
  await editor.getByRole("button", { name: /^贴图/ }).click();
  await editor.getByRole("textbox", { name: "新贴图的内容" }).fill("一枚花瓣");
  const chosen = page.waitForEvent("filechooser");
  await editor.getByRole("button", { name: "导入图片" }).click();
  await (await chosen).setFiles({ name: "petal.png", mimeType: "image/png", buffer: png(64) });
  await expect.poll(async () => Object.keys((await placed(page)).textures ?? {}).length).toBe(1);

  const { textures, ...graph } = await placed(page); // The draft keeps the pictures beside the design.
  const saving = page.waitForEvent("download");
  await page.getByRole("button", { name: "下载源文件", exact: true }).click();
  const imported = page.waitForResponse("**/production/vfx/source");
  await page.locator(".asset-library-heading input[type=file]").setInputFiles(await (await saving).path());
  const reply = await imported;
  expect(reply.status()).toBe(200);
  const { textures: pictures, ...opened } = (await reply.json()).graph;
  expect(opened).toEqual(graph);
  const [title] = Object.keys(textures);
  expect(pictures[title]).toMatchObject({ prompt: "一枚花瓣", textureId: textures[title].textureId });
  expect(pictures[title].url).toMatch(/^data:image\/png;base64,/);
  // The file holds the edited design, which the library did not have yet: it comes in as an effect of its own.
  await expect.poll(async () => (await draft(page)).items.map((i: { vfx: unknown }) => i.vfx)).toEqual([{ ...graph, textures }, { ...graph, textures }]);
  expect(errors).toEqual([]);
});

test("贴图照着附上的参考画；没画成时附件还在，重画时把原来的那张一起交出去", async ({ page }) => {
  test.setTimeout(400_000);
  const asked: Array<{ prompt: string; attachments: Array<{ name: string; path: string }>; soFar?: string }> = [];
  let fails = true;
  await page.route("**/vfx/textures/generate", (route) => {
    asked.push(route.request().postDataJSON());
    if (fails) return route.fulfill({ status: 422, json: { detail: "这个渠道不收参考图", code: "IMAGE_TOOL" } });
    return route.fulfill({ json: { textureId: String(asked.length).padStart(16, "0"), prompt: asked.at(-1)!.prompt, url: `data:image/png;base64,${png(16 * asked.length).toString("base64")}` } });
  });
  await openWorkshop(page);
  await openDesign(page, "melee_slash", "金色命中");
  const editor = page.locator(".vfx-editor");
  await editor.getByRole("button", { name: /^贴图/ }).click();
  const attach = async (...names: string[]) => {
    const chosen = page.waitForEvent("filechooser");
    await editor.getByRole("button", { name: "附上参考图或视频，画贴图时照着画" }).click();
    await (await chosen).setFiles(names.map((name, n) => ({ name, mimeType: "image/png", buffer: png(32 + n) })));
    for (const name of names) await expect(editor.getByText(name)).toBeVisible();
  };
  await attach("ring.png", "wall.png");
  await editor.getByRole("textbox", { name: "新贴图的内容" }).fill("一圈磨损的纹样");
  await editor.scrollIntoViewIfNeeded();
  if (process.env.SHOTS) await editor.screenshot({ path: join(process.env.SHOTS, "texture-panel.png") });
  // What went wrong is said, and the files are still there for the next try.
  const drawOne = editor.getByRole("button", { name: "AI 画一张" });
  await drawOne.click();
  await expect(editor.getByRole("alert")).toContainText("不收参考图");
  await expect(editor.getByText("ring.png")).toBeVisible();
  fails = false;
  await drawOne.click();
  await expect.poll(async () => Object.keys((await placed(page)).textures ?? {}).length).toBe(1);
  await expect(editor.getByText("ring.png")).toHaveCount(0);
  expect(asked.map((one) => [one.prompt, one.attachments.map((file) => file.name), one.soFar])).toEqual(Array(2).fill(["一圈磨损的纹样", ["ring.png", "wall.png"], undefined]));
  const redraw = editor.getByRole("button", { name: "重画", exact: true });
  await redraw.click();
  await expect.poll(() => asked.length).toBe(3);
  // No layer uses it yet, so nothing is said about what it lies on.
  expect(asked[2]).toEqual({ name: "texture_1", layers: [], prompt: "一圈磨损的纹样", attachments: [], soFar: `data:image/png;base64,${png(32).toString("base64")}` });
});

test("查看实际图案的通道和平铺，重排操作后保存并复查，读图失败不显示旧结果", async ({page}) => {
  test.setTimeout(180_000);
  await openWorkshop(page);
  const graph = design("shield");
  const row = graph.layers.find(l => l.id === "foot")!;
  const ops = [
    {write: "value", apply: {type: "blend", mask: {type: "valueNoise", grid:[7, 36], seed: 11}, mode: "multiply"}},
    {write: "value", apply: {type: "remap", levels: [[0,1],[1,0]]}},
    {write: "relief", apply: {type: "bend", path: [[.2,.1],[.8,.9],[.2,.9],[.8,.1]], width:.15, smooth:false}},
    {write: "reveal", apply: {type: "straighten", path: [[.5,0],[.5,1]], width:.5, smooth:true, wrap:"clip"}},
  ];
  row.look = {...row.look as object, mask: {type: "stack", base: {type: "full"}, operations: ops}};
  const source = {...fields("shield"), name:"纹理试验", graph};
  const reply = page.waitForResponse("**/production/vfx/source", {timeout: SLOW});
  await page.locator(".asset-library-heading input[type=file]").setInputFiles({
    name: "source.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(source)),
  });
  expect((await reply).status()).toBe(200);
  await expect(track(page, source.name)).toBeVisible({timeout: SLOW});
  await page.locator(".vfx-layer-name").filter({hasText: row.name}).click();
  const layer = page.locator(".vfx-layer-body").filter({has: page.getByRole("button",{name:"检查图案"})});
  const open = layer.getByRole("button", {name:"检查图案"});
  const modal = page.getByRole("dialog", {name: "图案检查 · " + row.name});
  await open.click();
  const image = modal.getByRole("img", { name: "单张与平铺对照" });
  await expect.poll(() => image.evaluate((img: HTMLImageElement) => img.naturalWidth)).toBe(1536);
  await expect(modal.getByText("起伏与消蚀")).toBeVisible();
  await expect(modal.getByText(/第 3 步 · 重叠 [1-9]/)).toBeVisible();
  await expect(modal.getByText("第 4 步 · 重叠 0 / 131,072 像素")).toBeVisible();
  await expect(modal.getByRole("img", {name: "第 3 步的路径范围"})).toBeVisible();
  const url = await image.getAttribute("src");
  await modal.getByRole("button", {name:"关闭"}).click();
  await layer.getByRole("button", {name:"图案", exact:true}).click({timeout: SLOW});
  await layer.getByRole("button", {name:"图案处理顺序", exact:true}).click();
  await layer.getByRole("button", {name:"上移第 2 项"}).click();
  await expect.poll(async () => (await placed(page)).layers.find((l: {id:string})=>l.id===row.id).look.mask.operations).toEqual([ops[1], ops[0], ops[2], ops[3]]);
  await open.click();
  await expect(image).toBeVisible();
  expect(await image.getAttribute("src")).not.toBe(url);
  await modal.getByRole("button", {name:"关闭"}).click();
  await page.route("**/production/vfx/patterns", route => route.fulfill({status:422,json:{detail:"本次图案读取失败"}}));
  await open.click();
  await expect(modal.getByRole("alert")).toContainText("本次图案读取失败");
  await expect(image).toHaveCount(0);
});

test("外部点：改名时条带跟着改，新点补全位置前不生效，还有条带用着的点不能删", async ({ page }) => {
  test.setTimeout(400_000);
  await openWorkshop(page);
  await openDesign(page, "swept_surface", "扫面");
  await expect(track(page, "扫面")).toBeVisible();
  const editor = page.locator(".vfx-editor");
  await editor.getByRole("button", { name: /^阶段、触发点与外部内容/ }).click();
  const point = (name: string) => editor.locator("details.vfx-phase", { has: page.locator(".name", { hasText: new RegExp(`^${name}$`) }) });

  await point("near").locator("summary").click();
  const name = point("near").getByRole("textbox", { name: "外部点名称" });
  await name.fill("inner_end");
  await name.press("Enter");
  await expect.poll(async () => (await placed(page)).layers[0].heldBy).toEqual(["inner_end", "far"]);
  expect(Object.keys((await placed(page)).design.points)).toEqual(["inner_end", "far"]);
  await expect(point("inner_end").getByRole("button", { name: "删除", exact: true })).toBeDisabled();

  await editor.getByRole("textbox", { name: "新外部点的名称" }).fill("third");
  await editor.getByRole("button", { name: "加一个外部点" }).click();
  // It is open at once, as its place is still missing, and stays open when that is filled in.
  for (const [axis, value] of [["X", "1"], ["Y", "2"], ["Z", "3"]]) {
    expect(Object.keys((await placed(page)).design.points)).not.toContain("third");
    const field = point("third").getByRole("textbox", { name: `位置 ${axis}`, exact: true });
    await field.fill(value);
    await field.press("Enter");
  }
  await expect.poll(async () => (await placed(page)).design.points.third).toEqual({ phase: "on", start: 0, length: 30, position: [1, 2, 3] });
  await expect(point("third").getByRole("textbox", { name: "外部点名称" })).toBeVisible();

  // The ribbon can be handed to another point.
  await page.locator(".vfx-layer-name").first().click();
  const second = page.locator(".vfx-layer-body").getByRole("combobox", { name: "由外部点带动 2" });
  await second.selectOption("third");
  await expect.poll(async () => (await placed(page)).layers[0].heldBy).toEqual(["inner_end", "third"]);
  await point("far").locator("summary").click();
  await point("far").getByRole("button", { name: "删除", exact: true }).click();
  await expect.poll(async () => Object.keys((await placed(page)).design.points)).toEqual(["inner_end", "third"]);
});

test("外部模型：改名时图层跟着改，还有图层用着的不能删，粒子可以改从另一个模型出发", async ({ page }) => {
  test.setTimeout(400_000);
  await openWorkshop(page);
  await openDesign(page, "on_a_body", "模型表面");
  await expect(track(page, "模型表面")).toBeVisible();
  const editor = page.locator(".vfx-editor");
  await editor.getByRole("button", { name: /^阶段、触发点与外部内容/ }).click();
  const body = (name: string) => editor.locator("details.vfx-phase", { has: page.locator(".name", { hasText: new RegExp(`^${name}$`) }) });

  await body("a").locator("summary").click();
  const name = body("a").getByRole("textbox", { name: "外部模型名称" });
  await name.fill("wearer");
  await name.press("Enter");
  await expect.poll(async () => (await placed(page)).layers[0].shape.name).toBe("wearer");
  expect((await placed(page)).layers[1].area.name).toBe("b");
  expect(Object.keys((await placed(page)).design.bodies)).toEqual(["wearer", "b"]);
  await expect(body("wearer").getByRole("button", { name: "删除", exact: true })).toBeDisabled();

  await page.locator(".vfx-layer-name").nth(1).click();
  await page.locator(".vfx-layer-body").getByRole("button", { name: "出生范围", exact: true }).click();
  await page.locator(".vfx-layer-body").getByRole("combobox", { name: "外部模型", exact: true }).selectOption("wearer");
  await expect.poll(async () => (await placed(page)).layers[1].area.name).toBe("wearer");
  await body("b").locator("summary").click();
  await body("b").getByRole("button", { name: "删除", exact: true }).click();
  await expect.poll(async () => Object.keys((await placed(page)).design.bodies)).toEqual(["wearer"]);
});

test("检查并入库：把整份设计和它的名称、分类、颜色交给工作流，不带工作流不认识的字段", async ({ page }) => {
  const started = await takeRuns(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(track(page, "测试护盾")).toBeVisible();
  await page.getByRole("button", { name: "检查并入库" }).click();
  await expect.poll(() => started.length).toBe(1);
  const { color, category } = fields("shield");
  expect(started[0]).toEqual({ workflow: "vfx.standard", title: "测试护盾", input: { prompt: "测试护盾", name: "测试护盾", color, category, graph: design("shield") } });
});

test("模拟的流体：模拟时有提示，失败时说明原因并能重试，改一个数就换一段录像", async ({ page }) => {
  test.setTimeout(400_000);
  // The recordings come from the test: whether a computer can simulate depends on its graphics card.
  const asked: string[] = [];
  let answer: "refuse" | "wait" | "give" = "refuse";
  await page.route("**/production/vfx/gas/simulated_*/png", async (route) => {
    const name = /simulated_[0-9a-f]+/.exec(route.request().url())![0];
    asked.push(name);
    if (answer === "refuse") return route.fulfill({ status: 503, json: { detail: "这台电脑上没有找到显卡", code: "VFX_GAS_NO_CARD" } });
    while (answer === "wait") await new Promise((done) => setTimeout(done, 100));
    const { entry } = await page.evaluate(async (name) =>
      (await fetch("/__studio/api/production/vfx/gas/" + name, { headers: { "X-Studio-Client": "workspace" } })).json(), name) as { entry: { size: number[]; frames: number } };
    return route.fulfill({ contentType: "image/png", body: png(entry.size[0] * entry.size[2], () => [90, 0, 255], entry.size[1] * entry.frames) });
  });
  const graph = structuredClone(design("projectile_impact")) as unknown as { layers: Record<string, unknown>[] };
  const gas = graph.layers.find((l) => (l.field as { type?: string } | undefined)?.type === "ellipsoid")!;
  gas.field = {
    type: "simulated", play: [[0, 0], [1, 1]], seconds: 0.4, cohesion: 0, steady: false, source: { type: "sphere", radius: 0.6, inner: 0 }, height: 1, open: 0.2, patches: 0.4, grain: 0.3,
    velocity: [0, 6, 0], outward: 2, swell: 12, life: 0.6, lift: 40, drag: 0.2, turbulence: { strength: 30, size: 0.4 }, seed: 3,
  };
  graph.layers = [gas];
  await openWorkshop(page);
  const created = await runCommand(page, { type: "vfx.create", ...fields("projectile_impact"), name: "模拟火焰", description: "测试", graph });
  await runCommand(page, { type: "item.add", assetId: created.data.assetId });
  await expect(track(page, "模拟火焰")).toBeVisible();

  const canvas = page.locator(".viewport, .vfx-viewport, main").filter({ has: page.locator("canvas") }).first();
  await expect(page.getByText("这台电脑上没有找到显卡").first()).toBeVisible({ timeout: SLOW });
  answer = "wait";
  await canvas.getByRole("button", { name: "重试", exact: true }).first().click();
  await expect(page.getByText("正在准备流体，第一次模拟需要几秒到几分钟").first()).toBeVisible({ timeout: SLOW });
  answer = "give";
  await expect(page.getByText("正在准备流体，第一次模拟需要几秒到几分钟")).toHaveCount(0, { timeout: SLOW });

  await page.locator(".vfx-layer-name").first().click();
  const body = page.locator(".vfx-layer-body");
  await body.getByText("气体分布", { exact: true }).click();
  for (const name of ["凝聚力", "源头高度", "源头开启占比", "消散时间", "上升力"]) await expect(body.getByRole("textbox", { name, exact: true })).toBeVisible();
  const life = body.getByRole("textbox", { name: "消散时间", exact: true });
  const before = asked.at(-1);
  await life.fill("0.9");
  await life.press("Enter");
  await expect.poll(async () => (await placed(page)).layers[0].field.life).toBe(0.9);
  await expect.poll(() => asked.at(-1), { timeout: SLOW }).not.toBe(before);
});

/** The page remembers what was open, and what is in there may still be on its way: only the header says whether it is open. */
async function unfold(section: Locator): Promise<void> {
  const header = section.getByRole("button", { name: "导出", exact: true });
  if ((await header.getAttribute("aria-expanded")) !== "true") await header.click();
}

test("导出 Unreal 包时说明谁不用编译、其他系统要先装什么，别的引擎不提", async ({ page }) => {
  test.setTimeout(400_000);
  let compiled: Record<string, string | null> = { unreal: "9.7" };
  await page.route("**/production/vfx/format", async (route) => {
    const response = await route.fetch();
    return route.fulfill({ response, json: { ...(await response.json()), compiled } });
  });
  const ready = "已为 Windows 上的 Unreal Engine 9.7 编译好", tools = "Mac 用 Xcode，Linux 用 Unreal 官方的 clang 工具链";
  for (const said of [ready, "内含 C++ 插件 AssetStudioVfx，首次打开工程时按提示编译。"]) {
    await openWorkshop(page);
    await openDesign(page, "shield");
    const section = page.locator(".vfx-editor .section", { has: page.getByText("导出", { exact: true }) });
    const engine = section.getByRole("combobox", { name: "引擎资源包" });
    await unfold(section);
    await engine.selectOption("unity");
    await expect(section).not.toContainText("编译");
    await engine.selectOption("unreal");
    await expect(section).toContainText(said);
    await expect(section).toContainText(tools);
    // The quick export of the stage says it with the package.
    await page.getByLabel("特效交付格式").selectOption("unreal");
    const pack = page.waitForEvent("download", { timeout: SLOW });
    await page.getByRole("button", { name: "下载引擎包", exact: true }).click();
    await pack;
    await expect(page.getByRole("status").filter({ hasText: said })).toBeVisible();
    compiled = { unreal: null };
  }
});

test("把特效直接发送进游戏工程：再发送会更新，改过的文件不覆盖，另一个特效可以顶替它", async ({ page }, info) => {
  test.setTimeout(400_000);
  const game = info.outputPath("game"), files = (path: string) => readFileSync(join(path, "effect.tres"), "utf8");
  mkdirSync(game, { recursive: true });
  writeFileSync(join(game, "project.godot"), "config_version=5\n");
  await openWorkshop(page);
  await openDesign(page, "shield", "护盾一");
  // The folder dialog belongs to the desktop app.
  await page.evaluate((folder) => { (window as unknown as Record<string, unknown>).assetStudio = { chooseProject: async () => folder }; }, game);
  const section = page.locator(".vfx-editor .section", { has: page.getByText("导出", { exact: true }) });
  const engine = section.getByRole("combobox", { name: "引擎资源包" }), send = section.getByRole("button", { name: "发送到工程" });
  const open = () => unfold(section);
  const said = section.getByRole("status");
  await open();
  await engine.selectOption("godot");
  await expect(send).toBeDisabled();
  await section.getByRole("button", { name: "选择 Godot 工程目录" }).click();
  await expect(section).toContainText(game);

  await send.click();
  await expect(said).toContainText("已发送到 Godot 工程：");
  const folder = (await said.innerText()).split("Godot 工程：")[1].split("\n")[0].trim(), first = files(folder);
  expect(folder.startsWith(game)).toBe(true);
  await expect(section).toContainText("这个特效已经在工程里");
  await send.click();
  await expect(said).toContainText("工程里已经是这个版本");

  const { id } = (await draft(page)).items[0];
  await runCommand(page, { type: "item.update", id, patch: { color: "#ff4a4a" } });
  await expect.poll(async () => (await draft(page)).items[0].color).toBe("#ff4a4a");
  await open();
  await send.click();
  await expect(said).toContainText("已更新 Godot 工程里的特效");
  expect(files(folder)).not.toBe(first);
  expect(files(folder).split("\n")[0]).toBe(first.split("\n")[0]);
  await page.screenshot({ path: info.outputPath("sent.png") });

  // Another effect may take its place; the choice is the user's.
  await openDesign(page, "area_burst", "爆发二");
  await expect(track(page, "爆发二")).toBeVisible();
  await track(page, "爆发二").click();
  await open();
  await engine.selectOption("godot");
  const how = section.getByRole("combobox", { name: "交付到 Godot 的方式" });
  await expect(how).toHaveValue("");
  await how.selectOption({ label: "更新 护盾一" });
  await how.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("choice.png") });
  writeFileSync(join(folder, "effect.tres"), "mine");
  await send.click();
  await expect(section.getByRole("alert")).toContainText("effect.tres");
  expect(files(folder)).toBe("mine");
  writeFileSync(join(folder, "effect.tres"), first);
  await how.selectOption("");
  await send.click();
  await expect(said).toContainText("已发送到 Godot 工程：");
  expect(files(folder)).toBe(first);
});

test("诊断视图和曝光只改变观察方式，保留源设计", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", error => errors.push(error.message));
  await openWorkshop(page);
  await openDesign(page, "melee_slash");
  const editor = page.locator(".vfx-editor");
  const channel = editor.getByRole("combobox", { name: "显示", exact: true });
  await expect(channel).toHaveValue("final");
  // The two rows stand in line with the sections below them, and are named once each.
  const left = (at: Locator) => at.evaluate((el) => el.getBoundingClientRect().left);
  const rows = editor.locator(".prop:not(.vfx-editor .section:has(.section-head) .prop)");
  await expect(rows.locator(".k")).toHaveText(["显示", "曝光"]);
  expect(await left(rows.first())).toBe(await left(editor.locator(".vfx-layers + .section-note")));
  const before = await placed(page);
  const canvas = page.getByLabel("可旋转的三维特效预览场景");
  for (const mode of ["rgb", "alpha", "depth", "final"]) {
    const count = Number(await canvas.getAttribute("data-render-count"));
    await channel.selectOption(mode);
    await expect(channel).toHaveValue(mode);
    await expect.poll(async () => Number(await canvas.getAttribute("data-render-count"))).toBeGreaterThan(count);
  }
  const ev = editor.getByRole("textbox", { name: "曝光", exact: true });
  await ev.fill("-2");
  await ev.press("Enter");
  await expect(ev).toHaveValue("-2");
  expect(await placed(page)).toEqual(before);
  expect(errors).toEqual([]);
});
