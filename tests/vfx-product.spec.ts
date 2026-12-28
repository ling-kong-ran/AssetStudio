import { test } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, serveCatalogue, serveRuns, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

// The input box under the preview (WorkshopComposer) starts a workflow either way: the one that changes the attached
// effect, or, with nothing attached ("新建"), the one that makes a new effect.

test.use({ locale: "zh-CN" });

test("切换前置组件一同审片保留帧和视角，加载失败能返回单独审片", async ({ page }) => {
  const runs = await serveRuns(page);
  const graph = design("melee_slash");
  const entry = fields("melee_slash");
  const response = await page.request.post("/__studio/api/production/vfx/compile", {
    headers: {"X-Studio-Client": "workspace"}, data: {graph, color: entry.color},
  });
  expect(response.ok()).toBeTruthy();
  const packed = await response.body();
  const base = packed.readUInt32LE(4) + 8;
  const header = JSON.parse(packed.toString("utf8", 8, base));
  let requests = 0;
  await page.route("**/workflow/runs/*/vfx/show-part*", route => {
    const together = new URL(route.request().url()).searchParams.get("together") === "true";
    if (together && ++requests === 1) return route.fulfill({status: 422, json: {detail: "前置文件已变化"}});
    const review = {name: entry.name, graph, upstream: ["linked"], together};
    const head = Buffer.from(JSON.stringify({...header, review}));
    const length = (head.length + 3) & ~3;
    const start = Buffer.from(packed.subarray(0, 8));
    start.writeUInt32LE(length, 4);
    return route.fulfill({contentType: "application/octet-stream", body:
      Buffer.concat([start, head, Buffer.alloc(length - head.length, 32), packed.subarray(base)])});
  });
  await openWorkshop(page);
  await composer(page).fill("检查组件的共同时间");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  runs.ask({
    interruptId: "show-part", domain: "vfx", nodeId: "component_confirm", kind: "viewport_review", title: "效果确认", summary: "完成", assetId: null,
    items: [], options: [{action: "approve", label: "确认", style: "primary"}],
    data: {file: "design.json", effect: entry, camera: {eye: [0, 2, 8], target: [0, 1, 0]}, frames: [0, 10]},
  });
  const pair = page.getByRole("button", {name: /与前置组件同看/});
  const frame = page.getByRole("slider", {name: "草稿进度"});
  const canvas = page.locator(".fx-screen canvas");
  await expect(canvas).toBeVisible();
  await page.getByRole("button", {name: "跳到开头"}).click();
  await frame.press("ArrowRight");
  await frame.press("ArrowRight");
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * .68, box.y + box.height * .45, {steps: 5});
  await page.mouse.up();
  const clip = {x: box.width * .25 + box.x, y: box.height * .25 + box.y, width: box.width * .5, height: box.height * .5};
  const original = await page.screenshot({clip});
  await pair.click();
  await expect(page.getByText("前置文件已变化", {exact: true})).toBeVisible();
  await expect(canvas).toBeHidden();
  await pair.click();
  await expect(canvas).toBeVisible();
  await expect(frame).toHaveValue("2");
  await pair.click();
  await expect(pair).toHaveAttribute("aria-pressed", "true");
  await expect(canvas).toBeVisible();
  expect(await page.screenshot({clip})).toEqual(original);
  const display = page.getByRole("button", {name: "显示", exact: true});
  await display.click();
  const panel = page.getByRole("dialog", {name: "显示"});
  const channel = panel.getByRole("combobox", {name: "显示"});
  const ev = panel.getByRole("textbox", {name: "曝光"});
  await channel.selectOption("depth");
  await expect(ev).toHaveCount(0);
  await channel.selectOption("final");
  await ev.fill("-3.5");
  await ev.press("Enter");
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  expect(await page.screenshot({clip})).not.toEqual(original);
  await expect(frame).toHaveValue("2");
  await expect(pair).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", {name: "恢复审片视角"}).click();
  await display.click();
  await expect(ev).toHaveValue("0");
  await expect(channel).toHaveValue("final");
  await page.keyboard.press("Escape");
  await expect(panel).toHaveCount(0);
  await page.getByRole("button", {name: "单独查看 " + graph.layers[0].name, exact: true}).click();
  await expect(pair).toHaveAttribute("aria-pressed", "false");
  await expect(frame).toHaveValue("2");
  await pair.click();
  await expect(canvas).toBeVisible();
  expect(requests).toBe(2);
});

test("审片时单独缩放和移动两图，滑动线跟着画框，切换对照不串位置或改动原稿", async ({page}) => {
  await page.setViewportSize({width: 728, height: 994});
  const runs = await serveRuns(page);
  const image = (w: number, h: number) => "data:image/svg+xml," + encodeURIComponent(
    `<svg width="${w}" height="${h}" xmlns="http://www.w3.org/2000/svg"><rect width="${w}" height="${h}" fill="#795629"/></svg>`);
  const items = [3, 10].map(frame => ({id: String(frame), label: "画面 " + frame, meta: {frame},
    imageUrl: image(640, 360), referenceUrl: image(512, 512)}));
  const film = {items, subject: "对照", comparison: "", assessment: {start: .1, end: .3, note: "复核"},
    data: {clip: {version: 1, fps: 30, count: 26, src: "1/review.webm"}, previousClip: null, frames: [0, 3, 10], frameNotes: []}};
  await page.route("**/workflow/runs/*/files/*/review.webm", route => route.fulfill({path: "tests/fixtures/clip.webm", contentType: "video/webm"}));
  await page.route("**/workflow/runs/*/screenings", route => route.fulfill({json: {warnings: [], groups: [
    {id: "run-test-1", node: "preview", title: "完整作品", component: null, current: 1, versions: [film]},
  ]}}));
  await openWorkshop(page);
  await composer(page).fill("制作一段有对照的特效");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  runs.showScreenings();
  runs.finish({digest: {passed: true, summary: "已完成"}});
  await page.getByRole("button", {name: "回看审片记录"}).click({timeout: SLOW});
  const dialog = page.getByRole("dialog", {name: "回看审片记录"});
  const click = (name: string) => dialog.getByRole("button", {name, exact: true}).click();
  const frame = dialog.getByRole("slider", {name: "审片进度"});
  const wipe = dialog.getByRole("slider", {name: "滑动对比"});
  await expect(frame).toBeEnabled();
  await click("画面 3");
  await expect(frame).toHaveValue("3");
  await wipe.press("ArrowRight");
  await click("对齐画面");
  await expect(wipe).toHaveCount(0);
  const left = dialog.getByRole("img", {name: "画面 3"});
  const right = dialog.getByRole("img", {name: "第 1 版"});
  const drag = dialog.getByRole("group", {name: "拖动移位，滚轮缩放"});
  const initial = await left.evaluate(el => (el as HTMLElement).style.transform);
  await click("放大");
  await expect(right).not.toHaveCSS("transform", "matrix(1, 0, 0, 1, 0, 0)");
  await expect(dialog.getByText("118.9%")).toBeVisible();
  await drag.scrollIntoViewIfNeeded();
  const box = (await drag.boundingBox())!;
  await page.mouse.move(box.x + box.width/2, box.y + box.height/2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width/2 + 27, box.y + box.height/2 - 13, {steps: 3});
  await page.mouse.up();
  const translation = () => right.evaluate(el => { const m = new DOMMatrix(getComputedStyle(el).transform); return [m.e, m.f]; });
  expect((await translation())[0]).toBeCloseTo(27, 0);
  expect((await translation())[1]).toBeCloseTo(-13, 0);
  expect(await left.evaluate(el => (el as HTMLElement).style.transform)).toBe(initial);
  await click("左图");
  await drag.press("ArrowLeft");
  await drag.hover();
  await page.mouse.wheel(0, -100);
  await expect.poll(() => left.evaluate(el => new DOMMatrix(getComputedStyle(el).transform).a)).toBeGreaterThan(1);
  await click("滑动对比");
  await expect(wipe).toHaveValue("51");
  await expect(frame).toHaveValue("3");
  expect((await translation())[0]).toBeCloseTo(27, 0);
  await click("还原对齐");
  expect(await right.evaluate(el => (el as HTMLElement).style.transform)).toBe(initial);
  await click("对齐画面");
  await click("放大");
  await click("画面 10");
  await expect(wipe).toHaveValue("50");
  await expect(frame).toHaveValue("10");
  await expect(dialog.getByRole("button", {name: "还原对齐"})).toHaveCount(0);
  await expect(right).toHaveAttribute("src", items[1].imageUrl);
  expect(await right.evaluate(el => (el as HTMLElement).style.transform)).toBe(initial);
  await click("返回视频");
  await expect(dialog.locator("video")).toBeVisible();
  await expect(frame).toHaveValue("10");
  expect(runs.started).toHaveLength(1);
});

test("历史审片按保留版打开，切版保留时间，组件独立且只读", async ({page}) => {
  const runs = await serveRuns(page);
  const clip = (version: number) => ({version, fps: 30, count: 26, src: version + "/review.webm"});
  const film = (v: number) => ({items: [], subject: "独立演示", comparison: "", assessment: {start: 0.1, end: 0.3, note: "看这段"},
    data: {clip: clip(v), previousClip: v === 1 ? null : clip(v - 1), frames: [0, 3, 10], frameNotes: []}});
  await page.route("**/workflow/runs/*/files/*/review.webm", route => route.fulfill({path: "tests/fixtures/clip.webm", contentType: "video/webm"}));
  await page.route("**/workflow/runs/*/screenings", route => route.fulfill({json: { warnings: [], groups: [
    {id: "run-test-1", node: "preview", title: "完整作品", component: null, current: 2, versions: [film(1), film(2), film(3)]},
    {id: "run-test-1:own", node: "component_preview", title: "独立组件", component: "own", current: 1, versions: [film(1)]},
  ]}}));
  await openWorkshop(page);
  await composer(page).fill("做一件包含独立组件的作品");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  runs.showScreenings();
  runs.finish({digest: {passed: true, summary: "已完成"}});
  await page.getByRole("button", {name: "回看审片记录"}).click({timeout: SLOW});
  const dialog = page.getByRole("dialog", {name: "回看审片记录"});
  const version = dialog.getByRole("combobox", {name: "审片版本"});
  await expect(version).toHaveValue("2");
  await expect(dialog.locator("video")).toHaveCount(2);
  await expect(dialog.getByRole("textbox")).toHaveCount(0);
  await dialog.getByRole("button", {name: "F10", exact: true}).click();
  await version.selectOption("3");
  await expect(dialog.getByRole("slider", {name: "审片进度"})).toHaveValue("10");
  await dialog.getByRole("button", {name: /跳到复核片段/}).click();
  await expect(dialog.locator("output")).toContainText("F3/25");
  await dialog.getByRole("combobox", {name: "审片对象"}).selectOption("1");
  await expect(version).toHaveValue("1");
  await expect(dialog.locator("video")).toHaveCount(1);
  await expect(dialog.locator("output")).toContainText("F0/25");
  await dialog.getByRole("button", {name: "关闭"}).click();
  expect(runs.started).toHaveLength(1);
});

test("草稿三维舞台与视频对齐，单看图层后能在同一帧留下多条独立意见", async ({ page }) => {
  const runs = await serveRuns(page);
  await serveCatalogue(page, { signedIn: true, presets: [{slug: "side", name: "另一件素材", state: "ready"}] });
  await page.route("**/workflow/runs/*/files/*/review.webm", r => r.fulfill({ path: "tests/fixtures/clip.webm", contentType: "video/webm" }));
  await openWorkshop(page);
  await composer(page).fill("先看看动作中的两个不同细节");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  const graph = design("melee_slash");
  const targets = graph.layers.map(({ id, name }) => ({id, label: name}));
  runs.ask({
    interruptId: "draft-1", domain: "vfx", nodeId: "confirm", kind: "viewport_review", title: "效果确认", summary: "完成", assetId: null,
    items: [], options: [{ action: "revise", label: "按意见修改", style: "secondary", requiresNote: true }, { action: "approve", label: "确认", style: "primary" }],
    data: { effect: fields("melee_slash"), graph, camera: {eye: [0, 2, 8], target: [0, 1, 0]},
      clip: { src: "one/review.webm", fps: 30, version: 1, count: 26 }, previousClip: null,
      frames: [0, 10, 16, 25], frameNotes: [], frameTargetOptional: true, frameTargets: targets },
  });
  await expect(page.getByRole("heading", { name: "三维审片" })).toBeVisible({ timeout: SLOW });
  const scrub = page.getByRole("slider", { name: "草稿进度" });
  await expect.poll(() => scrub.inputValue(), {timeout: SLOW}).not.toBe("0");
  await page.getByRole("button", {name: "跳到开头"}).click();
  await expect(scrub).toHaveValue("0");
  await page.getByRole("button", {name: "下一帧"}).click();
  await expect(scrub).toHaveValue("1");
  const solo = page.getByRole("button", {name: "单独查看 " + targets[0].label, exact: true});
  await solo.click();
  await expect(solo).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", {name: "审片与修改"}).click();
  const dialog = page.getByRole("dialog", {name: "审片与修改"});
  const words = dialog.getByLabel("这一帧的修改意见");
  const target = dialog.getByLabel("批注对象", {exact: true});
  await expect(dialog.locator("output")).toContainText("F1/25");
  await expect(target).toHaveValue(targets[0].id);
  await dialog.getByRole("button", {name: "F10", exact: true}).click();
  await words.fill("外边缘保持");
  await dialog.getByRole("button", {name: "在这一帧另记一条"}).click();
  await expect(words).toHaveValue("");
  await target.selectOption(targets[1].id);
  await words.fill("这里延后");
  await dialog.getByRole("button", {name: "在这一帧另记一条"}).click();
  await words.fill("整体减速");
  await dialog.getByText("外边缘保持").click();
  await words.fill("这里不动");
  await dialog.getByRole("button", {name: "关闭"}).click();
  await expect(scrub).toHaveValue("10");
  await page.getByRole("button", {name: "打开特效 另一件素材"}).click();
  await expect(page.getByRole("button", {name: "选中轨道 另一件素材"})).toBeVisible();
  await page.getByRole("button", {name: "三维审片", exact: true}).click();
  await expect(scrub).toHaveValue("10");
  await expect(solo).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", {name: "显示全部图层"}).click();
  await expect(solo).toHaveAttribute("aria-pressed", "false");
  await page.getByRole("button", {name: "审片 · 3 条批注"}).click();
  await dialog.getByText("这里延后").click();
  await expect(target).toHaveValue(targets[1].id);
  const post = page.waitForRequest("**/workflow/runs/*/resume");
  await dialog.getByRole("button", {name: "按意见修改"}).click();
  expect((await post).postDataJSON().formValues.frameNotes).toEqual([
    {frame: 10, target: targets[0].id, note: "这里不动"},
    {frame: 10, target: targets[1].id, note: "这里延后"},
    {frame: 10, note: "整体减速"},
  ]);
});

test("并行的待审组件可任意切换，意见与时间码始终只交给当前问题", async ({page}) => {
  const runs = await serveRuns(page);
  await page.route("**/workflow/runs/*/files/*/review.webm", r => r.fulfill({ path: "tests/fixtures/clip.webm", contentType: "video/webm" }));
  await openWorkshop(page);
  await composer(page).fill("两组部件");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  const question = (id: string) => ({
    interruptId: id, domain: "vfx", nodeId: "component_confirm", kind: "viewport_review", title: id, summary: "完成", assetId: null,
    items: [], options: [{action: "revise", label: "按意见修改", style: "secondary", requiresNote: true}, {action: "approve", label: "确认", style: "primary"}],
    data: {componentId: id, clip: {src: id + "/review.webm", fps: 30, version: 1, count: 26}, frames: [0, 7], frameNotes: []},
  });
  runs.ask(question("alpha"), question("beta"));
  const choice = page.getByRole("combobox", {name:"切换待审事项"});
  await expect(choice).toHaveValue("alpha", {timeout: SLOW});
  await expect(page.getByRole("button", {name:"确认此组件"})).toBeVisible();
  await expect(page.locator(".wf-bar-title")).toContainText("alpha · 整片待复核");
  await page.route("**/workflow/runs/*/vfx-trial/*", route => route.fulfill({status: 409, json: {detail: "缺少组件 beta"}}));
  await composer(page).fill("只改第一组");
  await page.getByRole("button", {name:"审片与修改"}).click();
  const dialog = page.getByRole("dialog", {name:"审片与修改"});
  await dialog.getByRole("button", {name:"F7",exact:true}).click();
  await dialog.getByRole("button", {name:"试合成"}).click();
  await expect(dialog.getByRole("alert")).toContainText("缺少组件 beta");
  await dialog.getByRole("button", {name:"仅看组件"}).click();
  await expect(dialog.getByRole("slider", {name:"审片进度"})).toHaveValue("7");
  await dialog.getByRole("textbox", {name:"这一帧的修改意见"}).fill("第七帧要改");
  await dialog.getByRole("button", {name:"关闭"}).click();
  await choice.selectOption("beta");
  await expect(composer(page)).toHaveValue("");
  await expect(page.getByRole("button", {name:"审片与修改"})).toBeVisible();
  await composer(page).fill("只改第二组");
  await page.reload();
  await expect(choice).toHaveValue("beta", {timeout: SLOW});
  await expect(composer(page)).toHaveValue("只改第二组");
  await choice.selectOption("alpha");
  await expect(composer(page)).toHaveValue("只改第一组");
  await expect(page.getByRole("button", {name:"审片 · 1 条批注"})).toBeVisible();
  await choice.selectOption("beta");
  await expect(composer(page)).toHaveValue("只改第二组");
  const response = page.waitForRequest("**/workflow/runs/*/resume");
  await page.getByRole("button", {name:"按意见修改"}).click();
  expect((await response).postDataJSON()).toEqual({interruptId:"beta", action:"revise", note:"只改第二组"});
});

test("审片时同步两版，暂停逐帧写意见，关闭重开后按帧号一起返工", async ({ page }) => {
  const runs = await serveRuns(page);
  await page.route("**/workflow/runs/*/files/*/review.webm", r => r.fulfill({ path: "tests/fixtures/clip.webm", contentType: "video/webm" }));
  await openWorkshop(page);
  await composer(page).fill("展开时层次要清楚");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  runs.ask({
    interruptId: "inspect-2", domain: "vfx", nodeId: "confirm", kind: "viewport_review", title: "效果确认", summary: "完成", assetId: null,
    items: [], options: [{ action: "revise", label: "按意见修改", style: "secondary", requiresNote: true }, { action: "approve", label: "确认", style: "primary" }],
    data: { clip: { src: "two/review.webm", fps: 30, version: 2, count: 45 }, previousClip: { src: "one/review.webm", version: 1, count: 25, fps: 30 },
      frames: [0, 14, 30, 44], frameNotes: [{ frame: 7, note: "这里要快一点" }],
      issues: [{what: "同一处复核结果"}, {what: "保留其他提示"}], notes: ["同一处复核结果", "保留其他提示"],
      assessment: {decision: "revise", start: 0.4, end: 0.6, note: "同一处复核结果", correction: "提前反转"} },
  });
  await expect(page.getByText("同一处复核结果", {exact: true})).toHaveCount(1);
  await expect(page.getByText("保留其他提示", {exact: true})).toHaveCount(1);
  await page.getByText("建议修改：提前反转").click();
  await expect(page.getByText("同一处复核结果", {exact: true})).toBeVisible();
  await page.getByRole("button", { name: /跳到复核片段/ }).click();
  const dialog = page.getByRole("dialog", { name: "审片与修改" });
  const words = dialog.getByRole("textbox", { name: "这一帧的修改意见" });
  await expect(dialog.locator("video")).toHaveCount(2);
  await expect(dialog.locator("output")).toContainText("F12/44");
  await expect(dialog.getByText("同一处复核结果", {exact: true})).toHaveCount(1);
  await dialog.getByRole("button", { name: "播放", exact: true }).click();
  await dialog.getByRole("button", { name: "暂停", exact: true }).click();
  await dialog.getByText("这里要快一点").click();
  await expect(dialog.locator("output")).toContainText("F7/44");
  await dialog.getByRole("button", { name: "下一帧" }).click();
  await expect.poll(() => dialog.locator("video").evaluateAll(videos => videos.map(v => Math.floor((v as HTMLVideoElement).currentTime * 30)))).toEqual([8, 8]);
  await words.fill("外缘先不要亮");
  await dialog.getByRole("button", { name: "F30", exact: true }).click();
  await expect(dialog.getByText("本版已结束")).toBeVisible();
  await words.fill("停住轮廓");
  await dialog.getByRole("button", { name: "上一帧" }).click();
  await words.fill("暂记");
  await dialog.getByRole("button", { name: "删除第 29 帧的批注" }).click();
  await dialog.getByRole("button", { name: "关闭" }).click();
  await page.reload();
  await expect(page.getByRole("button", { name: "审片 · 2 条批注" })).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "确认", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "审片 · 2 条批注" }).click();
  await dialog.getByText("停住轮廓").click();
  await expect(words).toHaveValue("停住轮廓");
  await words.fill("停住轮廓，里面继续流动");
  const post = page.waitForRequest("**/workflow/runs/*/resume");
  await dialog.getByRole("button", { name: "按意见修改" }).click();
  expect((await post).postDataJSON()).toMatchObject({ action: "revise", interruptId: "inspect-2",
    formValues: { frameNotes: [{ frame: 8, note: "外缘先不要亮" }, { frame: 30, note: "停住轮廓，里面继续流动" }] } });
  await expect.poll(() => page.evaluate(() => Object.keys(localStorage).filter(k => k.startsWith("asset-studio.film.")))).toEqual([]);
});

test("修改特效：在工坊里跟着运行，查询失败两次也照常给出结果；解除关联后按全新创建发送，没做成时说明原因并给出重试", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const runs = await serveRuns(page);
  let failed = 0;
  await page.route(/\/__studio\/api\/workflow\/runs\/run-test-1$/, (r) =>
    failed < 2 ? (failed++, r.fulfill({ status: 500, json: { detail: "磁盘忙" } })) : r.fallback());
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText(/修改\s*测试护盾/);
  const send = page.getByRole("button", { name: "交给 Agent" });
  await expect(send).toBeDisabled();
  const prompt = "调亮外圈层次，保持当前节奏";
  await composer(page).fill(prompt);
  await expect(send).toBeEnabled();
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  expect(runs.started[0]).toMatchObject({ workflow: "vfx.standard", title: prompt, input: { prompt, context: { itemName: "测试护盾", itemId: expect.any(String) } } });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible({ timeout: SLOW });
  // The run goes on by itself: the box is free for the next request.
  await expect(composer(page)).toBeEnabled();
  await expect(composer(page)).toHaveValue("");
  expect(failed).toBe(2);
  runs.finish({ digest: { passed: true, itemId: "x", resultId: "x", summary: "外圈已调亮", notices: ["外圈已调亮"] } });
  await expect(page.locator(".wa-composer")).toContainText("外圈已调亮", { timeout: SLOW });

  // With the mark taken off, the same bar and the same workflow make a new effect and leave this one alone.
  await page.getByRole("button", { name: "不修改它，改为新建" }).click();
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText("新建特效");
  await composer(page).fill("青色传送门，循环");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(2);
  expect(runs.started[1]).toEqual({ workflow: "vfx.standard", title: "青色传送门，循环", input: { prompt: "青色传送门，循环", attachments: [] } });
  runs.finish({ error: "测试 Agent 没有响应" });
  await expect(page.getByText("测试 Agent 没有响应").first()).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "重试", exact: true })).toBeEnabled();
  await expect(composer(page)).toBeEnabled();
  expect(errors).toEqual([]);
});

test("只放参考视频不写字也能开始：附件显示封面和时长，后台拆出各时刻", async ({ page }) => {
  await openWorkshop(page);
  await expect(composer(page)).toHaveAttribute("placeholder", /视频/);
  await page.locator(".wa-composer input[type=file]").setInputFiles("tests/fixtures/clip.webm");
  const chip = page.locator(".wa-attach-chip");
  await expect(chip).toContainText("clip.webm");
  await expect(chip).toContainText("1.5 秒");
  await expect(chip.locator("img")).toHaveAttribute("src", /^data:image\/png/);

  const started = page.waitForResponse((r) => r.url().endsWith("/workflow/runs") && r.request().method() === "POST", { timeout: SLOW });
  await page.getByRole("button", { name: "交给 Agent" }).click();
  const reply = await started;
  expect(reply.request().postDataJSON()).toMatchObject({ workflow: "vfx.standard", title: "clip.webm", input: { prompt: "", attachments: [{ kind: "video" }] } });
  expect(reply.status(), await reply.text()).toBe(200);
  await expect(chip).toHaveCount(0);
  const { run } = (await reply.json()) as { run: { id: string } };
  const shown = await page.evaluate(async (id) => {
    const headers = { "X-Studio-Client": "workspace" };
    return (await (await fetch(`/__studio/api/workflow/runs/${id}`, { headers })).json()) as { run?: { inputPicture?: string }; inputPicture?: string };
  }, run.id);
  expect((shown.run ?? shown).inputPicture, "all moments on one sheet").toBeTruthy();
});
