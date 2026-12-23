import { expect, test, type Page } from "@playwright/test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { EditOp } from "../src/workflow/types";
import { png, touchupGlb } from "./fixtures/touchupGlb";
import { withStroke } from "../src/workflow/touchup/ops";

// The hand touch-up as a user works in it, against a faked daemon: the model is a small real textured GLB (three parts
// that share one colour map), and the records the page saves are read back from the fake.

test.describe.configure({ timeout: 180_000 });

const SHOTS = process.env.TU_SHOTS ?? "";

interface Fake { edits: EditOp[]; saves: number; applied: number; layers: string[] }

async function open(page: Page, texture = 256, theme: "dark" | "light" = "dark", before: (fake: Fake) => Promise<void> = async () => {}): Promise<Fake> {
  const fake: Fake = { edits: [], saves: 0, applied: 0, layers: [] };
  await page.addInitScript((th) => {
    localStorage.setItem("asset-studio.theme", th);
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  }, theme);
  const glb = touchupGlb(texture);
  await page.route("**/__studio/api/workflow/**", (r) => r.fulfill({ json: { runs: [], definitions: [], enabled: false, workflows: [], skipped: 0 } }));
  await page.route("**/__studio/api/workflow/edits/layer", async (r) => {
    fake.layers.push(JSON.parse(r.request().postData() ?? "{}").dataUrl);
    await r.fulfill({ json: { layerPath: `workflow_edits/layer${fake.layers.length}.png` } });
  });
  await page.route("**/__studio/api/assets/hp/file", (r) => r.fulfill({ body: glb, contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/hp/joints", (r) => r.fulfill({ json: { joints: [] } }));
  await page.route("**/__studio/api/assets/hp/edits/apply", async (r) => { fake.applied++; await r.fulfill({ json: { assetId: "hp2", applied: fake.edits.map((e) => e.id), reconfirm: [], notes: [] } }); });
  await page.route("**/__studio/api/assets/hp/edits", async (r) => {
    if (r.request().method() === "PUT") { fake.edits = JSON.parse(r.request().postData() ?? "{}").edits; fake.saves++; }
    await r.fulfill({ json: { edits: fake.edits, rerunFrom: null } });
  });
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [{ id: "hp", name: "Tower", source: "agent" }] } }));
  await before(fake);
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".ms-root")).toBeVisible({ timeout: 90_000 });
  await page.getByRole("button", { name: "微调", exact: true }).click({ timeout: 60_000 });
  await expect(page.locator(".tu-3d canvas")).toBeVisible({ timeout: 90_000 });
  await page.waitForFunction(() => Boolean((window as never as { __touchup?: unknown }).__touchup), undefined, { timeout: 60_000 });
  return fake;
}

const ops = (page: Page) => page.evaluate(() => window.__touchup!.ops());

test("资产库微调可以请求 AI 建议，确认前不会应用", async ({ page }) => {
  const fake = await open(page);
  await page.route("**/__studio/api/assets/hp/edits/agent", (route) => route.fulfill({ json: { ops: [{
    id: "proposal", tool: "part", label: "升高盖子", target: { part: "lid" },
    params: { translate: [0, .1, 0] }, enabled: true, by: "agent", status: "ok", strokes: [],
  }] } }));
  await page.getByLabel("说一句话让 AI 改", { exact: true }).fill("升高盖子");
  await page.getByRole("button", { name: "交给 AI", exact: true }).click();
  await expect.poll(() => fake.edits[0]?.by).toBe("agent");
  expect(fake.edits[0].target.part).toBe("lid");
  expect(fake.applied).toBe(0);
});
const tool = (page: Page, name: string) => page.getByRole("tab", { name, exact: true }).click();

/** Screen position of a model-space point, in page pixels. */
const screen = (page: Page, p: [number, number, number]) =>
  page.evaluate(([x, y, z]) => {
    const v = window.__touchup!.viewer;
    const THREE_V = v.camera.position.clone().set(x, y, z);
    return v.project(THREE_V);
  }, p);

/** Model-space point and map position of a spot on the shared colour map. */
const spot = (page: Page, u: number, v: number) =>
  page.evaluate(([uu, vv]) => {
    const w = window.__touchup!.viewer;
    const hit = w.targets[0].atUv(uu, vv);
    return hit ? { pos: hit.pos, uv: hit.uv } : null;
  }, [u, v]);

const partBox = (page: Page, name: string) =>
  page.evaluate((n) => {
    const v = window.__touchup!.viewer;
    const part = v.parts.find((p) => p.name === n)!;
    part.node.updateWorldMatrix(true, true);
    const b = { min: [1e9, 1e9, 1e9], max: [-1e9, -1e9, -1e9] };
    part.meshes[0].geometry.computeBoundingBox();
    const bb = part.meshes[0].geometry.boundingBox!.clone().applyMatrix4(part.meshes[0].matrixWorld);
    b.min = bb.min.toArray();
    b.max = bb.max.toArray();
    return b;
  }, name);

const texel = (page: Page, u: number, v: number) =>
  page.evaluate(([uu, vv]) => {
    const t = window.__touchup!.viewer.targets[0];
    return { layer: t.layerAlphaAt(Math.floor(uu * t.width), Math.floor(vv * t.height)), shown: t.colorAt(uu, vv) };
  }, [u, v]);

const FRONT_U = 0.1875, FRONT_V = 0.5; // centre of the base's front face on the colour map

async function clickPart(page: Page, name: string) {
  const b = await partBox(page, name);
  const p = await screen(page, [(b.min[0] + b.max[0]) / 2 + 0.01, (b.min[1] + b.max[1]) / 2, b.max[2] - 0.001]);
  await page.mouse.click(p.x, p.y);
}

test("悬空和穿插的零件有计数，点贴到最近的表面后悬空归零", async ({ page }) => {
  await open(page);
  const counts = page.getByTestId("tu-contacts");
  await expect(counts).toContainText("悬空 1 个");
  await expect(counts).toContainText("穿插 1 个");
  await clickPart(page, "lid");
  await expect.poll(() => page.evaluate(() => window.__touchup!.viewer.selected)).toBe("lid");
  await page.getByRole("button", { name: "贴到最近的表面" }).click();
  await expect(counts).toContainText("悬空 0 个");
  const lid = await partBox(page, "lid");
  const base = await partBox(page, "base");
  expect(lid.min[1]).toBeCloseTo(base.max[1], 2);
  const op = (await ops(page))[0];
  expect(op.target.part).toBe("lid");
  expect(op.params.translate![1]).toBeCloseTo(-0.9, 2);
  // Straight down: the shortest way to the base, nothing sideways.
  expect(op.params.translate![0]).toBeCloseTo(0, 3);
});

test("拖手柄、撤销重做、关掉和删除记录保持一致", async ({ page }) => {
  const fake = await open(page);
  await clickPart(page, "lid");
  const handle = await page.evaluate(() => { const v = window.__touchup!.viewer; return v.project(v.handle.proxy.position); });
  // The up arrow of the handle starts just above its centre.
  await page.mouse.move(handle.x, handle.y - 38);
  await page.mouse.down();
  await page.mouse.move(handle.x, handle.y - 70, { steps: 6 });
  await page.mouse.move(handle.x, handle.y - 110, { steps: 6 });
  await page.mouse.up();
  await expect.poll(async () => (await ops(page)).length).toBe(1);
  const moved = (await ops(page))[0].params.translate!;
  expect(moved[1]).toBeGreaterThan(0.05);
  await expect(page.locator(".tu-rec")).toHaveCount(1);
  const y0 = (await partBox(page, "lid")).min[1];

  await page.getByRole("button", { name: "撤销", exact: true }).click();
  await expect(page.locator(".tu-rec")).toHaveCount(0);
  expect((await partBox(page, "lid")).min[1]).toBeCloseTo(1.3, 3);
  await page.getByRole("button", { name: "重做", exact: true }).click();
  await expect(page.locator(".tu-rec")).toHaveCount(1);
  expect((await partBox(page, "lid")).min[1]).toBeCloseTo(y0, 3);

  await page.getByRole("button", { name: "暂时关掉" }).click();
  expect((await partBox(page, "lid")).min[1]).toBeCloseTo(1.3, 3);
  await page.getByRole("button", { name: "重新打开" }).click();
  expect((await partBox(page, "lid")).min[1]).toBeCloseTo(y0, 3);

  // Clicking a record goes back to that part with its handle.
  await page.mouse.click(5, 5);
  await page.locator(".tu-rec-main").click();
  await expect.poll(() => page.evaluate(() => window.__touchup!.viewer.selected)).toBe("lid");

  await expect.poll(() => fake.edits.length).toBe(1);
  await page.getByRole("button", { name: "删除这条修改" }).click();
  await expect(page.locator(".tu-rec")).toHaveCount(0);
  expect((await partBox(page, "lid")).min[1]).toBeCloseTo(1.3, 3);
  await expect.poll(() => fake.edits.length).toBe(0);
});

test("按住 Shift 旋转每次 15 度", async ({ page }) => {
  await open(page);
  await clickPart(page, "pin");
  await page.keyboard.press("e");
  expect(await page.evaluate(() => window.__touchup!.viewer.handle.mode)).toBe("rotate");
  expect(await page.evaluate(() => window.__touchup!.viewer.handle.rotationSnap)).toBeNull();
  await page.keyboard.down("Shift");
  expect(await page.evaluate(() => window.__touchup!.viewer.handle.rotationSnap)).toBeCloseTo(Math.PI / 12, 6);
  const c = await page.evaluate(() => { const v = window.__touchup!.viewer; return v.project(v.handle.proxy.position); });
  // Drag around the ring; with Shift held the turn lands on a multiple of 15 degrees.
  await page.mouse.move(c.x + 60, c.y);
  await page.mouse.down();
  for (let i = 1; i <= 12; i++) await page.mouse.move(c.x + 60 * Math.cos(i * 0.12), c.y + 60 * Math.sin(i * 0.12));
  await page.mouse.up();
  await page.keyboard.up("Shift");
  expect(await page.evaluate(() => window.__touchup!.viewer.handle.rotationSnap)).toBeNull();
  const list = await ops(page);
  if (list.length) {
    const q = list[0].params.rotate!;
    const deg = (2 * Math.acos(Math.min(1, Math.abs(q[3]))) * 180) / Math.PI;
    expect(Math.abs(deg / 15 - Math.round(deg / 15))).toBeLessThan(0.02);
  }
});

test("模型上和平铺图上画同一处，落在同一个像素", async ({ page }) => {
  await open(page);
  await tool(page, "贴图");
  await page.keyboard.press("b");
  await page.getByLabel("边缘").fill("1");
  const target = await spot(page, FRONT_U, FRONT_V);
  expect(target).not.toBeNull();
  const at = await screen(page, target!.pos);
  await page.mouse.move(at.x, at.y);
  await page.mouse.down();
  await page.mouse.up();
  const strokes = (await ops(page))[0].strokes;
  expect(strokes).toHaveLength(1);
  const [u, v] = strokes[0].points[0].uv;
  const size = (await page.evaluate(() => window.__touchup!.layerSize()))!;
  const onModel = { x: Math.floor(u * size.w), y: Math.floor(v * size.h) };
  expect(Math.abs(u - FRONT_U)).toBeLessThan(0.02);
  expect((await texel(page, u, v)).layer).toBeGreaterThan(200);

  // Undo, then the same spot from the flat layout: the same pixel is painted.
  await page.getByRole("button", { name: "撤销", exact: true }).click();
  expect((await texel(page, u, v)).layer).toBe(0);
  const flat = (await page.getByTestId("tu-layout").boundingBox())!;
  await page.mouse.move(flat.x + FRONT_U * flat.width, flat.y + FRONT_V * flat.height);
  await page.mouse.down();
  await page.mouse.up();
  const second = (await ops(page))[0].strokes[0].points[0].uv;
  const onFlat = { x: Math.floor(second[0] * size.w), y: Math.floor(second[1] * size.h) };
  expect(Math.abs(onFlat.x - onModel.x)).toBeLessThanOrEqual(Math.ceil(size.w * 0.01));
  expect(Math.abs(onFlat.y - onModel.y)).toBeLessThanOrEqual(Math.ceil(size.h * 0.01));
  expect((await texel(page, second[0], second[1])).layer).toBeGreaterThan(200);
});

test("一笔画过接缝，两边的块都上色", async ({ page }) => {
  await open(page);
  await tool(page, "贴图");
  await page.keyboard.press("b");
  // The edge between the base's front face and its top face: two separate blocks on the colour map.
  const edge: [number, number, number] = [0.3, 0.4, 1];
  const at = await screen(page, edge);
  await page.mouse.move(at.x, at.y - 1);
  await page.mouse.down();
  await page.mouse.up();
  const points = (await ops(page))[0].strokes[0].points;
  expect(points.length).toBeGreaterThanOrEqual(2);
  const [a, b] = [points[0].uv, points[1].uv];
  expect(Math.hypot(a[0] - b[0], a[1] - b[1])).toBeGreaterThan(0.03);
  for (const [u, v] of [a, b]) expect((await texel(page, u, v)).layer).toBeGreaterThan(0);
});

test("绘画时右键拖动转视角，不会画上去", async ({ page }) => {
  await open(page);
  await tool(page, "贴图");
  await page.keyboard.press("b");
  const before = await page.evaluate(() => window.__touchup!.viewer.camera.position.toArray());
  const box = (await page.locator(".tu-3d").boundingBox())!;
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  await page.mouse.move(x, y);
  await page.mouse.down({ button: "right" });
  await page.mouse.move(x + 120, y + 20, { steps: 8 });
  await page.mouse.up({ button: "right" });
  const after = await page.evaluate(() => window.__touchup!.viewer.camera.position.toArray());
  expect(Math.hypot(...after.map((v, i) => v - before[i]))).toBeGreaterThan(0.2);
  expect(await ops(page)).toHaveLength(0);
});

test("橡皮只擦手绘的部分，不动原来的贴图", async ({ page }) => {
  await open(page);
  await tool(page, "贴图");
  await page.keyboard.press("b");
  await page.getByLabel("边缘").fill("1");
  const painted = await spot(page, FRONT_U, FRONT_V);
  const clean = await spot(page, 0.0625 * 3.2, 0.5);
  const a = await screen(page, painted!.pos);
  const untouched = await texel(page, clean!.uv[0], clean!.uv[1]);
  await page.keyboard.press("b");
  await page.mouse.move(a.x, a.y);
  await page.mouse.down();
  await page.mouse.up();
  expect((await texel(page, painted!.uv[0], painted!.uv[1])).layer).toBeGreaterThan(200);
  const shownPainted = (await texel(page, painted!.uv[0], painted!.uv[1])).shown;

  // Erase over the painted spot and over an unpainted one: only the first changes.
  await page.keyboard.press("e");
  await page.mouse.move(a.x, a.y);
  await page.mouse.down();
  await page.mouse.up();
  const c = await screen(page, clean!.pos);
  await page.mouse.move(c.x, c.y);
  await page.mouse.down();
  await page.mouse.up();
  const after = await texel(page, painted!.uv[0], painted!.uv[1]);
  expect(after.layer).toBe(0);
  expect(after.shown).not.toEqual(shownPainted);
  const stillClean = await texel(page, clean!.uv[0], clean!.uv[1]);
  expect(stillClean.shown).toEqual(untouched.shown);
  expect(stillClean.layer).toBe(0);
});

test("外部编辑保存后同步图层，停止后保留可撤销的修改", async ({ page }) => {
  await page.addInitScript((bytes: number[]) => {
    let accepted = false;
    Object.assign(window, { assetStudio: { textureEditor: {
      start: async () => "png-session",
      read: async () => accepted ? null : { bytes: new Uint8Array(bytes), stamp: "one" },
      accept: async () => { accepted = true; },
      stop: async () => {},
    } } });
  }, [...png(256, () => [230, 50, 10])]);
  const fake = await open(page);
  await tool(page, "贴图");
  await page.getByRole("button", { name: "外部编辑 PNG" }).click();
  await expect.poll(() => fake.layers.length).toBe(1);
  await page.getByRole("button", { name: "停止同步" }).click();
  await expect.poll(() => fake.edits.length).toBe(1);
  expect(fake.edits[0].layerPath).toMatch(/layer1\.png$/);
  expect(fake.applied).toBe(0);
});

test("导入改好的 PNG 时，只有和导出时不同的像素成为一层", async ({ page }) => {
  const fake = await open(page, 256);
  await tool(page, "贴图");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "导出 PNG" }).click();
  await download;
  // A 10 x 10 red patch, and noise of 2 levels everywhere else (below the threshold).
  const edited = png(256, (x, y) => {
    const base = ((x >> 5) + (y >> 5)) & 1 ? 150 : 120;
    if (x >= 40 && x < 50 && y >= 60 && y < 70) return [220, 30, 30];
    const n = (x * 7 + y * 13) % 5 === 0 ? 2 : 0;
    return [base + n, base + n, base - n];
  });
  const dir = test.info().outputPath("edited.png");
  writeFileSync(dir, edited);
  await page.locator(".tu-file input").setInputFiles(dir);
  await expect.poll(() => fake.layers.length).toBe(1);
  const opaque = await page.evaluate(async (url) => {
    const img = new Image();
    img.src = url;
    await img.decode();
    const c = document.createElement("canvas");
    c.width = img.width; c.height = img.height;
    const g = c.getContext("2d")!;
    g.drawImage(img, 0, 0);
    const d = g.getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 0) n++;
    return { n, red: d[(65 * c.width + 45) * 4], clear: d[(10 * c.width + 10) * 4 + 3] };
  }, fake.layers[0]);
  expect(opaque.n).toBe(100);
  expect(opaque.red).toBe(220);
  expect(opaque.clear).toBe(0);
  const list = await ops(page);
  expect(list[0].layerPath).toMatch(/layer1\.png$/);
  expect((await texel(page, 45 / 256, 65 / 256)).shown![0]).toBeGreaterThan(200);
});

test("活动关节：改类型和范围，记录里留下一条", async ({ page }) => {
  const fake = await open(page);
  await clickPart(page, "lid");
  await tool(page, "活动关节");
  await page.getByRole("button", { name: "转动", exact: true }).click();
  await page.getByLabel("最大").fill("120");
  await expect.poll(() => fake.edits.find((e) => e.tool === "joint")?.params.range).toEqual([0, 120]);
  const hi = await page.evaluate(() => window.__touchup!.viewer.jointDotAt("hi"));
  expect(hi).not.toBeNull();
  // Dragging the end of the arc changes the range again.
  await page.mouse.move(hi!.x, hi!.y);
  await page.mouse.down();
  await page.mouse.move(hi!.x + 25, hi!.y + 25, { steps: 6 });
  await page.mouse.up();
  await expect.poll(() => fake.edits.find((e) => e.tool === "joint")?.params.range?.[1]).not.toBe(120);
  await page.getByLabel("试转").fill("30");
  await expect(page.locator(".tu-rec")).toContainText("活动关节");
});

test("应用把记录交给后台，换成新版本", async ({ page }) => {
  const fake = await open(page);
  await clickPart(page, "lid");
  await page.getByRole("button", { name: "贴到最近的表面" }).click();
  await page.getByRole("button", { name: "应用", exact: true }).click();
  await expect.poll(() => fake.applied).toBe(1);
  expect(fake.edits).toHaveLength(1);
  await expect(page.locator(".tu-host")).toHaveCount(0);
});

test("界面上没有 UV、法线、权重、顶点这些词", async ({ page }) => {
  await open(page);
  for (const name of ["零件", "贴图", "活动关节"]) {
    await tool(page, name);
    const text = await page.locator(".tu-host").innerText();
    expect(text).not.toMatch(/UV|法线|权重|顶点/i);
    const labels = await page.locator(".tu-host [aria-label], .tu-host [title]").evaluateAll((els) => els.map((e) => `${e.getAttribute("aria-label") ?? ""} ${e.getAttribute("title") ?? ""}`).join(" "));
    expect(labels).not.toMatch(/UV|法线|权重|顶点/i);
  }
});

test("4K 贴图上连续绘制的延迟", async ({ page }) => {
  test.setTimeout(240_000);
  await open(page, 4096);
  await tool(page, "贴图");
  await page.keyboard.press("b");
  const a = await spot(page, 0.16, 0.45);
  const b = await spot(page, 0.22, 0.55);
  const p = await screen(page, a!.pos), q = await screen(page, b!.pos);
  await page.evaluate(() => { window.__touchup!.viewer.latency.length = 0; window.__touchup!.viewer.renderMs.length = 0; });
  await page.mouse.move(p.x, p.y);
  await page.mouse.down();
  for (let i = 1; i <= 60; i++) await page.mouse.move(p.x + ((q.x - p.x) * i) / 60, p.y + ((q.y - p.y) * i) / 60);
  await page.mouse.up();
  const lat = await page.evaluate(() => [...window.__touchup!.viewer.latency]);
  expect(lat.length).toBeGreaterThan(20);
  const rend = await page.evaluate(() => [...window.__touchup!.viewer.renderMs].sort((x, y) => x - y));
  const sorted = [...lat].sort((x, y) => x - y);
  const p50 = sorted[Math.floor(sorted.length * 0.5)], p95 = sorted[Math.floor(sorted.length * 0.95)];
  // A frame paced the way the page actually presents: the time of a rAF after the last stroke work.
  const frame = await page.evaluate(() => new Promise<number>((r) => { const t0 = performance.now(); requestAnimationFrame(() => requestAnimationFrame(() => r(performance.now() - t0))); }));
  console.log(`4K render+upload (GPU finished): n=${rend.length} p50=${rend[Math.floor(rend.length / 2)]?.toFixed(2)} ms p95=${rend[Math.floor(rend.length * 0.95)]?.toFixed(2)} ms max=${rend[rend.length - 1]?.toFixed(2)} ms`);
  console.log(`4K stroke latency: n=${lat.length} p50=${p50.toFixed(2)} ms p95=${p95.toFixed(2)} ms max=${sorted[sorted.length - 1].toFixed(2)} ms, two frames after the stroke ${frame.toFixed(1)} ms`);
  test.info().annotations.push({ type: "4K latency", description: `p50 ${p50.toFixed(1)} ms, p95 ${p95.toFixed(1)} ms` });
  expect(p95).toBeLessThan(100);
  expect(rend[Math.floor(rend.length * 0.95)]).toBeLessThan(100);
});

for (const theme of ["dark", "light"] as const) {
  test(`截图 ${theme}`, async ({ page }) => {
    test.skip(!SHOTS, "set TU_SHOTS to a folder to write screenshots");
    test.setTimeout(180_000);
    await page.setViewportSize({ width: 1440, height: 900 });
    await open(page, 256, theme);
    mkdirSync(SHOTS, { recursive: true });
    await clickPart(page, "lid");
    await page.getByRole("button", { name: "贴到最近的表面" }).click();
    await page.getByRole("button", { name: "转正" }).click();
    await page.screenshot({ path: join(SHOTS, `part-${theme}.png`) });
    await tool(page, "贴图");
    await page.keyboard.press("b");
    await page.getByLabel("边缘").fill("1");
    for (const [u, v] of [[0.19, 0.5], [0.3, 0.5], [0.8, 0.2]] as const) {
      const s = await spot(page, u, v);
      if (!s) continue;
      const p = await screen(page, s.pos);
      await page.keyboard.press("b");
      await page.mouse.move(p.x, p.y);
      await page.mouse.down();
      await page.mouse.move(p.x + 18, p.y + 6, { steps: 4 });
      await page.mouse.up();
    }
    await page.screenshot({ path: join(SHOTS, `texture-${theme}.png`) });
    await clickPart(page, "pin").catch(() => {});
    await tool(page, "活动关节");
    await page.getByRole("button", { name: "转动", exact: true }).click();
    await page.screenshot({ path: join(SHOTS, `joint-${theme}.png`) });
  });
}

const saved = (id: string, extra: Partial<EditOp> = {}): EditOp => ({
  id, tool: "part", by: "user", enabled: true, label: id, target: { part: "lid" }, params: { translate: [0, .1, 0] },
  strokes: [], layerPath: null, status: "ok", ...extra,
});

test("读取微调记录失败时可以重试，已保存的记录不会被清空", async ({ page }) => {
  let broken = true;
  const opening = open(page, 256, "dark", async (fake) => {
    fake.edits = [saved("kept")];
    await page.route("**/__studio/api/assets/hp/edits", async (r) => {
      if (r.request().method() === "GET" && broken) return r.fulfill({ status: 500, json: { error: "x" } });
      return r.fallback();
    });
  });
  const retry = page.locator(".tu-state.is-bad").getByRole("button", { name: "重试" });
  await expect(retry).toBeVisible({ timeout: 90_000 });
  await page.waitForTimeout(900); // longer than the autosave delay
  broken = false;
  await retry.click();
  const fake = await opening;
  await expect.poll(async () => (await ops(page)).map((o) => o.id)).toEqual(["kept"]);
  await page.waitForTimeout(900);
  expect(fake.saves).toBe(0);
  expect(fake.edits.map((o) => o.id)).toEqual(["kept"]);
});

test("改完马上关闭也会保存，保存失败时留在界面", async ({ page }) => {
  let broken = true;
  const fake = await open(page, 256, "dark", async (f) => {
    f.edits = [saved("one"), saved("two", { target: { part: "lid" }, params: { translate: [0, .2, 0] } })];
    await page.route("**/__studio/api/assets/hp/edits", (r) =>
      r.request().method() === "PUT" && broken ? r.fulfill({ status: 500, json: { error: "x" } }) : r.fallback());
  });
  await page.getByRole("button", { name: "删除这条修改" }).first().click();
  await page.getByRole("button", { name: "关闭微调" }).click();
  await expect(page.getByText("没能保存修改，请稍后再试。")).toBeVisible();
  await expect(page.locator(".tu-3d canvas")).toBeVisible();
  expect(fake.edits).toHaveLength(2);
  broken = false;
  await page.getByRole("button", { name: "关闭微调" }).click();
  await expect(page.locator(".tu-3d canvas")).toHaveCount(0);
  expect(fake.edits).toHaveLength(1);
});

test("新笔画只并入最上面一条仍启用的手绘记录", () => {
  const stroke = { color: "#ffffff" } as never;
  const paint = (id: string, extra: Partial<EditOp> = {}) => saved(id, { tool: "texture", target: { material: "m", slot: "baseColor" }, params: {}, strokes: [stroke], ...extra });
  const layer = paint("layer", { strokes: [], layerPath: "x.png" });
  const count = (list: EditOp[]) => withStroke(list, "m", stroke).map((o) => o.strokes.length);
  expect(count([])).toEqual([1]);
  expect(count([paint("a")])).toEqual([2]);
  expect(count([paint("a"), paint("other", { target: { material: "n" } })])).toEqual([2, 1]);
  expect(count([paint("a"), layer])).toEqual([1, 0, 1]);
  expect(count([paint("a"), layer, paint("b")])).toEqual([1, 0, 2]);
  const off = withStroke([paint("a", { enabled: false })], "m", stroke);
  expect(off.map((o) => [o.enabled, o.strokes.length])).toEqual([[false, 1], [true, 1]]);
});
