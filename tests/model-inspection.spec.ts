import { expect, test } from "@playwright/test";
import { boxesGlb, PARTS } from "./fixtures/touchupGlb";
import { Fake, openWith, SLOW, STANDARD } from "./fixtures/workflows";

test("导出等级由用户明确选择，取消、读取失败和切换模型都不能偷偷改用别的文件", async ({ page }) => {
  await page.setViewportSize({ width: 1760, height: 996 });
  await page.addInitScript(() => Object.defineProperty(window, "showSaveFilePicker", { value: undefined }));
  const selected = { id: "changed", name: "Sheet.glb", source: "local", category: "scene_prop", createdAt: 3 };
  const other = { ...selected, id: "other", name: "Spindle.glb", createdAt: 1 };
  const broken = { ...selected, id: "broken", name: "Fold.glb", createdAt: 2 };
  const assets = [selected, broken, other];
  const current = boxesGlb(PARTS, 64), source = boxesGlb(PARTS.slice(1), 128);
  const downloaded: string[] = [];
  let release!: () => void;
  const ready = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/__studio/api/assets", (route) => route.fulfill({ json: { assets } }));
  for (const asset of assets) {
    const base = "**/__studio/api/assets/" + asset.id;
    await page.route(base + "/history", (r) => r.fulfill({ json: { revisions: [] } }));
    await page.route(base + "/file*", (r) => {
      if (r.request().url().endsWith("/file?export=1")) downloaded.push(asset.id + "/current");
      return r.fulfill({ contentType: "model/gltf-binary", body: current });
    });
    await page.route(base + "/masters", async (r) => {
      if (asset === broken) return r.fulfill({ status: 409, json: { detail: "母版损坏" } });
      if (asset === other) return r.fulfill({ json: { available: false } });
      await ready;
      return r.fulfill({ json: { available: true, engineeringBytes: 2345, exchangeBytes: source.length, masterId: "source" } });
    });
    await page.route(base + "/masters/*", (r) => {
      const kind = r.request().url().split("/").pop();
      downloaded.push(asset.id + "/" + kind);
      return r.fulfill({ body: source, contentType: "application/octet-stream" });
    });
  }
  await openWith(page, new Fake(STANDARD), "3D 模型");
  const button = page.locator(".insp .plate-foot").getByRole("button", { name: "下载", exact: true });
  const popup = page.getByRole("dialog", { name: "选择导出版本" });
  await expect(page.locator(".list.parts .row-main")).toHaveCount(3, { timeout: SLOW });
  await expect(button).toBeDisabled();
  release();
  await button.click();
  await expect(popup.getByText("Sheet", { exact: true })).toBeVisible();
  await popup.getByRole("button", { name: "关闭" }).click();
  expect(downloaded).toEqual([]);
  await button.click();
  await expect(popup.getByRole("button", { name: "从母版生成 PC 版" })).toBeEnabled();
  await expect(popup.locator(".ms-export-game")).toContainText("交付时自动计算面数");
  await expect(page.getByRole("spinbutton", { name: "三角面预算" })).toHaveCount(0);
  await popup.getByRole("button", { name: "关闭" }).click();
  expect(downloaded).toEqual([]);
  for (const [label, file] of [["当前版本 .glb", "Sheet.glb"], ["工程 .blend", "Sheet_master.blend"], ["交换 .glb", "Sheet_master.glb"]]) {
    await button.click();
    const next = page.waitForEvent("download");
    await popup.getByRole("button", { name: label }).click();
    expect((await next).suggestedFilename()).toBe(file);
    await expect(popup).toHaveCount(0);
  }
  expect(downloaded).toEqual(["changed/current", "changed/engineering", "changed/exchange"]);
  const library = page.locator(".ms-drawer-pane:not([hidden])");
  const pick = async (name: string) => {
    if (!await library.isVisible()) await page.getByRole("button", { name: /^模型库/ }).first().click();
    await library.getByText(name).first().click();
  };
  await pick("Fold");
  await button.click();
  await expect(popup.getByRole("alert")).toContainText("母版损坏");
  await expect(popup.getByRole("button", { name: "交换 .glb" })).toHaveCount(0);
  await popup.getByRole("button", { name: "关闭" }).click();
  await pick("Spindle");
  const only = page.waitForEvent("download");
  await button.click();
  expect((await only).suggestedFilename()).toBe("Spindle.glb");
  expect(downloaded).toEqual(["changed/current", "changed/engineering", "changed/exchange", "other/current"]);
});

test("可逐档下载这次交付的 LOD，版本改变时显示错误并停止下载", async ({ page }) => {
  await page.setViewportSize({ width: 1760, height: 996 });
  await page.addInitScript(() => Object.defineProperty(window, "showSaveFilePicker", { value: undefined }));
  const asset = { id: "final", name: "Gimbal.glb", source: "local", category: "scene_prop", createdAt: 4 };
  const base = "**/__studio/api/assets/final";
  const files = [PARTS, PARTS.slice(1), PARTS.slice(2)].map((pieces) => boxesGlb(pieces, 64));
  const levels = files.map((data, level) => ({ level, triangles: 12 * (3 - level), bytes: data.length }));
  const requested: string[] = [], names: string[] = [];
  page.on("download", d => names.push(d.suggestedFilename()));
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [asset] } }));
  await page.route(base + "/history", r => r.fulfill({ json: { revisions: [
    { asset: "final", id: "v7", name: asset.name, created: 4, operation: { kind: "deliver_package" } },
  ] } }));
  await page.route(base + "/file*", r => {
    if (r.request().url().includes("?export=")) requested.push("current");
    return r.fulfill({ contentType: "model/gltf-binary", body: files[0] });
  });
  await page.route(base + "/masters", r => r.fulfill({ json: { available: false, lods: { revision: "v7", levels } } }));
  await page.route(base + "/lods/**", r => {
    const url = new URL(r.request().url());
    const level = Number(url.pathname.split("/").pop());
    requested.push(level + url.search);
    if (level === 2) return r.fulfill({ status: 409, json: { detail: "交付版本已改变，请重新选择要导出的模型" } });
    return r.fulfill({ contentType: "model/gltf-binary", body: files[level] });
  });
  await openWith(page, new Fake(STANDARD), "3D 模型");
  await expect(page.locator(".list.parts .row-main")).toHaveCount(3, { timeout: SLOW });
  const button = page.locator(".insp .plate-foot").getByRole("button", { name: "下载", exact: true });
  const popup = page.getByRole("dialog", { name: "选择导出版本" });
  for (const { level, triangles } of levels) {
    await button.click();
    const choices = popup.getByRole("button", { name: /^LOD[012] / });
    await expect(choices).toHaveCount(3);
    await expect(choices.nth(level)).toContainText(triangles + " 面");
    await expect(popup.getByRole("button", { name: "当前版本 .glb" })).toHaveCount(0);
    await choices.nth(level).click();
    if (level !== 2) await expect.poll(() => names[level]).toBe("Gimbal_LOD" + level + ".glb");
    else await expect(page.getByText("交付版本已改变，请重新选择要导出的模型").first()).toBeVisible();
  }
  expect(requested).toEqual(["0?revision=v7", "1?revision=v7", "2?revision=v7"]);
  expect(names).toEqual(["Gimbal_LOD0.glb", "Gimbal_LOD1.glb"]);
});

test("预览其他模型时不能误把原稿定版，切回后再答复", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const asset = { id: "copy", name: "Variant.glb", source: "local", category: "scene_prop", createdAt: 1 };
  const glb = boxesGlb(PARTS, 64);
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [asset] } }));
  for (const id of [asset.id, "source"]) {
    const route = "**/__studio/api/assets/" + id;
    await page.route(route + "/history", r => r.fulfill({ json: { revisions: [] } }));
    await page.route(route + "/file*", r => r.fulfill({ contentType: "model/gltf-binary", body: glb }));
    await page.route(route + "/masters", r => r.fulfill({ json: { available: false } }));
  }
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({ kind: "viewport_review", assetId: "source", title: "待审", summary: "复核完成",
    options: [{ action: "approve", label: "确认原稿", style: "primary" }, { action: "revise", label: "修改原稿", style: "secondary" }] });
  await openWith(page, fake, "3D 模型");
  const confirm = page.getByRole("button", { name: "确认原稿" });
  await expect(confirm).toBeVisible({ timeout: SLOW });
  const library = page.locator(".ms-drawer-pane:not([hidden])");
  if (!await library.isVisible()) await page.getByRole("button", { name: /^模型库/ }).first().click();
  await library.getByText("Variant", { exact: true }).click();
  const back = page.getByRole("button", { name: "切回待审模型" });
  await expect(back).toBeVisible();
  await expect(confirm).toHaveCount(0);
  const field = page.getByRole("textbox", { name: "向 3D 建模 Agent 发送新建或修改指令" });
  await field.fill("只调整原稿的表面");
  await expect(page.getByRole("button", { name: "答复", exact: true })).toBeDisabled();
  await field.press("Enter");
  await expect(back).toBeVisible();
  expect(fake.answers).toEqual([]);
  await back.click();
  await expect(confirm).toBeVisible();
  await expect(field).toHaveValue("只调整原稿的表面");
  await page.getByRole("button", { name: "修改原稿", exact: true }).click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise", note: "只调整原稿的表面" }]);
});

test("长评语、材质建议和展开的评分都不会挤掉模型或答复框", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  const issues = Array.from({ length: 8 }, (_, i) => ({ what: i + " · " + "Review the local surface. ".repeat(40) }));
  const note = "逐帧审查".repeat(300);
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "revise", label: "局部返工", style: "secondary" }],
    data: { issues, notes: [note], reviewDetails: {
      score: 4, threshold: 7, grades: {}, view: {}, problems: { mat: 4, shape: 2, placement: 2 }, missing: 0,
      finishComparison: { version: 1, layoutUnchanged: true },
      views: { baseline: "before.png", viewerPbr: "current.png" },
    }, finishes: [{ id: "surface", entry: ["ccddee", 0.251, 0.2, {}, 0, 1, 1],
      changes: { color: ["bb8844", "ccddee"] }, parts: [{ id: "panel", label: "外板" }] }] },
  });
  await openWith(page, fake, "3D 模型");
  const field = page.getByRole("textbox", { name: "向 3D 建模 Agent 发送新建或修改指令" });
  const stage = page.locator(".model-stage");
  const link = page.getByRole("button", { name: "检查结果 · 9" });
  await expect(link).toBeInViewport({ timeout: SLOW });
  await field.fill("保留批注");
  for (const width of [1280, 1024]) {
    await page.setViewportSize({ width, height: 720 });
    await expect(stage).toBeInViewport({ ratio: 0.95 });
    expect((await stage.boundingBox())!.height).toBeGreaterThan(150);
    await expect(field).toBeInViewport({ ratio: 0.95 });
    await link.click();
    const findings = page.getByRole("dialog", { name: "检查结果 · 9" });
    await expect(findings.getByRole("listitem")).toHaveCount(9);
    await findings.getByText(note).scrollIntoViewIfNeeded();
    await expect(findings.getByText(note)).toBeInViewport();
    await findings.getByRole("button", { name: "关闭" }).click();
    await expect(field).toHaveValue("保留批注");
    await page.locator(".wf-master-grade summary").click();
    if (width === 1280) {
      await expect(page.getByText(/网格、UV 和摆放未变/)).toBeVisible();
      await page.getByRole("button", { name: "对照修改前的实渲" }).click();
      const comparison = page.getByRole("dialog", { name: "工坊实渲" });
      await expect(comparison).toBeVisible();
      await comparison.getByRole("button", { name: "关闭" }).click();
    }
    const materials = page.getByRole("region", { name: "复核建议改的材质" });
    await materials.scrollIntoViewIfNeeded();
    await expect(materials).toBeInViewport();
    await expect(stage).toBeInViewport();
    await expect(field).toBeInViewport();
  }
  expect(fake.answers).toEqual([]);
});

test("同时修正整机发现的造型和材质，仅在完整选择仍有效时提交", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const entry = ["c0ffee", 0.38, 0.3];
  const a = { id: "one", label: "内板" }, b = { id: "two", label: "外板" };
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "revise", label: "返工选中的件", style: "secondary" }],
    data: { finishes: [{ id: "shared", entry, changes: { roughness: [0.4, 0.38] }, parts: [a, b] }],
      shapeRepairs: [a] },
  });
  await openWith(page, fake, "3D 模型");
  const panel = page.getByRole("region", { name: "复核建议改的材质" });
  const apply = panel.getByRole("button", { name: "改材质并修正 1 件造型" });
  await expect(apply).toBeVisible({ timeout: SLOW });
  await panel.getByText(/材质修改范围/).click();
  const checkbox = panel.getByRole("checkbox", { name: "外板", exact: true });
  await checkbox.press("Space");
  await expect(apply).toHaveCount(0);
  await checkbox.press("Space");
  await apply.click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise",
    formValues: { palettePatch: { shared: entry }, shapeRepairs: ["one"] } }]);
});

test("共享材质只改选中的部件，排除未绑定到选择范围的调整", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const shared = ["ccddee", 0.25, 0.2, {}, 0, 1, 1];
  const first = { id: "u", label: "内板" };
  const second = { id: "v", label: "外板" };
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "approve", label: "定版", style: "primary" }, { action: "revise", label: "返工选中的件", style: "secondary" }],
    data: { finishes: [
      { id: "side", entry: shared, changes: { roughness: [0.4, 0.25] }, parts: [first, second] },
      { id: "edge", entry: ["ccddff", 0.2, 1], changes: { metallic: [0.4, 1] }, parts: [second] },
    ] },
  });
  await openWith(page, fake, "3D 模型");
  const panel = page.getByRole("region", { name: "复核建议改的材质" });
  await panel.getByText(/材质修改范围/).click({ timeout: SLOW });
  await panel.getByText("外板", { exact: true }).click();
  await expect(panel.getByRole("checkbox", { name: "外板", exact: true })).not.toBeChecked();
  const apply = panel.getByRole("button", { name: "按建议改材质" });
  await panel.getByRole("checkbox", { name: "内板", exact: true }).press("Space");
  await expect(apply).toBeDisabled();
  await panel.getByRole("checkbox", { name: "内板", exact: true }).press("Space");
  await expect(panel).toContainText("复查 1 个部件");
  await apply.click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise",
    formValues: { palettePatch: { side: shared }, finishScope: "local" }, selectedParts: ["u"] }]);
});

test("逐项选择材质与实际受影响的部件，保留尚未提交的修改意见", async ({ page }) => {
  const fake = new Fake(STANDARD);
  const shell = ["ccddee", 0.251, 0.2, { clearcoat: [0.6, 0.1] }, 0, 1, 1];
  const trim = ["ecd198", 0.4, 0.8, {}, 0, 1, 1];
  const seam = ["111122", 0.3, 0.4, {}, 0, 1, 1];
  const panel = { id: "a", label: "外板" };
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "approve", label: "定版", style: "primary" }, { action: "revise", label: "返工选中的件", style: "secondary" }],
    data: { finishes: [
      { id: "shell", entry: shell, changes: { roughness: [0.252, 0.251], surface: [{}, shell[3]] }, parts: [panel] },
      { id: "trim", entry: trim, changes: { color: ["bb8844", "ecd198"] }, parts: [{ id: "b", label: "边框" }] },
      { id: "seam", entry: seam, changes: { metallic: [0, 0.4] }, parts: [panel, { id: "c", label: "接缝" }] },
    ] },
  });
  await openWith(page, fake, "3D 模型");
  const proposed = page.getByRole("region", { name: "复核建议改的材质" });
  await expect(proposed).toContainText("0.252 → 0.251", { timeout: SLOW });
  await proposed.getByText("表面细节也会变").click();
  await expect(proposed.getByText(/"clearcoat"/)).toBeVisible();
  const checkbox = (name: string) => proposed.getByRole("checkbox", { name, exact: true });
  const take = proposed.getByRole("button", { name: "按建议改材质" });
  for (const name of ["shell", "trim", "seam"]) {
    await expect(checkbox(name)).toBeChecked();
    await checkbox(name).press("Space");
  }
  await expect(take).toBeDisabled();
  await proposed.getByText("shell", { exact: true }).click();
  await checkbox("seam").press("Space");
  await expect(proposed).toContainText("2/3");
  const words = page.getByRole("textbox", { name: "向 3D 建模 Agent 发送新建或修改指令" });
  await words.fill("下一步把外形改圆");
  await expect(take).toBeDisabled();
  await expect(checkbox("trim")).not.toBeChecked();
  await words.clear();
  await take.click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise",
    formValues: { palettePatch: { shell, seam } }, selectedParts: ["a", "c"] }]);
});

test("旋转审片按帧指定不同部件，切换视角不会把意见套用到别处", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "approve", label: "定版", style: "primary" }, { action: "revise", label: "返工选中的件", style: "secondary" }],
    data: {
      clip: { src: "two/orbit.webm", fps: 30, version: 2, count: 45 },
      previousClip: { src: "one/orbit.webm", fps: 30, version: 1, count: 45 },
      frames: [0, 11, 22, 33], frameNotes: [{ frame: 11, target: "a", note: "检查顶部" }],
      frameTargets: [{ id: "a", label: "外壳 · a" }, { id: "b", label: "端面 · b" }],
    },
  });
  await page.route("**/workflow/runs/*/files/*/orbit.webm", r => r.fulfill({ path: "tests/fixtures/clip.webm", contentType: "video/webm" }));
  await openWith(page, fake, "3D 模型");
  await page.getByRole("button", { name: "审片与修改" }).click({ timeout: SLOW });
  const dialog = page.getByRole("dialog", { name: "审片与修改" });
  const target = dialog.getByLabel("批注对象", { exact: true });
  const words = dialog.getByLabel("这一帧的修改意见");
  await expect(dialog.locator("video")).toHaveCount(2);
  await expect(target).toBeEnabled();
  await expect(target).toHaveValue("");
  await expect(words).toBeDisabled();
  await dialog.getByText("检查顶部").click();
  await expect(target).toHaveValue("");
  await target.selectOption("b");
  await words.fill("这里更厚");
  await target.selectOption("a");
  await dialog.getByRole("button", { name: "F22", exact: true }).click();
  await expect(words).toBeDisabled();
  await target.selectOption("b");
  await words.fill("保留尺寸，调低粗糙度");
  await dialog.getByRole("button", { name: "关闭" }).click();
  await page.getByRole("button", { name: "审片 · 2 条批注" }).click();
  await dialog.getByText("这里更厚").click();
  await expect(target).toHaveValue("a");
  await expect(words).toHaveValue("这里更厚");
  await dialog.getByRole("button", { name: "按意见修改" }).click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise", formValues: { frameNotes: [
    { frame: 11, target: "a", note: "这里更厚" }, { frame: 22, target: "b", note: "保留尺寸，调低粗糙度" },
  ] } }]);
});

function version(number: number, span: number) {
  const camera = { basis: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], centre: [0, 0, 0], span };
  const image = (value: number) => "data:image/svg+xml," + encodeURIComponent(
    `<svg xmlns="http://www.w3.org/2000/svg" width="128" height="64"><circle cx="64" cy="32" r="${value}"/></svg>`);
  const images = { neutral: image(20), roughness: image(8 * number), metallic: image(6 * number), normal: image(4 * number) };
  return {
    number, sha256: String(number), triangles: 120, texels: 0, bytes: 300, missing: [],
    parts: { panel: { triangles: 120, instances: ["body"], slots: [] } }, restorable: ["panel"],
    cameras: { threeQuarter: camera, back: camera, top: camera },
    views: { threeQuarter: { images }, back: { images }, top: { images: { ...images, normal: "data:image/png,broken" } } },
  };
}

test("只能滑动对比同机位两版，切换材质通道，按原部件和版本恢复", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("run-1", "model_3d.standard")];
  fake.ask({
    kind: "viewport_review", title: "整机高模定版", summary: "复核完成",
    options: [{ action: "approve", label: "定版", style: "primary" }, { action: "revise", label: "返工选中的件", style: "secondary" }],
    data: { versions: [version(1, 2), version(2, 1), version(3, 1)] },
  });
  await openWith(page, fake, "3D 模型");
  const button = page.getByRole("button", { name: "版本对比" });
  await expect(button).toBeVisible({ timeout: SLOW });
  await button.click();
  const dialog = page.getByRole("dialog", { name: "版本对比" });
  const wipe = dialog.getByRole("button", { name: "滑动对比" });
  const at = dialog.getByRole("slider", { name: "滑动对比" });
  const view = dialog.getByLabel("视图");
  const material = dialog.getByLabel("材质", { exact: true });
  await wipe.click();
  await expect(at).toHaveValue("50");
  await at.press("ArrowRight");
  await expect(at).toHaveAttribute("aria-valuetext", "v2 51% · v3 49%");
  await view.selectOption("back");
  await material.selectOption("roughness");
  const left = dialog.getByRole("img", { name: "v2" });
  await expect(left).toHaveAttribute("src", version(2, 1).views.back.images.roughness);
  await expect(left).toHaveCSS("clip-path", "inset(0px 49% 0px 0px)");
  const size = (await left.boundingBox())!;
  expect(size.width / size.height).toBeCloseTo(2, 1);
  await material.selectOption("metallic");
  await expect(left).toHaveAttribute("src", version(2, 1).views.back.images.metallic);
  await view.selectOption("top");
  await material.selectOption("normal");
  await expect(dialog.getByRole("alert")).toContainText("图像读取失败");
  await view.selectOption("back");
  await expect(at).toBeVisible();
  await dialog.getByLabel("A", { exact: true }).selectOption("v1");
  await expect(wipe).toBeDisabled();
  await expect(at).toHaveCount(0);
  await dialog.getByRole("button", { name: "恢复" }).click();
  await expect.poll(() => fake.answers).toEqual([{ interruptId: "q-1", action: "revise", formValues: { restore: { version: 1, componentId: "panel" } } }]);
});
