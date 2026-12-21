import { test } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, runCommand, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

// The VFX workshop as a user works in it: submit a new VFX workflow run or place an explicit structured design via
// workspace commands / source.json, edit layers and keyframes, export to engine packages, and send to the director.
// Offline recipe guessing from prompt text was retired (explicit structured designs only). Finished presets are cloud
// presets (tests/vfx-cloud-library.spec.ts). WebGL is software rendering here, hence the generous limits.

test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(120_000));

test("向 Agent 要特效，调整图层和关键帧后向引擎和导演台发送同一份设计", async ({ page }) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const startedRuns: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/workflow/runs", async (route) => {
    if (route.request().method() === "POST") {
      startedRuns.push(route.request().postDataJSON() as Record<string, unknown>);
      return route.fulfill({
        json: {
          run: {
            id: "run-vfx-composer",
            domain: "vfx",
            title: "青色护盾",
            status: "completed",
            createdAt: 1,
            updatedAt: 1,
            steps: [],
            events: [],
          },
        },
      });
    }
    return route.fallback();
  });
  await openWorkshop(page);

  // Ask: with nothing selected the request starts a durable VFX workflow run and clears the composer.
  const prompt = "俯视角，青色治疗法阵，持续2秒，莲花从中心向外逐瓣打开";
  await composer(page).fill(prompt);
  await page.getByRole("button", { name: "交给 Agent" }).click();
  await expect.poll(() => startedRuns.length).toBe(1);
  expect(startedRuns[0]).toMatchObject({ domain: "vfx", input: { prompt } });
  await expect(composer(page)).toHaveValue("");

  // Place an explicit structured design into the workshop via the workspace command bus (same path as MCP tools).
  const f = fields("shield");
  const initialGraph = design("shield");
  const created = await runCommand(page, {
    type: "vfx.create",
    name: "测试护盾",
    kind: f.kind,
    color: f.color,
    category: f.category,
    tags: f.tags,
    description: prompt,
    graph: initialGraph,
  });
  await runCommand(page, { type: "item.add", assetId: created.data.assetId });
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await expect(page.locator(".form-controls")).toHaveCount(initialGraph.layers.length);

  // Edit a layer's form, then one of its curves.
  const layer = page.locator(".form-controls").nth(2);
  await layer.locator("summary").click();
  await layer.getByLabel("造型").selectOption("shard");
  await layer.getByLabel("排列").selectOption("grid");
  await layer.getByLabel("次序").selectOption("left");
  const card = page.locator(".vfx-layer-card").nth(2);
  const key = card.locator(".vfx-key-btn").first();
  await expect(key).not.toHaveClass(/is-keyed/);
  await key.click();
  await expect(key).toHaveClass(/is-keyed/);
  await expect(card.locator(".vfx-key-pills button").first()).toHaveText(/^F\d+:/);

  // Engine export: the editable source first, then the Godot package. Neither is held back by the free plan; the
  // licence line only says what the exported files may be used for.
  await expect(page.getByLabel("特效交付格式")).toHaveValue("pack-source");
  await expect(page.getByText("免费版导出仅限非商业使用")).toBeVisible();
  const saved = page.waitForEvent("download");
  await page.getByRole("button", { name: "下载源文件", exact: true }).click();
  expect((await saved).suggestedFilename()).toBe("source.json");
  await page.getByLabel("特效交付格式").selectOption("pack-godot");
  const request = page.waitForRequest("**/production/vfx/native/godot");
  const pack = page.waitForEvent("download", { timeout: SLOW });
  await page.getByText("下载引擎包", { exact: true }).click();
  const [{ graph }] = (await request).postDataJSON().items;
  expect((await pack).suggestedFilename()).toMatch(/^AssetStudio-godot-.+\.zip$/);
  expect(graph.layers[2]).toMatchObject({ shape: "shard", layout: "grid", motion: "front", order: "left", visible: true });
  expect(graph.layers[1].nodes[0].params.speed).toBe(1);
  expect(Object.values(graph.layers[2].nodes[0].keys).flat()).toHaveLength(1);

  // Send the same design to the director stage.
  await page.locator('button[title^="将当前选中的特效"]').click();
  const director = page.getByRole("button", { name: "场景导演台" });
  await expect(director).toHaveAttribute("aria-current", "page");
  await expect(director).toContainText("1");
  const scene = await page.evaluate(() =>
    JSON.parse(localStorage.getItem("asset-studio.v1.scene-director-draft")!),
  );
  expect(scene.items).toHaveLength(1);
  expect(scene.items[0].vfx).toEqual(graph);
  expect(scene.customAssets[0].id).toEqual(scene.items[0].assetId);
  await expect(page.getByText("0 角色 · 1 特效 · 0 音效").first()).toBeVisible();
  expect(errors).toEqual([]);
});

test("命中生效帧锁定、图层增删、PNG 遮罩和源文件重开", async ({ page }) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await openWorkshop(page);
  await openDesign(page, "strike", "金色命中");
  await expect(page.getByRole("button", { name: "选中轨道 金色命中", exact: true })).toBeVisible();

  // Locking the landing frame disables its control while unlocked structured parameters (radius) stay editable.
  const adjust = page.locator(".form-adjust");
  await adjust.locator("summary").first().click();
  await adjust.getByLabel("生效帧", { exact: true }).check();
  await expect(adjust.locator('input[type="range"]').first()).toBeDisabled();
  const radius = adjust.getByLabel("半径（米）");
  await radius.fill("3");
  await radius.blur();
  await expect(radius).toHaveValue("3", { timeout: SLOW });
  await expect(adjust.getByText(/生效帧 · 12/)).toBeVisible();

  // Lock a layer, copy it, delete the copy.
  const controls = page.locator(".form-controls");
  const first = controls.first();
  await first.locator("summary").click();
  await first.getByRole("button", { name: "锁定", exact: true }).click();
  await expect(first.getByLabel("造型")).toBeDisabled();
  await first.getByRole("button", { name: "解锁", exact: true }).click();
  const before = await controls.count();
  await first.getByRole("button", { name: "复制", exact: true }).click();
  await expect(controls).toHaveCount(before + 1);
  await controls.last().locator("summary").click();
  await controls.last().getByRole("button", { name: "删除", exact: true }).click();
  await expect(controls).toHaveCount(before);

  // A transparent PNG replaces a layer's outline, and the built-in one can be brought back.
  const png = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#fff";
    ctx.fillRect(12, 5, 18, 43);
    return canvas.toDataURL().split(",")[1];
  });
  await first.locator("input[type=file]").setInputFiles({
    name: "sample.png",
    mimeType: "image/png",
    buffer: Buffer.from(png, "base64"),
  });
  await expect(first.getByText("还原内置造型")).toBeVisible();
  await adjust.getByText("检查画面").click();
  await expect(adjust.getByRole("status").filter({ hasText: "实例" })).toBeVisible({ timeout: SLOW });

  // Save the source and open it again: the design comes back with its mask.
  const saving = page.waitForEvent("download");
  await adjust.getByText("存源文件").click();
  const download = await saving;
  const imported = page.waitForResponse("**/production/vfx/source");
  await page.locator(".asset-library-heading input[type=file]").setInputFiles(await download.path());
  const reply = await imported;
  expect(reply.status()).toBe(200);
  await expect
    .poll(() =>
      page.evaluate(
        () => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!).customAssets.length,
      ),
    )
    .toBe(2);
  expect((await reply.json()).graph.layers[0].texture.url).toContain(png);
  expect(errors).toEqual([]);
});

test("保存组合后重开，设计和关键帧保持不变，也能从导演台回到工坊继续改", async ({ page }) => {
  test.setTimeout(300_000);
  await openWorkshop(page);
  await openDesign(page, "strike", "测试雷击");
  const track = page.getByRole("button", { name: "选中轨道 测试雷击", exact: true });
  await expect(track).toBeVisible();
  const placed = await page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!).items);
  await page.getByRole("button", { name: "保存组合", exact: true }).click();
  const dialog = page.getByRole("dialog");
  await dialog.getByLabel("组合名称").fill("雷击试放");
  await dialog.getByRole("button", { name: "保存组合", exact: true }).click();
  await expect(dialog).toHaveCount(0);
  await page.getByRole("button", { name: "打开组合", exact: true }).click();
  await dialog.getByRole("button", { name: "新建空场景" }).click();
  await expect(track).toHaveCount(0);
  await page.getByRole("button", { name: "打开组合", exact: true }).click();
  await dialog.getByRole("button", { name: /^雷击试放/ }).click();
  await expect(track).toBeVisible();
  await expect.poll(() => page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft")!).items)).toEqual(placed);

  // To the director and back: the workshop keeps its instance.
  await page.locator('button[title^="将当前选中的特效"]').click();
  await expect(page.getByRole("button", { name: "场景导演台" })).toHaveAttribute("aria-current", "page");
  await page.getByRole("button", { name: "特效工坊", exact: true }).click();
  await expect(page.getByRole("button", { name: "特效工坊", exact: true })).toHaveAttribute("aria-current", "page");
  await expect(track).toBeVisible();
});

test("动态材质会加载，能切到经典材质再切回", async ({ page }) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error" && /shader error|validate_status|vmapuv/i.test(m.text())) errors.push(m.text());
  });
  await openWorkshop(page);
  const texture = page.waitForResponse((r) => r.url().endsWith("/vfx/flow/wave.png"), { timeout: SLOW * 2 });
  await openDesign(page, "strike", "动态雷击");
  expect((await texture).ok()).toBeTruthy();
  await expect(page.getByRole("button", { name: "选中轨道 动态雷击", exact: true })).toBeVisible();
  const surface = page.getByLabel("特效材质");
  await expect(surface).toHaveValue("flow");
  await surface.selectOption("classic");
  await expect(surface).toHaveValue("classic");
  await surface.selectOption("flow");
  await expect(surface).toHaveValue("flow");
  expect(errors).toEqual([]);
});
