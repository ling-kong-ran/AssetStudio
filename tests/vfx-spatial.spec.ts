import { test } from "@playwright/test";
import { expect, openWorkshop, runCommand, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

// The spatial (3D) effect from several angles: the switch for the spatial material, the multi-view check of a placed
// effect (front, side, above) and the workshop viewport from the perspective and the top camera, all drawn by the real
// renderer. (The plan dialog with its four preview angles is no longer reachable from the workshop.)

test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(120_000));

test("空间效果能开关并做多视角检查", async ({ page }) => {
  test.setTimeout(500_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.text().includes("Shader Error")) errors.push(m.text());
  });
  await openWorkshop(page);
  const f = fields("strike");
  const g = design("strike");
  g.design!.spatial = true;
  const created = await runCommand(page, {
    type: "vfx.create",
    name: "空间冲击",
    kind: f.kind,
    color: f.color,
    category: f.category,
    tags: f.tags,
    description: "空间冲击",
    graph: g,
  });
  await runCommand(page, { type: "item.add", assetId: created.data.assetId });
  await expect(page.getByRole("button", { name: "选中轨道 空间冲击", exact: true })).toBeVisible();

  // The spatial switch.
  const toggle = page.getByLabel("空间效果与场景交互");
  await expect(toggle).toBeChecked();
  await toggle.uncheck();
  await expect(toggle).not.toBeChecked();
  await toggle.check();
  await expect(toggle).toBeChecked();

  // The check draws the effect from front, side and above.
  await page.getByText("检查画面").click();
  await expect(page.getByAltText("空间效果多视角检查")).toBeVisible({ timeout: SLOW });
  await expect(page.getByText(/第 \d+ 帧 · 正面 \/ 侧面 \/ 俯视/)).toBeVisible();
  await expect(page.getByText(/WebGL 实测/)).toBeVisible();

  // The workshop viewport shows it from the perspective camera and from above, and both draw something.
  const canvas = page.getByTestId("viewport").locator("canvas");
  await page.getByRole("button", { name: "暂停场景" }).or(page.getByRole("button", { name: "播放场景" })).first().waitFor();
  if (await page.getByRole("button", { name: "暂停场景" }).count()) await page.getByRole("button", { name: "暂停场景" }).click();
  const view = page.getByLabel("场景视角");
  await view.selectOption("perspective");
  const perspective = (await canvas.screenshot()).toString("base64");
  await view.selectOption("top");
  await expect(view).toHaveValue("top");
  await expect.poll(async () => (await canvas.screenshot()).toString("base64"), { timeout: SLOW }).not.toBe(perspective);
  const above = (await canvas.screenshot()).toString("base64");
  expect(above).not.toBe(perspective);
  await view.selectOption("perspective");
  await expect(view).toHaveValue("perspective");
  expect(errors).toEqual([]);
});
