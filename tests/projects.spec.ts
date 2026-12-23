import { expect, test } from "@playwright/test";
import { touchupGlb } from "./fixtures/touchupGlb";

test("项目切换、资产隔离、全部项目展示、移动资产与迁移删除完整流程", async ({ page, request }) => {
  test.setTimeout(90_000);
  // Start from a clean default project even when earlier specs left models in the shared pw-data dir.
  const headers = { "X-Studio-Client": "workspace" };
  const projRes = await request.get("/__studio/api/projects", { headers });
  if (projRes.ok()) {
    const projJson = (await projRes.json()) as { projects?: Array<{ id: string; name: string }> };
    const defaultProj = projJson.projects?.find((p) => p.name === "默认项目");
    for (const p of projJson.projects ?? []) {
      if (p.name === "星穹远征" && defaultProj) {
        await request.post(`/__studio/api/projects/${encodeURIComponent(p.id)}/delete`, {
          headers,
          data: { moveToProjectId: defaultProj.id },
        });
      }
    }
    if (defaultProj) {
      await request.post(`/__studio/api/projects/${encodeURIComponent(defaultProj.id)}/activate`, { headers });
    }
  }
  const assetsRes = await request.get("/__studio/api/assets", { headers });
  if (assetsRes.ok()) {
    const assetsJson = (await assetsRes.json()) as { assets?: Array<{ id: string }> };
    for (const a of assetsJson.assets ?? []) {
      await request.delete(`/__studio/api/assets/${encodeURIComponent(a.id)}`, { headers });
    }
  }

  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.removeItem("asset-studio.selected-project");
  });

  await page.goto("/");

  // 1. Wait for switcher to load default project
  const switcher = page.getByTestId("project-switcher");
  await expect(switcher).toBeVisible({ timeout: 30_000 });
  await expect(switcher).toContainText("默认项目");

  // 2. Import a local model in the default project from the empty stage
  const importBtn = page.getByRole("button", { name: "导入本地模型" });
  await expect(importBtn).toBeVisible({ timeout: 35_000 });
  const choosing = page.waitForEvent("filechooser");
  await importBtn.click();
  await (await choosing).setFiles({ name: "测试模型.glb", mimeType: "model/gltf-binary", buffer: touchupGlb() });

  // Open the model library drawer and verify the imported model is visible
  const libraryRailBtn = page.locator(".rail button", { hasText: "模型库" }).first();
  await expect(libraryRailBtn).toBeVisible({ timeout: 15_000 });
  await libraryRailBtn.click();

  const libList = page.locator(".lib-scroll");
  await expect(libList).toContainText("测试模型", { timeout: 20_000 });

  // 3. Create a second project from the switcher via the inline input
  await switcher.click();
  await expect(page.getByTestId("project-switcher-menu")).toBeVisible();
  await page.getByTestId("project-action-new").click();
  const inlineInput = page.getByTestId("project-inline-input");
  await expect(inlineInput).toBeVisible();
  await inlineInput.fill("星穹远征");
  await inlineInput.press("Enter");

  // Switcher updates to the new project
  await expect(switcher).toContainText("星穹远征", { timeout: 10_000 });

  // 4. Open library drawer in the second project and see an empty library
  await libraryRailBtn.click();
  await expect(page.locator(".lib-scroll")).not.toContainText("测试模型", { timeout: 10_000 });
  // The empty stage offers the import again
  await expect(importBtn).toBeVisible();

  // 5. Switch back to the default project and see the model again
  await switcher.click();
  await page.getByTestId("project-switcher-menu").getByRole("menuitemradio", { name: "默认项目" }).click();
  await expect(switcher).toContainText("默认项目", { timeout: 10_000 });
  await libraryRailBtn.click();
  await expect(page.locator(".lib-scroll")).toContainText("测试模型", { timeout: 10_000 });

  // 6. Select "全部项目" and see the model with its project name as quiet text
  await switcher.click();
  await page.getByTestId("project-option-all").click();
  await expect(switcher).toContainText("全部项目", { timeout: 10_000 });
  const modelCard = page.locator(".lib-scroll .lib-card, .lib-scroll .lib-row").filter({ hasText: "测试模型" }).first();
  await expect(modelCard).toBeVisible({ timeout: 10_000 });
  await expect(modelCard.locator(".proj-row-badge")).toHaveText("默认项目");

  // 7. Move the model to "星穹远征" via right-click context menu submenu
  await modelCard.click({ button: "right" });
  const ctxMenu = page.locator(".as-ctx-menu").first();
  await expect(ctxMenu).toBeVisible();
  const moveSubTrigger = ctxMenu.getByRole("menuitem", { name: "移动到项目" });
  await moveSubTrigger.hover();
  const submenu = page.locator(".as-ctx-submenu");
  await expect(submenu).toBeVisible();
  await submenu.getByRole("menuitem", { name: "星穹远征" }).click();

  // Badge updates to "星穹远征" under "全部项目"
  await expect(modelCard.locator(".proj-row-badge")).toHaveText("星穹远征", { timeout: 10_000 });

  // 8. Open Settings -> Projects pane via switcher "管理项目…"
  await switcher.click();
  await page.getByTestId("project-action-manage").click();
  const pane = page.getByTestId("projects-pane");
  await expect(pane).toBeVisible({ timeout: 10_000 });

  // Delete "星穹远征" with its items moved back to "默认项目"
  const secondRow = pane.locator('[data-project-name="星穹远征"]');
  await expect(secondRow).toBeVisible();
  await secondRow.getByTestId("project-btn-delete").click();
  const confirmBox = secondRow.getByTestId("project-delete-confirm");
  await expect(confirmBox).toBeVisible();

  // Confirm button is disabled until a receiving project is chosen
  const confirmBtn = confirmBox.getByTestId("project-confirm-delete");
  await expect(confirmBtn).toBeDisabled();
  await confirmBox.locator("select").selectOption({ label: "默认项目" });
  await expect(confirmBtn).toBeEnabled();
  await confirmBtn.click();

  // Second project row is gone
  await expect(pane.locator('[data-project-name="星穹远征"]')).toHaveCount(0, { timeout: 10_000 });

  // Close settings, switch to default project, and confirm the model is back in the default project
  await page.keyboard.press("Escape");
  await switcher.click();
  await page.getByTestId("project-switcher-menu").getByRole("menuitemradio", { name: "默认项目" }).click();
  await expect(switcher).toContainText("默认项目");
  if (!(await page.locator(".lib-scroll").isVisible())) {
    await libraryRailBtn.click();
  }
  await expect(page.locator(".lib-scroll")).toContainText("测试模型", { timeout: 10_000 });
});
