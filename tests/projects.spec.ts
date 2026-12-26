import { expect, test, type APIRequestContext } from "@playwright/test";
import { touchupGlb } from "./fixtures/touchupGlb";
import { Fake, openWith, SLOW, STANDARD } from "./fixtures/workflows";

const headers = { "X-Studio-Client": "workspace" };

/** The daemon's data outlives a run: back to the default project alone, with no assets. */
async function onlyTheDefaultProject(request: APIRequestContext) {
  await expect.poll(async () => (await request.get("/__studio/api/projects", { headers })).ok()).toBe(true); // the daemon is starting
  const { projects } = (await (await request.get("/__studio/api/projects", { headers })).json()) as { projects: Array<{ id: string; name: string }> };
  const home = projects.find((p) => p.name === "默认项目")!.id;
  expect((await request.post(`/__studio/api/projects/${encodeURIComponent(home)}/activate`, { headers })).ok()).toBe(true);
  for (const p of projects.filter((p) => p.name === "星穹远征"))
    expect((await request.delete(`/__studio/api/projects/${encodeURIComponent(p.id)}?moveTo=${encodeURIComponent(home)}`, { headers })).ok()).toBe(true);
  const { assets } = (await (await request.get("/__studio/api/assets", { headers })).json()) as { assets: Array<{ id: string }> };
  for (const a of assets) await request.delete("/__studio/api/assets/" + encodeURIComponent(a.id), { headers });
}

test("项目切换、资产隔离、全部项目展示、移动资产与迁移删除完整流程", async ({ page, request }) => {
  await onlyTheDefaultProject(request);
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.removeItem("asset-studio.selected-project");
  });

  await page.goto("/");

  // 1. Wait for switcher to load default project
  const switcher = page.getByTestId("project-switcher");
  await expect(switcher).toBeVisible();
  await expect(switcher).toContainText("默认项目");

  // 2. Import a local model in the default project from the empty stage
  const importBtn = page.getByRole("button", { name: "导入本地模型" });
  await expect(importBtn).toBeVisible();
  const choosing = page.waitForEvent("filechooser");
  await importBtn.click();
  await (await choosing).setFiles({ name: "测试模型.glb", mimeType: "model/gltf-binary", buffer: touchupGlb() });

  // Open the model library drawer and verify the imported model is visible
  const libraryRailBtn = page.locator(".rail button", { hasText: "模型库" }).first();
  await expect(libraryRailBtn).toBeVisible();
  await libraryRailBtn.click();

  const libList = page.locator(".lib-scroll");
  await expect(libList).toContainText("测试模型");

  // 3. Create a second project from the switcher via the inline input
  await switcher.click();
  await expect(page.getByTestId("project-switcher-menu")).toBeVisible();
  await page.getByTestId("project-action-new").click();
  const inlineInput = page.getByTestId("project-inline-input");
  await expect(inlineInput).toBeVisible();
  await inlineInput.fill("星穹远征");
  await inlineInput.press("Enter");

  // Switcher updates to the new project
  await expect(switcher).toContainText("星穹远征");

  // 4. A project opens a workshop of its own, with its drawers closed: open the library and see it empty
  await expect(libList).toHaveCount(0);
  await libraryRailBtn.click();
  await expect(libList).not.toContainText("测试模型");
  // The empty stage offers the import again
  await expect(importBtn).toBeVisible();

  // 5. Switch back to the default project and see the model again
  await switcher.click();
  await page.getByTestId("project-switcher-menu").getByRole("menuitemradio", { name: "默认项目" }).click();
  await expect(switcher).toContainText("默认项目");
  await expect(libList).toHaveCount(0);
  await libraryRailBtn.click();
  await expect(libList).toContainText("测试模型");

  // 6. Select "全部项目" and see the model with its project name as quiet text
  await switcher.click();
  await page.getByTestId("project-option-all").click();
  await expect(switcher).toContainText("全部项目");
  const modelCard = page.locator(".lib-scroll .lib-card, .lib-scroll .lib-row").filter({ hasText: "测试模型" }).first();
  await expect(modelCard).toBeVisible();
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
  await expect(modelCard.locator(".proj-row-badge")).toHaveText("星穹远征");

  // 8. Open Settings -> Projects pane via switcher "管理项目…"
  await switcher.click();
  await page.getByTestId("project-action-manage").click();
  const pane = page.getByTestId("projects-pane");
  await expect(pane).toBeVisible();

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
  await expect(pane.locator('[data-project-name="星穹远征"]')).toHaveCount(0);

  // Close settings, switch to default project, and confirm the model is back in the default project
  await page.keyboard.press("Escape");
  await switcher.click();
  await page.getByTestId("project-switcher-menu").getByRole("menuitemradio", { name: "默认项目" }).click();
  await expect(switcher).toContainText("默认项目");
  if (!(await libList.isVisible())) await libraryRailBtn.click();
  await expect(libList).toContainText("测试模型");
});

test("换了项目，特效工坊里不再是上一个项目的工作流；切回来又是它", async ({ page, request }) => {
  await onlyTheDefaultProject(request);
  const { activeProjectId } = await (await request.get("/__studio/api/projects", { headers })).json();
  const fake = new Fake(STANDARD);
  fake.runs.push(fake.run("run-home", "vfx.standard", { projectId: activeProjectId }));
  await openWith(page, fake, "特效工坊");
  const switcher = page.getByTestId("project-switcher"), progress = page.getByRole("list", { name: "工作流进度" });
  await expect(progress).toBeVisible({ timeout: SLOW });

  await switcher.click();
  await page.getByTestId("project-action-new").click();
  await page.getByTestId("project-inline-input").fill("星穹远征");
  await page.getByTestId("project-inline-input").press("Enter");
  await expect(switcher).toContainText("星穹远征");
  await expect(progress).toHaveCount(0);

  await switcher.click();
  await page.getByTestId("project-switcher-menu").getByRole("menuitemradio", { name: "默认项目" }).click();
  await expect(switcher).toContainText("默认项目");
  await expect(progress).toBeVisible();
});
