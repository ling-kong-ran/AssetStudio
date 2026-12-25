import { expect, test } from "@playwright/test";

const API = "/__studio/api/ui", SLOW = 120_000;
const DOCUMENT = {
  version: 2, name: "Pause", textStyles: { plain: { size: 18, weight: 400 } }, components: [],
  artboards: [{ id: "pause", name: "Pause", x: 0, y: 0, width: 640, height: 360, root: { id: "root", type: "box", width: "fill", height: "fill", layout: "column", children: [
    { id: "resume", type: "control", role: "button", width: 160, height: 48, layout: "row", fill: "#303840", ink: "#FFFFFF", children: [{ id: "word", type: "text", width: "hug", height: "hug", text: "Resume", style: "plain" }] }] } }],
};

test("界面交付到 Unreal 时，发送前就说明谁不用编译、其他系统要先装什么，别的引擎不提", async ({ page }) => {
  test.setTimeout(300_000);
  let compiled: Record<string, string | null> = { unreal: "9.7" };
  await page.route("**/production/vfx/format", async (route) => {
    const response = await route.fetch();
    return route.fulfill({ response, json: { ...(await response.json()), compiled } });
  });
  for (const said of ["已为 Windows 上的 Unreal Engine 9.7 编译好", "内含 C++ 插件 AssetStudioVfx，首次打开工程时按提示编译。"]) {
    await page.goto("/");
    const made = await page.request.post(`${API}/documents`, { headers: { "X-Studio-Client": "workspace" }, data: { document: DOCUMENT } });
    expect(made.ok(), await made.text()).toBe(true);
    await page.getByRole("button", { name: "UI 矢量", exact: true }).click({ timeout: SLOW });
    await expect(page.locator(".uiv-ab-frame")).toBeVisible({ timeout: SLOW });
    const engines = page.getByRole("radiogroup", { name: "交付引擎" }), dialog = page.getByRole("dialog");
    if (!(await engines.isVisible())) await page.locator(".uiv-insp").getByRole("button", { name: /^交付/ }).first().click();
    for (const engine of ["Godot", "Unreal"]) {
      await engines.getByRole("radio", { name: engine }).click();
      await page.locator(".uiv-insp .plate-foot").getByRole("button", { name: "交付" }).click();
      await expect(dialog).toContainText(`交付到 ${engine}`);
      if (engine === "Godot") await expect(dialog).not.toContainText("编译");
      else {
        await expect(dialog).toContainText(said);
        await expect(dialog).toContainText("Mac 用 Xcode，Linux 用 Unreal 官方的 clang 工具链");
        const pack = page.waitForEvent("download", { timeout: SLOW });
        await dialog.getByRole("button", { name: "下载资源包" }).click();
        expect((await pack).suggestedFilename()).toMatch(/\.zip$/);
      }
      await dialog.getByRole("button", { name: "关闭" }).click();
    }
    compiled = { unreal: null };
  }
});
