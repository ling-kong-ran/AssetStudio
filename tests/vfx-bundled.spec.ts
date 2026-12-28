import { test } from "@playwright/test";
import { readFile } from "node:fs/promises";
import { expect, openWorkshop } from "./fixtures/vfxWorkshop";

test.use({locale: "zh-CN"});

test("切换内置大网格特效后，刷新恢复一条轨道，导出源文件保留全部网格和贴图", async ({page}) => {
  await openWorkshop(page);
  const tile = (name: string) => page.getByRole("button", { name: "打开特效 " + name, exact: true });
  await tile("蓝白能量脉冲").click();
  await expect(tile("蓝白能量脉冲")).toHaveAttribute("aria-pressed", "true");
  const request = page.waitForResponse("**/production/vfx/presets/undertow_seal/preview");
  await tile("逆潮鲸印").click();
  const response = await request;
  expect(response.ok()).toBe(true);
  await expect(tile("逆潮鲸印")).toHaveAttribute("aria-pressed", "true");
  const draft = await page.evaluate(() => {
    const raw = localStorage.getItem("asset-studio.v1.vfx-lab-draft")!;
    return { assets: JSON.parse(raw).items.map((row: {assetId: string}) => row.assetId),
      meshes: raw.includes("draft-mesh:"), pictures: raw.includes("draft-texture:") };
  });
  expect(draft).toEqual({assets: ["vfx.undertow_seal"], meshes: true, pictures: true});
  await page.reload();
  await expect(page.getByRole("button", {name: "选中轨道 逆潮鲸印", exact: true})).toBeVisible();
  await expect(page.getByRole("button", {name: /^选中轨道 /})).toHaveCount(1);
  const saved = page.waitForEvent("download");
  await page.getByRole("button", {name: "下载源文件", exact: true}).click();
  const file = await (await saved).path();
  const restored = await readFile(file!);
  // The full package can exceed Chromium's inspector response buffer. Read it from the same daemon directly.
  const original = await page.request.get(response.url(), {headers: {"X-Studio-Client": "workspace"}});
  expect(original.ok()).toBe(true);
  const { preset: { name, category, color }, graph } = await original.json();
  // Compare the entire source file in its export encoding. JSON.stringify writes matrix values of -0 as 0.
  const expected = Buffer.from(JSON.stringify({ name, category, color, graph }, null, 2));
  expect(restored.equals(expected)).toBe(true);
});
