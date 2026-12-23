import { expect, test } from "@playwright/test";

test.setTimeout(300_000); // WebGL is drawn in software here

test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
});

test("动作库是空的也能看到人偶走路，内置动作可以筛选和预览", async ({ page }) => {
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
  const sample = page.waitForResponse((r) => r.url().includes("/production/motion/preview/sample-walk-cycle"));
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  expect((await sample).status()).toBe(200);
  await expect(page.locator(".mo-empty")).toHaveCount(0, { timeout: 60_000 });

  const library = page.locator(".mo-lib");
  await expect(library.locator(".mo-lib-builtin")).toContainText("内置动作");
  const rows = library.locator(".mo-lib-row");
  const all = await rows.count();
  expect(all).toBeGreaterThan(10);
  await library.getByRole("radio", { name: /^战斗/ }).click();
  await expect.poll(() => rows.count(), { timeout: 60_000 }).toBeLessThan(all);
  await library.getByRole("radio", { name: /^全部/ }).click();

  const run = rows.filter({ hasText: "敏捷慢跑循环" });
  const shown = page.waitForResponse((r) => r.url().includes("/production/motion/presets/run_cycle/preview"));
  await run.locator(".mo-lib-main").click();
  expect((await shown).status()).toBe(200);
  await expect(run).toHaveClass(/is-selected/);
});

test("没登录也能把内置动作加入动作库", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  const rows = page.locator(".mo-lib-row").filter({ hasText: "敏捷慢跑循环" });
  await rows.last().hover();
  await rows.last().getByRole("button", { name: "添加到动作库" }).click();
  // The copy joins the user's own motions, above the built-in ones, and the stage moves to it.
  await expect(rows).toHaveCount(2, { timeout: 120_000 });
  await expect(rows.first()).toHaveClass(/is-selected/);
  page.on("dialog", (d) => void d.accept());
  await rows.first().hover();
  await rows.first().getByRole("button", { name: "删除此动作" }).click();
  await expect(rows).toHaveCount(1, { timeout: 60_000 });
});
