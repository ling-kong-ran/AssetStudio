import { expect, test } from "@playwright/test";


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

test("播放动作时，浏览器每一帧最多画一次舞台", async ({ page }) => {
  // A picture that asks for the next one by itself leaves no time for input where pictures are slow.
  await page.addInitScript(() => {
    const seen = { pictures: 0, frames: 0 };
    Object.assign(window, { seen });
    const gl = WebGL2RenderingContext.prototype;
    const { bindFramebuffer, clear } = gl;
    let offscreen = false; // the shadow pass clears too, but not the canvas
    gl.bindFramebuffer = function (target, buffer) { offscreen = Boolean(buffer); return bindFramebuffer.call(this, target, buffer); };
    gl.clear = function (mask) { if (!offscreen) seen.pictures += 1; return clear.call(this, mask); };
    const next = () => { seen.frames += 1; requestAnimationFrame(next); };
    requestAnimationFrame(next);
  });
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [] } }));
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  const read = () => page.evaluate(() => ({ ...(window as unknown as { seen: { pictures: number; frames: number } }).seen }));
  const drawn = async (since: number) => (await read()).pictures - since;
  // Only frames of the playing motion count: before it, the browser has frames without a picture that would hide a second one.
  await expect(page.locator(".stage-chip .num").first()).toBeVisible();
  const { pictures: loaded } = await read();
  await expect.poll(() => drawn(loaded)).toBeGreaterThan(3);
  const from = await read();
  await expect.poll(() => drawn(from.pictures), { timeout: 120_000 }).toBeGreaterThan(20);
  const to = await read();
  expect(to.pictures - from.pictures).toBeLessThanOrEqual(to.frames - from.frames + 1);
});
