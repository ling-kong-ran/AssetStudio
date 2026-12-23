import { expect, test } from "@playwright/test";
import { quiet } from "./fixtures/quiet";
import { open, screen, spot, tool } from "./fixtures/touchupPage";

test.beforeAll(quiet);

test("4K 贴图上连续绘制的延迟", async ({ page }) => {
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
