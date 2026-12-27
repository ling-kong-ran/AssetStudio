import { expect, test, type Locator } from "@playwright/test";
import { Fake, openWith, STANDARD } from "./fixtures/workflows";
import { png } from "./fixtures/touchupGlb";
import { openDesign, openDirector, openWorkshop } from "./fixtures/vfxWorkshop";

/* The workshops in a window as narrow as a phone: nothing lies on something else, and what one works with has the room. */

const NARROW = { width: 390, height: 844 };

/** Fails when two of these lie on each other or one leaves the window. */
async function apart(parts: Locator) {
  const all = await parts.evaluateAll((found) => found.map((one) => ({ name: one.getAttribute("aria-label") ?? one.textContent!, box: one.getBoundingClientRect().toJSON() })).filter((one) => one.box.width > 0));
  expect(all.length).toBeGreaterThan(3);
  for (const [n, { name, box }] of all.entries()) {
    expect(box.left, name).toBeGreaterThanOrEqual(0);
    expect(box.right, name).toBeLessThanOrEqual(NARROW.width);
    for (const other of all.slice(n + 1))
      expect(box.right <= other.box.left + 0.5 || other.box.right <= box.left + 0.5 || box.bottom <= other.box.top + 0.5 || other.box.bottom <= box.top + 0.5, `${name} / ${other.name}`).toBe(true);
  }
}

test("特效工坊：标题和按钮不互相盖住，换成更长的语言也一样", async ({ page }) => {
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  const rows = [page.locator(".shell-docrow .doc-title, .shell-docrow button:not(.doc-title-btn)"), page.locator(".stage-header h1, .stage-header button")];
  await page.setViewportSize(NARROW);
  for (const row of rows) await apart(row);
  await expect(page.getByRole("button", { name: "保存场景" })).toBeVisible();
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.getByRole("button", { name: "界面语言" }).click();
  await page.getByRole("menuitemradio", { name: "Deutsch" }).click();
  await expect(page.locator("html")).toHaveAttribute("lang", "de");
  await page.setViewportSize(NARROW);
  for (const row of rows) await apart(row);
});

test("导演台：工具栏收窄、大纲收起，舞台、输入框和时间轴有地方；大纲仍然点得开", async ({ page }) => {
  await openDirector(page);
  const outline = page.getByRole("button", { name: "大纲", exact: true }), stage = page.locator(".director > .stage-plate");
  await expect(outline).toHaveAttribute("aria-pressed", "true");
  await page.setViewportSize(NARROW);
  await expect(outline).toHaveAttribute("aria-pressed", "false");
  for (const part of [stage, page.locator(".director > .dir-composer"), page.locator(".director > .timeline")])
    await expect.poll(async () => (await part.boundingBox())!.width).toBeGreaterThan(NARROW.width - 70);
  await expect(page.getByRole("button", { name: "窗口较窄，工具栏已自动收起" })).toBeDisabled();
  await outline.click();
  await expect(page.locator(".director > .drawer")).toBeVisible();
});

test("分屏的导演台：打开的大纲在拖窄舞台时留着", async ({ page }) => {
  await openWorkshop(page);
  await page.keyboard.press("Control+\\");
  const outline = page.locator(".as-split-right").getByRole("button", { name: "大纲", exact: true }), width = async () => (await page.locator(".as-split-right").boundingBox())!.width;
  await outline.click();
  await expect(outline).toHaveAttribute("aria-pressed", "true");
  const before = await width();
  await page.getByRole("separator", { name: "拖动调整工坊与 3D 舞台分屏比例" }).press("ArrowRight");
  await expect.poll(width).toBeLessThan(before);
  await page.waitForTimeout(300); // the observer of the size, then the effect that would close it
  await expect(page.locator(".as-split-right .director > .drawer")).toBeVisible();
});

test("音效工坊：频率的字不叠在一起", async ({ page }) => {
  // What a canvas has on it since it was cleared.
  await page.addInitScript(() => {
    const proto = CanvasRenderingContext2D.prototype, { clearRect, fillText } = proto;
    const words = new WeakMap<HTMLCanvasElement, [string, number, number][]>();
    proto.clearRect = function (...all) { words.set(this.canvas, []); return clearRect.apply(this, all); };
    proto.fillText = function (text, x, y) { words.get(this.canvas)?.push([text, x, x + this.measureText(text).width]); return fillText.call(this, text, x, y); };
    (window as any).hertz = () => [...document.querySelectorAll("canvas")].map((one) => (words.get(one) ?? []).filter(([text]) => text.endsWith("Hz"))).find((all) => all.length > 0) ?? [];
  });
  await openWith(page, new Fake(STANDARD), "音效工坊");
  const labels = () => page.evaluate(() => (window as any).hertz() as [string, number, number][]);
  await expect.poll(async () => (await labels()).map(([text]) => text)).toEqual(["60 Hz", "250 Hz", "1 kHz", "4 kHz", "16 kHz"]);
  await page.setViewportSize(NARROW);
  await expect.poll(async () => (await labels()).length).toBeLessThan(5);
  const left = await labels();
  expect(left.length).toBeGreaterThan(1);
  for (const [n, [, from]] of left.entries()) if (n) expect(from).toBeGreaterThan(left[n - 1][2]);
});

test("音效试听：先看到的是每一条声音，入库一直在，别的答复在最后", async ({ page }) => {
  const fake = new Fake(STANDARD);
  fake.runs = [fake.run("run-1", "sfx.standard")];
  fake.ask({
    kind: "audio_review", title: "试听确认", summary: "0.8 秒 · 播放一次",
    items: ["1", "2", "3"].map((id) => ({ id, label: `第 ${id} 条`, imageUrl: `/workflow/runs/run-1/files/take${id}.png`, status: "pending", meta: { audioPath: `takes/${id}.wav`, durationSec: 0.8, loudness: -21.4, issues: [] } })),
    options: [{ action: "approve", label: "保留选中的，入库", style: "primary" }, { action: "review", label: "让模型对照画面再改一轮", style: "secondary" }, { action: "revise", label: "按意见修改", style: "secondary", requiresNote: true },
      { action: "replan", label: "同一方案换一组随机", style: "secondary", refusesNote: true }, { action: "abort", label: "放弃", style: "danger" }],
    data: { marks: [{ t: 0.05, name: "撞上" }], notes: [], before: { audioPath: "before.wav", seconds: 1.1 } },
  });
  await page.route("**/files/take*.png", (r) => r.fulfill({ contentType: "image/png", body: png(400) }));
  await page.setViewportSize(NARROW);
  await openWith(page, fake, "音效工坊");
  const panel = page.getByRole("dialog", { name: "试听确认" }), keep = panel.getByRole("button", { name: "留下这条" }), approve = panel.getByRole("button", { name: /入库/ });
  // A click that needs no scrolling, and hits what one sees.
  const reached = (one: Locator) => one.evaluate((el) => { const { left, top, width, height } = el.getBoundingClientRect(); return el.contains(document.elementFromPoint(left + width / 2, top + height / 2)); });
  /** How much of the question is the takes, from its top to its bottom. */
  const share = () => panel.evaluate((el) => {
    const { left, top, width, height } = el.getBoundingClientRect(), rows = [...Array(100).keys()];
    return rows.filter((n) => document.elementFromPoint(left + width / 2, top + (height * (n + 0.5)) / 100)?.closest(".wf-ov-body")).length / 100;
  });
  await expect(keep).toHaveCount(3);
  await expect.poll(share).toBeGreaterThan(0.45);
  await expect.poll(() => reached(approve)).toBe(true);
  await panel.getByRole("button", { name: "放大 第 3 条" }).scrollIntoViewIfNeeded();
  await expect.poll(() => reached(panel.getByRole("button", { name: "放大 第 3 条" }))).toBe(true);
  await expect.poll(() => reached(approve)).toBe(true);
  await panel.getByRole("button", { name: "同一方案换一组随机" }).click();
  await expect.poll(() => fake.answers.map((one) => one.action)).toEqual(["replan"]);
});
