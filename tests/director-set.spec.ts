import { readFileSync } from "node:fs";
import { test, type Page } from "@playwright/test";
import { WorkspaceBus } from "../src/commandBus";
import { expect, SLOW } from "./fixtures/vfxWorkshop";

const DRAFT = "asset-studio.v1.scene-director-draft";
const shipped = (slug: string) => JSON.parse(readFileSync(new URL(`../core_daemon/presets/bundled/set/${slug}/payload.json`, import.meta.url), "utf8"));

/* The set of a scene in the inspector: ready sets are values that a person goes on changing. Real daemon, software WebGL. */
test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(60_000));

const scene = async (page: Page) => {
  const draft = await page.evaluate((key) => localStorage.getItem(key), DRAFT);
  return new WorkspaceBus({ getItem: (key) => (key === DRAFT ? draft : null), setItem: () => {} }, { draftKey: DRAFT }).readWorkspace().scene;
};
const undo = (page: Page) => page.locator(".dr.sd .stage-head").getByRole("button", { name: /^撤销/ }).click();

test("自带的布景是一组取值：选中写进场景，逐项改只动那一项，撤销一次退一步", async ({ page }, info) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  const cards = page.getByRole("group", { name: "自带的布景" }).getByRole("button"), card = cards.filter({ hasText: "双色灯影棚" });
  await expect(cards).toHaveCount(9, { timeout: SLOW * 2 });
  // Every card shows its picture, not a stand-in, once it is looked at.
  for (const one of await cards.all()) {
    await one.scrollIntoViewIfNeeded();
    await expect(one.locator("img")).toHaveCount(1);
  }
  await expect.poll(() => cards.locator("img").evaluateAll((all) => all.map((img) => { (img as HTMLImageElement).loading = "eager"; return (img as HTMLImageElement).naturalWidth > 0; })), { timeout: SLOW }).not.toContain(false);
  // A new scene stands in one of them.
  await expect(cards.filter({ hasText: "明亮影棚" })).toHaveAttribute("aria-pressed", "true");
  const before = (await scene(page)).set;

  const built = page.waitForResponse((r) => r.url().includes("/production/scene/set/build") && r.ok(), { timeout: SLOW });
  await card.click();
  await expect.poll(async () => (await scene(page)).set).toEqual(shipped("dark_studio"));
  await expect(card).toHaveAttribute("aria-pressed", "true");
  await built;

  await page.locator(".section-head", { hasText: "成像" }).click();
  const exposure = page.getByRole("textbox", { name: "曝光" });
  await exposure.fill("9");
  await exposure.press("Enter");
  const { finish, ...rest } = shipped("dark_studio");
  await expect.poll(async () => (await scene(page)).set).toEqual({ ...rest, finish: { ...finish, exposure: 9 } });
  await expect(card).toHaveAttribute("aria-pressed", "false");
  await page.screenshot({ path: info.outputPath("changed.png") });

  await undo(page);
  await expect.poll(async () => (await scene(page)).set).toEqual(shipped("dark_studio"));
  await undo(page);
  await expect.poll(async () => (await scene(page)).set).toEqual(before);

  // A new lamp starts empty and says what it needs; it has the fields of its kind, and goes into the scene when it is whole.
  await page.locator(".section-head", { hasText: "灯" }).first().click();
  await page.getByRole("button", { name: "加一项" }).click();
  const part = page.locator(".ff-part.is-open"), lacks = part.getByRole("status");
  await expect(lacks).toContainText("类型");
  const fill = async (name: string, value: string) => {
    const box = part.getByRole("textbox", { name, exact: true });
    await box.fill(value);
    await box.press("Enter");
  };
  await fill("名称", "mine");
  await part.getByRole("combobox", { name: "类型" }).selectOption("spot");
  await expect(lacks).toContainText("张角");
  await part.getByRole("combobox", { name: "类型" }).selectOption("point");
  await expect(lacks).not.toContainText("张角");
  await fill("亮度", "400");
  expect((await scene(page)).set.lights).toEqual(before.lights);
  for (const [axis, value] of [["X", "1"], ["Y", "2"], ["Z", "0.5"]]) await fill(`位置 ${axis}`, value);
  await expect(lacks).toHaveCount(0);
  await expect.poll(async () => (await scene(page)).set.lights.at(-1)).toEqual({ id: "mine", type: "point", strength: 400, shadow: false, at: [1, 2, 0.5] });

  expect(errors).toEqual([]);
});

test("布景里散布的模型已经删掉时，表单说出是哪一个，列表里没有的旧版本照样写名字", async ({ page }) => {
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => void stored.set(key, value) }, { draftKey: DRAFT });
  const row = { count: 3, area: [2, 8], gather: 0, size: [1, 1], sink: 0, align: false, seed: 1 };
  const patch = { set: { ...shipped("dark_studio"), spread: [{ ...row, asset: "glb-gone-1" }, { ...row, asset: "glb-older-2" }] } };
  expect(bus.dispatchCommand({ type: "scene.update", patch }).error).toBeUndefined();
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);
  await page.route("**/__studio/api/assets/glb-older-2/history", (r) => r.fulfill({ json: { revisions: [{ asset: "glb-new-3", name: "新灌木" }, { asset: "glb-older-2", name: "旧灌木" }] } }));
  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  await expect(page.getByText("布景搭不出来：模型 glb-gone-1 已经不在素材库里")).toBeVisible({ timeout: SLOW * 2 });
  await page.locator(".section-head", { hasText: "散布的物体" }).click();
  const rows = page.locator(".ff-part");
  await rows.nth(0).locator(".ff-part-name").click();
  await expect(rows.nth(0).getByRole("combobox").first().locator("option:checked")).toHaveText("已删除的模型（glb-gone-1）");
  await expect(rows.nth(0).getByRole("alert")).toContainText("glb-gone-1");
  await rows.nth(1).locator(".ff-part-name").click();
  await expect(rows.nth(1).getByRole("combobox").first().locator("option:checked")).toHaveText("旧灌木");
  await expect(rows.nth(1).getByRole("alert")).toHaveCount(0);
});
