import { expect as baseExpect, test, type Page } from "@playwright/test";

/* Where a model is delivered: every chosen engine gets its turn, and the choices are the project's own and are kept. */

const expect = baseExpect.configure({ timeout: 20_000 });
test.setTimeout(240_000); // WebGL is drawn in software here

type Sent = { target: string; projectPath: string | null };

/** The workshop with a model loaded, a project with these settings, and a daemon in which `missing` is not installed. */
async function open(page: Page, settings: Record<string, string>, missing: string[] = []) {
  const sent: Sent[] = [], current = { settings };
  await page.route(/\/__studio\/api\/projects(\?.*)?$/, async (r) => {
    if (r.request().method() !== "GET") return r.fallback();
    const real = await (await r.fetch()).json();
    for (const p of real.projects) if (p.active) Object.assign(p.settings, { brief: "", targetEngine: "", platform: "" }, current.settings);
    await r.fulfill({ json: real });
  });
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/\w+/, async (r) => {
    const target = r.request().url().split("/").pop()!.split("?")[0];
    sent.push({ target, projectPath: r.request().postDataJSON().projectPath ?? null });
    if (missing.includes(target)) return r.fulfill({ status: 412, json: { detail: `未检测到 ${target}`, code: "EDITOR_NOT_FOUND" } });
    await r.fulfill({ json: { assetId: "a", status: "succeeded", target, path: `/game/${target}/model`, projectPath: "/game", sha256: "0" } });
  });
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });
  await page.goto("/");
  // The library is shared with the other specs: it may already hold a model, which is then open.
  const sample = page.getByRole("button", { name: "宝箱", exact: true });
  await expect(sample.or(page.locator(".insp .plate-foot button.btn-primary:enabled")).first()).toBeVisible({ timeout: 60_000 });
  if (await sample.isVisible()) await sample.click();
  await expect(deliver(page)).toBeEnabled({ timeout: 60_000 });
  return { sent, current };
}
const deliver = (page: Page) => page.locator(".insp .plate-foot").getByRole("button", { name: "交付" });
const pill = (page: Page, name: string) => page.getByRole("group", { name: "交付引擎" }).getByRole("button", { name });
const folder = (page: Page, name: string) => page.locator(".engine-dir", { hasText: name });
async function showFolders(page: Page) {
  if (!(await page.locator(".engine-dirs").isVisible())) await page.getByRole("button", { name: "工程目录", exact: true }).click();
  await expect(page.locator(".engine-dirs")).toBeVisible();
}

test("一个引擎交付失败，后面的引擎照常交付，结果逐个说明", async ({ page }, info) => {
  const { sent } = await open(page, {}, ["godot"]);
  await deliver(page).click();
  await expect.poll(() => sent.map((s) => s.target)).toEqual(["godot", "unity", "unreal"]);
  await expect(page.getByText(/Godot 没有交付成功：未检测到 godot/).first()).toBeVisible();
  await expect(page.getByText(/已导入 Unity：\/game\/unity\/model/).first()).toBeVisible();
  await expect(page.getByText(/已导入 Unreal[^：]*：\/game\/unreal\/model/).first()).toBeVisible();
  // Something was delivered, so the settings window stays out of the way.
  await expect(page.locator(".sw-window")).toHaveCount(0);
  await page.screenshot({ path: info.outputPath("deliver.png") });
});

test("选过的工程目录刷新后还在，交付时使用；清除后回到应用的导出文件夹", async ({ page }, info) => {
  const { sent } = await open(page, { targetEngine: "unity" });
  await showFolders(page);
  await expect(folder(page, "Unity")).toContainText("应用的导出文件夹");
  // The folder dialog belongs to the desktop app.
  await page.evaluate(() => { (window as unknown as Record<string, unknown>).assetStudio = { chooseProject: async () => "/work/harbour" }; });
  await page.getByRole("button", { name: "选择 Unity 工程目录" }).click();
  await expect(folder(page, "Unity")).toContainText("/work/harbour");

  await page.reload();
  await expect(deliver(page)).toBeEnabled({ timeout: 60_000 });
  await showFolders(page);
  await expect(folder(page, "Unity")).toContainText("/work/harbour");
  await folder(page, "Unity").scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("folder.png") });
  await deliver(page).click();
  await expect.poll(() => sent).toEqual([{ target: "unity", projectPath: "/work/harbour" }]);

  await page.getByRole("button", { name: "改为交付到应用的导出文件夹" }).click();
  await expect(folder(page, "Unity")).toContainText("应用的导出文件夹");
  await expect(deliver(page)).toBeEnabled();
  await deliver(page).click();
  await expect.poll(() => sent[1]).toEqual({ target: "unity", projectPath: null });
});

test("项目的目标引擎和平台是默认值；手动选择会记住，直到项目设置改变", async ({ page }) => {
  const { current } = await open(page, { targetEngine: "unity", platform: "mobile" });
  const platform = page.getByRole("group", { name: "目标平台" });
  await expect(pill(page, "Unity")).toHaveAttribute("aria-pressed", "true");
  await expect(pill(page, "Godot")).toHaveAttribute("aria-pressed", "false");
  await expect(platform.getByRole("button", { name: "移动端" })).toHaveAttribute("aria-pressed", "true");

  await pill(page, "Blender").click();
  await page.reload();
  await expect(pill(page, "Blender")).toHaveAttribute("aria-pressed", "true", { timeout: 60_000 });
  await expect(pill(page, "Unity")).toHaveAttribute("aria-pressed", "true");

  current.settings = { targetEngine: "godot", platform: "pc_console" };
  await page.reload();
  await expect(pill(page, "Godot")).toHaveAttribute("aria-pressed", "true", { timeout: 60_000 });
  await expect(pill(page, "Blender")).toHaveAttribute("aria-pressed", "false");
  await expect(platform.getByRole("button", { name: "PC" })).toHaveAttribute("aria-pressed", "true");
});

test("读不出的音效单独列出并能删除，其余音效照常显示", async ({ page }, info) => {
  const deleted: string[] = [];
  const good = { id: "aaaaaaaaaaaa", name: "木门", prompt: "", source: "imported", engine: "imported", url: "/x.wav", fileRoute: "/x.wav", durationSec: 1, sampleRate: 44100, size: 10, category: "sfx", waveform: [0.5], spectrum: [], layers: [], tags: [], warnings: [], params: { weight: 50, brightness: 0, tightness: 50, distance: 0 }, seed: 0, createdAt: 1, loop: false };
  const bad = { id: "bbbbbbbbbbbb", name: "旧铃声", detail: "unknown source" };
  await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { items: [good], unreadable: deleted.length ? [] : [bad] } }));
  await page.route("**/__studio/api/production/sfx/bbbbbbbbbbbb", (r) => {
    deleted.push(r.request().method());
    return r.fulfill({ json: { ok: true, id: bad.id } });
  });
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.goto("/");
  await page.getByRole("button", { name: "音效工坊", exact: true }).click();
  await page.locator(".sfx-root .rail button", { hasText: "我的音效" }).click();
  const drawer = page.locator(".sfx-drawer");
  await expect(drawer.locator(".sfx-lib-row")).toHaveCount(1);
  await expect(drawer.locator(".sfx-unreadable")).toContainText("旧铃声");
  await page.screenshot({ path: info.outputPath("unreadable.png") });
  await drawer.locator(".sfx-unreadable").getByRole("button", { name: "删除音效" }).click();
  await expect(drawer.locator(".sfx-unreadable")).toHaveCount(0);
  expect(deleted).toEqual(["DELETE"]);
  await expect(drawer.locator(".sfx-lib-row")).toHaveCount(1);
});
