import { test, type Page } from "@playwright/test";
import { expect, openWorkshop, serveCatalogue, SLOW } from "./fixtures/vfxWorkshop";
import { design } from "./fixtures/vfxDesigns";
import { png } from "./fixtures/touchupGlb";

// The cloud preset library in the workshop (src/AssetLibrary.tsx): finished presets come from the cloud catalogue
// (docs/PRESET_DELIVERY.md). The daemon's catalogue routes are served by the test, signed out and signed in, with the
// states a preset can have for an account: ready, download, locked (credits or commercial licence), offline, login.

test.use({ locale: "zh-CN" });

const tile = (page: Page, name: string) => page.getByRole("button", { name: `打开特效 ${name}`, exact: true });
const items = (page: Page) =>
  page.evaluate(() => JSON.parse(localStorage.getItem("asset-studio.v1.vfx-lab-draft") ?? '{"items":[]}').items);

test("单击切换预览、重播同一资产不重复建轨，右键仍可叠加，编辑过的实例可找回", async ({ page }) => {
  await serveCatalogue(page, { signedIn: true, presets: [
    { slug: "one", name: "第一件", state: "ready" },
    { slug: "two", name: "第二件", state: "ready" },
    { slug: "three", name: "第三件", state: "ready" },
  ] });
  await openWorkshop(page);
  const first = tile(page, "第一件"), second = tile(page, "第二件");
  const ids = async () => (await items(page)).map((i: { assetId: string }) => i.assetId);
  let compile!: () => void;
  const waiting = new Promise<void>((resolve) => { compile = resolve; });
  await page.route("**/production/vfx/compile", async (route) => {
    await waiting;
    await route.continue();
  }, { times: 1 });
  const started = page.waitForRequest("**/production/vfx/compile");
  await first.click();
  await started;
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(first).toHaveAttribute("aria-busy", "true");
  compile();
  await expect(first).toHaveAttribute("aria-busy", "false");
  await second.click();
  await expect(second).toHaveAttribute("aria-pressed", "true");
  await expect(first).toHaveAttribute("aria-pressed", "false");
  await expect.poll(ids).toEqual(["vfx.two"]);
  const original = await items(page);
  await second.click();
  await expect.poll(ids).toEqual(["vfx.two"]);
  await first.click();
  await expect.poll(ids).toEqual(["vfx.one"]);
  await page.getByRole("button", { name: "撤销", exact: true }).click();
  await expect.poll(() => items(page)).toEqual(original);
  await page.getByRole("button", { name: "隐藏 第二件", exact: true }).click();
  await first.click();
  await expect.poll(ids).toEqual(["vfx.two", "vfx.one"]);
  expect((await items(page))[0].visible).toBe(false);
  await expect(page.locator(".stage-count")).toContainText("1 个实例");
  await tile(page, "第三件").click();
  await expect.poll(ids).toEqual(["vfx.two", "vfx.three"]);
  await expect(page.locator(".stage-count")).toContainText("1 个实例");
  await page.getByRole("button", { name: "显示全部", exact: true }).click();
  await expect(page.locator(".stage-count")).toContainText("2 个实例");
  await first.click({ button: "right" });
  await page.getByRole("menuitem", { name: "添加到当前特效预览" }).click();
  await expect.poll(ids).toEqual(["vfx.two", "vfx.three", "vfx.one"]);
  await expect(page.locator(".stage-count")).toContainText("3 个实例");
});

test("先点的预览后返回，舞台仍停在最后一次选中的资产", async ({ page }) => {
  const catalogue = await serveCatalogue(page, { signedIn: true, presets: [
    { slug: "slow", name: "较早选择", state: "ready" },
    { slug: "next", name: "最后选择", state: "ready" },
  ] });
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/vfx/presets/slow/preview", async (route) => {
    await pending;
    await route.fallback();
  });
  await openWorkshop(page);
  const requested = page.waitForRequest("**/vfx/presets/slow/preview");
  await tile(page, "较早选择").click();
  await requested;
  await expect(tile(page, "较早选择")).toHaveAttribute("aria-busy", "true");
  await tile(page, "最后选择").click();
  await expect(tile(page, "最后选择")).toHaveAttribute("aria-pressed", "true");
  release();
  await expect.poll(() => catalogue.designs).toContain("slow");
  await expect(page.getByRole("button", { name: "选中轨道 最后选择", exact: true })).toBeVisible();
  await expect(tile(page, "较早选择")).toHaveAttribute("aria-pressed", "false");
  await expect(tile(page, "较早选择")).toHaveAttribute("aria-busy", "false");
  expect((await items(page)).map((i: { assetId: string }) => i.assetId)).toEqual(["vfx.next"]);
});

test("未登录：说明要登录，缩略图和名称仍可见，点用时说明原因且不放进场景", async ({ page }) => {
  const catalogue = await serveCatalogue(page, {
    signedIn: false,
    presets: [
      { slug: "free_shield", name: "免费护盾", state: "login" },
      { slug: "paid_shield", name: "点数护盾", state: "login", tier: "paid", price: 10 },
    ],
  });
  await openWorkshop(page);
  const library = page.getByLabel("特效资产库");

  // The public thumbnails and names are shown before anything is granted; each tile says it needs a login.
  await expect(tile(page, "免费护盾")).toBeVisible();
  await expect(tile(page, "点数护盾")).toBeVisible();
  const picture = tile(page, "免费护盾").locator("img");
  // Through the app's own connection: the packaged app has no address that a picture could be loaded from.
  await expect(picture).toHaveAttribute("src", /^blob:/);
  await expect.poll(() => picture.evaluate((img: HTMLImageElement) => img.complete && img.naturalWidth)).toBeGreaterThan(0);
  await expect(tile(page, "免费护盾")).toContainText("需登录");
  await expect(tile(page, "点数护盾")).toContainText("需登录");
  await expect(library.getByRole("button", { name: /解锁/ })).toHaveCount(0);

  // Clicking a cloud preset plays it directly in the 3D viewport (previewOnly) without requiring login; exporting asks to sign in.
  await tile(page, "免费护盾").click();
  await expect(page.getByRole("button", { name: "选中轨道 免费护盾", exact: true })).toBeVisible({ timeout: SLOW });
  expect(catalogue.designs).toEqual(["free_shield"]);
  // Preview-only item does not persist plaintext vfx into localStorage.
  await expect.poll(async () => (await items(page))[0]?.vfx).toBeUndefined();

  await page.getByRole("button", { name: "下载源文件", exact: true }).click();
  const loginDialog = page.getByRole("dialog", { name: "需要登录账号" });
  await expect(loginDialog).toBeVisible();
  await loginDialog.getByRole("button", { name: "前往登录", exact: true }).click();
  await expect(page.locator(".sw-window")).toHaveAttribute("data-pane", "account");
});

test("登录后：各状态的标记和按钮，取设计放进场景，实例带着设计，可以导出引擎包", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const catalogue = await serveCatalogue(page, {
    signedIn: true,
    presets: [
      { slug: "free_shield", name: "免费护盾", state: "download" },
      { slug: "have_shield", name: "已下载护盾", state: "ready" },
      { slug: "paid_shield", name: "点数护盾", state: "locked", tier: "paid", price: 10 },
      { slug: "plan_shield", name: "商业护盾", state: "locked", tier: "paid", access: "plan", price: 12 },
      { slug: "far_shield", name: "离线护盾", state: "offline" },
    ],
  });
  await openWorkshop(page);
  const library = page.getByLabel("特效资产库");
  await expect(tile(page, "免费护盾")).toBeVisible();
  await expect(tile(page, "点数护盾")).toContainText("10 点");
  await expect(tile(page, "商业护盾")).toContainText("商业授权");
  await expect(tile(page, "离线护盾")).toContainText("离线未下载");
  await expect(tile(page, "免费护盾")).not.toContainText("需登录");
  await expect(library.getByRole("button", { name: "解锁 · 10 点" })).toBeVisible();
  await expect(library.getByRole("button", { name: "需要商业授权" })).toBeVisible();
  // What is paid says so on its own card and nowhere else in the library.
  await expect(library.locator(".asset-library-filters")).not.toContainText(/点数|付费|免费/);
  await expect(library.locator(".asset-tile")).toHaveCount(5);

  // Placing a preset fetches its design; the instance carries it.
  await tile(page, "免费护盾").click();
  await expect(page.getByRole("button", { name: "选中轨道 免费护盾", exact: true })).toBeVisible({ timeout: SLOW });
  expect(catalogue.designs).toEqual(["free_shield"]);
  await expect.poll(async () => (await items(page))[0]?.assetId).toBe("vfx.free_shield");
  expect((await items(page))[0].vfx).toEqual(design("shield"));
  await expect(page.getByText("显示全部", { exact: true })).toHaveCount(0);
  await expect(page.getByText("仅看当前", { exact: true })).toBeVisible();

  // Offline preset still refuses with a reason.
  await tile(page, "离线护盾").click();
  await expect(page.getByText("当前离线，这个预设还没有下载到本机")).toBeVisible();
  expect(await items(page)).toHaveLength(1);

  // Engine export of the placed effect. The page is signed in here, the daemon behind it is
  // not, so it gets the design without the preset it came from (what a preset costs to export: test_paid_export.py).
  await page.route("**/production/vfx/native/*", (route) => {
    const { item: { assetId: _asset, originPreset: _origin, ...item }, ...body } = route.request().postDataJSON() as { item: Record<string, unknown> };
    return route.continue({ postData: JSON.stringify({ ...body, item }) });
  });
  await page.getByLabel("特效交付格式").selectOption("unity");
  const request = page.waitForRequest("**/production/vfx/native/unity");
  const pack = page.waitForEvent("download", { timeout: SLOW });
  await page.getByRole("button", { name: "下载引擎包", exact: true }).click();
  expect((await request).postDataJSON().item.graph).toEqual(design("shield"));
  expect((await pack).suggestedFilename()).toMatch(/^AssetStudio-unity-.+\.zip$/);

  // What needs a commercial licence leads to the plans, not to the official drops.
  await library.getByRole("button", { name: "需要商业授权" }).click();
  await expect(page.locator(".sw-window")).toHaveAttribute("data-pane", "plans");
  expect(errors).toEqual([]);
});

test("付费预设：先确认价格，取消不扣点；确认后按云端价格解锁，列表刷新后可放进场景", async ({ page }) => {
  const catalogue = await serveCatalogue(page, {
    signedIn: true,
    presets: [{ slug: "paid_shield", name: "点数护盾", state: "locked", tier: "paid", price: 10 }],
  });
  await openWorkshop(page);
  const unlock = page.getByRole("button", { name: "解锁 · 10 点" });
  await expect(unlock).toBeVisible();

  // Declining the confirmation spends nothing.
  page.once("dialog", (d) => {
    expect(d.message()).toBe("用 10 点解锁「点数护盾」？（商业授权有效期内可用，续费自动恢复）");
    void d.dismiss();
  });
  await unlock.click();
  await expect(unlock).toBeEnabled();
  expect(catalogue.unlocks).toEqual([]);

  // Locked while still locked: clicking plays in 3D viewport as previewOnly, but exporting is blocked until unlocked.
  await tile(page, "点数护盾").click();
  await expect(page.getByRole("button", { name: "选中轨道 点数护盾", exact: true })).toBeVisible({ timeout: SLOW });
  await page.getByRole("button", { name: "下载源文件", exact: true }).click();
  await expect(page.getByText("预览特效不能保存或导出，请先解锁。")).toBeVisible();

  page.once("dialog", (d) => void d.accept());
  await unlock.click();
  await expect(unlock).toHaveCount(0);
  expect(catalogue.unlocks).toEqual([{ assetId: "vfx.paid_shield", body: { expectedCredits: 10 } }]);
  await expect(tile(page, "点数护盾")).not.toContainText("10 点");
  await tile(page, "点数护盾").click();
  await expect(page.getByRole("button", { name: "选中轨道 点数护盾", exact: true })).toBeVisible({ timeout: SLOW });
  // A paid design is not written into the scene file (src/useStudio.ts): the item names its preset, the design is drawn
  // from memory while the licence lasts and needs the cloud again after a reload.
  await expect.poll(async () => (await items(page))[0]?.originPreset).toBe("vfx.paid_shield");
  expect((await items(page))[0].vfx).toBeUndefined();
  await expect(page.locator(".timeline-subrow").filter({ hasText: "底环" })).toHaveCount(1);

  // Whoever draws one of its pictures anew does not get the picture that is there, and the button says so.
  const asked: unknown[] = [];
  await page.route("**/vfx/textures/generate", (route) => {
    asked.push(route.request().postDataJSON());
    return route.fulfill({ json: { textureId: String(asked.length).padStart(16, "0"), prompt: "一圈纹样", url: `data:image/png;base64,${png(16 * asked.length).toString("base64")}` } });
  });
  const editor = page.locator(".vfx-editor");
  await editor.getByRole("button", { name: /^贴图/ }).click();
  await editor.getByRole("textbox", { name: "新贴图的内容" }).fill("一圈纹样");
  await editor.getByRole("button", { name: "AI 画一张" }).click();
  const redraw = editor.getByRole("button", { name: "重画", exact: true });
  await expect(redraw).toHaveAttribute("title", "原来的图片属于付费特效，不交给画图的模型看");
  await redraw.click();
  await expect.poll(() => asked).toEqual(Array(2).fill({ name: "texture_1", layers: [], prompt: "一圈纹样", attachments: [] }));
});

test("离线时说明哪些预设还能用", async ({ page }) => {
  await serveCatalogue(page, {
    signedIn: true,
    online: false,
    presets: [
      { slug: "have_shield", name: "已下载护盾", state: "ready" },
      { slug: "far_shield", name: "离线护盾", state: "offline" },
    ],
  });
  await openWorkshop(page);
  await expect(page.getByLabel("特效资产库")).toContainText("当前离线，只能使用已下载到本机的素材。");
  await expect(page.getByLabel("特效资产库").getByRole("button", { name: "重试", exact: true }).first()).toBeVisible();
  await tile(page, "已下载护盾").click();
  await expect(page.getByRole("button", { name: "选中轨道 已下载护盾", exact: true })).toBeVisible({ timeout: SLOW });
});

test("付费预设按引用到达应用：设计由应用用自己的会话取，取不到的在场景里标出原因", async ({ page }) => {
  await serveCatalogue(page, {
    signedIn: true,
    presets: [
      { slug: "free_shield", name: "免费护盾", state: "download" },
      { slug: "paid_shield", name: "点数护盾", state: "locked", tier: "paid", price: 10 },
    ],
  });
  await page.route("**/preset-test", (route) => route.fulfill({ contentType: "text/html", body: "<!doctype html><html></html>" }));
  await page.goto("/preset-test");
  const result = await page.evaluate(async () => {
    const { withPresetDesigns } = await import("/src/vfxPresets.ts");
    const byReference = { type: "item.add", assetId: "vfx.free_shield", originPreset: "vfx.free_shield", preset: { name: "n" }, x: 1 };
    const added = (await withPresetDesigns(byReference)) as { vfx?: unknown; x?: number };
    const kept = await withPresetDesigns({ type: "item.add", assetId: "fx-own", vfx: { version: 1, layers: [] }, preset: { name: "own" } });
    let refused = "";
    await withPresetDesigns({ ...byReference, originPreset: "vfx.paid_shield" }).catch((e: { code?: string }) => (refused = String(e.code)));
    const loaded = (await withPresetDesigns({
      type: "scene.load", name: "s",
      scene: { name: "s", items: [
        { id: "a", assetId: "vfx.free_shield", originPreset: "vfx.free_shield" },
        { id: "b", assetId: "vfx.paid_shield", originPreset: "vfx.paid_shield" },
        { id: "c", assetId: "fx-own", vfx: { version: 1, layers: [] } },
        { id: "d", assetId: "vfx.paid_shield", originPreset: "vfx.paid_shield", vfx: null, unavailable: { code: "ONLINE_REQUIRED", detail: "x", assetId: "vfx.paid_shield" } },
      ] },
    })) as { scene: { items: Array<Record<string, unknown>> } };
    return { added, kept, refused, items: loaded.scene.items };
  });
  expect(result.added.vfx).toEqual(design("shield"));
  expect(result.added.x).toBe(1);
  expect(result.kept).toEqual({ type: "item.add", assetId: "fx-own", vfx: { version: 1, layers: [] }, preset: { name: "own" } });
  expect(result.refused).toBe("NOT_ENTITLED");
  const [a, b, c, d] = result.items;
  expect(a.vfx).toEqual(design("shield"));
  expect(b.vfx).toBeNull();
  expect(b.unavailable).toMatchObject({ code: "NOT_ENTITLED", assetId: "vfx.paid_shield", price: 10 });
  expect(c.vfx).toEqual({ version: 1, layers: [] });
  expect(d.unavailable).toMatchObject({ code: "ONLINE_REQUIRED" });
});

test("素材独立审片、图层和编辑副本沿用实际预览，关闭不改工程", async ({page}) => {
  const catalogue = await serveCatalogue(page, { signedIn: true, presets: [
    { slug: "first", name: "本地作品", state: "ready" },
    { slug: "second", name: "可用素材", state: "ready" },
    { slug: "locked", name: "受限素材", state: "locked", tier: "paid", price: 3 },
    { slug: "offline", name: "断开连接", state: "offline" },
  ] });
  await openWorkshop(page);
  await tile(page, "本地作品").click();
  await expect.poll(async () => (await items(page)).length).toBe(1);
  const original = await items(page);
  const preview = async (name: string) => {
    await page.getByRole("button", { name: "三维预览 " + name, exact: true }).click();
    const dialog = page.getByRole("dialog", {name, exact: true});
    await expect(dialog).toBeVisible();
    return dialog;
  };
  const open = await preview("可用素材");
  await expect(open.getByText("读取中…")).toHaveCount(0, {timeout: SLOW});
  await expect(open.getByRole("alert")).toHaveCount(0);
  await open.getByRole("button", { name: "跳到开头" }).click();
  await open.getByRole("button", { name: "下一帧" }).click();
  await expect(open.getByRole("slider", { name: "预览进度" })).toHaveValue("1");
  await open.getByRole("button", { name: /^图层 · / }).click();
  const one = open.getByRole("button", { name: /^单独查看 / }).first();
  await one.click();
  await expect(one).toHaveAttribute("aria-pressed", "true");
  await open.getByRole("button", { name: "显示", exact: true }).click();
  const view = page.getByRole("dialog", { name: "显示", exact: true });
  const exposure = view.getByRole("textbox", {name: "曝光"});
  await exposure.click();
  await exposure.fill("-3");
  await expect(exposure).toHaveValue("-3");
  await page.keyboard.press("Escape");
  await expect(view).toHaveCount(0);
  await expect(open).toBeVisible();
  await expect(one).toHaveAttribute("aria-pressed", "true");
  await expect(open.getByRole("slider", { name: "预览进度" })).toHaveValue("1");
  await open.getByRole("button", { name: "显示全部图层" }).click();
  await expect(one).toHaveAttribute("aria-pressed", "false");
  await open.getByRole("button", {name: "关闭", exact: true}).click();
  expect(await items(page)).toEqual(original);
  const locked = await preview("受限素材");
  await expect(locked.getByRole("slider", {name: "预览进度"})).toBeVisible({timeout: SLOW});
  await expect(locked.getByText("编辑副本")).toHaveCount(0);
  await page.keyboard.press("Escape");
  await expect(locked).toHaveCount(0);
  const offline = await preview("断开连接");
  await expect(offline.getByRole("alert")).toContainText("当前离线");
  await offline.getByRole("button",{name:"关闭"}).click();
  expect(await items(page)).toEqual(original);
  const edit = await preview("可用素材");
  await edit.getByRole("button", {name:"编辑副本"}).click();
  await expect(edit).toHaveCount(0);
  await expect.poll(async () => (await items(page)).length).toBe(2);
  const copies = await items(page);
  expect(copies[0]).toEqual(original[0]);
  expect(copies[1].vfx).toEqual(design("shield"));
  expect(copies[1].assetId).toBe("vfx.second");
  expect(catalogue.designs).toEqual(["first","second","locked","offline","second"]);
});
