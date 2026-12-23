import { expect, test, type Page } from "@playwright/test";
import { touchupGlb } from "./fixtures/touchupGlb";

/* Where a model is delivered: every chosen engine gets its turn, and the choices are the project's own and are kept. */


type Version = { assetId: string; name: string; path: string; direct: boolean };
type Sent = { target: string; projectPath: string | null };

/** The workshop with a model loaded, a project with these settings, and a daemon in which `missing` is not installed. */
async function open(page: Page, settings: Record<string, string>, missing: string[] = [], updatable: Version[] = []) {
  const sent: Sent[] = [], current = { settings, updatable };
  // The versions are in the Unity project, or in the one of the engine named in their path.
  await page.route(/\/__studio\/api\/assets\/[^/]+\/deliveries\/\w+/, (r) => {
    const engine = /deliveries\/(\w+)/.exec(r.request().url())![1];
    return r.fulfill({ json: { delivered: false, updatable: current.updatable.filter((v) => v.path.startsWith(`/${engine}/`)) } });
  });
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
  // The library is shared with the other specs: it may already hold a model. The workshop opens the newest one.
  const headers = { "X-Studio-Client": "workspace" };
  const { assets } = await (await page.request.get("/__studio/api/assets", { headers })).json() as { assets: unknown[] };
  if (!assets.length) {
    const made = await page.request.post("/__studio/api/assets?name=" + encodeURIComponent("测试模型.glb"), { headers, data: touchupGlb() });
    expect(made.ok(), await made.text()).toBe(true);
  }
  await page.goto("/");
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

test("工程里已有旧版本时可以原位更新，也可以作为新模型加入", async ({ page }, info) => {
  const bodies: Array<Record<string, unknown>> = [];
  const old = { assetId: "glb-old", name: "旧木箱.glb", path: "/unity/old", direct: true };
  const { current } = await open(page, { targetEngine: "unity" }, [], [old]);
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/unity/, (r) => {
    const body = r.request().postDataJSON();
    bodies.push(body);
    return r.fulfill({ json: { assetId: "a", status: "succeeded", target: "unity", path: "/game/old/model.prefab", projectPath: "/game", sha256: "0",
      ...(body.replaces ? { updated: true, missingParts: ["Body/Handle"] } : {}) } });
  });
  const how = page.getByLabel("交付到 Unity 的方式");
  await expect(how).toHaveValue("glb-old");
  await how.scrollIntoViewIfNeeded();
  await expect(how.locator("option", { hasText: "更新 旧木箱" })).toHaveCount(1);
  await deliver(page).click();
  await expect.poll(() => bodies.length).toBe(1);
  expect(bodies[0].replaces).toBe("glb-old");
  await expect(page.getByText(/已更新 Unity 中的模型，工程里的引用保持不变/).first()).toBeVisible();
  await expect(page.getByText(/新版本没有这些部件或动画，工程里对它们的修改不再生效.*Body\/Handle/).first()).toBeVisible();
  await page.screenshot({ path: info.outputPath("update.png") });

  await expect(deliver(page)).toBeEnabled();
  await how.selectOption({ label: "作为新模型加入" });
  await deliver(page).click();
  await expect.poll(() => bodies.length).toBe(2);
  expect(bodies[1].replaces).toBeUndefined();

  // Several versions, or one that only shares a source, are never picked for the user.
  current.updatable = [{ ...old, direct: false }, { assetId: "glb-other", name: "另一版", path: "/unity/other", direct: false }];
  await page.reload();
  await expect(how).toHaveValue("", { timeout: 60_000 });
  await expect(how.locator("option")).toHaveCount(3);
  current.updatable = [old, { ...old, assetId: "glb-older", name: "更早的木箱" }];
  await page.reload();
  await expect(how.locator("option")).toHaveCount(3, { timeout: 60_000 });
  await expect(how).toHaveValue("");
});

test("每个引擎各自选择更新哪个版本，结果里说明保留了什么", async ({ page }, info) => {
  const bodies: Record<string, Record<string, unknown>> = {};
  const old = { assetId: "glb-old", name: "旧木箱.glb", direct: true };
  await open(page, { targetEngine: "unreal" }, [], [{ ...old, path: "/godot/a" }, { ...old, assetId: "glb-ue", path: "/unreal/a" }]);
  await page.getByRole("button", { name: "Godot", exact: true }).click();
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/\w+/, (r) => {
    const engine = /publish\/(\w+)/.exec(r.request().url())![1];
    bodies[engine] = r.request().postDataJSON();
    return r.fulfill({ json: { assetId: "a", status: "succeeded", target: engine, path: `/${engine}/a`, projectPath: "/game", sha256: "0",
      ...(bodies[engine].replaces ? { updated: true, missingParts: ["model_Lid"], keptAssets: ["Paint"] } : {}) } });
  });
  const godot = page.getByLabel("交付到 Godot 的方式"), unreal = page.getByLabel("交付到 Unreal 的方式");
  await expect(godot).toHaveValue("glb-old");
  await expect(unreal).toHaveValue("glb-ue");
  await godot.selectOption({ label: "作为新模型加入" });
  await expect(unreal).toHaveValue("glb-ue");
  await unreal.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("engines.png") });
  await deliver(page).click();
  await expect.poll(() => Object.keys(bodies).sort()).toEqual(["godot", "unreal"]);
  expect(bodies.godot.replaces).toBeUndefined();
  expect(bodies.unreal.replaces).toBe("glb-ue");
  await expect(page.getByText(/工程里的旧版保持原样：model_Lid/).first()).toBeVisible();
  await expect(page.getByText(/这些你在工程里改过，保留了你的版本：Paint/).first()).toBeVisible();
});

test("没有选 Unreal 工程时，结果说明只是一份交换包，不说已经打开引擎", async ({ page }) => {
  await open(page, { targetEngine: "unreal" });
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/unreal/, (r) =>
    r.fulfill({ json: { assetId: "a", status: "succeeded", target: "unreal", mode: "ue5_bundle", engineLaunched: true, path: "/exports/bundle", projectPath: "/exports", sha256: "0" } }));
  await deliver(page).click();
  await expect(page.getByText(/只导出了 UE5 交换包.*import_to_ue5\.py.*\/exports\/bundle/).first()).toBeVisible();
  await expect(page.getByText(/已导出并自动打开/)).toHaveCount(0);
});

test("没有 WebGL 2 时舞台说明原因，不画线框代替；交付照常", async ({ page }, info) => {
  await page.addInitScript(() => {
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, kind: string, ...rest: unknown[]) {
      if (kind.startsWith("webgl")) return null;
      return (real as (...args: unknown[]) => unknown).call(this, kind, ...rest);
    } as typeof real;
  });
  const { sent } = await open(page, { targetEngine: "unity" });
  await expect(page.locator('canvas[aria-label="模型三维视口"]')).toBeAttached();
  await expect(page.getByRole("alert").filter({ hasText: "不支持 WebGL 2" })).toBeVisible();
  await expect(page.getByText("几何线框预览")).toHaveCount(0);
  await page.screenshot({ path: info.outputPath("no-webgl.png") });
  await deliver(page).click();
  await expect.poll(() => sent.map((s) => s.target)).toEqual(["unity"]);
});

test("读不出的音效单独列出并能删除，其余音效照常显示", async ({ page }, info) => {
  const deleted: string[] = [];
  const good = { id: "aaaaaaaaaaaa", name: "木门", prompt: "", source: "imported", engine: "imported", url: "/x.wav", fileRoute: "/x.wav", durationSec: 1, sampleRate: 44100, size: 10, category: "sfx", waveform: [0.5], spectrum: [], layers: [], tags: [], params: { weight: 50, brightness: 0, tightness: 50, distance: 0 }, seed: 0, createdAt: 1, loop: false };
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

test("带状态机的角色：说明去哪里试玩、哪些动作没接上、哪个引擎还没有状态机", async ({ page }) => {
  await open(page, { targetEngine: "" });
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/\w+/, (r) => {
    const target = r.request().url().split("/").pop()!.split("?")[0];
    return r.fulfill({ json: { assetId: "a", status: "succeeded", target, path: `/game/${target}/model`, projectPath: "/game", sha256: "0",
      ...(target === "unreal" ? { withoutStateMachine: true } : { playScene: "play.tscn", unplacedClips: ["挥手"] }) } });
  });
  for (const name of ["Blender", "Godot", "Unity", "Unreal"]) {
    const wanted = name === "Godot" || name === "Unreal";
    if (((await pill(page, name).getAttribute("aria-pressed")) === "true") !== wanted) await pill(page, name).click();
  }
  await deliver(page).click();
  const said = page.locator(".toast").first();
  await expect(said).toContainText("打开 play.tscn 就能用键盘控制这个角色");
  await expect(said).toContainText("请手动添加：挥手");
  await expect(said).toContainText("Unreal 收到了全部动作，但还不会自动生成状态机");
});
