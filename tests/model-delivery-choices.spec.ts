import { expect, test, type Page } from "@playwright/test";
import { touchupGlb } from "./fixtures/touchupGlb";

/* Where a model is delivered: every chosen engine gets its turn, and the choices are the project's own and are kept. */

type Version = { assetId: string; name: string; path: string; direct: boolean };
type Sent = { target: string; projectPath: string | null };

/** The workshop with a model loaded, a project with these settings, and a daemon in which `missing` is not installed. */
async function open(page: Page, settings: Record<string, string>, missing: string[] = [], updatable: Version[] = []) {
  const sent: Sent[] = [], current = { settings, updatable };
  await page.route("**/production/editors/unity/running", (r) => r.fulfill({ json: { editors: [], unavailable: [] } }));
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
    await r.fulfill({ json: { assetId: "a", status: "succeeded", target, path: `/game/${target}/model`, projectPath: "/game", sha256: "0", notes: [`${target} 里看起来不同`] } });
  });
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });
  // The library is shared with the other specs, which may leave files that are no models. The same file again adds nothing.
  const made = await page.request.post("/__studio/api/assets?name=" + encodeURIComponent("测试模型.glb"), {
    headers: { "X-Studio-Client": "workspace" }, data: touchupGlb(),
  });
  expect(made.ok(), await made.text()).toBe(true);
  await page.goto("/");
  await expect(deliver(page)).toBeEnabled();
  return { sent, current };
}
const deliver = (page: Page) => page.locator(".insp .plate-foot").getByRole("button", { name: "导出", exact: true });
const pill = (page: Page, name: string) => page.getByRole("group", { name: "选择导出引擎" }).getByRole("button", { name });
const folder = (page: Page, name: string) => page.locator(".engine-dir", { hasText: name });
async function showFolders(page: Page) {
  if (!(await page.locator(".engine-dirs").isVisible())) await page.getByRole("button", { name: "工程目录", exact: true }).click();
  await expect(page.locator(".engine-dirs")).toBeVisible();
}

test("一个引擎交付失败，后面的引擎照常交付，结果和每个引擎里看起来不同的地方逐个说明", async ({ page }) => {
  const { sent } = await open(page, {}, ["godot"]);
  await deliver(page).click();
  await expect.poll(() => sent.map((s) => s.target)).toEqual(["godot", "unity", "unreal"]);
  await expect(page.getByText(/Godot · 未检测到 godot/).first()).toBeVisible();
  await expect(page.getByText(/已导入 Unity：\/game\/unity\/model/).first()).toBeVisible();
  await expect(page.getByText(/已导入 Unreal[^：]*：\/game\/unreal\/model/).first()).toBeVisible();
  for (const engine of ["unity", "unreal"]) await expect(page.locator(".toast").first()).toContainText(`${engine} 里看起来不同`);
  // Something was delivered, so the settings window stays out of the way.
  await expect(page.locator(".sw-window")).toHaveCount(0);
});

test("选过的工程目录刷新后还在，交付时使用；清除后回到应用的导出文件夹", async ({ page }) => {
  const { sent } = await open(page, { targetEngine: "unity" });
  await showFolders(page);
  await expect(folder(page, "Unity")).toContainText("应用的导出文件夹");
  // The folder dialog belongs to the desktop app.
  await page.evaluate(() => { (window as unknown as Record<string, unknown>).assetStudio = { chooseProject: async () => "/work/harbour" }; });
  await page.getByRole("button", { name: "选择 Unity 工程目录" }).click();
  await expect(folder(page, "Unity")).toContainText("/work/harbour");

  await page.reload();
  await expect(deliver(page)).toBeEnabled();
  await showFolders(page);
  await expect(folder(page, "Unity")).toContainText("/work/harbour");
  await deliver(page).click();
  await expect.poll(() => sent).toEqual([{ target: "unity", projectPath: "/work/harbour" }]);

  await page.getByRole("button", { name: "不再使用这个工程目录" }).click();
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
  await expect(pill(page, "Blender")).toHaveAttribute("aria-pressed", "true");
  await expect(pill(page, "Unity")).toHaveAttribute("aria-pressed", "true");

  current.settings = { targetEngine: "godot", platform: "pc_console" };
  await page.reload();
  await expect(pill(page, "Godot")).toHaveAttribute("aria-pressed", "true");
  await expect(pill(page, "Blender")).toHaveAttribute("aria-pressed", "false");
  await expect(platform.getByRole("button", { name: "PC" })).toHaveAttribute("aria-pressed", "true");
});

test("工程里已有旧版本时可以原位更新，也可以作为新模型加入，每个引擎各选各的", async ({ page }) => {
  const sent: Record<string, Array<{ replaces?: string }>> = { unity: [], unreal: [] };
  const old = { assetId: "glb-old", name: "旧木箱.glb", path: "/unity/old", direct: true };
  const { current } = await open(page, { targetEngine: "unity" }, [], [old, { ...old, assetId: "glb-ue", path: "/unreal/old" }]);
  await pill(page, "Unreal").click();
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/\w+/, (r) => {
    const target = /publish\/(\w+)/.exec(r.request().url())![1], body = r.request().postDataJSON();
    sent[target].push(body);
    const lost = target === "unity" ? { missingParts: ["Body/Handle"] } : { missingParts: ["model_Lid"], keptAssets: ["Paint"] };
    return r.fulfill({ json: { assetId: "a", status: "succeeded", target, path: `/game/${target}/model`, projectPath: "/game", sha256: "0",
      ...(body.replaces ? { updated: true, ...lost } : {}) } });
  });
  const unity = page.getByLabel("交付到 Unity 的方式"), unreal = page.getByLabel("交付到 Unreal 的方式");
  await expect(unity).toHaveValue("glb-old");
  await expect(unreal).toHaveValue("glb-ue");
  await expect(unity.locator("option", { hasText: "更新 旧木箱" })).toHaveCount(1);
  await deliver(page).click();
  await expect.poll(() => [sent.unity.map((b) => b.replaces), sent.unreal.map((b) => b.replaces)]).toEqual([["glb-old"], ["glb-ue"]]);
  for (const said of [
    /已更新 Unity 中的模型，工程里的引用保持不变/, /工程里对它们的修改不再生效.*Body\/Handle/,
    /已更新 Unreal 中的模型/, /工程里的旧版保持原样：model_Lid/, /这些你在工程里改过，保留了你的版本：Paint/,
  ]) await expect(page.getByText(said).first()).toBeVisible();

  await expect(deliver(page)).toBeEnabled();
  await unity.selectOption({ label: "作为新模型加入" });
  await expect(unreal).toHaveValue("glb-ue");
  await deliver(page).click();
  await expect.poll(() => [sent.unity.map((b) => b.replaces), sent.unreal.map((b) => b.replaces)]).toEqual([["glb-old", undefined], ["glb-ue", "glb-ue"]]);

  // Several versions, or one that only shares a source, are never picked for the user.
  for (const versions of [
    [{ ...old, direct: false }, { ...old, assetId: "glb-other", name: "另一版", direct: false }],
    [old, { ...old, assetId: "glb-older", name: "更早的木箱" }],
  ]) {
    current.updatable = versions;
    await page.reload();
    await expect(unity.locator("option")).toHaveCount(3);
    await expect(unity).toHaveValue("");
  }
});

test("没有选 Unreal 工程时，结果说明只是一份交换包，不说已经打开引擎", async ({ page }) => {
  await open(page, { targetEngine: "unreal" });
  await page.route(/\/__studio\/api\/assets\/[^/]+\/publish\/unreal/, (r) =>
    r.fulfill({ json: { assetId: "a", status: "succeeded", target: "unreal", mode: "ue5_bundle", engineLaunched: true, path: "/exports/bundle", projectPath: "/exports", sha256: "0" } }));
  await deliver(page).click();
  await expect(page.getByText(/只导出了 UE5 交换包.*import_to_ue5\.py.*\/exports\/bundle/).first()).toBeVisible();
  await expect(page.getByText(/已导出并自动打开/)).toHaveCount(0);
});

test("没有 WebGL 2 时舞台说明原因；交付照常", async ({ page }) => {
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
  await deliver(page).click();
  await expect.poll(() => sent.map((s) => s.target)).toEqual(["unity"]);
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

test("选择正在运行的 Unity，确认当前场景，拒绝把其他目录里选的版本带过来", async ({ page }) => {
  const { sent } = await open(page, { targetEngine: "unity" }, [], [{ assetId: "old", name: "Old", path: "/unity/old", direct: true }]);
  const editors = [{ pid: 51, session: "51:4", projectPath: "/work/first" }, { pid: 61, session: "61:6", projectPath: "/work/second" }];
  await page.route("**/production/editors/unity/running", (r) => r.fulfill({ json: { editors, unavailable: [99] } }));
  const requests: Record<string, unknown>[] = [];
  await page.route("**/assets/*/unity-scene", (r) => {
    const body = r.request().postDataJSON();
    requests.push(body);
    return r.fulfill({ json: { placed: !!body.sceneKey, sceneKey: "selected", sceneName: "Assets/Stage.unity" } });
  });
  await deliver(page).click();
  const dialog = page.getByRole("dialog", { name: "选择 Unity 工程" });
  await expect(dialog).toContainText("PID 99");
  await dialog.getByRole("button", { name: "关闭" }).click();
  expect(sent).toEqual([]);
  await deliver(page).click();
  const exporting = page.waitForRequest("**/assets/*/publish/unity");
  await dialog.getByRole("button", { name: /PID 61/ }).click();
  const actual = (await exporting).postDataJSON();
  expect(actual).toEqual({ projectPath: "/work/second", editorSession: "61:6", openEngine: false });
  const placement = page.getByRole("dialog", { name: "已导入 Unity 工程" });
  await expect(placement).toContainText("Assets/Stage.unity");
  expect(requests).toHaveLength(1);
  await placement.getByRole("button", { name: "放入当前场景" }).click();
  await expect.poll(() => requests).toEqual([
    { projectPath: "/work/second", editorSession: "61:6" },
    { projectPath: "/work/second", editorSession: "61:6", sceneKey: "selected" },
  ]);
  await expect(page.getByText(/已放入当前场景/).first()).toBeVisible();
});
