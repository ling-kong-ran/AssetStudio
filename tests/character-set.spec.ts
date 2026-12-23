import { expect, test, type Page } from "@playwright/test";

// The character set in the motion workshop: clips get their use from the user, never from their names, and only what was
// chosen is saved and baked.
test.use({ locale: "zh-CN" });
test.describe.configure({ timeout: 120_000 });

type Clip = Record<string, unknown>;
type Saved = { id?: string; name: string; rigAssetId: string; clips: Clip[]; tags: string[]; notes: string };

async function open(page: Page, stored: Array<Record<string, unknown>> = []) {
  const saved: Saved[] = [], baked: string[] = [];
  const assets = [
    { id: "hero", name: "hero.glb", source: "local", category: "rigged_char" },
    { id: "m1", name: "run_attack.glb", source: "local", category: "motion_clip" },
    { id: "m2", name: "walk_cycle.glb", source: "local", category: "motion_clip" },
  ];
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets } }));
  await page.route(/__studio\/api\/assets\/[^/]+\/file/, r => r.fulfill({ status: 404, json: { detail: "no file" } }));
  await page.route(/__studio\/api\/assets\/[^/]+\/history/, r => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/production/assemblies", r => {
    if (r.request().method() === "GET") return r.fulfill({ json: { assemblies: stored } });
    const body = r.request().postDataJSON() as Saved;
    saved.push(body);
    const assembly = { bakedAssetId: null, updatedAt: 1, ...body, id: body.id ?? "asm-1" };
    stored.splice(0, stored.length, assembly);
    return r.fulfill({ json: { ok: true, assembly } });
  });
  await page.route("**/__studio/api/production/assemblies/*/bake", r => {
    baked.push(r.request().url().split("/").at(-2)!);
    stored[0].bakedAssetId = "done";
    assets.push({ id: "done", name: "骑士.glb", source: "motion", category: "character_anim" });
    return r.fulfill({ json: { jobId: "job1" } });
  });
  await page.route("**/__studio/api/production/jobs/job1", r => r.fulfill({ json: {
    status: "succeeded", asset: { id: "done", name: "骑士.glb", source: "motion", warnings: ["“jump”里双脚没有离地"] },
  } }));
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await page.getByRole("tab", { name: "动作集" }).click();
  return { saved, baked };
}
const panel = (page: Page) => page.locator(".mo-insp");
const bake = (page: Page) => panel(page).getByRole("button", { name: "合成角色" });

test("用途由用户选定，名字像别的动作也不会被猜", async ({ page }) => {
  const { saved, baked } = await open(page);
  await expect(bake(page)).toBeDisabled();
  await panel(page).getByLabel("角色名称").fill("骑士");
  await panel(page).getByLabel("选择角色模型").selectOption("hero");
  await panel(page).getByLabel("添加动作到动作集").selectOption("m1");
  await panel(page).getByLabel("添加动作到动作集").selectOption("m2");
  const use = panel(page).getByLabel("用途");
  await expect(use).toHaveCount(2);
  await expect(use.nth(0)).toHaveValue("");
  await expect(use.nth(1)).toHaveValue("");
  await expect(panel(page)).toContainText("请为每段动作选择用途");

  await use.nth(0).selectOption("walk");
  await use.nth(1).selectOption("action");
  await expect(panel(page)).toContainText("还缺一段待机动作");
  await expect(bake(page)).toBeDisabled();
  await use.nth(1).selectOption("idle");
  await expect(use.nth(0).locator('option[value="idle"]')).toHaveCount(0);  // one clip per use
  await panel(page).getByLabel("移动速度").fill("1.5");
  await bake(page).click();

  await expect(page.locator(".mo-toast")).toContainText("双脚没有离地");
  expect(saved).toEqual([{ name: "骑士", rigAssetId: "hero", tags: [], notes: "",
    clips: [{ assetId: "m1", role: "walk", speed: 1.5 }, { assetId: "m2", role: "idle" }] }]);
  expect(baked).toEqual(["asm-1"]);

  await panel(page).getByRole("button", { name: "去交付" }).click();
  await expect(page.locator(".insp .plate-foot").getByRole("button", { name: "交付" })).toBeVisible();
});

test("打开已有动作集后保留界面不显示的字段，改动后不再交付旧成品", async ({ page }) => {
  const { saved } = await open(page, [{
    id: "asm-7", name: "旧角色", rigAssetId: "hero", bakedAssetId: "m2", tags: ["npc"], notes: "备注", updatedAt: 1,
    clips: [{ assetId: "m2", role: "idle", leftHandPose: "fist" }, { assetId: "m1", name: "Slash" }],
  }]);
  await panel(page).getByLabel("打开动作集").selectOption("asm-7");
  await expect(panel(page).getByRole("button", { name: "去交付" })).toBeVisible();
  await expect(panel(page).getByLabel("用途").nth(1)).toHaveValue("plain");
  await panel(page).getByLabel("用途").nth(1).selectOption("action");
  await panel(page).getByLabel("动作名字").fill("挥砍");
  await expect(panel(page).getByRole("button", { name: "去交付" })).toHaveCount(0);
  await bake(page).click();
  await expect.poll(() => saved).toEqual([{ id: "asm-7", name: "旧角色", rigAssetId: "hero", tags: ["npc"], notes: "备注",
    clips: [{ assetId: "m2", role: "idle", leftHandPose: "fist" }, { assetId: "m1", role: "action", name: "挥砍" }] }]);
});

test("还没合成的改动不会因为切换动作集而悄悄丢掉", async ({ page }) => {
  await open(page, [{ id: "asm-7", name: "旧角色", rigAssetId: "hero", bakedAssetId: null, tags: [], notes: "", updatedAt: 1, clips: [{ assetId: "m2", role: "idle" }] }]);
  await panel(page).getByLabel("角色名称").fill("骑士");
  await panel(page).getByLabel("添加动作到动作集").selectOption("m1");
  page.once("dialog", (d) => d.dismiss());
  await panel(page).getByLabel("打开动作集").selectOption("asm-7");
  await expect(panel(page).getByLabel("角色名称")).toHaveValue("骑士");
  page.once("dialog", (d) => d.accept());
  await panel(page).getByLabel("打开动作集").selectOption("asm-7");
  await expect(panel(page).getByLabel("角色名称")).toHaveValue("旧角色");
});

test("读不到动作集时说明原因", async ({ page }) => {
  await page.route("**/__studio/api/production/assemblies", r => r.fulfill({ status: 500, json: { detail: "数据库打不开" } }));
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [] } }));
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await expect(page.locator(".mo-toast")).toContainText("数据库打不开", { timeout: 60_000 }); // the figure is drawn in software here
});
