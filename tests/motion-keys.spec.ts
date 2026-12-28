import { readFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { anotherFile } from "./fixtures/motionClip";
import { apart, forget, headers, jobAsset, joints, library, openMotion, posable, still } from "./motion-stage";

const RUN = "敏捷慢跑循环";
const rows = (page: Page) => page.locator(".mo-lib-row").filter({ hasText: RUN });
const keys = (page: Page, frame?: number) => page.locator(".mo-joint-lane .key" + (frame === undefined ? "[data-frame]" : `[data-frame="${frame}"]`));


let before: string[] = [];
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  before = await library(page);
});
test.afterEach(({ page }) => forget(page, before));

async function paused(page: Page) {
  await posable(page);
  await page.getByRole("button", { name: "暂停", exact: true }).click();
}

/** Clicks the ruler at a frame, and waits until the figure stands there. */
async function goTo(page: Page, frame: number) {
  const ruler = (await page.locator(".mo-lanes .tl-ruler .mo-lane-in").boundingBox())!;
  const frames = Number((await page.locator(".timecode .d").innerText()).replace("/", ""));
  await page.mouse.click(ruler.x + (ruler.width * frame) / frames, ruler.y + 3);
  await expect(page.locator(".timecode .f")).toHaveText("F" + String(frame).padStart(3, "0"));
  await still(page);
}

async function pull(page: Page, slot: string, dx: number, dy: number) {
  const { x, y } = (await joints(page))[slot];
  await page.mouse.click(x, y);
  await posable(page, slot);
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x + dx / 2, y + dy / 2, { steps: 3 });
  await page.mouse.move(x + dx, y + dy, { steps: 3 });
  await page.mouse.up();
}

test("停下来点关节就能摆姿势和打关键帧，存好以后还是看到的样子，也还能再改", async ({ page }) => {
  const made = await jobAsset(page, "/production/motion/preset", { presetId: "run_cycle", targetModelId: null });
  await openMotion(page);
  await expect(rows(page).first()).toHaveClass(/is-selected/);
  await paused(page);
  await goTo(page, 6);
  const motion = await still(page);

  // A click picks the joint, everywhere; one beside the figure lets go of it.
  const chosen = page.getByLabel("关节", { exact: true });
  await page.mouse.click(motion.left_hand.x, motion.left_hand.y);
  await expect(chosen).toHaveValue("left_hand");
  await expect(page.locator(".mo-joint-head")).toHaveText("左手腕");
  const stage = (await page.locator(".mo-stage canvas").first().boundingBox())!;
  await page.mouse.click(stage.x + 30, stage.y + stage.height / 2);
  await expect(chosen).toHaveValue("");

  // A hand that is dragged takes the arm along and leaves the chest where it is.
  await pull(page, "left_hand", 30, -40);
  await expect(keys(page)).toHaveCount(1);
  const reached = await still(page);
  expect(apart({ hand: motion.left_hand }, { hand: reached.left_hand }).centimetres).toBeGreaterThan(5);
  const rest = apart({ chest: motion.chest, leg: motion.left_foot }, { chest: reached.chest, leg: reached.left_foot });
  expect(rest.degrees + rest.centimetres).toBeLessThan(1e-3);

  // On the time line the key is moved in one step, which can be taken back; the figure always shows the list.
  const ruler = (await page.locator(".mo-lanes .tl-ruler .mo-lane-in").boundingBox())!;
  const frames = Number((await page.locator(".timecode .d").innerText()).replace("/", ""));
  const key = (await keys(page, 6).boundingBox())!;
  await page.mouse.move(key.x + key.width / 2, key.y + key.height / 2);
  await page.mouse.down();
  await page.mouse.move(ruler.x + (ruler.width * 9) / frames, key.y + key.height / 2, { steps: 5 });
  await expect(keys(page, 6)).toHaveCount(1); // still where it was until the pointer lets go
  await page.mouse.up();
  await expect(keys(page, 9)).toHaveCount(1);
  await expect(keys(page, 6)).toHaveCount(0);
  await page.keyboard.press("Control+z");
  await expect(keys(page, 6)).toHaveCount(1);
  await goTo(page, 6);
  expect(apart(reached, await still(page)).degrees).toBeLessThan(0.01);
  await page.keyboard.press("Control+z");
  await expect(keys(page)).toHaveCount(0);
  expect(apart(motion, await still(page)).degrees).toBeLessThan(0.01);
  await page.keyboard.press("Control+y");
  await expect(keys(page, 6)).toHaveCount(1);

  // The key button holds the pose as it is, the fields turn it, and any joint can be turned.
  await goTo(page, 12);
  const between = await still(page);
  await page.keyboard.press("k");
  await expect(keys(page, 12)).toHaveCount(1);
  expect(apart(between, await still(page)).degrees).toBeLessThan(0.01);
  await chosen.selectOption("head");
  await page.getByLabel("Y°", { exact: true }).fill("35");
  await page.keyboard.press("Tab");
  await expect(keys(page, 12)).toHaveCount(1);
  const turned = await still(page);
  expect(apart({ head: between.head }, { head: turned.head }).degrees).toBeCloseTo(35, 1);
  await keys(page, 12).click({ button: "right" });
  await expect(page.getByRole("menu")).toBeVisible();
  await page.keyboard.press("Escape"); // closes the menu, and the joint stays chosen
  await expect(page.getByRole("menu")).toHaveCount(0);
  await expect(chosen).toHaveValue("head");

  const seen: Record<number, Awaited<ReturnType<typeof still>>> = { 12: turned };
  for (const frame of [6, 9]) {
    await goTo(page, frame);
    seen[frame] = await still(page);
  }
  await page.getByRole("button", { name: /^应用 · / }).click();
  await expect(page.getByRole("button", { name: "应用", exact: true })).toBeDisabled({ timeout: 120_000 });
  await expect(page.locator(".mo-lib-row").filter({ hasText: RUN })).toHaveCount(2); // the new version in the place of the old one, and the built-in one

  await openMotion(page);
  await paused(page);
  for (const [frame, pose] of Object.entries(seen)) {
    await goTo(page, Number(frame));
    const now = apart(pose, await still(page));
    expect(now.degrees).toBeLessThan(0.05);
    expect(now.centimetres).toBeLessThan(0.05);
  }
  // Still single keys: without the one of the head it looks where the motion does.
  await chosen.selectOption("head");
  await keys(page, 12).click();
  await page.keyboard.press("Delete");
  await expect(keys(page)).toHaveCount(0);
  await goTo(page, 12);
  expect(apart({ head: between.head }, { head: (await still(page)).head }).degrees).toBeLessThan(0.05);
  expect(await page.evaluate(() => (window as unknown as { figure: { options: { selected: string } } }).figure.options.selected)).toBe("head");

  // What was replaced is in the history and can be put back, once nothing is left unsaved.
  await page.getByRole("button", { name: "修订历史" }).click();
  await page.getByRole("button", { name: "换回" }).last().click();
  await expect(page.locator(".mo-toast")).toContainText("先应用或放弃未保存的姿态修改");
  await page.keyboard.press("Control+z");
  await expect(keys(page, 12)).toHaveCount(1);
  await page.getByRole("button", { name: "换回" }).last().click();
  await expect.poll(async () => (await library(page)).includes(made)).toBe(true);
});

test("内置动作直接能改，存成动作库里的一份，自己不变", async ({ page }) => {
  await openMotion(page);
  const own = rows(page).last();
  await own.locator(".mo-lib-main").click();
  await expect(own).toHaveClass(/is-selected/);
  await paused(page);
  await goTo(page, 8);
  const motion = await still(page);
  await pull(page, "right_hand", -30, -40);
  await expect(keys(page, 8)).toHaveCount(1);
  const pose = await still(page);
  await page.getByRole("button", { name: "存入动作库" }).click();
  await expect(rows(page)).toHaveCount(2, { timeout: 120_000 });
  await expect(rows(page).first()).toHaveClass(/is-selected/);
  await expect(page.getByRole("button", { name: "应用", exact: true })).toBeDisabled();
  await goTo(page, 8);
  expect(apart(pose, await still(page)).degrees).toBeLessThan(0.05);
  await own.locator(".mo-lib-main").click();
  await expect(own).toHaveClass(/is-selected/);
  await goTo(page, 8);
  await expect(page.locator(".mo-lanes .key[data-frame]")).toHaveCount(0);
  expect(apart(motion, await still(page)).degrees).toBeLessThan(0.05);

  // A motion that cannot be opened does not leave the last one under its name.
  await page.route("**/motion/presets/*/preview?*", (r) => r.fulfill({ status: 403, json: { detail: "需要登录" } }));
  await page.locator(".mo-lib-row").filter({ hasText: "快速刺拳突击" }).last().locator(".mo-lib-main").click();
  await expect(page.locator(".mo-toast")).toContainText("需要登录");
  await expect(page.locator(".mo-empty")).toBeVisible();
});

test("没保存的关键帧换了工坊、存不进去都还在；循环的首尾是同一刻", async ({ page }) => {
  await jobAsset(page, "/production/motion/preset", { presetId: "run_cycle", targetModelId: null });
  await openMotion(page);
  await paused(page);
  const end = Number((await page.locator(".timecode .d").innerText()).replace("/", ""));
  const chosen = page.getByLabel("关节", { exact: true });
  const turnHead = async (degrees: string) => {
    await chosen.selectOption("head");
    const field = page.getByLabel("Y°", { exact: true });
    await field.click();
    await page.keyboard.type(degrees); // one character after the other, the sign first
    await expect(field).toHaveValue(degrees);
    await page.keyboard.press("Enter");
    return still(page);
  };
  await goTo(page, end);
  await turnHead("-20.5");
  await turnHead("30");
  await page.keyboard.press("Control+z"); // Enter has left the field, and each number is a step of its own
  await expect(page.getByLabel("Y°", { exact: true })).toHaveValue("-20.5");
  await page.keyboard.press("Control+z");
  await expect(keys(page)).toHaveCount(0);
  await page.keyboard.press("Control+y");
  await expect(keys(page)).toHaveCount(1);
  await goTo(page, 0);
  const pose = await turnHead("40");
  await expect(keys(page)).toHaveCount(1); // it took the place of the one on the last frame, where it stands too
  await goTo(page, end);
  expect(apart({ head: pose.head }, { head: (await still(page)).head }).degrees).toBeLessThan(1);

  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".mo-dope")).toHaveCount(0);
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await paused(page);
  await chosen.selectOption("head");
  await expect(keys(page)).toHaveCount(1);

  // Everything can be taken back, physics too; then there is nothing to save.
  const apply = page.getByRole("button", { name: /^应用( · \d+)?$/ }), physics = page.getByLabel("物理", { exact: true });
  await page.locator(".mo-physics").click();
  await expect(physics).toBeChecked();
  await page.keyboard.press("Control+z");
  await expect(physics).not.toBeChecked();
  await expect(keys(page)).toHaveCount(1);
  for (let i = 0; i < 3; i++) await page.keyboard.press("Control+z");
  await expect(keys(page)).toHaveCount(0);
  await expect(apply).toBeDisabled();
  for (let i = 0; i < 5; i++) await page.keyboard.press("Control+y");
  await expect(physics).toBeChecked();
  await page.keyboard.press("Control+z");
  await expect(physics).not.toBeChecked();
  await expect(keys(page)).toHaveCount(1);
  await expect(apply).toBeEnabled();

  await page.route("**/production/jobs/*", async (r) => {
    const response = await r.fetch(), job = await response.json();
    await r.fulfill({ response, json: job.status === "succeeded" ? { ...job, status: "failed", asset: null, error: "磁盘已满" } : job });
  });
  await apply.click();
  await expect(page.locator(".mo-toast")).toContainText("磁盘已满", { timeout: 120_000 });
  await page.unroute("**/production/jobs/*");
  await expect(keys(page)).toHaveCount(1);
  await expect(apply).toBeEnabled();
  // Saved while another workshop is open.
  await apply.click();
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".mo-dope")).toHaveCount(0);
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await expect(rows(page)).toHaveCount(2);
  await expect(apply).toBeDisabled({ timeout: 120_000 });
  await paused(page);
  await goTo(page, 0);
  expect(apart(pose, await still(page)).degrees).toBeLessThan(0.05);
});

test("没保存的关键帧在页面重新载入、窗口关掉再开以后还在，关掉时正在保存的也接着存完", async ({ page }) => {
  await jobAsset(page, "/production/motion/preset", { presetId: "run_cycle", targetModelId: null });
  await openMotion(page);
  await paused(page);
  await goTo(page, 6);
  await pull(page, "left_hand", 30, -40);
  await expect(keys(page, 6)).toHaveCount(1);
  const pose = await still(page), apply = (at: Page) => at.getByRole("button", { name: /^应用( · \d+)?$/ });
  const asBefore = async (at: Page) => {
    await openMotion(at);
    await paused(at);
    await at.getByLabel("关节", { exact: true }).selectOption("left_hand");
    await expect(keys(at, 6)).toHaveCount(1);
    await goTo(at, 6);
    expect(apart(pose, await still(at)).degrees).toBeLessThan(0.05);
  };
  await asBefore(page);
  await expect(apply(page)).toBeEnabled();

  // The window goes while they are being saved, and the next one knows nothing of the job but what was kept.
  let held = true, other = "running";
  await page.context().route("**/production/jobs/*", async (r) => {
    if (r.request().url().endsWith("/another")) return r.fulfill({ json: { status: other, asset: null, error: "没做成" } });
    const response = await r.fetch(), job = await response.json();
    await r.fulfill({ response, json: held ? { ...job, status: "running", asset: null } : job });
  });
  await Promise.all([page.waitForResponse((r) => r.url().includes("/commit") && r.ok()), apply(page).click()]);
  await expect.poll(() => page.evaluate(() => localStorage.getItem("asset-studio.v1.motion-keys"))).toMatch(/"saving":"./);
  const next = await page.context().newPage();
  await page.goto("about:blank");
  // It watches a job of its own: when that is over, the one that was left has its turn.
  await next.addInitScript(() => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.setItem("asset-studio.pending.motion", JSON.stringify({ id: "another", label: "别的任务" }));
  });
  await openMotion(next);
  await expect(next.locator(".mo-dope")).toBeVisible();
  await expect(apply(next)).toBeDisabled();
  other = "failed";
  await expect(next.getByText("没做成").first()).toBeVisible();
  await expect(next.getByText("应用视口姿态修改 · 处理中").first()).toBeVisible();
  await expect(apply(next)).toBeDisabled();
  held = false;
  await expect.poll(() => next.evaluate(() => localStorage.getItem("asset-studio.v1.motion-keys")), { timeout: 120_000 }).toBeNull();
  await asBefore(next);
  await expect(apply(next)).toBeDisabled();
  await next.close();
});

test("没有骨骼映射的动作说明缺什么，补上以后关节就在", async ({ page }) => {
  const file = anotherFile(readFileSync("core_daemon/presets/bundled/motion/punch_jab/payload.glb"));
  const sent = await page.request.post("/__studio/api/assets?category=motion_clip&name=" + encodeURIComponent("外来动作.glb"),
    { headers: { ...headers, "Content-Type": "model/gltf-binary" }, data: file });
  expect(sent.ok()).toBe(true);
  await openMotion(page);
  await expect(page.locator(".mo-empty")).toContainText("这段动作还没有骨骼映射");
  await page.getByRole("button", { name: "设置骨骼映射" }).click();
  const { id } = await sent.json();
  const standard = await page.request.post("/__studio/api/production/motion/rig-map/" + id, { headers, data: { boneMap: {}, skeletonStandard: "quaternius_ual" } });
  expect(standard.ok()).toBe(true);
  await openMotion(page);
  await paused(page);
  expect(Object.keys(await still(page))).toContain("left_hand");
});

test("重名关节选定文件节点后预览保留同一骨盆，另一版同名角色需重新选择", async ({ page }) => {
  let hips = -1, duplicate = -1;
  async function upload() {
    const file = anotherFile(readFileSync("bridges/mannequins/female_mannequin.glb"), (doc) => {
      hips = doc.nodes.findIndex(node => node.name === "Hips");
      duplicate = doc.nodes.length;
      doc.nodes.push({ name: "Hips" });
      doc.scenes[doc.scene].nodes.unshift(duplicate);
      doc.skins.unshift({ joints: [duplicate] });
      for (const node of doc.nodes) if (node.skin !== undefined) node.skin++;
    });
    const response = await page.request.post("/__studio/api/assets?category=rigged_char&name=role.glb",
      { headers: { ...headers, "Content-Type": "model/gltf-binary" }, data: file });
    expect(response.ok(), await response.text()).toBe(true);
    return (await response.json()).id as string;
  }
  const first = await upload(), second = await upload();
  await jobAsset(page, "/production/motion/preset", { presetId: "arc_bound", targetModelId: null });
  await openMotion(page);
  await page.getByRole("tab", { name: "角色映射" }).click();
  const target = page.getByLabel("选择目标角色模型");
  const standard = page.getByLabel("骨架标准", { exact: true });
  const choice = page.getByLabel("骨盆 (Hips)", { exact: true });
  const rig = async (id: string) => (await page.request.get("/__studio/api/production/motion/rig-map/" + id, { headers })).json();
  await target.selectOption(first);
  await standard.selectOption("assetstudio_mannequin");
  await expect(page.locator(".mo-rig-list [role=alert]")).toContainText("hips");
  expect((await rig(first)).skeletonStandard).toBeNull();
  await expect(choice).toHaveValue("");
  expect(await choice.locator("option").allTextContents()).toEqual(expect.arrayContaining([`Hips (#${hips})`, `Hips (#${duplicate})`]));
  await choice.selectOption(String(hips));
  await page.getByRole("button", { name: "保存映射并刷新预览" }).click();
  await expect.poll(async () => (await rig(first)).effectiveNodes.hips).toBe(hips);
  await posable(page);
  await expect.poll(() => page.evaluate(() => {
    const { figure } = window as unknown as { figure: any };
    const node = figure.bones.get("hips");
    return [figure.options.boneMap?.hips, node?.userData.name, node?.children.some((child: any) => child.isBone)];
  })).toEqual([hips, "Hips", true]);
  await target.selectOption(second);
  await expect(standard).toHaveValue("");
  await standard.selectOption("assetstudio_mannequin");
  await expect(page.locator(".mo-rig-list [role=alert]")).toContainText("hips");
  await expect(choice).toHaveValue("");
  await target.selectOption(first);
  await expect(choice).toHaveValue(String(hips));
  expect((await rig(first)).savedMap).toEqual({ hips: { assetId: first, node: hips } });
  expect((await rig(second)).savedMap).toEqual({});
});
