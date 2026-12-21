import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";

test.use({ locale: "zh-CN" });
// Real GLBs of several MB; software WebGL in CI-like runs is slow.
test.describe.configure({ timeout: 240_000 });

// Set JOINT_SHOTS_DIR to keep screenshots of the panel for review.
const shots = process.env.JOINT_SHOTS_DIR;
const shot = async (page: Page, name: string) => {
  if (shots) await page.screenshot({ path: join(shots, name + ".png") });
};
const builtin = (id: string) => readFileSync(join(process.cwd(), "bridges", "builtin_models", id + ".glb"));

const wheel = (n: string, x: number, z: number) => ({
  name: "cannon_01_wheel_" + n, type: "spin", axis: [1, 0, 0], origin: [x, 0.151, z],
  declaredRange: [0, 360], range: [0, 360], parent: "cannon_01_frame", verified: true, hits: [],
});
// Recoil slide on the carriage, the barrel's elevation hinge riding on it (a two-level chain), wheels that spin
// with the carriage, and an unverified wedge slide. The barrel runs into the wedge from 6 degrees up.
const cannonJoints = [
  { name: "cannon_01_frame", type: "slide", axis: [0, 0, -1], origin: [0, 0, 0], declaredRange: [0, 0.3], range: [0, 0.3],
    parent: null, verified: true, hits: [] },
  { name: "cannon_01_barrel", type: "hinge", axis: [-1, 0, 0], origin: [0, 0.6, 0], declaredRange: [-15, 20], range: [-15, 6],
    parent: "cannon_01_frame", verified: true,
    hits: [{ with: "cannon_01_pusherblock", from: 6, to: 20, peakPct: 6.5, at: 20 }] },
  { name: "cannon_01_pusherblock", type: "slide", axis: [0, 0, 1], origin: [0, 0, 0], declaredRange: [-0.1, 0.15],
    range: [-0.1, 0.15], parent: "cannon_01_frame", verified: false, hits: [] },
  wheel("01", -0.374, 0.0035), wheel("02", -0.374, -0.929), wheel("03", 0.374, 0.0035), wheel("04", 0.374, -0.9285),
];

type Hook = { partMatrix: (name: string) => number[] | null };
/** Where a rest-pose point of a part is now, in the glTF scene frame. */
async function placed(page: Page, part: string, p: [number, number, number]) {
  const m = await page.evaluate(name => (window as unknown as { __assetStudioJoints?: Hook }).__assetStudioJoints?.partMatrix(name) ?? null, part);
  expect(m, part + " loaded").not.toBeNull();
  return [0, 1, 2].map(i => m![i] * p[0] + m![4 + i] * p[1] + m![8 + i] * p[2] + m![12 + i]);
}
const expectNear = (actual: number[], expected: number[]) =>
  expected.forEach((v, i) => expect(actual[i]).toBeCloseTo(v, 4));
const slider = (page: Page, part: string) => page.locator(`.joint[data-joint="${part}"] input[type=range]`);

test("试动面板按关节摆放部件，父链联动，碰撞区间标红", async ({ page }) => {
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [
    { id: "cannon", name: "cannon_01.glb", source: "builtin", category: "scene_prop" },
  ] } }));
  await page.route("**/__studio/api/assets/cannon/file", r => r.fulfill({ body: builtin("cannon_01"), contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/cannon/history", r => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/assets/cannon/joints", r => r.fulfill({ json: { joints: cannonJoints, status: "partial" } }));
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();

  const panel = page.getByRole("region", { name: "试动" });
  await expect(panel).toBeVisible({ timeout: 30_000 });
  await expect(panel.locator(".joint")).toHaveCount(7); // fixed parts get no row
  await expect(panel.locator('.joint[data-joint="cannon_01_pusherblock"]')).toContainText("未校验");
  await expect.poll(() => page.evaluate(() => !!(window as unknown as { __assetStudioJoints?: Hook })
    .__assetStudioJoints?.partMatrix("cannon_01_barrel")), { timeout: 30_000 }).toBe(true);
  await page.waitForTimeout(400);
  await shot(page, "1-rest");

  const muzzle: [number, number, number] = [0, 0.6, 1.15];
  expectNear(await placed(page, "cannon_01_barrel", muzzle), muzzle);

  // Carriage recoils 20 cm: everything parented to it follows.
  await slider(page, "cannon_01_frame").fill("0.2");
  // The number field shows the value with its unit beside it.
  const frameValue = panel.getByRole("textbox", { name: "frame 的数值" });
  await expect(frameValue).toHaveValue("20.0");
  await expect(frameValue.locator("xpath=following-sibling::*[1]")).toHaveText("cm");
  expectNear(await placed(page, "cannon_01_barrel", muzzle), [0, 0.6, 0.95]);
  // Elevate 10 degrees about -X through (0, 0.6, 0), which has moved back with the carriage:
  // the muzzle 1.15 m ahead rises by 1.15 sin 10 and comes back to 1.15 cos 10.
  await slider(page, "cannon_01_barrel").fill("10");
  expectNear(await placed(page, "cannon_01_barrel", muzzle), [0, 0.6 + 1.15 * Math.sin(Math.PI / 18), 1.15 * Math.cos(Math.PI / 18) - 0.2]);
  expectNear(await placed(page, "cannon_01_barrel", [0.3, 0.6, 0]), [0.3, 0.6, -0.2]); // on the hinge line
  // Spin a wheel a quarter turn: its top rim point goes forward (+Z) to axle height.
  await slider(page, "cannon_01_wheel_01").fill("90");
  expectNear(await placed(page, "cannon_01_wheel_01", [-0.374, 0.302, 0.0035]), [-0.374, 0.151, 0.0035 + 0.151 - 0.2]);
  await slider(page, "cannon_01_pusherblock").fill("0.05");
  expectNear(await placed(page, "cannon_01_pusherblock", [0, 0, 0]), [0, 0, 0.05 - 0.2]);

  const barrelRow = panel.locator('.joint[data-joint="cannon_01_barrel"]');
  await expect(barrelRow).toHaveClass(/is-hit/);
  await expect(barrelRow).toContainText("撞到 pusherblock");
  await page.mouse.move(700, 450);
  await page.waitForTimeout(300);
  await shot(page, "3-collision");

  await slider(page, "cannon_01_barrel").fill("4");
  await expect(barrelRow).not.toHaveClass(/is-hit/);
  await expect(barrelRow.locator(".joint-hit")).toHaveCount(0);
  await page.mouse.move(700, 450);
  await page.waitForTimeout(300);
  await shot(page, "2-mid-travel");

  // Demo sweeps inside the clear range only, then reset restores the rest pose exactly.
  await panel.getByRole("button", { name: "演示" }).click();
  const seen = new Set<number>();
  for (let i = 0; i < 4; i++) {
    const state = await page.evaluate(() => ({
      value: Number(document.querySelector<HTMLInputElement>('.joint[data-joint="cannon_01_barrel"] input[type=range]')!.value),
      hits: document.querySelectorAll(".dock .joint.is-hit").length,
    }));
    expect(state.value).toBeGreaterThanOrEqual(-15 - 1e-6);
    expect(state.value).toBeLessThanOrEqual(6 + 1e-6);
    expect(state.hits).toBe(0);
    seen.add(state.value);
    await page.waitForTimeout(500);
  }
  expect(seen.size).toBeGreaterThan(1);
  await panel.getByRole("button", { name: "全部复位" }).click();
  await expect(panel.getByRole("button", { name: "演示" })).toHaveAttribute("aria-pressed", "false");
  for (const part of ["cannon_01_barrel", "cannon_01_frame", "cannon_01_wheel_01", "cannon_01_pusherblock"]) {
    const m = await page.evaluate(name => (window as unknown as { __assetStudioJoints?: Hook }).__assetStudioJoints!.partMatrix(name), part);
    expect(m).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  }

  // Posing keeps working with an inspection mode on.
  const views = page.getByRole("radiogroup", { name: "质检视图" });
  if (await views.getByRole("radio", { name: "线框" }).isEnabled()) {
    await views.getByRole("radio", { name: "线框" }).click();
    await slider(page, "cannon_01_barrel").fill("12");
    await expect(barrelRow).toHaveClass(/is-hit/);
    await views.getByRole("radio", { name: "标准" }).click();
    expectNear(await placed(page, "cannon_01_barrel", muzzle), [0, 0.6 + 1.15 * Math.sin(Math.PI / 15), 1.15 * Math.cos(Math.PI / 15)]);
  }
});

/** Open a builtin sample from the empty-project card; joints come from the daemon's own preset declaration. */
async function openSample(page: Page, label: string, part: string, rows: number) {
  let empty = true;
  await page.route("**/__studio/api/assets", r => (empty ? r.fulfill({ json: { assets: [] } }) : r.fallback()));
  await page.route("**/__studio/api/production/models/presets/*/generate", r => { empty = false; return r.fallback(); });
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  const samples = page.getByRole("group", { name: "内置示例" });
  await expect(samples).toBeVisible({ timeout: 30_000 });
  await expect(samples).toContainText("CC0");
  await samples.getByRole("button", { name: label }).click();
  const panel = page.getByRole("region", { name: "试动" });
  // Importing runs the daemon's motion check on a 10 MB model.
  await expect(panel).toBeVisible({ timeout: 90_000 });
  await expect(panel.locator(".joint")).toHaveCount(rows);
  await expect.poll(() => page.evaluate(name => !!(window as unknown as { __assetStudioJoints?: Hook })
    .__assetStudioJoints?.partMatrix(name), part), { timeout: 60_000 }).toBe(true);
  await page.mouse.move(700, 450);
  await page.waitForTimeout(400);
  return panel;
}

const rotated = (p: number[], o: number[], axis: "X" | "Y" | "Z", deg: number) => {
  const [c, s] = [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)];
  const [x, y, z] = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
  const r = axis === "X" ? [x, y * c - z * s, y * s + z * c]
    : axis === "Y" ? [x * c + z * s, y, -x * s + z * c] : [x * c - y * s, x * s + y * c, z];
  return r.map((v, i) => v + o[i]);
};

test("空项目可以直接打开内置示例，宝箱盖绕后沿转动", async ({ page }) => {
  const panel = await openSample(page, "宝箱", "treasure_chest_lid", 3);
  await shot(page, "chest-0-rest");
  const lid = panel.locator('.joint[data-joint="treasure_chest_lid"]');
  // Poly Haven parts are open meshes; the clearance check verifies them too (9c0af9e), so no unverified tag.
  await expect(lid).toContainText("铰链");
  await expect(lid).not.toContainText("未校验");
  const hinge = [0, 0.423, -0.2613];
  const front: [number, number, number] = [0, 0.423, 0.245];
  expectNear(await placed(page, "treasure_chest_lid", front), front);

  // Drag the lid slider from its closed end (0, the left end) about half way.
  const box = (await slider(page, "treasure_chest_lid").boundingBox())!;
  await page.mouse.move(box.x + 4, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2, { steps: 12 });
  await page.mouse.up();
  const value = Number(await slider(page, "treasure_chest_lid").inputValue());
  expect(value).toBeGreaterThan(40);
  expect(value).toBeLessThan(80);
  // Positive turns about -X through the rear edge: the front edge rises and comes back over the box.
  const moved = await placed(page, "treasure_chest_lid", front);
  expectNear(moved, rotated(front, hinge, "X", -value));
  expect(moved[1]).toBeGreaterThan(0.423 + 0.3);
  expectNear(await placed(page, "treasure_chest_lock", front), front); // on the box: stays at rest
  await slider(page, "treasure_chest_lid").fill("110");
  await page.mouse.move(700, 450);
  await page.waitForTimeout(300);
  await shot(page, "chest-1-open");
  // A side bail swings out about the eyes of its staples.
  await slider(page, "treasure_chest_handle_right").fill("90");
  const grip = [0.4682, 0.2357, 0];
  expectNear(await placed(page, "treasure_chest_handle_right", grip as [number, number, number]), [0.4682 + 0.06, 0.2957, 0]);
  await expect(panel.locator(".joint.is-hit")).toHaveCount(0);
});

test("内置示例古炮：炮管绕炮耳抬起，车轮原地转", async ({ page }) => {
  const panel = await openSample(page, "古炮", "cannon_01_barrel", 6);
  await shot(page, "cannon-0-rest");
  const muzzle = [0, 0.6072, 1.15];
  await slider(page, "cannon_01_barrel").fill("5");
  const raised = await placed(page, "cannon_01_barrel", muzzle as [number, number, number]);
  expectNear(raised, rotated(muzzle, [0, 0.6072, -0.0438], "X", -5)); // +5 about -X
  expect(raised[1]).toBeGreaterThan(0.6072 + 0.1);
  const hub = [-0.374, 0.1508, 0.0033], rim = [-0.374, 0.3016, 0.0033];
  await slider(page, "cannon_01_wheel_01").fill("90");
  expectNear(await placed(page, "cannon_01_wheel_01", hub as [number, number, number]), hub);
  expectNear(await placed(page, "cannon_01_wheel_01", rim as [number, number, number]), rotated(rim, hub, "X", 90));
  await expect(panel.locator(".joint.is-hit")).toHaveCount(0);
  await page.mouse.move(700, 450);
  await page.waitForTimeout(300);
  await shot(page, "cannon-1-raised");
});

test("内置示例城堡大门：门扇绕门轴向外开", async ({ page }) => {
  const panel = await openSample(page, "城堡大门", "large_castle_door_left", 2);
  await shot(page, "door-0-rest");
  const edge = [-0.004, 1.5, -0.0155];
  await slider(page, "large_castle_door_left").fill("90");
  expectNear(await placed(page, "large_castle_door_left", edge as [number, number, number]), [-0.9418, 1.5, -0.0155 + 0.9378]);
  await slider(page, "large_castle_door_right").fill("90");
  expectNear(await placed(page, "large_castle_door_right", [0.004, 1.5, -0.0155]), [0.94, 1.5, -0.0155 + 0.936]);
  await expect(panel.locator(".joint.is-hit")).toHaveCount(0);
  await page.mouse.move(700, 450);
  await page.waitForTimeout(300);
  await shot(page, "door-1-open");
});

test("单图任务的版本列出活动部件、碰撞部件和姿态图", async ({ page }) => {
  const image = readFileSync(join(process.cwd(), "public", "icon.png"));
  const revision = (n: number, joints: unknown) => ({
    revision: n, asset: "rev" + n, triangles: 24000, meshCount: 6, buildSeconds: 41, views: null, meanMatch: null,
    ready: true, stale: false, trusted: ["front", "side"], blockers: [], warnings: [], parts: ["Body", "Lid"],
    review: null, mesh: null, joints,
  });
  const job = {
    id: "job-chest", name: "宝箱", stage: "modeling", busy: false, elapsedSeconds: 300, remainingSeconds: 420,
    overBudget: false, timeBudget: 720, maxImageCalls: 6, usage: { imageCalls: 2, cacheHits: 0 }, selectedRevision: 2,
    accepted: null, acceptedBelow: [], maxPreviews: 4, downloads: [],
    turnaround: { status: "off", source: null, dimensions: null, consistency: null },
    revisions: [
      revision(1, { ready: true, status: "ready", moving: 1, colliding: [] }),
      revision(2, { ready: false, status: "partial", moving: 3, colliding: ["Lid"] }),
    ],
  };
  await page.route("**/__studio/api/mcp/concepts", r => r.fulfill({ json: { jobs: [job] } }));
  await page.route("**/__studio/api/mcp/concepts/job-chest/**", r => r.fulfill({ body: image, contentType: "image/png" }));
  await page.goto("/");
  await page.getByRole("button", { name: /^任务/ }).click({ timeout: 30_000 });
  const watch = page.getByRole("region", { name: "单图交付检查" });
  const summary = watch.locator("summary", { hasText: "活动部件" });
  await expect(summary).toHaveText("活动部件 · 3 个，Lid 会碰撞，部分未校验");
  await summary.click();
  await expect(watch.getByRole("button", { name: "放大V2 · 活动姿态" })).toBeVisible();
  await expect(watch).toContainText("Agent 不能交付这一版");
  // A colliding declaration blocks the agent, but the user may still accept the revision.
  await expect(watch.getByRole("button", { name: "仍按 V2 交付…" })).toBeVisible();
  await page.waitForTimeout(300);
  await shot(page, "6-concept-panel");
  await watch.getByRole("button", { name: "V1", exact: true }).click();
  await expect(watch.locator("summary", { hasText: "活动部件" })).toHaveText("活动部件 · 1 个");
});
