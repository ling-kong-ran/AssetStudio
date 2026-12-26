import { expect, test, type Page } from "@playwright/test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { boxesGlb, type Box } from "./fixtures/touchupGlb";

test.use({ locale: "zh-CN" });
// Software WebGL in CI-like runs is slow.
const rig: Box[] = [
  { name: "rig_base", size: [0.5, 0.04, 2.4], at: [0, 0.02, 0] },
  { name: "rig_frame", size: [0.5, 0.2, 1.3], at: [0, 0.3, -0.3] },
  { name: "rig_arm", size: [0.2, 0.2, 1.5], at: [0, 0.6, 0.4] },
  { name: "rig_block", size: [0.2, 0.06, 0.2], at: [0, 0.44, 0.2] },
  { name: "rig_wheel_01", size: [0.08, 0.3, 0.3], at: [-0.374, 0.151, 0.0035] },
  { name: "rig_wheel_02", size: [0.08, 0.3, 0.3], at: [-0.374, 0.151, -0.929] },
  { name: "rig_wheel_03", size: [0.08, 0.3, 0.3], at: [0.374, 0.151, 0.0035] },
  { name: "rig_wheel_04", size: [0.08, 0.3, 0.3], at: [0.374, 0.151, -0.9285] },
];
const wheel = (n: string, x: number, z: number) => ({
  name: "rig_wheel_" + n, type: "spin", axis: [1, 0, 0], origin: [x, 0.151, z],
  declaredRange: [0, 360], range: [0, 360], parent: "rig_frame", verified: true, hits: [],
});
// A slide on the frame, an arm hinge riding on it (a two-level chain), wheels that spin with the frame, and an
// unverified slide of the block under the arm. The arm runs into the block from 6 degrees up.
const rigJoints = [
  { name: "rig_frame", type: "slide", axis: [0, 0, -1], origin: [0, 0, 0], declaredRange: [0, 0.3], range: [0, 0.3],
    parent: null, verified: true, hits: [] },
  { name: "rig_arm", type: "hinge", axis: [-1, 0, 0], origin: [0, 0.6, 0], declaredRange: [-15, 20], range: [-15, 6],
    parent: "rig_frame", verified: true,
    hits: [{ with: "rig_block", from: 6, to: 20, peakPct: 6.5, at: 20 }] },
  { name: "rig_block", type: "slide", axis: [0, 0, 1], origin: [0, 0, 0], declaredRange: [-0.1, 0.15],
    range: [-0.1, 0.15], parent: "rig_frame", verified: false, hits: [] },
  wheel("01", -0.374, 0.0035), wheel("02", -0.374, -0.929), wheel("03", 0.374, 0.0035), wheel("04", 0.374, -0.9285),
];

type Hook = { partMatrix: (name: string) => number[] | null };
/** Where each part's node stands at rest: the centre of its box. */
const centres = new Map<string, [number, number, number]>();
const model = (boxes: Box[]) => { for (const b of boxes) centres.set(b.name, b.at); return boxesGlb(boxes); };
/** Where a rest-pose point of a part is now, in the glTF scene frame. */
async function placed(page: Page, part: string, p: [number, number, number]) {
  const m = await page.evaluate(name => (window as unknown as { __assetStudioJoints?: Hook }).__assetStudioJoints?.partMatrix(name) ?? null, part);
  expect(m, part + " loaded").not.toBeNull();
  const q = centres.get(part)!.map((c, i) => p[i] - c);
  return [0, 1, 2].map(i => m![i] * q[0] + m![4 + i] * q[1] + m![8 + i] * q[2] + m![12 + i]);
}
const expectNear = (actual: number[], expected: number[]) =>
  expected.forEach((v, i) => expect(actual[i]).toBeCloseTo(v, 4));
const slider = (page: Page, part: string) => page.locator(`.joint[data-joint="${part}"] input[type=range]`);

test("试动面板按关节摆放部件，父链联动，碰撞区间标红", async ({ page }) => {
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [
    { id: "rig", name: "rig.glb", source: "local", category: "scene_prop" },
  ] } }));
  await page.route("**/__studio/api/assets/rig/file", r => r.fulfill({ body: model(rig), contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/rig/history", r => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/assets/rig/joints", r => r.fulfill({ json: { joints: rigJoints, status: "partial" } }));
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();

  const panel = page.getByRole("region", { name: "试动" });
  await expect(panel).toBeVisible();
  await expect(panel.locator(".joint")).toHaveCount(7); // fixed parts get no row
  await expect(panel.locator('.joint[data-joint="rig_block"]')).toContainText("未校验");
  await expect.poll(() => page.evaluate(() => !!(window as unknown as { __assetStudioJoints?: Hook })
    .__assetStudioJoints?.partMatrix("rig_arm"))).toBe(true);

  const tip: [number, number, number] = [0, 0.6, 1.15];
  expectNear(await placed(page, "rig_arm", tip), tip);

  // The frame slides back 20 cm: everything parented to it follows.
  await slider(page, "rig_frame").fill("0.2");
  // The number field shows the value with its unit beside it.
  const frameValue = panel.getByRole("textbox", { name: "frame 的数值" });
  await expect(frameValue).toHaveValue("20.0");
  await expect(frameValue.locator("xpath=following-sibling::*[1]")).toHaveText("cm");
  expectNear(await placed(page, "rig_arm", tip), [0, 0.6, 0.95]);
  // Elevate 10 degrees about -X through (0, 0.6, 0), which has moved back with the frame:
  // the tip 1.15 m ahead rises by 1.15 sin 10 and comes back to 1.15 cos 10.
  await slider(page, "rig_arm").fill("10");
  expectNear(await placed(page, "rig_arm", tip), [0, 0.6 + 1.15 * Math.sin(Math.PI / 18), 1.15 * Math.cos(Math.PI / 18) - 0.2]);
  expectNear(await placed(page, "rig_arm", [0.3, 0.6, 0]), [0.3, 0.6, -0.2]); // on the hinge line
  // Spin a wheel a quarter turn: its top rim point goes forward (+Z) to axle height.
  await slider(page, "rig_wheel_01").fill("90");
  expectNear(await placed(page, "rig_wheel_01", [-0.374, 0.302, 0.0035]), [-0.374, 0.151, 0.0035 + 0.151 - 0.2]);
  await slider(page, "rig_block").fill("0.05");
  expectNear(await placed(page, "rig_block", [0, 0, 0]), [0, 0, 0.05 - 0.2]);

  // A joint takes what is typed once the field is left: every digit of it, with a comma as well as with a point. What is
  // no number, or given up with Escape, changes nothing.
  const armValue = panel.getByRole("textbox", { name: "arm 的数值" });
  const armAt = (degrees: number) => { const a = (degrees * Math.PI) / 180; return [0, 0.6 + 1.15 * Math.sin(a), 1.15 * Math.cos(a) - 0.2]; };
  for (const [typed, key, degrees] of [["7,24", "Enter", 7.24], ["7 up", "Enter", 7.24], ["3", "Escape", 7.24], ["", "Enter", 7.24], ["90", "Enter", 20], ["7.0", "Enter", 7]] as const) {
    await armValue.fill(typed);
    await armValue.press(key);
    expectNear(await placed(page, "rig_arm", tip), armAt(degrees));
    await expect(armValue).toHaveValue(degrees.toFixed(1));
  }
  // A click selects what is there.
  await armValue.click();
  await page.keyboard.type("7.24");
  await page.keyboard.press("Enter");
  expectNear(await placed(page, "rig_arm", tip), armAt(7.24));
  // The whole travel, here 35 degrees, is 240 px of dragging; an arrow key is one step of the slider.
  const grip = (await panel.locator('.joint[data-joint="rig_arm"] .scrub').boundingBox())!;
  await page.mouse.move(grip.x + 5, grip.y + 5);
  await page.mouse.down();
  await page.mouse.move(grip.x + 53, grip.y + 5, { steps: 6 });
  await page.mouse.up();
  await expect(armValue).toHaveValue("14.2");
  expectNear(await placed(page, "rig_arm", tip), armAt(14.2));
  await frameValue.press("ArrowDown");
  expectNear(await placed(page, "rig_frame", [0, 0, 0]), [0, 0, -0.199]);
  await frameValue.press("ArrowUp");

  const armRow = panel.locator('.joint[data-joint="rig_arm"]');
  await expect(armRow).toHaveClass(/is-hit/);
  await expect(armRow).toContainText("撞到 block");

  await slider(page, "rig_arm").fill("4");
  await expect(armRow).not.toHaveClass(/is-hit/);
  await expect(armRow.locator(".joint-hit")).toHaveCount(0);

  // Demo sweeps inside the clear range only, then reset restores the rest pose exactly.
  await panel.getByRole("button", { name: "演示" }).click();
  const seen = new Set<number>();
  for (let i = 0; i < 4; i++) {
    const state = await page.evaluate(() => ({
      value: Number(document.querySelector<HTMLInputElement>('.joint[data-joint="rig_arm"] input[type=range]')!.value),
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
  for (const part of ["rig_arm", "rig_frame", "rig_wheel_01", "rig_block"]) {
    const m = await page.evaluate(name => (window as unknown as { __assetStudioJoints?: Hook }).__assetStudioJoints!.partMatrix(name), part);
    expectNear(m, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...centres.get(part)!, 1]);
  }

  // Posing keeps working with an inspection mode on.
  const views = page.getByRole("radiogroup", { name: "质检视图" });
  if (await views.getByRole("radio", { name: "线框" }).isEnabled()) {
    await views.getByRole("radio", { name: "线框" }).click();
    await slider(page, "rig_arm").fill("12");
    await expect(armRow).toHaveClass(/is-hit/);
    await views.getByRole("radio", { name: "标准" }).click();
    expectNear(await placed(page, "rig_arm", tip), [0, 0.6 + 1.15 * Math.sin(Math.PI / 15), 1.15 * Math.cos(Math.PI / 15)]);
  }
});

/** Put a model and its joints in the daemon, which checks them, and open it alone in the workshop. */
async function openModel(page: Page, name: string, boxes: Box[], joints: Record<string, unknown>, part: string) {
  const headers = { "X-Studio-Client": "workspace" };
  const made = await page.request.post("/__studio/api/assets?name=" + encodeURIComponent(name + ".glb"), { headers, data: model(boxes) });
  expect(made.ok(), await made.text()).toBe(true);
  const { id } = await made.json() as { id: string };
  const checked = await page.request.post(`/__studio/api/assets/${id}/joints`, { headers, data: { joints } });
  expect(checked.ok(), await checked.text()).toBe(true);
  expect((await checked.json()).status).toBe("ready");
  await page.route("**/__studio/api/assets", async r => {
    const real = await (await r.fetch()).json() as { assets: Array<{ id: string }> };
    await r.fulfill({ json: { ...real, assets: real.assets.filter(a => a.id === id) } });
  });
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  const panel = page.getByRole("region", { name: "试动" });
  await expect(panel).toBeVisible({ timeout: 90_000 });
  await expect(panel.locator(".joint")).toHaveCount(Object.keys(joints).length);
  await expect.poll(() => page.evaluate(name => !!(window as unknown as { __assetStudioJoints?: Hook })
    .__assetStudioJoints?.partMatrix(name), part), { timeout: 60_000 }).toBe(true);
  return panel;
}

const rotated = (p: number[], o: number[], axis: "X" | "Y" | "Z", deg: number) => {
  const [c, s] = [Math.cos(deg * Math.PI / 180), Math.sin(deg * Math.PI / 180)];
  const [x, y, z] = [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
  const r = axis === "X" ? [x, y * c - z * s, y * s + z * c]
    : axis === "Y" ? [x * c + z * s, y, -x * s + z * c] : [x * c - y * s, x * s + y * c, z];
  return r.map((v, i) => v + o[i]);
};

test("导入的模型声明关节后可以试动：盖子和门绕自己的轴转，抽屉平移，轮子原地转", async ({ page }) => {
  const panel = await openModel(page, "带盖的箱子和门", [
    { name: "crate_body", size: [0.9, 0.42, 0.5], at: [0, 0.21, 0] },
    { name: "crate_lid", size: [0.9, 0.1, 0.5], at: [0, 0.48, 0] },
    { name: "crate_drawer", size: [0.6, 0.12, 0.1], at: [0, 0.2, 0.31] },
    { name: "gate", size: [0.9, 2, 0.06], at: [1.96, 1, 0] },
    { name: "wheel", size: [0.05, 0.3, 0.3], at: [-1.3, 0.5, 0] },
  ], {
    crate_lid: { type: "hinge", axis: [-1, 0, 0], origin: [0, 0.43, -0.25], range: [0, 110] },
    crate_drawer: { type: "slide", axis: "Z", range: [0, 0.2] },
    gate: { type: "hinge", axis: "Y", origin: [2.41, 0, 0], range: [0, 90] },
    wheel: { type: "spin", axis: "X", origin: [-1.3, 0.5, 0] },
  }, "crate_lid");
  const lid = panel.locator('.joint[data-joint="crate_lid"]');
  await expect(lid).toContainText("铰链");
  await expect(lid).not.toContainText("未校验");
  const hinge = [0, 0.43, -0.25];
  const front: [number, number, number] = [0, 0.43, 0.25];
  expectNear(await placed(page, "crate_lid", front), front);

  // Drag the lid slider from its closed end (0, the left end) about half way.
  const box = (await slider(page, "crate_lid").boundingBox())!;
  await page.mouse.move(box.x + 4, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height / 2, { steps: 12 });
  await page.mouse.up();
  const value = Number(await slider(page, "crate_lid").inputValue());
  expect(value).toBeGreaterThan(40);
  expect(value).toBeLessThan(80);
  // Positive turns about -X through the rear edge: the front edge rises and comes back over the body.
  const moved = await placed(page, "crate_lid", front);
  expectNear(moved, rotated(front, hinge, "X", -value));
  expect(moved[1]).toBeGreaterThan(0.43 + 0.3);
  expectNear(await placed(page, "crate_body", front), front); // stays at rest
  await slider(page, "crate_lid").fill("110");
  await slider(page, "crate_drawer").fill("0.15");
  expectNear(await placed(page, "crate_drawer", [0, 0.2, 0.36]), [0, 0.2, 0.51]);
  // The free edge of the gate comes forward about its post; the wheel turns on the spot.
  await slider(page, "gate").fill("90");
  expectNear(await placed(page, "gate", [1.51, 1.5, 0]), [2.41, 1.5, 0.9]);
  const hub: [number, number, number] = [-1.3, 0.5, 0], rim: [number, number, number] = [-1.3, 0.65, 0];
  await slider(page, "wheel").fill("90");
  expectNear(await placed(page, "wheel", hub), hub);
  expectNear(await placed(page, "wheel", rim), rotated(rim, hub, "X", 90));
  await expect(panel.locator(".joint.is-hit")).toHaveCount(0);
});

test("单图任务的版本列出活动部件、碰撞部件和姿态图", async ({ page }) => {
  const image = readFileSync(join(process.cwd(), "public", "icon.png"));
  const revision = (n: number, joints: unknown) => ({
    revision: n, asset: "rev" + n, triangles: 24000, meshCount: 6, buildSeconds: 41, meanMatch: 95,
    views: Object.fromEntries(["front", "side", "back", "top"].map(view => [view, { match: 95, iou: 93 }])),
    ready: true, stale: false, trusted: ["front", "side"], blockers: [], warnings: [], parts: ["Body", "Lid"],
    review: { available: true, reason: null, shape: 8, surface: 7, clean: 7, defects: [], pass: true, bar: 6 },
    mesh: null, joints,
  });
  const job = {
    id: "job-1", name: "箱子", stage: "modeling", busy: false, elapsedSeconds: 300, remainingSeconds: 420,
    overBudget: false, timeBudget: 720, maxImageCalls: 6, usage: { imageCalls: 2, cacheHits: 0 }, selectedRevision: 2,
    accepted: null, acceptedBelow: [], maxPreviews: 4, downloads: [], waitingFor: null,
    turnaround: { status: "ready", source: "provided", dimensions: { width: 0.6, depth: 0.4, height: 0.5 },
      consistency: { consistent: true, trusted: ["front", "side", "back", "top"], repairs: [] } },
    revisions: [
      revision(1, { ready: true, status: "ready", moving: 1, colliding: [] }),
      revision(2, { ready: false, status: "partial", moving: 3, colliding: ["Lid"] }),
    ],
  };
  await page.route("**/__studio/api/mcp/concepts", r => r.fulfill({ json: { jobs: [job] } }));
  await page.route("**/__studio/api/mcp/concepts/job-1/**", r => r.fulfill({ body: image, contentType: "image/png" }));
  await page.goto("/");
  await page.getByRole("button", { name: /^任务/ }).click();
  const watch = page.getByRole("region", { name: "单图交付检查" });
  const summary = watch.locator("summary", { hasText: "活动部件" });
  await expect(summary).toHaveText("活动部件 · 3 个，Lid 会碰撞，部分未校验");
  await summary.click();
  await expect(watch.getByRole("button", { name: "放大V2 · 活动姿态" })).toBeVisible();
  await expect(watch).toContainText("Agent 不能交付这一版");
  // A colliding declaration blocks the agent, but the user may still accept the revision.
  await expect(watch.getByRole("button", { name: "仍按 V2 交付…" })).toBeVisible();
  await watch.getByRole("button", { name: "V1", exact: true }).click();
  await expect(watch.locator("summary", { hasText: "活动部件" })).toHaveText("活动部件 · 1 个");
});
