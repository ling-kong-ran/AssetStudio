import { expect, test, type Page } from "@playwright/test";

// Automatic rigging in the model workshop: joints are proposed, checked and moved on the model, and only what the
// user confirmed is sent to be bound.
test.use({ locale: "zh-CN" });
test.describe.configure({ timeout: 120_000 });

/** A closed box, 1 x 2 x 0.5 m, standing on the ground: its middle (0, 1, 0) is the middle of the picture. */
function boxGlb(extra: Record<string, unknown> = {}) {
  const corners = [0, 1, 2, 3, 4, 5, 6, 7].map(i => [i & 1 ? 0.5 : -0.5, i & 2 ? 2 : 0, i & 4 ? 0.25 : -0.25]);
  const quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
  const position = new Float32Array(corners.flat());
  const index = new Uint16Array(quads.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]));
  const bin = Buffer.concat([Buffer.from(position.buffer), Buffer.from(index.buffer)]);
  const json = Buffer.from(JSON.stringify({
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }], nodes: [{ name: "body", mesh: 0 }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 8, type: "VEC3", min: [-0.5, 0, -0.25], max: [0.5, 2, 0.25] },
      { bufferView: 1, componentType: 5123, count: 36, type: "SCALAR" },
    ],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 96 }, { buffer: 0, byteOffset: 96, byteLength: 72 }],
    buffers: [{ byteLength: bin.length }],
    ...extra,
  }));
  const text = Buffer.concat([json, Buffer.alloc((4 - (json.length % 4)) % 4, 32)]);
  const word = (...values: number[]) => Buffer.from(new Uint32Array(values).buffer);
  return Buffer.concat([
    word(0x46546c67, 2, 28 + text.length + bin.length), word(text.length, 0x4e4f534a), text, word(bin.length, 0x004e4942), bin,
  ]);
}

const proposal = (front: string) => ({
  assetId: "hero", front, height: 2,
  joints: { hips: [0, 0.4, 0], left_lower_arm: [0, 1, 0], right_lower_arm: [-0.4, 1.7, 0] },
  parents: { hips: null, left_lower_arm: "hips", right_lower_arm: "hips" },
  sources: { hips: "estimated", left_lower_arm: "measured", right_lower_arm: "mirrored" },
  warnings: ["脖子按比例估计"],
  availableStandards: ["mixamo", "unity"],
});

async function open(page: Page, body: Buffer) {
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [
    { id: "hero", name: "hero.glb", source: "local", category: "rigged_char" },
  ] } }));
  await page.route("**/__studio/api/assets/hero/file", r => r.fulfill({ body, contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/hero/history", r => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/assets/hero/joints", r => r.fulfill({ json: { joints: [] } }));
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".parts .row")).toHaveCount(1, { timeout: 30_000 });
}
const section = (page: Page) => page.locator('[data-section="autorig"]');
const row = (page: Page, name: string) => section(page).getByRole("listbox", { name: "关节" }).getByRole("option", { name });

test("识别关节后可在模型上点选拖动，确认骨架标准才绑定", async ({ page }) => {
  const asked: unknown[] = [];
  const bound: Array<{ joints: Record<string, number[]>; skeletonStandard: string; front: string }> = [];
  await page.route("**/__studio/api/production/rig/propose/hero", r => {
    const body = r.request().postDataJSON();
    asked.push(body);
    return r.fulfill({ json: proposal(body.front) });
  });
  await page.route("**/__studio/api/production/rig/bind/hero", r => {
    bound.push(r.request().postDataJSON());
    return r.fulfill({ json: { jobId: "job1" } });
  });
  await page.route("**/__studio/api/production/jobs/job1", r => r.fulfill({ json: {
    status: "succeeded", asset: { id: "hero", name: "hero_rigged.glb", source: "local", warnings: ["碰撞体不会跟随骨骼"] },
  } }));
  await open(page, boxGlb());
  await section(page).locator(".section-toggle").click();
  await section(page).getByRole("button", { name: "识别关节" }).click();
  await expect(section(page).getByRole("listbox", { name: "关节" }).getByRole("option")).toHaveCount(3);
  expect(asked).toEqual([{ front: "+Z" }]);
  await expect(section(page)).toContainText("脖子按比例估计");
  await expect(row(page, "骨盆")).toContainText("估计");
  await expect(row(page, "右肘")).toContainText("镜像");

  // The marker in the middle of the picture is the left elbow: click it, then drag it.
  await page.waitForTimeout(500);
  const canvas = (await page.locator(".model-viewer canvas").boundingBox())!;
  const [cx, cy] = [canvas.x + canvas.width / 2, canvas.y + canvas.height / 2];
  await page.mouse.click(cx, cy);
  await expect(row(page, "左肘")).toHaveAttribute("aria-selected", "true");
  await page.waitForTimeout(300);
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 30, cy - 20, { steps: 4 });
  await page.mouse.move(cx + 60, cy - 40, { steps: 4 });
  await page.mouse.up();
  await expect(row(page, "左肘")).toContainText("手动");
  await expect(row(page, "右肘")).toContainText("手动");
  await expect(row(page, "骨盆")).toContainText("估计");

  const bind = section(page).getByRole("button", { name: "绑定骨骼" });
  await expect(bind).toBeDisabled();
  await section(page).getByLabel("骨架标准").selectOption("mixamo");
  await bind.click();
  await expect(page.locator(".app-toast")).toContainText("自动绑骨完成 · 碰撞体不会跟随骨骼", { timeout: 15_000 });
  expect(bound).toHaveLength(1);
  const { joints, skeletonStandard, front } = bound[0];
  expect([skeletonStandard, front]).toEqual(["mixamo", "+Z"]);
  expect(joints.hips).toEqual([0, 0.4, 0]);
  expect(joints.left_lower_arm[0]).toBeGreaterThan(0.05);
  expect(joints.left_lower_arm[1]).toBeGreaterThan(1.02);
  // The other side follows, mirrored about the hips.
  expect(joints.right_lower_arm[0]).toBeCloseTo(-joints.left_lower_arm[0], 6);
  expect(joints.right_lower_arm.slice(1)).toEqual(joints.left_lower_arm.slice(1));
});

test("换正面方向会作废已识别的关节，识别失败时显示原因", async ({ page }) => {
  let refuse = false;
  await page.route("**/__studio/api/production/rig/propose/hero", r => refuse
    ? r.fulfill({ status: 422, json: { detail: "看不出人形", code: "RIG_NOT_HUMANOID" } })
    : r.fulfill({ json: proposal(r.request().postDataJSON().front) }));
  await open(page, boxGlb());
  await section(page).locator(".section-toggle").click();
  await section(page).getByRole("button", { name: "识别关节" }).click();
  await expect(section(page).getByRole("listbox", { name: "关节" }).getByRole("option")).toHaveCount(3);
  await section(page).getByLabel("模型正面").selectOption("-X");
  await expect(section(page).getByRole("listbox", { name: "关节" }).getByRole("option")).toHaveCount(0);
  refuse = true;
  await section(page).getByRole("button", { name: "识别关节" }).click();
  await expect(page.locator(".app-toast")).toContainText("看不出人形");
  await expect(section(page).getByRole("listbox", { name: "关节" }).getByRole("option")).toHaveCount(0);
});

test("已有骨架的模型不显示自动绑骨", async ({ page }) => {
  await open(page, boxGlb({
    scenes: [{ nodes: [0, 1] }], nodes: [{ name: "body", mesh: 0, skin: 0 }, { name: "Hips" }], skins: [{ joints: [1] }],
    // The skin has to be in use for the viewer to count its bones.
    meshes: [{ primitives: [{ attributes: { POSITION: 0, JOINTS_0: 2, WEIGHTS_0: 3 }, indices: 1 }] }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 8, type: "VEC3", min: [-0.5, 0, -0.25], max: [0.5, 2, 0.25] },
      { bufferView: 1, componentType: 5123, count: 36, type: "SCALAR" },
      { componentType: 5121, count: 8, type: "VEC4" },
      { componentType: 5126, count: 8, type: "VEC4" },
    ],
  }));
  await expect(section(page)).toHaveCount(0);
});
