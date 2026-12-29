import { createHash } from "node:crypto";
import { expect, test } from "@playwright/test";
import { boxesGlb, PARTS } from "./fixtures/touchupGlb";
import { Fake, openWith, STANDARD } from "./fixtures/workflows";

test("局部预览按节点绑定，修改前与高亮状态不可保存，调整时撤回旧预览", async ({ page }) => {
  const asset = { id: "work", name: "Block.glb", source: "local", category: "scene_prop", createdAt: 1 };
  const file = boxesGlb(PARTS, 64);
  const sha256 = createHash("sha256").update(file).digest("hex");
  const root = "**/__studio/api/production/materials";
  const surfaces = [0, 1].map(node => ({
    node, primitive: 0, nodeName: "copy", material: 0, materialName: "shared", textures: [], variantMaterials: [],
    factors: { baseColorFactor: [.3, .3, .5, 1], metallicFactor: .4, roughnessFactor: .8, alphaMode: "OPAQUE", alphaCutoff: .5 },
  }));
  await page.route("**/__studio/api/assets", r => r.fulfill({ json: { assets: [asset] } }));
  await page.route("**/__studio/api/assets/work/history", r => r.fulfill({ json: { revisions: [] } }));
  await page.route("**/__studio/api/assets/work/masters", r => r.fulfill({ json: { available: false } }));
  await page.route("**/__studio/api/assets/work/file*", r => r.fulfill({ contentType: "model/gltf-binary", body: file }));
  await page.route(root, r => r.fulfill({ json: { items: [], skipped: 0 } }));
  const versions = ["v1", "v2"].map((id, idx) => ({
    id, name: "Finish " + id, createdAt: idx, side: 256, files: { baseColorTexture: id, blend: id },
    prompt: "task " + id, images: [], graph: {
      nodes: [{ id: "paint", type: "ShaderNodeValToRGB", location: [40, 90], inputs: [["Fac", .5]],
        ramp: [[0, [0, 0, 0, .15]], [1, [1, 1, 1, .96]]] }],
      links: [], outputs: { baseColorTexture: ["paint", 0] },
    }, parent: idx ? "v1" : null, seconds: .3,
    sources: [], surface: null, baked: ["baseColorTexture"], reused: [], openedSnapshot: !!idx,
  }));
  const sourceHistory = [{ editId: "r", version: versions[1], slots: ["baseColorTexture"], surfaces: [surfaces[1]] }];
  await page.route(root + "/models/work", r => r.fulfill({ json: { sha256, surfaces, sourceHistory } }));
  for (const item of versions) {
    await page.route(root + "/versions/" + item.id, r => r.fulfill({ json: item }));
    await page.route(root + "/versions/" + item.id + "/baseColorTexture", r => r.fulfill({ contentType: "image/png",
      body: Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=", "base64") }));
  }
  const requests: unknown[] = [];
  await page.route(root + "/preview?*", r => {
    requests.push(r.request().postDataJSON());
    return r.fulfill({ json: { id: "draft", affected: [surfaces[1]], snapshot: null,
      seconds: .2, warnings: ["没有已关联的工程"] } });
  });
  await page.route(root + "/edits/draft/glb", r => r.fulfill({ contentType: "model/gltf-binary", body: file }));
  await openWith(page, new Fake(STANDARD), "3D 模型");
  const launch = page.locator("button.mc-launch");
  await expect(launch).toBeVisible();
  await launch.click();
  const dialog = page.getByRole("dialog", { name: "材质中心" });
  const button = (name: string) => dialog.getByRole("button", { name, exact: true });
  await dialog.getByLabel("目标表面").selectOption("1/0");
  await expect(button("仅此表面")).toHaveAttribute("aria-pressed", "true");
  await expect(button("生成预览")).toBeDisabled();
  await dialog.getByRole("slider").first().press("ArrowLeft");
  await button("生成预览").click();
  const save = button("另存模型副本");
  await expect(save).toBeEnabled();
  await expect(dialog.getByText("没有已关联的工程")).toBeInViewport();
  await expect(save).toBeInViewport();
  expect(requests).toHaveLength(1);
  expect(requests[0]).toMatchObject({ surface: { assetId: "work", sha256, node: 1, primitive: 0 },
    scope: "instance", snapshot: true, slots: [] });
  await button("修改前").click();
  await expect(save).toBeDisabled();
  await button("本次预览").click();
  await button("高亮范围").click();
  await expect(save).toBeDisabled();
  await button("高亮范围").click();
  await expect(save).toBeEnabled();
  await button("共享 · 2 处").click();
  await expect(save).toHaveCount(0);
  await dialog.getByLabel("透明模式").selectOption("MASK");
  await dialog.getByLabel("镂空阈值").fill("0.45");
  await dialog.getByLabel("镂空阈值").press("Enter");
  await button("生成预览").click();
  await expect(save).toBeEnabled();
  expect(requests[1]).toMatchObject({ scope: "shared", patch: { alphaMode: "MASK", alphaCutoff: .45 } });
  await dialog.getByLabel("目标表面").selectOption("0/0");
  await expect(save).toHaveCount(0);
  await expect(button("生成预览")).toBeDisabled();
  const source = dialog.getByRole("button", { name: /Finish v2/ });
  await expect(source).toHaveCount(0);
  await dialog.getByLabel("目标表面").selectOption("1/0");
  await source.click();
  await expect(dialog.getByLabel("材质要求")).toHaveValue("task v2");
  await expect(button("验收并保存")).toBeEnabled();
  await button("打开上版材质").click();
  await expect(dialog.getByLabel("材质要求")).toHaveValue("task v1");
  await expect(button("打开上版材质")).toHaveCount(0);
  await expect(button("生成预览")).toBeDisabled();
  await dialog.locator(".mc-nodes summary").click();
  await dialog.getByLabel("节点参数").selectOption("paint");
  await dialog.getByLabel("inputs · Fac").fill("0.33");
  await dialog.getByLabel("inputs · Fac").press("Enter");
  await dialog.getByLabel("颜色 1").fill("#ff0000");
  await expect(button("验收并保存")).toHaveCount(0);
  const graph = JSON.parse(await dialog.getByLabel("编辑节点").inputValue());
  expect(graph.nodes[0].inputs[0]).toEqual(["Fac", .33]);
  expect(graph.nodes[0].ramp).toEqual([[0, [1, 0, 0, .15]], [1, [1, 1, 1, .96]]]);
  expect(graph.outputs).toEqual(versions[0].graph.outputs);
});
