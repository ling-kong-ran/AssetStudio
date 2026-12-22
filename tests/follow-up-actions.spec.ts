import { test, type Page } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, serveAgent, SLOW } from "./fixtures/vfxWorkshop";

/* A request that fails, or lacks something, must leave the user able to go on. */

test.setTimeout(300_000); // WebGL is drawn in software here

test("一次会话查询失败只提示一次，任务照常跟到完成", async ({ page }) => {
  const agent = await serveAgent(page);
  let broken = 0;
  await page.route("**/__studio/api/production/agent-cli/turns/turn-test", (r) => {
    if (broken >= 2) return r.fallback();
    broken += 1;
    return r.fulfill({ status: 500, json: { detail: "磁盘忙" } });
  });
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await composer(page).fill("调亮外圈层次");
  await composer(page).press("Enter");
  await expect.poll(() => agent.asked.length).toBe(1);
  await expect(page.getByText("磁盘忙").first()).toBeVisible();
  await expect.poll(() => broken).toBe(2);
  await expect(page.locator(".wa-session")).toContainText("执行中");
  agent.finish("completed");
  await expect(page.locator(".wa-session")).toContainText("已完成", { timeout: SLOW });
});

test("批注没有保存成功时，写好的文字留在输入框里", async ({ page }) => {
  let refuse = true;
  await page.route(/\/__studio\/api\/notes(\?.*)?$/, (r) => {
    if (r.request().method() !== "POST") return r.fulfill({ json: { ok: true, notes: [] } });
    if (refuse) return r.fulfill({ status: 500, json: { detail: "批注写入失败" } });
    const body = r.request().postDataJSON();
    return r.fulfill({ json: { ok: true, note: { id: "n1", status: "open", createdAt: 1, updatedAt: 1, steps: [], ...body } } });
  });
  await openWorkshop(page);
  await openDesign(page, "lasting_aura", "测试篝火");
  await page.getByRole("button", { name: /批注/ }).first().click();
  const comment = page.getByRole("textbox", { name: "逐帧修改留言" });
  await comment.fill("火苗再高一些");
  const add = page.locator(".fnd-composer, .fnd-form, .fnd").getByRole("button", { name: /添加|提交|保存/ }).first();
  await add.click();
  await expect(page.getByText("批注写入失败").first()).toBeVisible();
  await expect(comment).toHaveValue("火苗再高一些");
  refuse = false;
  await add.click();
  await expect(comment).toHaveValue("");
});

/** Three joints with a colon in their names and no rig map: a clip as it comes out of another program. The library keeps
 *  one asset per content, so the name is part of the file. */
function unmappedClip(name: string): Buffer {
  const values = Buffer.from(new Float32Array([0, 0.5, 1, 0, 0, 0, 1, 0, 0.1, 0, 0.995, 0, 0, 0, 1]).buffer);
  const json = {
    asset: { version: "2.0" }, scene: 0, scenes: [{ nodes: [0] }],
    nodes: [{ name: "rig:Root", children: [1] }, { name: "rig:Pelvis", translation: [0, 1, 0], children: [2] }, { name: "rig:Chest", translation: [0, 0.4, 0] }],
    buffers: [{ byteLength: values.length }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 12 }, { buffer: 0, byteOffset: 12, byteLength: 48 }],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: "SCALAR", min: [0], max: [1] },
      { bufferView: 1, componentType: 5126, count: 3, type: "VEC4" },
    ],
    animations: [{ name, samplers: [{ input: 0, output: 1 }], channels: [{ sampler: 0, target: { node: 2, path: "rotation" } }] }],
  };
  let text = Buffer.from(JSON.stringify(json));
  text = Buffer.concat([text, Buffer.alloc((4 - (text.length % 4)) % 4, 0x20)]);
  const head = Buffer.alloc(12), a = Buffer.alloc(8), b = Buffer.alloc(8);
  head.write("glTF"); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + text.length + values.length, 8);
  a.writeUInt32LE(text.length, 0); a.write("JSON", 4);
  b.writeUInt32LE(values.length, 0); b.write("BIN\0", 4);
  return Buffer.concat([head, a, text, b, values]);
}

async function addClip(page: Page, name: string) {
  const base64 = unmappedClip(name).toString("base64");
  const answer = await page.evaluate(async ([data, file]) => {
    const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    const res = await fetch(`/__studio/api/assets?name=${file}&category=motion_clip`, {
      method: "POST", body: bytes, headers: { "X-Studio-Client": "workspace", "Content-Type": "application/octet-stream" },
    });
    return { status: res.status, text: await res.text() };
  }, [base64, name + ".glb"] as const);
  expect(answer.status, answer.text).toBe(200);
  return JSON.parse(answer.text) as { id: string };
}

test("没有骨骼映射的动作能打开、先要求映射，审核时说明用的是哪个人偶", async ({ page }, info) => {
  const runs: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/workflow/runs", (r) => {
    if (r.request().method() !== "POST") return r.fallback();
    runs.push(r.request().postDataJSON());
    return r.fulfill({ status: 422, json: { detail: "测试到此为止" } });
  });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "动作工坊", exact: true })).toBeVisible({ timeout: SLOW });
  const name = "bob_" + Date.now().toString(36);
  const clip = await addClip(page, name);
  await page.reload();
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await page.getByText(name).first().click({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "审核后导出" })).toBeVisible({ timeout: SLOW });
  // The stage says what is missing and leads there. The asset's internal number is of no use to anyone.
  await expect(page.getByText("这段动作还没有骨骼映射", { exact: true })).toBeVisible({ timeout: SLOW });
  await expect(page.getByText(clip.id)).toHaveCount(0);
  await page.screenshot({ path: info.outputPath("stage.png") });
  await page.getByRole("button", { name: "设置骨骼映射" }).click();
  await expect(page.getByText(/所以不能套到角色上/)).toBeVisible({ timeout: SLOW });
  await page.screenshot({ path: info.outputPath("motion.png") });
  await page.getByRole("button", { name: "审核后导出" }).click();
  await expect.poll(() => runs.length).toBe(1);
  const input = (runs[0].input ?? runs[0]) as Record<string, unknown>;
  expect(input.motionId).toBe(clip.id);
  expect(["female", "male"]).toContain(input.mannequin);
  expect(input.modelId ?? null).toBeNull();
  await expect(page.getByText("测试到此为止").first()).toBeVisible();
});
