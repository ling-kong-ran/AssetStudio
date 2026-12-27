import { test, type Page } from "@playwright/test";
import { unmappedClip } from "./fixtures/motionClip";
import { expect, openDesign, openWorkshop, SLOW } from "./fixtures/vfxWorkshop";
import { forget, library } from "./motion-stage";

/* A request that fails, or lacks something, must leave the user able to go on. */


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

test("没有骨骼映射的动作能打开、先要求映射，审核时说明用的是哪个人偶", async ({ page }) => {
  const runs: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/workflow/runs", (r) => {
    if (r.request().method() !== "POST") return r.fallback();
    runs.push(r.request().postDataJSON());
    return r.fulfill({ status: 422, json: { detail: "测试到此为止" } });
  });
  await page.goto("/");
  await expect(page.getByRole("button", { name: "动作工坊", exact: true })).toBeVisible({ timeout: SLOW });
  const before = await library(page), name = "bob_" + Date.now().toString(36);
  const clip = await addClip(page, name);
  await page.reload();
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
  await page.getByText(name).first().click({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "审核后导出" })).toBeVisible({ timeout: SLOW });
  // The stage says what is missing and leads there. The asset's internal number is of no use to anyone.
  await expect(page.getByText("这段动作还没有骨骼映射", { exact: true })).toBeVisible({ timeout: SLOW });
  await expect(page.getByText(clip.id)).toHaveCount(0);
  await page.getByRole("button", { name: "设置骨骼映射" }).click();
  await expect(page.getByText(/所以不能套到角色上/)).toBeVisible({ timeout: SLOW });
  await page.getByRole("button", { name: "审核后导出" }).click();
  await expect.poll(() => runs.length).toBe(1);
  expect(runs[0]).toEqual({ workflow: "motion.standard", input: { deliver: { assetId: clip.id, mannequin: expect.stringMatching(/^(fe)?male$/) } } });
  await expect(page.getByText("测试到此为止").first()).toBeVisible();
  await forget(page, before);
});
