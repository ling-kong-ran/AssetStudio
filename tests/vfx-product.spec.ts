import { test } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, serveRuns, SLOW } from "./fixtures/vfxWorkshop";

// The input box under the preview (WorkshopComposer) starts a workflow either way: the one that changes the attached
// effect, or, with nothing attached ("新建"), the one that makes a new effect.

test.use({ locale: "zh-CN" });

test("修改特效：在工坊里跟着运行，查询失败两次也照常给出结果；解除关联后按全新创建发送", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const runs = await serveRuns(page);
  let failed = 0;
  await page.route(/\/__studio\/api\/workflow\/runs\/run-test-1$/, (r) =>
    failed < 2 ? (failed++, r.fulfill({ status: 500, json: { detail: "磁盘忙" } })) : r.fallback());
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText(/修改\s*测试护盾/);
  const send = page.getByRole("button", { name: "交给 Agent" });
  await expect(send).toBeDisabled();
  const prompt = "调亮外圈层次，保持当前节奏";
  await composer(page).fill(prompt);
  await expect(send).toBeEnabled();
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  expect(runs.started[0]).toMatchObject({ workflow: "vfx.standard", title: prompt, input: { prompt, context: { itemName: "测试护盾", itemId: expect.any(String) } } });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible({ timeout: SLOW });
  // The run goes on by itself: the box is free for the next request.
  await expect(composer(page)).toBeEnabled();
  await expect(composer(page)).toHaveValue("");
  expect(failed).toBe(2);
  runs.finish({ digest: { passed: true, itemId: "x", resultId: "x", summary: "外圈已调亮", notices: ["外圈已调亮"] } });
  await expect(page.locator(".wa-composer")).toContainText("外圈已调亮", { timeout: SLOW });

  // With the mark taken off, the same bar and the same workflow make a new effect and leave this one alone.
  await page.getByRole("button", { name: "不修改它，改为新建" }).click();
  await expect(page.getByRole("group", { name: "这次要做什么" })).toContainText("新建特效");
  await composer(page).fill("青色传送门，循环");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(2);
  expect(runs.started[1]).toEqual({ workflow: "vfx.standard", title: "青色传送门，循环", input: { prompt: "青色传送门，循环", attachments: [] } });
  expect(errors).toEqual([]);
});

test("修改失败时说明原因并给出重试", async ({ page }) => {
  const runs = await serveRuns(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await composer(page).fill("提高外圈亮度");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  runs.finish({ error: "测试 Agent 没有响应" });
  await expect(page.getByText("测试 Agent 没有响应").first()).toBeVisible({ timeout: SLOW });
  await expect(page.getByRole("button", { name: "重试", exact: true })).toBeEnabled();
  await expect(composer(page)).toBeEnabled();
});

test("只放参考视频不写字也能开始：附件显示封面和时长，后台拆出各时刻", async ({ page }) => {
  await openWorkshop(page);
  await expect(composer(page)).toHaveAttribute("placeholder", /视频/);
  await page.locator(".wa-composer input[type=file]").setInputFiles("tests/fixtures/clip.webm");
  const chip = page.locator(".wa-attach-chip");
  await expect(chip).toContainText("clip.webm");
  await expect(chip).toContainText("1.5 秒");
  await expect(chip.locator("img")).toHaveAttribute("src", /^data:image\/png/);

  const started = page.waitForResponse((r) => r.url().endsWith("/workflow/runs") && r.request().method() === "POST", { timeout: SLOW });
  await page.getByRole("button", { name: "交给 Agent" }).click();
  const reply = await started;
  expect(reply.request().postDataJSON()).toMatchObject({ workflow: "vfx.standard", title: "clip.webm", input: { prompt: "", attachments: [{ kind: "video" }] } });
  expect(reply.status(), await reply.text()).toBe(200);
  await expect(chip).toHaveCount(0);
  const { run } = (await reply.json()) as { run: { id: string } };
  const shown = await page.evaluate(async (id) => {
    const headers = { "X-Studio-Client": "workspace" };
    return (await (await fetch(`/__studio/api/workflow/runs/${id}`, { headers })).json()) as { run?: { inputPicture?: string }; inputPicture?: string };
  }, run.id);
  expect((shown.run ?? shown).inputPicture, "all moments on one sheet").toBeTruthy();
});
