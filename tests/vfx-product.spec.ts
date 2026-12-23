import { test } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, serveRuns, SLOW } from "./fixtures/vfxWorkshop";

// The input box under the preview (WorkshopComposer) starts a workflow either way: the one that changes the attached
// effect, or, with nothing attached ("新建"), the one that makes a new effect.

test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => {
  test.setTimeout(240_000); // the live preview is slow to draw without a GPU
  page.setDefaultTimeout(120_000);
});

test("修改特效：在工坊里跟着运行，完成后给出结果，输入框马上能再写", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const runs = await serveRuns(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  const send = page.getByRole("button", { name: "交给 Agent" });
  await expect(send).toBeDisabled();
  const prompt = "调亮外圈层次，保持当前节奏";
  await composer(page).fill(prompt);
  await expect(send).toBeEnabled();
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  expect(runs.started[0]).toMatchObject({ workflow: "vfx.edit", title: prompt, input: { prompt, context: { itemName: "测试护盾" } } });
  await expect(page.getByRole("list", { name: "工作流进度" })).toBeVisible({ timeout: SLOW });
  // The run goes on by itself: the box is free for the next request.
  await expect(composer(page)).toBeEnabled();
  await expect(composer(page)).toHaveValue("");
  runs.finish({ digest: { passed: true, itemId: "x", resultId: "x", summary: "外圈已调亮", notices: ["外圈已调亮"] } });
  await expect(page.locator(".wa-composer")).toContainText("外圈已调亮", { timeout: SLOW });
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

test("选中特效时请求按修改发送，解除关联后按全新创建发送", async ({ page }) => {
  // Two requests in one test: more than the default limit allows on a busy machine.
  test.slow();
  const runs = await serveRuns(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();

  // The bar is tied to the selected effect: the request names it and its frame.
  const tie = page.locator(".wa-composer-tag").filter({ hasText: "测试护盾" });
  await expect(tie).toBeVisible();
  await composer(page).fill("改为冰霜蓝白配色");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(1);
  expect(runs.started[0].workflow).toBe("vfx.edit");
  expect(runs.started[0].input.context).toMatchObject({ itemName: "测试护盾" });
  expect(runs.started[0].input.context).toHaveProperty("itemId");

  // Untie it: the same bar now starts a new VFX workflow run and leaves the selected effect alone.
  await page.getByRole("button", { name: "解除关联，改为全新创建" }).click();
  await expect(page.getByRole("button", { name: "新建", exact: true })).toBeVisible();
  await composer(page).fill("青色传送门，循环");
  await composer(page).press("Enter");
  await expect.poll(() => runs.started.length).toBe(2);
  expect(runs.started[1]).toEqual({ workflow: "vfx.standard", title: "青色传送门，循环", input: { prompt: "青色传送门，循环", attachments: [] } });
});

test("只放参考视频不写字也能开始：附件显示封面和时长，后台拆出各时刻", async ({ page }) => {
  await openWorkshop(page);
  await expect(composer(page)).toHaveAttribute("placeholder", /视频/);
  await page.locator(".wa-composer input[type=file]").setInputFiles("tests/fixtures/clip.webm");
  const chip = page.locator(".wa-attach-chip");
  await expect(chip).toContainText("clip.webm");
  await expect(chip).toContainText("1.5 秒");
  await expect(chip.locator("img")).toHaveAttribute("src", /^data:image\/png/);
  await page.screenshot({ path: "test-results/video-entry.png" });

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
