import { test } from "@playwright/test";
import { composer, expect, openDesign, openWorkshop, serveAgent, SLOW } from "./fixtures/vfxWorkshop";

// The agent bar under the preview (src/App.tsx, WorkshopComposer in src/WorkshopAgent.tsx) routes requests by target:
// - When an existing effect is selected (attached), it starts a coding-agent turn (/production/agent-cli/turn).
// - When nothing is selected or detached ("新建"), it starts a durable VFX workflow run (/workflow/runs).

test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => {
  test.setTimeout(240_000); // the live preview is slow to draw without a GPU
  page.setDefaultTimeout(120_000);
});

test("交给 Agent：会话显示进度，完成后给出结果，输入框清空", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const agent = await serveAgent(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  const send = page.getByRole("button", { name: "交给 Agent" });
  await expect(send).toBeDisabled();
  const prompt = "调亮外圈层次，保持当前节奏";
  await composer(page).fill(prompt);
  await expect(send).toBeEnabled();
  await composer(page).press("Enter");
  await expect.poll(() => agent.asked.length).toBe(1);
  expect(agent.asked[0]).toMatchObject({ scope: "vfx", prompt, context: { itemName: "测试护盾" } });
  const session = page.locator(".wa-session");
  await expect(session).toContainText("测试 Agent");
  await expect(session).toContainText("执行中");
  await expect(page.getByRole("button", { name: "执行中…" })).toBeDisabled();
  await expect(composer(page)).toBeDisabled();
  agent.finish("completed");
  await expect(session).toContainText("已完成", { timeout: SLOW });
  await expect(page.getByText("已放入场景：青色传送门").first()).toBeVisible();
  await expect(composer(page)).toBeEnabled();
  await expect(composer(page)).toHaveValue("");
  await expect(session.getByRole("button", { name: "重试" })).toBeVisible();
  await session.getByRole("button", { name: "关闭" }).click();
  await expect(session).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("本地 Agent 失败时说明原因并给出重试", async ({ page }) => {
  const agent = await serveAgent(page);
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();
  await composer(page).fill("提高外圈亮度");
  await composer(page).press("Enter");
  await expect.poll(() => agent.asked.length).toBe(1);
  agent.finish("failed");
  const session = page.locator(".wa-session");
  await expect(session).toContainText("执行失败", { timeout: SLOW });
  await expect(page.getByText("测试 Agent 没有响应").first()).toBeVisible();
  await expect(session.getByRole("button", { name: "重试" })).toBeVisible();
  await expect(composer(page)).toBeEnabled();
});

test("选中特效时请求按修改发送，解除关联后按全新创建发送", async ({ page }) => {
  // Two requests in one test: more than the default limit allows on a busy machine.
  test.slow();
  const agent = await serveAgent(page);
  const runs: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/workflow/runs", async (route) => {
    if (route.request().method() === "POST") {
      const body = route.request().postDataJSON() as Record<string, unknown>;
      runs.push(body);
      return route.fulfill({
        json: {
          run: {
            id: "run-vfx-new",
            domain: "vfx",
            title: "青色传送门，循环",
            status: "running",
            createdAt: 1,
            updatedAt: 1,
            steps: [],
            events: [],
          },
        },
      });
    }
    return route.fallback();
  });
  await openWorkshop(page);
  await openDesign(page, "shield", "测试护盾");
  await expect(page.getByRole("button", { name: "选中轨道 测试护盾", exact: true })).toBeVisible();

  // The bar is tied to the selected effect: the request names it and its frame.
  const tie = page.locator(".wa-composer-tag").filter({ hasText: "测试护盾" });
  await expect(tie).toBeVisible();
  await composer(page).fill("改为冰霜蓝白配色");
  await composer(page).press("Enter");
  await expect.poll(() => agent.asked.length).toBe(1);
  expect(agent.asked[0].context).toMatchObject({ itemName: "测试护盾" });
  expect(agent.asked[0].context).toHaveProperty("itemId");
  expect(agent.asked[0].context).not.toHaveProperty("createNew");
  agent.finish("completed");
  await expect(page.locator(".wa-session")).toContainText("已完成", { timeout: SLOW });

  // Untie it: the same bar now starts a new VFX workflow run and leaves the selected effect alone.
  await page.getByRole("button", { name: "解除关联，改为全新创建" }).click();
  await expect(page.getByRole("button", { name: "新建", exact: true })).toBeVisible();
  await composer(page).fill("青色传送门，循环");
  await composer(page).press("Enter");
  await expect.poll(() => runs.length).toBe(1);
  expect(runs[0]).toMatchObject({ workflow: "vfx.standard", input: { prompt: "青色传送门，循环" } });
  expect(agent.asked).toHaveLength(1);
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
