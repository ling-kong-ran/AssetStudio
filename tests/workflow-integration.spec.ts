import { expect, test } from "@playwright/test";

test("审批设置从后端读取每个工坊的工作流，首屏只提供 Token 上限", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  await page.goto("/");
  await page.getByRole("button", { name: "设置", exact: true }).click();
  await page.getByRole("button", { name: "审批与通知", exact: true }).click();
  const panel = page.locator('.sw-window[data-pane="approvals"]');
  await expect(panel.getByLabel("Token 上限")).toBeInViewport({ timeout: 20_000 });
  await expect(panel.getByLabel(/^(Tripo|Meshy) 上限$/)).toHaveCount(0);
  for (const name of ["3D 模型 · 3D 建模", "3D 模型 · 修改模型", "动作 · 制作动作", "动作 · 动作体检与导出", "特效 · 制作特效", "音效 · 制作音效", "UI 矢量 · 设计界面", "导演台 · 编排场景"]) {
    await expect(panel.getByLabel(name + " 的审批方式", { exact: true })).toHaveCount(1);
  }
  if (process.env.WF_SHOTS) await page.screenshot({ path: `${process.env.WF_SHOTS}/token-setting.png` });
});

test("真实音效工作流可以在刷新后继续审批并交付所选变体", async ({ page }) => {
  test.setTimeout(120_000);
  await page.goto("/");
  const headers = { "X-Studio-Client": "workspace", "X-Studio-Locale": "zh-CN" };
  const base = "/__studio/api/workflow/runs";
  const start = await page.request.post(base, { headers, data: {
    workflow: "sfx.standard", policy: { mode: "key" },
    input: { soundClass: "impact", material: "flesh", weight: "heavy", variations: 3, seed: 17 },
  } });
  expect(start.ok(), await start.text()).toBeTruthy();
  const { run } = await start.json();
  const path = base + "/" + encodeURIComponent(run.id);
  const read = async () => (await (await page.request.get(path, { headers })).json()).run;
  try {
    await expect.poll(async () => (await read()).status, { timeout: 60_000 }).toBe("waiting_human");
    const [approval] = (await read()).interrupts;
    expect(approval.nodeId).toBe("audition");
    await page.reload();
    await page.getByRole("button", { name: "音效工坊", exact: true }).click();
    const choose = page.getByRole("button", { name: "选这个", exact: true });
    await expect(choose).toHaveCount(3, { timeout: 20_000 });
    await choose.nth(1).click();
    await page.getByRole("button", { name: "选用变体并母带导出" }).click();
    await expect.poll(async () => (await read()).status, { timeout: 30_000 }).toBe("completed");
    const done = await read();
    expect(done.interrupts).toEqual([]);
    expect(done.digest.mastered.sourceAudioId).toBe(approval.items[1].id);
    expect(done.digest.filePath).toBeTruthy();
    expect(done.digest.zipPath).toBeTruthy();
  } finally {
    if (!["completed", "cancelled", "failed"].includes((await read()).status)) {
      await page.request.post(path + "/cancel", { headers, data: {} });
    }
    await page.request.delete(path, { headers });
  }
});
