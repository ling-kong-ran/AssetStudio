import { expect, test } from "@playwright/test";

test("审批设置从后端读取每个工坊的工作流，首屏只提供 Token 上限", async ({ page }) => {
  await page.setViewportSize({ width: 1100, height: 720 });
  await page.goto("/");
  await page.getByRole("button", { name: "设置", exact: true }).click();
  await page.getByRole("button", { name: "审批与通知", exact: true }).click();
  const panel = page.locator('.sw-window[data-pane="approvals"]');
  await expect(panel.getByLabel("Token 上限")).toBeInViewport();
  await expect(panel.getByLabel(/^(Tripo|Meshy) 上限$/)).toHaveCount(0);
  for (const name of ["3D 模型 · 3D 建模", "3D 模型 · 修改模型", "动作 · 设计动作", "动作 · 动作体检与导出", "特效 · 制作特效", "音效 · 设计声音", "UI 矢量 · 设计界面", "导演台 · 编排场景"]) {
    await expect(panel.getByLabel(name + " 的审批方式", { exact: true })).toHaveCount(1);
  }
});

test("真实音效工作流可以在刷新后继续试听并把所选的一条存进音效库", async ({ page }) => {
  await page.goto("/");
  const headers = { "X-Studio-Client": "workspace", "X-Studio-Locale": "zh-CN" };
  const base = "/__studio/api/workflow/runs";
  const start = await page.request.post(base, { headers, data: {
    workflow: "sfx.make", policy: { mode: "key" },
    input: {
      prompt: "木盒合上", name: "木盒合上", category: "sfx", takes: 3, seed: 17,
      design: {
        seconds: 0.4, loop: false, loudness: -24, vary: { pitch: 2, gain: 2 },
        layers: [{
          name: "lid", gain: 0,
          source: {
            type: "hits", events: [{ t: 0 }, { t: 0.06, gain: -9 }], strike: 0.6,
            modes: [{ freq: 310, gain: 0, ring: 0.09 }, { freq: 780, gain: -4, ring: 0.05 }], noise: { slope: -4, ring: 0.03, gain: -4 },
          },
        }],
      },
    },
  } });
  expect(start.ok(), await start.text()).toBeTruthy();
  const { run } = await start.json();
  const path = base + "/" + encodeURIComponent(run.id);
  const read = async () => (await (await page.request.get(path, { headers })).json()).run;
  try {
    await expect.poll(async () => (await read()).status).toBe("waiting_human");
    const [approval] = (await read()).interrupts;
    expect(approval.nodeId).toBe("confirm");
    await page.reload();
    await page.getByRole("button", { name: "音效工坊", exact: true }).click();
    const keep = page.getByRole("button", { name: "留下这条", exact: true });
    await expect(keep).toHaveCount(3);
    for (const [n, wanted] of [false, true, false].entries()) {
      if ((await keep.nth(n).getAttribute("aria-pressed")) !== String(wanted)) await keep.nth(n).click();
    }
    await page.getByRole("button", { name: "保留选中的，入库" }).click();
    await expect.poll(async () => (await read()).status).toBe("completed");
    const done = await read();
    expect(done.interrupts).toEqual([]);
    expect(done.digest.audioIds).toHaveLength(1);
    const sound = "/__studio/api/production/sfx/" + done.digest.assetId;
    expect((await (await page.request.get(sound + "/design", { headers })).json()).take).toBe(1);
    expect((await page.request.delete(sound, { headers })).ok()).toBeTruthy();
  } finally {
    if (!["completed", "cancelled", "failed"].includes((await read()).status)) {
      await page.request.post(path + "/cancel", { headers, data: {} });
    }
    await page.request.delete(path, { headers });
  }
});
