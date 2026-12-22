import { expect, test } from "@playwright/test";

test("MCP 直播条关掉后不再自己弹出，可在 MCP 中心重新打开", async ({ page }) => {
  test.slow();
  let seq = 1;
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  // An agent that is always busy: every poll reports a call in progress.
  await page.route("**/__studio/api/mcp/live?*", (r) => r.fulfill({ json: {
    ok: true, seq: ++seq, totalCalls: seq, newEvents: [], recent: [], broadcast: null, pendingReview: null,
    active: [{ id: "a", tool: "model_3d", action: "task_status", label: "查看进度", source: "local", clientIp: "127.0.0.1" }],
  } }));
  await page.goto("/");
  const bar = page.getByRole("status", { name: "MCP 实时交互直播" });
  await expect(bar).toBeVisible();
  await bar.getByRole("button", { name: "关闭 MCP 直播条" }).click();
  await expect(bar).toBeHidden();
  const closedAt = seq;
  // Several more polls, however slowly this machine draws the page.
  await expect.poll(() => seq, { timeout: 30_000 }).toBeGreaterThan(closedAt + 3);
  await expect(bar).toBeHidden();

  await page.reload();
  const reloadedAt = seq;
  await expect.poll(() => seq, { timeout: 30_000 }).toBeGreaterThan(reloadedAt + 2);
  await expect(bar).toBeHidden();

  await page.evaluate(() => localStorage.setItem("asset-studio.mcp-live-bar", "on"));
  await page.reload();
  await bar.getByRole("button", { name: "MCP 中心" }).click();
  const row = page.locator(".sw-row", { hasText: "实时直播条" });
  await expect(row.getByRole("checkbox")).toBeChecked();
  await row.locator("label.check-row").click();
  await expect(bar).toBeHidden();
  await row.locator("label.check-row").click();
  await expect(bar).toBeVisible();
});

test("供应商窗口收在左下角，点击才展开", async ({ page }, info) => {
  await page.addInitScript(() => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    const listeners = new Set<(list: unknown[]) => void>();
    const opened: string[] = [];
    Object.assign(window, {
      __dock: { opened, emit: (list: unknown[]) => listeners.forEach((fn) => fn(list)) },
      assetStudio: {
        openProvider: async (kind: string) => { opened.push(kind); },
        onAsset: () => () => {},
        providerWindows: {
          getState: async () => [{ provider: "tripo", name: "Tripo Studio", visible: false, stage: "generating", message: "正在生成", percent: 40 }],
          onChange: (fn: (list: unknown[]) => void) => { listeners.add(fn); return () => listeners.delete(fn); },
        },
      },
    });
  });
  const emit = (state: Record<string, unknown>) => page.evaluate((s) => {
    (window as unknown as { __dock: { emit(list: unknown[]): void } }).__dock.emit([{ provider: "tripo", name: "Tripo Studio", percent: null, message: null, stage: null, visible: false, ...s }]);
  }, state);
  await page.goto("/");
  const dock = page.getByRole("group", { name: "在线建模网站" });
  const item = dock.getByRole("button");
  await expect(item).toHaveAccessibleName("Tripo Studio · 正在生成");
  const box = (await item.boundingBox())!, size = page.viewportSize()!;
  expect(box.x).toBeLessThan(60);
  expect(box.y).toBeGreaterThan(size.height * 0.7);
  await page.screenshot({ path: info.outputPath("dock.png") });

  await emit({ stage: "awaiting_auth", message: "请登录" });
  await expect(item).toHaveClass(/is-attention/);
  await item.hover();
  await page.screenshot({ path: info.outputPath("dock-attention.png") });
  await item.click();
  expect(await page.evaluate(() => (window as unknown as { __dock: { opened: string[] } }).__dock.opened)).toEqual(["tripo"]);
  await emit({ visible: true });
  await expect(dock).toBeHidden();
  await emit({});
  await expect(item).toHaveAccessibleName("Tripo Studio 已收起，点击展开");
});
