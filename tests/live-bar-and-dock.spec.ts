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
  await page.setViewportSize({ width: 723, height: 820 });
  await expect(page.getByRole("contentinfo").getByRole("status", { name: "MCP 实时交互直播" })).toBeVisible();
  expect(await bar.evaluate(el => el.getBoundingClientRect().top)).toBeGreaterThan(780);
  await bar.getByRole("button", { name: "查看 MCP 直播详情" }).click();
  await expect(page.getByRole("dialog", { name: "MCP 实时交互直播" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog", { name: "MCP 实时交互直播" })).toBeHidden();
  await bar.getByRole("button", { name: "关闭 MCP 直播条" }).click();
  await expect(bar).toBeHidden();
  const closedAt = seq;
  // Several more polls, however slowly this machine draws the page.
  await expect.poll(() => seq).toBeGreaterThan(closedAt + 3);
  await expect(bar).toBeHidden();

  await page.reload();
  const reloadedAt = seq;
  await expect.poll(() => seq).toBeGreaterThan(reloadedAt + 2);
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

test("工作流步骤里的 Agent 用别的工坊的工具时，窗口停在用户所在的工坊；AI 助手的操作仍会带过去", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  let seq = 1, events: object[] = [], told = 0;
  const imported = (scope: string) => [{ id: "e" + ++seq, seq, tool: "assets", action: "import_glb", ok: true, mutating: true, scope, assetId: null }];
  await page.route("**/__studio/api/mcp/live?*", (r) => {
    const since = Number(new URL(r.request().url()).searchParams.get("since"));
    if (since >= seq) told++;
    return r.fulfill({ json: { ok: true, seq, totalCalls: seq, newEvents: since < seq ? events : [], recent: [], active: [], broadcast: null, pendingReview: null } });
  });
  await page.goto("/");
  const stage = page.getByRole("button", { name: "场景导演台", exact: true });
  await expect.poll(() => told).toBeGreaterThan(0);
  await stage.click();
  await expect(stage).toHaveAttribute("aria-current", "page");
  events = imported("scene");
  told = 0;
  await expect.poll(() => told).toBeGreaterThan(1);
  await expect(stage).toHaveAttribute("aria-current", "page");
  events = imported("all");
  await expect(page.getByRole("button", { name: "3D 模型", exact: true })).toHaveAttribute("aria-current", "page");
});

test("供应商窗口收在左下角，点击才展开", async ({ page }) => {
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
          getState: async () => [{ provider: "tripo", name: "Tripo", visible: false, working: true }],
          onChange: (fn: (list: unknown[]) => void) => { listeners.add(fn); return () => listeners.delete(fn); },
        },
      },
    });
  });
  const emit = (state: Record<string, unknown>) => page.evaluate((s) => {
    (window as unknown as { __dock: { emit(list: unknown[]): void } }).__dock.emit([{ provider: "tripo", name: "Tripo", visible: false, working: false, ...s }]);
  }, state);
  await page.goto("/");
  const dock = page.getByRole("group", { name: "在线建模网站" });
  const item = dock.getByRole("button");
  await expect(item).toHaveAccessibleName("Agent 正在 Tripo 上操作，点击查看");
  await expect(item).toHaveClass(/is-working/);
  const box = (await item.boundingBox())!, size = page.viewportSize()!;
  expect(box.x).toBeLessThan(60);
  expect(box.y).toBeGreaterThan(size.height * 0.7);

  await item.click();
  expect(await page.evaluate(() => (window as unknown as { __dock: { opened: string[] } }).__dock.opened)).toEqual(["tripo"]);
  await emit({ visible: true });
  await expect(dock).toBeHidden();
  await emit({});
  await expect(item).toHaveAccessibleName("Tripo 已收起，点击展开");
  await expect(item).not.toHaveClass(/is-working/);
});
