import { expect, test } from "@playwright/test";

const PANES: Array<{ id: string; title: string }> = [
  { id: "account", title: "账号" },
  { id: "plans", title: "方案与点数" },
  { id: "drops", title: "官方上新" },
  { id: "ai", title: "AI 模型与密钥" },
  { id: "mcp", title: "MCP 接入" },
  { id: "agent_history", title: "Agent 会话历史" },
  { id: "env", title: "运行环境" },
  { id: "updates", title: "更新" },
  { id: "appearance", title: "语言与外观" },
];

test("设置窗口支持每个面板深链、记住上次面板、键盘导航与 Escape 关闭", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.removeItem("asset-studio.settings-pane");
  });

  await page.goto("/");

  for (const p of PANES) {
    await page.evaluate((pane) => {
      window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane } }));
    }, p.id);
    const dialog = page.locator(`.sw-window[data-pane="${p.id}"]`);
    await expect(dialog).toBeVisible();
    await expect(dialog.locator(".sw-pane-title")).toHaveText(p.title);
    await page.keyboard.press("Escape");
    await expect(page.locator(".sw-window")).toHaveCount(0);
  }

  // Last pane ("appearance") is remembered when opening from the gear button.
  await page.getByRole("button", { name: "设置" }).click();
  await expect(page.locator('.sw-window[data-pane="appearance"]')).toBeVisible();

  // ArrowUp moves focus in the nav list and Enter selects the focused pane.
  await page.locator('[data-nav-pane="appearance"]').focus();
  await page.keyboard.press("ArrowUp");
  await page.keyboard.press("Enter");
  await expect(page.locator('.sw-window[data-pane="updates"]')).toBeVisible();
  await expect(page.locator(".sw-pane-title")).toHaveText("更新");
});

test("高风险操作使用行内确认且不弹出浏览器确认框（MCP 令牌轮换与设备移除）", async ({ page }) => {
  let browserDialogFired = false;
  let rotated = false;
  let removedDeviceId: string | null = null;

  page.on("dialog", async (d) => {
    browserDialogFired = true;
    await d.dismiss();
  });

  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });

  await page.route("**/__studio/api/mcp/info", (r) =>
    r.fulfill({
      json: {
        ok: true,
        schemaVersion: "1",
        transport: "streamable-http",
        endpoint: "http://127.0.0.1:4282/mcp",
        requireToken: false,
        toolCount: 1,
        tools: [{ name: "studio_info", description: "Inspect studio status" }],
        estimatedSchemaTokens: 420,
        schemaBytes: 1800,
        activity: { totalCalls: 0, active: [], items: [] },
        configs: {
          claudeCode: "claude mcp add --transport http assetstudio http://127.0.0.1:4282/mcp",
          cursor: { mcpServers: {} },
          antigravity: { mcpServers: {} },
          stdio: { mcpServers: {} },
        },
        remote: {
          mainAddress: "127.0.0.1:4282",
          remoteEnabled: true,
          lanEnabled: false,
          running: true,
          boundAddresses: [
            {
              ip: "100.64.0.9",
              port: 4282,
              kind: "tailscale",
              address: "100.64.0.9:4282",
              endpoint: "http://100.64.0.9:4282/mcp",
            },
          ],
          reason: null,
          port: 4282,
          token: rotated ? "as_mcp_rotated_token_9999" : "as_mcp_initial_token_1111",
          tailscaleIps: ["100.64.0.9"],
          lanIps: [],
          hasTailscale: true,
          primaryEndpoint: "http://100.64.0.9:4282/mcp",
          configs: {
            claudeCode: "claude mcp add --transport http assetstudio http://100.64.0.9:4282/mcp",
            cursor: { mcpServers: {} },
            antigravity: { mcpServers: {} },
          },
        },
      },
    }),
  );

  await page.route("**/__studio/api/mcp/config", async (r) => {
    const body = r.request().postDataJSON() as { rotateToken?: boolean };
    if (body.rotateToken) rotated = true;
    await r.fulfill({
      json: {
        ok: true,
        remote: {
          mainAddress: "127.0.0.1:4282",
          remoteEnabled: true,
          lanEnabled: false,
          running: true,
          boundAddresses: [
            {
              ip: "100.64.0.9",
              port: 4282,
              kind: "tailscale",
              address: "100.64.0.9:4282",
              endpoint: "http://100.64.0.9:4282/mcp",
            },
          ],
          reason: null,
          port: 4282,
          token: "as_mcp_rotated_token_9999",
          tailscaleIps: ["100.64.0.9"],
          lanIps: [],
          hasTailscale: true,
          primaryEndpoint: "http://100.64.0.9:4282/mcp",
          configs: {
            claudeCode: "claude mcp add --transport http assetstudio http://100.64.0.9:4282/mcp",
            cursor: { mcpServers: {} },
            antigravity: { mcpServers: {} },
          },
        },
      },
    });
  });

  const signedInStatus = {
    account: {
      signedIn: true,
      accountId: "acc_1",
      userId: "acc_1",
      username: "tester",
      email: "tester@example.com",
      emailVerified: true,
      displayName: "tester",
    },
    plan: "commercial",
    commercial: true,
    planExpiresAt: null,
    licenseKey: null,
    credits: 120,
    unlockedDrops: [],
    unlockedVfx: [],
    entitlements: {
      byokUnlimited: true,
      aiDrawerFree: true,
      agentModelingFree: true,
      canUseCredits: true,
      commercial: true,
      planPresets: true,
      cloudDropDiscount: 0.8,
      isPaid: true,
    },
    ledger: [],
    plans: [],
    creditPacks: [],
    hostedPrices: [],
    cloud: { configured: true, offline: false, licence: { valid: true, commercial: true, problem: null } },
  };

  await page.route("**/__studio/api/production/commercial/status", (r) => r.fulfill({ json: signedInStatus }));
  await page.route("**/__studio/api/production/commercial/account/me", (r) => r.fulfill({ json: signedInStatus }));
  await page.route("**/__studio/api/production/commercial/account/devices", (r) =>
    r.fulfill({
      json: {
        devices: [
          { id: "dev_local", name: "workstation-1", platform: "linux x86_64", lastSeenAt: 1797345000, current: true },
          ...(removedDeviceId === "dev_other"
            ? []
            : [{ id: "dev_other", name: "laptop-2", platform: "macOS arm64", lastSeenAt: 1797340000, current: false }]),
        ],
        limit: 3,
      },
    }),
  );
  await page.route("**/__studio/api/production/commercial/account/devices/dev_other", async (r) => {
    removedDeviceId = "dev_other";
    await r.fulfill({ json: { current: false, status: signedInStatus } });
  });

  await page.goto("/");

  // 1. MCP token rotation in-row confirmation (cancel first, then confirm).
  await page.evaluate(() => {
    window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "mcp" } }));
  });
  const mcpPane = page.locator('.sw-window[data-pane="mcp"]');
  await expect(mcpPane).toContainText("as_mcp_initial_token_1111");
  await mcpPane.getByRole("button", { name: "轮换" }).click();
  await expect(mcpPane.locator(".sw-confirm")).toContainText("旧令牌立即失效");
  await mcpPane.locator(".sw-confirm").getByRole("button", { name: "取消" }).click();
  expect(rotated).toBe(false);

  await mcpPane.getByRole("button", { name: "轮换" }).click();
  await mcpPane.locator(".sw-confirm").getByRole("button", { name: "确认" }).click();
  await expect(mcpPane).toContainText("as_mcp_rotated_token_9999");
  expect(rotated).toBe(true);

  // 2. Account device removal in-row confirmation.
  await page.locator('[data-nav-pane="account"]').click();
  const otherRow = page.locator(".sw-devices .sw-list-row", { hasText: "laptop-2" });
  await expect(otherRow).toBeVisible();
  await otherRow.getByRole("button", { name: "移除" }).click();
  await expect(otherRow.locator(".sw-confirm")).toContainText("重新登录");
  await otherRow.locator(".sw-confirm").getByRole("button", { name: "确认" }).click();
  await expect(page.locator(".sw-devices")).not.toContainText("laptop-2");
  expect(removedDeviceId).toBe("dev_other");
  expect(browserDialogFired).toBe(false);
});

test("顶栏 Agent 切换器、缺 Blender 提示、网页登录与 Agent 会话历史完整可用", async ({ page }) => {
  let preferredCli = "auto";
  let retriedId: string | null = null;
  let deletedId: string | null = null;

  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    const sessions: Record<string, { provider: string; persistent: boolean; partition: string; cookieCount: number; hasSession: boolean; storageDir: string }> = {
      tripo: { provider: "tripo", persistent: true, partition: "persist:tripo", cookieCount: 5, hasSession: true, storageDir: "/data/tripo" },
      meshy: { provider: "meshy", persistent: true, partition: "persist:meshy", cookieCount: 0, hasSession: false, storageDir: "/data/meshy" },
    };
    (window as unknown as Record<string, unknown>).__webOpened = [];
    (window as unknown as Record<string, unknown>).assetStudio = {
      openProvider: async (kind: string) => {
        ((window as unknown as Record<string, unknown>).__webOpened as string[]).push(kind);
      },
      getProviderSession: async (kind: string) => sessions[kind],
      clearProviderSession: async (kind: string) => {
        sessions[kind] = { ...sessions[kind], cookieCount: 0, hasSession: false };
        return sessions[kind];
      },
      onAsset: () => () => {},
    };
  });

  await page.route("**/__studio/api/production/agent-model/capabilities", (r) =>
    r.fulfill({
      json: {
        activeCli: preferredCli === "codex" ? "codex" : "claude",
        activeCliLabel: preferredCli === "codex" ? "Codex CLI" : "Claude Code",
        preferredCli,
        cliOrder: ["claude", "codex"],
        clis: {
          claude: { id: "claude", label: "Claude Code", binary: "claude", installed: true, path: "/usr/bin/claude" },
          codex: { id: "codex", label: "Codex CLI", binary: "codex", installed: true, path: "/usr/bin/codex" },
        },
        timeoutMinutes: 60,
      },
    }),
  );

  await page.route("**/__studio/api/production/agent-model/settings", async (r) => {
    const body = r.request().postDataJSON() as { preferredCli?: string };
    if (body.preferredCli) preferredCli = body.preferredCli;
    await r.fulfill({ json: { ok: true } });
  });

  await page.route("**/__studio/api/production/status", (r) =>
    r.fulfill({
      json: {
        editors: {
          blender: { id: "blender", name: "Blender", available: false, required: true, source: "missing", purpose: "3D", downloadUrl: "https://blender.org" },
          godot: { id: "godot", name: "Godot", available: false, required: false, source: "missing", purpose: "Engine", downloadUrl: "https://godotengine.org" },
          unity: { id: "unity", name: "Unity", available: false, required: false, source: "missing", purpose: "Engine", downloadUrl: "https://unity.com" },
          unreal: { id: "unreal", name: "Unreal", available: false, required: false, source: "missing", purpose: "Engine", downloadUrl: "https://unrealengine.com" },
        },
        videoMotion: { available: true, detail: "" },
        damagedRecords: [],
      },
    }),
  );

  const turns = [
    {
      id: "turn_aaaa1111",
      status: "failed",
      scope: "model_3d",
      cli: "claude",
      label: "Claude Code",
      prompt: "精修火焰骑士肩甲细节\n并保留拓扑",
      startedAt: 1797345000,
      updatedAt: 1797345120,
      finishedAt: 1797345120,
      elapsedSec: 120,
      events: [
        { seq: 1, ts: 1797345010, kind: "tool", text: "model_refine.inspect", ok: true },
        { seq: 2, ts: 1797345120, kind: "error", text: "服务重启导致本次执行中断" },
      ],
      reply: "",
      toolLogs: [],
      assetId: "asset_knight",
      createdNewAsset: false,
      error: "服务重启导致本次执行中断",
      resumeId: "conv_resume_01",
      hasContext: true,
      canRetry: true,
      retryCount: 1,
    },
    {
      id: "turn_bbbb2222",
      status: "completed",
      scope: "all",
      cli: "codex",
      label: "Codex CLI",
      prompt: "给场景添加火把音效",
      startedAt: 1797344000,
      updatedAt: 1797344030,
      finishedAt: 1797344030,
      elapsedSec: 30,
      events: [{ seq: 1, ts: 1797344030, kind: "message", text: "已添加音效" }],
      reply: "已添加音效",
      toolLogs: [],
      assetId: null,
      createdNewAsset: false,
      hasContext: false,
      canRetry: false,
    },
  ];

  await page.route("**/__studio/api/production/agent-cli/turns?*", (r) =>
    r.fulfill({ json: { ok: true, turns: turns.filter((x) => x.id !== deletedId) } }),
  );
  await page.route("**/__studio/api/production/agent-cli/turns/turn_aaaa1111/retry", async (r) => {
    retriedId = "turn_aaaa1111";
    await r.fulfill({
      json: {
        ok: true,
        turn: { ...turns[0], status: "running", canRetry: false, retryCount: 2 },
      },
    });
  });
  await page.route("**/__studio/api/production/agent-cli/turns/turn_aaaa1111/record", async (r) => {
    deletedId = "turn_aaaa1111";
    await r.fulfill({ json: { ok: true, removed: true } });
  });

  await page.goto("/");

  // 1. Top bar Agent CLI switcher pill -> switch CLI, then open AI settings pane.
  const agentPill = page.locator(".shell-cell-agent");
  await expect(agentPill).toContainText("Claude Code");
  await agentPill.click();
  await page.getByRole("menuitemradio", { name: "Codex CLI" }).click();
  await expect(agentPill).toContainText("Codex CLI");

  await agentPill.click();
  await page.getByRole("menuitem", { name: "管理与自定义 Agent…" }).click();
  await expect(page.locator('.sw-window[data-pane="ai"]')).toBeVisible();
  await expect(page.getByLabel("Agent 超时时间（分钟）")).toBeVisible();
  await page.keyboard.press("Escape");

  // 2. Top bar Blender-missing chip opens 运行环境 pane -> 网页登录 section with Tripo/Meshy.
  const blenderChip = page.locator(".shell-cell-blender");
  await expect(blenderChip).toContainText("缺少 Blender");
  await blenderChip.click();
  const envDialog = page.locator('.sw-window[data-pane="env"]');
  await expect(envDialog).toBeVisible();
  const tripoRow = envDialog.locator('[data-web-provider="tripo"]');
  await expect(tripoRow).toContainText("Cookie 已持久化（重启保留 · 5 项）");
  const looks: string[] = [];
  await page.route("**/__studio/api/workflow/providers/*/check", (r) => { looks.push(r.request().url()); return r.fulfill({ json: { providers: [] } }); });
  await tripoRow.getByRole("button", { name: "清除登录" }).click();
  await expect(tripoRow.locator(".sw-confirm")).toContainText("Tripo");
  await tripoRow.locator(".sw-confirm").getByRole("button", { name: "确认清除" }).click();
  await expect(tripoRow).toContainText("未登录");
  // The workflows learn that nobody is signed in there any more.
  expect(looks.map((url) => new URL(url).pathname.replace("/__studio/api", ""))).toEqual(["/workflow/providers/tripo/check"]);

  // 3. Agent 会话历史 pane -> filter, open detail with back row, retry, delete with in-row confirm.
  await envDialog.locator('[data-nav-pane="agent_history"]').click();
  const ahDialog = page.locator('.sw-window[data-pane="agent_history"]');
  await expect(ahDialog).toBeVisible();
  await expect(ahDialog.locator('[data-turn-id="turn_aaaa1111"]')).toContainText("精修火焰骑士肩甲细节");
  await ahDialog.locator('[data-turn-id="turn_aaaa1111"]').click();
  await expect(ahDialog.getByRole("button", { name: "返回列表" })).toBeVisible();
  await expect(ahDialog).toContainText("conv_resume_01");
  await ahDialog.getByRole("button", { name: "恢复上下文并重试" }).click();
  expect(retriedId).toBe("turn_aaaa1111");
  await ahDialog.getByRole("button", { name: "删除" }).click();
  await expect(ahDialog.locator(".sw-confirm")).toBeVisible();
  await ahDialog.locator(".sw-confirm").getByRole("button", { name: "确认删除" }).click();
  expect(deletedId).toBe("turn_aaaa1111");
  await expect(ahDialog.locator('[data-turn-id="turn_aaaa1111"]')).toHaveCount(0);
});

for (const open of [false, true]) {
  test(open ? "后台开放订阅后，设置和顶栏出现方案与点数" : "后台没有开放订阅时，设置和顶栏都不出现方案与点数", async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.setItem("assetstudio.locale", "zh-CN");
      localStorage.setItem("asset-studio.settings-pane", "plans"); // where the window was last left
    });
    // The switch is the only thing that differs; everything else is what this daemon says.
    const headers = { "X-Studio-Client": "workspace" };
    const status = await (await page.request.get("/__studio/api/production/commercial/status", { headers })).json();
    const answer = (route: import("@playwright/test").Route) => route.fulfill({ json: { ...status, subscriptionOpen: open } });
    await page.route("**/__studio/api/production/commercial/status", answer);
    await page.route("**/__studio/api/production/commercial/account/me", answer);
    const known = page.waitForResponse((r) => r.url().endsWith("/production/commercial/status"));
    await page.goto("/");
    await known;
    await expect(page.locator(".shell-cell-credits")).toHaveCount(open ? 1 : 0);
    await page.getByRole("button", { name: "设置", exact: true }).click();
    await expect(page.locator(".sw-window")).toHaveAttribute("data-pane", open ? "plans" : "account");
    await expect(page.locator('[data-nav-pane="account"]')).toHaveCount(1);
    for (const pane of ["plans", "drops"]) await expect(page.locator(`[data-nav-pane="${pane}"]`)).toHaveCount(open ? 1 : 0);
  });
}

test("损坏的技能修改在技能页里标出来，点恢复就能修好", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });
  const reason = "这处本地修改的版本记录读不出来，文字仍在使用。";
  let damaged = true;
  const chapter = (id: string, bad = false) => ({ id, modified: bad, damaged: bad ? reason : "", overrideBaseVersion: null, updateAvailable: false });
  await page.route("**/__studio/api/production/skills", (r) =>
    r.fulfill({
      json: {
        ok: true, appVersion: "1.0.0", damagedPackages: [], lessons: [],
        skills: [
          { name: "assetstudio-sfx", description: "Sounds.", version: 1, source: "bundled", modified: damaged, updateAvailable: false,
            chapters: [chapter("SKILL"), chapter("layering-and-foley", damaged)] },
          { name: "assetstudio-ui", description: "UI.", version: 1, source: "bundled", modified: false, updateAvailable: false, chapters: [chapter("SKILL")] },
        ],
        settings: { telemetryEnabled: false, lastCheckAt: null, lastCheckStatus: "error", lastCheckError: "设置文件读不出来，点一次「检查更新」。",
          lastCheckFailures: [], lastTelemetryUploadAt: null, pendingTelemetryCount: 0, cloudConfigured: false, signedIn: false },
      },
    }));
  await page.route("**/__studio/api/production/skills/assetstudio-sfx/chapters/layering-and-foley", (r) =>
    r.fulfill({
      json: { skill: "assetstudio-sfx", chapter: "layering-and-foley", officialVersion: 1, source: "bundled", officialContent: "# Official", content: "# Mine",
        modified: true, overrideBaseVersion: null, overrideUpdatedAt: null, updateAvailable: false, diff: "" },
    }));
  await page.route("**/__studio/api/production/skills/assetstudio-sfx/chapters/layering-and-foley/override", (r) => {
    expect(r.request().method()).toBe("DELETE");
    damaged = false;
    return r.fulfill({ json: {} });
  });

  await page.goto("/");
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "agent_skills" } })));
  const dialog = page.locator('.sw-window[data-pane="agent_skills"]');
  await expect(dialog.getByText("设置文件读不出来，点一次「检查更新」。")).toBeVisible();
  const row = dialog.locator('[data-skill-row="assetstudio-sfx"]');
  await expect(row.getByText("本地修改已损坏")).toHaveCount(1);
  await expect(dialog.locator('[data-skill-row="assetstudio-ui"]').getByText("本地修改已损坏")).toHaveCount(0);
  await row.locator(".sw-skill-toggle").click();
  await expect(row.getByText(reason)).toBeVisible();
  // The version it was made from is not known, so none is shown.
  await row.getByRole("button", { name: "查看" }).nth(1).click();
  await expect(dialog.getByTestId("skill-chapter-panel")).toContainText("已本地修改");
  await expect(dialog.getByTestId("skill-chapter-panel")).not.toContainText("基线");
  await row.getByRole("button", { name: "恢复官方版本" }).click();
  await row.locator(".sw-confirm").getByRole("button", { name: "恢复官方版本" }).click();
  await expect(row.getByText("本地修改已损坏")).toHaveCount(0);
  await expect(row.getByText(reason)).toHaveCount(0);
});
