import { expect, test, type Page } from "@playwright/test";
import { presetRow, servePresets } from "./fixtures/presets";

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

const PRODUCTION = "**/__studio/api/production";

test.beforeEach(({ page }) => page.addInitScript(() => {
  localStorage.setItem("asset-studio.theme", "dark");
  localStorage.setItem("assetstudio.locale", "zh-CN");
}));

/** Opens a pane the way the rest of the app asks for it. */
async function openPane(page: Page, pane: string) {
  await page.evaluate((pane) => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane } })), pane);
  return page.locator(`.sw-window[data-pane="${pane}"]`);
}

/** The account as the daemon states it: nobody signed in, or somebody with a commercial licence. */
const account = (signedIn: boolean, credits = 0) => ({
  account: signedIn
    ? { signedIn: true, accountId: "acc_1", userId: "acc_1", username: "tester", email: "", emailVerified: false, displayName: "tester" }
    : { signedIn: false, accountId: null, userId: null, username: "", email: "", emailVerified: false, displayName: "本地创作者" },
  plan: signedIn ? "commercial" : "free", commercial: signedIn, planExpiresAt: null, licenseKey: null, credits, unlockedDrops: [], unlockedVfx: [],
  entitlements: {
    commercial: signedIn, planPresets: signedIn,
    cloudDropDiscount: signedIn ? 0.8 : 1, isPaid: signedIn,
  },
  ledger: [], plans: [], creditPacks: [],
  cloud: { configured: true, offline: false, licence: { valid: signedIn, commercial: signedIn, problem: null } },
});
async function serveAccount(page: Page, status: () => ReturnType<typeof account>) {
  for (const route of ["status", "account/me"]) await page.route(`${PRODUCTION}/commercial/${route}`, (r) => r.fulfill({ json: status() }));
}
const THIS_DEVICE = { id: "dev_local", name: "workstation-1", platform: "linux x86_64", lastSeenAt: 1797345000, current: true };

test("设置窗口支持每个面板深链、记住上次面板、键盘导航与 Escape 关闭", async ({ page }) => {
  await page.goto("/");

  for (const p of PANES) {
    const dialog = await openPane(page, p.id);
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
  let browserDialogFired = false, rotated = false, removed = false;
  page.on("dialog", async (d) => {
    browserDialogFired = true;
    await d.dismiss();
  });

  const configs = { claudeCode: "claude mcp add --transport http assetstudio http://127.0.0.1:4282/mcp", cursor: { mcpServers: {} }, antigravity: { mcpServers: {} } };
  const remote = () => ({
    mainAddress: "127.0.0.1:4282", remoteEnabled: true, lanEnabled: false, running: true, reason: null, port: 4282,
    boundAddresses: [{ ip: "100.64.0.9", port: 4282, kind: "tailscale", address: "100.64.0.9:4282", endpoint: "http://100.64.0.9:4282/mcp" }],
    token: rotated ? "as_mcp_rotated_token_9999" : "as_mcp_initial_token_1111",
    tailscaleIps: ["100.64.0.9"], lanIps: [], hasTailscale: true, primaryEndpoint: "http://100.64.0.9:4282/mcp", configs,
  });
  await page.route("**/__studio/api/mcp/info", (r) => r.fulfill({ json: {
    ok: true, schemaVersion: "1", transport: "streamable-http", endpoint: "http://127.0.0.1:4282/mcp", requireToken: false, toolCount: 1,
    tools: [{ name: "studio_info", description: "Inspect studio status" }], estimatedSchemaTokens: 420, schemaBytes: 1800,
    activity: { totalCalls: 0, active: [], items: [] }, configs: { ...configs, stdio: { mcpServers: {} } }, remote: remote(),
  } }));
  await page.route("**/__studio/api/mcp/config", (r) => {
    if ((r.request().postDataJSON() as { rotateToken?: boolean }).rotateToken) rotated = true;
    return r.fulfill({ json: { ok: true, remote: remote() } });
  });
  await serveAccount(page, () => account(true, 120));
  await page.route(`${PRODUCTION}/commercial/account/devices`, (r) => r.fulfill({ json: {
    devices: [THIS_DEVICE, ...(removed ? [] : [{ id: "dev_other", name: "laptop-2", platform: "macOS arm64", lastSeenAt: 1797340000, current: false }])],
    limit: 3,
  } }));
  await page.route(`${PRODUCTION}/commercial/account/devices/dev_other`, (r) => {
    removed = true;
    return r.fulfill({ json: { current: false, status: account(true, 120) } });
  });

  await page.goto("/");

  // 1. MCP token rotation in-row confirmation (cancel first, then confirm).
  const mcpPane = await openPane(page, "mcp");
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
  expect(removed).toBe(true);
  expect(browserDialogFired).toBe(false);
});

test("顶栏 Agent 切换器、缺 Blender 提示、网页登录与 Agent 会话历史完整可用", async ({ page }) => {
  let preferredCli = "auto";
  let retriedId: string | null = null;
  let deletedId: string | null = null;

  await page.addInitScript(() => {
    const session = (provider: string, cookieCount: number) =>
      ({ provider, persistent: true, partition: "persist:" + provider, cookieCount, hasSession: cookieCount > 0, storageDir: "/data/" + provider });
    const sessions: Record<string, ReturnType<typeof session>> = { tripo: session("tripo", 5), meshy: session("meshy", 0) };
    (window as unknown as Record<string, unknown>).assetStudio = {
      openProvider: async () => {},
      getProviderSession: async (kind: string) => sessions[kind],
      clearProviderSession: async (kind: string) => {
        return (sessions[kind] = session(kind, 0));
      },
      onAsset: () => () => {},
    };
  });

  await page.route(PRODUCTION + "/agent-model/capabilities", (r) =>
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

  await page.route(PRODUCTION + "/agent-model/settings", async (r) => {
    const body = r.request().postDataJSON() as { preferredCli?: string };
    if (body.preferredCli) preferredCli = body.preferredCli;
    await r.fulfill({ json: { ok: true } });
  });

  const missing = (id: string) => [id, { id, name: id, available: false, required: id === "blender", source: "missing", purpose: "", downloadUrl: `https://${id}.example` }];
  await page.route(`${PRODUCTION}/status`, (r) => r.fulfill({ json: {
    editors: Object.fromEntries(["blender", "godot", "unity", "unreal"].map(missing)),
    videoMotion: { available: true, detail: "" }, damagedRecords: [],
  } }));

  const turn = {
    id: "turn_aaaa1111", status: "failed", scope: "model_3d", cli: "claude", label: "Claude Code", prompt: "精修火焰骑士肩甲细节\n并保留拓扑",
    startedAt: 1797345000, updatedAt: 1797345120, finishedAt: 1797345120, elapsedSec: 120,
    events: [
      { seq: 1, ts: 1797345010, kind: "tool", text: "model_refine.inspect", ok: true },
      { seq: 2, ts: 1797345120, kind: "error", text: "服务重启导致本次执行中断" },
    ],
    reply: "", toolLogs: [], assetId: "asset_knight", createdNewAsset: false, error: "服务重启导致本次执行中断",
    resumeId: "conv_resume_01", hasContext: true, canRetry: true, retryCount: 1,
  };
  const other = {
    ...turn, id: "turn_bbbb2222", status: "completed", scope: "all", cli: "codex", label: "Codex CLI", prompt: "给场景添加火把音效",
    events: [{ seq: 1, ts: 1797344030, kind: "message", text: "已添加音效" }], reply: "已添加音效", assetId: null, error: undefined,
    resumeId: undefined, hasContext: false, canRetry: false, retryCount: undefined,
  };
  await page.route(`${PRODUCTION}/agent-cli/turns?*`, (r) => r.fulfill({ json: { ok: true, turns: [turn, other].filter((x) => x.id !== deletedId) } }));
  await page.route(`${PRODUCTION}/agent-cli/turns/*/{retry,record}`, (r) => {
    const [id, action] = new URL(r.request().url()).pathname.split("/").slice(-2);
    if (action === "retry") retriedId = id;
    else deletedId = id;
    return r.fulfill({ json: action === "retry" ? { ok: true, turn: { ...turn, status: "running", canRetry: false, retryCount: 2 } } : { ok: true, removed: true } });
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
  await expect.poll(() => looks.map((url) => new URL(url).pathname.replace("/__studio/api", ""))).toEqual(["/workflow/providers/tripo/check"]);

  // 3. Agent 会话历史 pane -> filter, open detail with back row, retry, delete with in-row confirm.
  await envDialog.locator('[data-nav-pane="agent_history"]').click();
  const ahDialog = page.locator('.sw-window[data-pane="agent_history"]');
  await expect(ahDialog).toBeVisible();
  await expect(ahDialog.locator('[data-turn-id="turn_aaaa1111"]')).toContainText("精修火焰骑士肩甲细节");
  await ahDialog.locator('[data-turn-id="turn_aaaa1111"]').click();
  await expect(ahDialog.getByRole("button", { name: "返回列表" })).toBeVisible();
  await expect(ahDialog).toContainText("conv_resume_01");
  await ahDialog.getByRole("button", { name: "恢复上下文并重试" }).click();
  await expect.poll(() => retriedId).toBe("turn_aaaa1111");
  await ahDialog.getByRole("button", { name: "删除" }).click();
  await expect(ahDialog.locator(".sw-confirm")).toBeVisible();
  await ahDialog.locator(".sw-confirm").getByRole("button", { name: "确认删除" }).click();
  await expect.poll(() => deletedId).toBe("turn_aaaa1111");
  await expect(ahDialog.locator('[data-turn-id="turn_aaaa1111"]')).toHaveCount(0);
  await expect(ahDialog.locator('[data-turn-id="turn_bbbb2222"]')).toBeVisible();
});

test("登录后设备列表立即可见，官方上新按模型/动作/特效分组并显示会员折后价", async ({ page }) => {
  let signedIn = false, unlocked = false;
  let unlockBody: Record<string, unknown> | null = null;
  await serveAccount(page, () => account(signedIn, !signedIn ? 0 : unlocked ? 88 : 100));
  await page.route(`${PRODUCTION}/commercial/account/login`, (r) => {
    signedIn = true;
    return r.fulfill({ json: account(true, 100) });
  });
  await page.route(`${PRODUCTION}/commercial/account/devices`, async (r) => {
    // Delay the devices call to verify the UI never flashes "no devices" right after login.
    await new Promise((res) => setTimeout(res, 150));
    await r.fulfill({ json: { devices: [THIS_DEVICE], limit: 3 } });
  });
  // An official drop is a cloud preset with a `drop` block, in each of the three families.
  const drop = { badge: "官方上新", version: "2026.12.W3", author: "AssetStudio 官方团队" };
  // What an account with the commercial plan sees of a preset sold for credits; signed out, everything asks to log in.
  const sold = (price: number, member: number) => ({ tier: "credits", price, yourPrice: signedIn ? member : price });
  const locked = () => (signedIn ? "locked" : "login");
  const boss = () => presetRow("motion", "drop-motion-boss", "巨剑劈斩", signedIn && unlocked ? "download" : locked(), {
    ...sold(15, 12), drop, duration: 1.5, motionCategory: null, unlocked,
  });
  await servePresets(page, () => ({
    signedIn,
    rows: {
      model: [presetRow("model", "drop-model-oak", "橡木桶", locked(), { ...sold(10, 8), drop })],
      motion: [
        boss(),
        presetRow("motion", "drop-motion-evade", "战术翻滚", signedIn ? "download" : "login", { ...sold(10, 0), planFree: true, duration: 1.1, motionCategory: null }),
      ],
      vfx: [
        presetRow("vfx", "free_flame", "免费特效", "download", { drop }),
        presetRow("vfx", "meteor", "陨灭阵", locked(), { ...sold(15, 12), drop }),
        presetRow("vfx", "plain_paid", "不是上新的付费特效", locked(), sold(10, 8)),
      ],
    },
  }));
  await page.route(`${PRODUCTION}/presets/motion.drop-motion-boss/unlock`, (r) => {
    unlockBody = r.request().postDataJSON();
    unlocked = true;
    return r.fulfill({ json: { ok: true, cost: 12, credits: 88, preset: boss() } });
  });

  await page.goto("/");
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-account")));
  await expect(page.locator('.sw-window[data-pane="account"]')).toBeVisible();

  // Logged out: drops pane shows unauthenticated state, lets users browse public drops, and asks to log in to unlock.
  await openPane(page, "drops");
  await expect(page.locator(".sw-pane")).toContainText("未登录");
  await expect(page.locator(".sw-pane")).toContainText("登录后解锁");

  // Log in and assert current device is visible immediately (no "暂无设备信息").
  await page.locator('[data-nav-pane="account"]').click();
  await page.fill("#acct-username", "tester");
  await page.fill("#acct-password", "correct horse battery");
  await page.click('.sw-pane-foot button[type="submit"]');
  await page.waitForSelector(".sw-devices");
  await expect(page.locator(".sw-devices")).not.toContainText("暂无设备信息");
  await expect(page.locator(".sw-devices")).toContainText("workstation-1");
  await expect(page.locator(".sw-devices")).toContainText("本机");

  // Drops pane: models, motions, effects in order; discounted price + base strikethrough + tooltip.
  await openPane(page, "drops");
  await expect(page.locator(".sw-sec .sw-sec-title")).toHaveText(["模型", "动作", "特效"]);
  // Only paid presets with a drop block are listed: the free effect and the paid effect without one are not.
  await expect(page.locator('[data-drop-group="vfx"] .sw-drop-row')).toHaveCount(1);
  await expect(page.locator('[data-drop-group="vfx"] .sw-drop-row')).toContainText("陨灭阵");
  const motionRow = page.locator(".sw-drop-row", { hasText: "巨剑劈斩" });
  await expect(motionRow).toContainText("12 点");
  await expect(motionRow.locator(".preset-price-base")).toHaveText("15");
  await expect(motionRow.locator(".preset-price")).toHaveAttribute("title", "商业授权折扣已生效");

  // Unlock uses in-row confirmation (never window.confirm) and posts discounted expectedCredits.
  await motionRow.getByRole("button", { name: "解锁" }).click();
  await expect(motionRow.locator(".sw-confirm")).toContainText("12");
  await motionRow.getByRole("button", { name: "确认" }).click();
  await expect(motionRow).toContainText("已解锁");
  expect(unlockBody).toEqual({ expectedCredits: 12 });

  // "Open in workshop" closes the settings window and shows this motion in the motion workshop's library.
  await motionRow.getByRole("button", { name: "在工坊中打开" }).click();
  await expect(page.locator(".sw-window")).toHaveCount(0);
  await expect(page.locator(".mo-lib-main[aria-current]")).toContainText("巨剑劈斩");
});

for (const open of [false, true]) {
  test(open ? "后台开放订阅后，设置和顶栏出现方案与点数" : "后台没有开放订阅时，设置和顶栏都不出现方案与点数", async ({ page }) => {
    await page.addInitScript(() => localStorage.setItem("asset-studio.settings-pane", "plans")); // where the window was last left
    // The switch is the only thing that differs; everything else is what this daemon says.
    const headers = { "X-Studio-Client": "workspace" };
    const status = await (await page.request.get("/__studio/api/production/commercial/status", { headers })).json();
    await serveAccount(page, () => ({ ...status, subscriptionOpen: open }));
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
