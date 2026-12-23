import { expect, test } from "@playwright/test";

function baseStatus(signedIn: boolean, plan = "free", credits = 0) {
  const isPaid = plan !== "free";
  return {
    account: signedIn
      ? { signedIn: true, accountId: "acc_1", userId: "acc_1", username: "tester", email: "", emailVerified: false, displayName: "tester" }
      : { signedIn: false, accountId: null, userId: null, username: "", email: "", emailVerified: false, displayName: "本地创作者" },
    plan,
    commercial: isPaid,
    planExpiresAt: null,
    licenseKey: null,
    credits,
    unlockedDrops: [],
    unlockedVfx: [],
    entitlements: {
      byokUnlimited: true,
      aiDrawerFree: true,
      agentModelingFree: true,
      canUseCredits: true,
      commercial: isPaid,
      planPresets: isPaid,
      cloudDropDiscount: isPaid ? 0.8 : 1.0,
      isPaid,
    },
    ledger: [],
    plans: [],
    creditPacks: [],
    hostedPrices: [],
    cloud: { configured: true, offline: false, licence: { valid: signedIn, commercial: isPaid, problem: null } },
  };
}

test("登录后设备列表立即可见，官方上新按模型/动作/特效分组并显示会员折后价", async ({ page }) => {
  let signedIn = false;
  let unlockedBoss = false;
  let unlockBody: Record<string, unknown> | null = null;

  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });

  await page.route("**/__studio/api/production/commercial/status", (r) =>
    r.fulfill({ json: baseStatus(signedIn, signedIn ? "commercial" : "free", signedIn ? (unlockedBoss ? 88 : 100) : 0) }),
  );
  await page.route("**/__studio/api/production/commercial/account/me", (r) =>
    r.fulfill({ json: baseStatus(signedIn, signedIn ? "commercial" : "free", signedIn ? (unlockedBoss ? 88 : 100) : 0) }),
  );
  await page.route("**/__studio/api/production/commercial/account/login", async (r) => {
    signedIn = true;
    await r.fulfill({ json: baseStatus(true, "commercial", 100) });
  });
  await page.route("**/__studio/api/production/commercial/account/devices", async (r) => {
    // Delay the devices call to verify the UI never flashes "no devices" right after login.
    await new Promise((res) => setTimeout(res, 150));
    await r.fulfill({
      json: {
        devices: [{ id: "dev_local", name: "workstation-1", platform: "linux x86_64", lastSeenAt: 1797345000, current: true }],
        limit: 3,
      },
    });
  });
  await page.route("**/__studio/api/production/models/presets", (r) =>
    r.fulfill({
      json: {
        store: { loggedIn: signedIn, online: true, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1024 },
        presets: [
          { id: "drop-model-oak", assetId: "model.drop-model-oak", name: "橡木桶", tier: "credits", price: 10, yourPrice: signedIn ? 8 : 10, access: "credits", state: signedIn ? "locked" : "login", drop: { badge: "官方上新", version: "2026.12.W3", author: "AssetStudio 官方团队" } },
        ],
      },
    }),
  );
  await page.route("**/__studio/api/production/motion/presets", (r) =>
    r.fulfill({
      json: {
        store: { loggedIn: signedIn, online: true, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1024 },
        presets: [
          {
            id: "drop-motion-boss",
            assetId: "motion.drop-motion-boss",
            name: "巨剑劈斩",
            duration: 1.5,
            description: "",
            tier: "credits",
            price: 15,
            yourPrice: signedIn ? 12 : 15,
            access: signedIn && unlockedBoss ? "granted" : "credits",
            state: !signedIn ? "login" : unlockedBoss ? "download" : "locked",
            drop: { badge: "官方上新", version: "2026.12.W3", author: "AssetStudio 官方团队" },
          },
          {
            id: "drop-motion-evade",
            assetId: "motion.drop-motion-evade",
            name: "战术翻滚",
            duration: 1.1,
            description: "",
            tier: "credits",
            price: 10,
            yourPrice: signedIn ? 0 : 10,
            planFree: true,
            access: signedIn ? "granted" : "credits",
            state: signedIn ? "download" : "login",
          },
        ],
      },
    }),
  );
  // Effects are cloud presets like the other two families: an official drop carries a `drop` block in its meta.
  await page.route("**/__studio/api/production/vfx/presets", (r) =>
    r.fulfill({
      json: {
        store: { loggedIn: signedIn, online: true, cloudConfigured: true, cacheBytes: 0, cacheLimit: 1024 },
        presets: [
          { id: "free_flame", assetId: "vfx.free_flame", name: "免费特效", tier: "free", price: 0, yourPrice: 0, access: "granted", state: "download", drop: { badge: "官方上新", version: "2026.12.W3", author: "AssetStudio 官方团队" } },
          { id: "meteor", assetId: "vfx.meteor", name: "陨灭阵", tier: "credits", price: 15, yourPrice: signedIn ? 12 : 15, access: "credits", state: signedIn ? "locked" : "login", drop: { badge: "官方上新", version: "2026.12.W3", author: "AssetStudio 官方团队" } },
          { id: "plain_paid", assetId: "vfx.plain_paid", name: "不是上新的付费特效", tier: "credits", price: 10, yourPrice: signedIn ? 8 : 10, access: "credits", state: signedIn ? "locked" : "login" },
        ],
      },
    }),
  );
  await page.route("**/__studio/api/production/presets/motion.drop-motion-boss/unlock", async (r) => {
    unlockBody = r.request().postDataJSON();
    unlockedBoss = true;
    await r.fulfill({ json: { ok: true, cost: 12, credits: 88 } });
  });

  await page.goto("/");
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-account")));
  await page.waitForSelector('.sw-window[data-pane="account"]');

  // Logged out: drops pane shows unauthenticated state, lets users browse public drops, and asks to log in to unlock.
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "drops" } })));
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
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "drops" } })));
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

  // "Open in workshop" closes settings window and opens Motion workshop with template preset list showing.
  await motionRow.getByRole("button", { name: "在工坊中打开" }).click();
  await expect(page.locator(".sw-window")).toHaveCount(0);
  await expect(page.locator('select[aria-label="选择动作模板"]')).toBeVisible({ timeout: 15_000 });
});

test("窄音效片段只显示图标并保留完整悬浮提示，拖入音效可填充空位且撤销恢复", async ({ page }) => {
  await page.route("**/__studio/api/production/sfx/library", (r) =>
    r.fulfill({
      json: {
        unreadable: [],
        items: [
          {
            id: "sfx_sword_1",
            name: "轻剑挥斩",
            url: "/__studio/api/production/sfx/sfx_sword_1/audio",
            durationSec: 0.9,
            category: "sfx",
            soundClass: "swing",
            material: "blade",
            waveform: [0.2, 0.9, 0.6, 0.3],
          },
          // One sound the timeline could not use: it is named, the others stay.
          { id: "sfx_broken", name: "坏掉的音效", url: "/x.wav", durationSec: 1, category: "music", waveform: [] },
        ],
      },
    }),
  );

  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.setItem(
      "asset-studio.v1.scene-director-draft",
      JSON.stringify({
        version: 1,
        name: "声画回归",
        items: [],
        actors: [],
        audioClips: [
          { id: "c1", audioId: "a1", name: "石板脚步", url: "/x.wav", startFrame: 12, durationSec: 0.9, volume: 0.9, muted: false, category: "sfx", waveform: [0.4, 0.8] },
          { id: "c2", audioId: "a1", name: "极短脚步", url: "/x.wav", startFrame: 140, durationSec: 0.15, volume: 0.9, muted: false, category: "sfx", waveform: [0.4, 0.8] },
        ],
        audioCues: [
          { id: "q1", startFrame: 18, soundClass: "impact", material: "metal", name: "金属招架撞击", reason: "撞击", unfilledReason: "gate_failed" },
          { id: "q2", startFrame: 42, soundClass: "footstep", material: "stone", name: "骑士·脚步 #2", reason: "脚步", unfilledReason: "no_source" },
          { id: "q3", startFrame: 102, soundClass: "ambience", material: "dungeon", name: "地牢氛围循环", reason: "氛围", unfilledReason: "no_source" },
          { id: "q4", startFrame: 171, soundClass: "swing", material: "blade", name: "末帧挥剑收招", reason: "收招", unfilledReason: "no_source" },
        ],
        customAssets: [],
        selectedId: null,
      }),
    );
  });

  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  await page.waitForSelector(".dr.sd .timeline");

  // Filled clips and unfilled cues pack without overlapping.
  const boxes = await page.locator(".dr.sd .tl-lane .clip.sfx").evaluateAll((els) =>
    els.map((e) => {
      const r = e.getBoundingClientRect();
      return { x: r.x, y: r.y, w: r.width, h: r.height };
    }),
  );
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      const ox = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x);
      const oy = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y);
      expect(ox > 1 && oy > 1).toBe(false);
    }
  }

  // Narrow viewport: chips < 44px show icon only; >= 44px show label; tooltip keeps full name.
  await page.setViewportSize({ width: 760, height: 800 });
  const chips = await page.locator(".dr.sd .tl-lane .clip.sfx").evaluateAll((els) =>
    els.map((e) => {
      const ct = e.querySelector(".ct");
      return { w: e.getBoundingClientRect().width, ctDisplay: ct ? getComputedStyle(ct).display : "none" };
    }),
  );
  expect(chips.some((c) => c.w < 44)).toBe(true);
  expect(chips.some((c) => c.w >= 44)).toBe(true);
  for (const c of chips) {
    expect(c.ctDisplay === "none").toBe(c.w < 44);
  }
  await page.locator('.dr.sd .clip.sfx.is-cue[aria-label*="末帧挥剑收招"]').first().hover();
  await expect(page.locator(".tl-cue-tip")).toContainText("末帧挥剑收招");

  // Drag an SFX from the director's library onto an unfilled cue, then undo.
  await page.setViewportSize({ width: 1280, height: 800 });
  await page.locator(".dr.sd .rail .rail-item", { hasText: "资产库" }).click();
  await page.locator(".dr.sd .drawer.assets button", { hasText: "音效" }).first().click();
  await expect(page.locator(".toast", { hasText: "音效库有 1 个音效无法读取，已跳过：坏掉的音效" })).toBeVisible();
  await page.locator(".toast").getByRole("button").first().click();
  await expect(page.locator(".toast")).toHaveCount(0);
  await expect(page.locator(".dr.sd .sfx-row")).toHaveCount(1);
  const sfxRow = page.locator(".dr.sd .sfx-row", { hasText: "轻剑挥斩" }).first();
  const cue = page.locator(".dr.sd .clip.sfx.is-cue").filter({ hasText: "脚步" }).first();
  await sfxRow.dragTo(cue);
  await expect(page.locator(".dr.sd .clip.sfx.is-cue")).toHaveCount(3);
  await expect(page.locator(".dr.sd .clip.sfx:not(.is-cue)")).toHaveCount(3);
  await expect(page.locator('.dr.sd .clip.sfx:not(.is-cue)[title*="F042"]')).toHaveCount(1);

  await page.locator('.dr.sd .stage-head button[aria-label*="撤销"], .dr.sd .stage-head button[title*="撤销"]').first().click();
  await expect(page.locator(".dr.sd .clip.sfx.is-cue")).toHaveCount(4);
  await expect(page.locator(".dr.sd .clip.sfx:not(.is-cue)")).toHaveCount(2);
});
