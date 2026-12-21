import { test } from "@playwright/test";
import { expect, openWorkshop, serveCatalogue } from "./fixtures/vfxWorkshop";

// Small things in the VFX workshop that were wrong when the workshop was first clicked through in a browser; each test
// belongs to one fix.

test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(60_000));

test("需要商业授权的预设，按钮通向方案页而不是官方上新", async ({ page }) => {
  await serveCatalogue(page, {
    signedIn: true,
    presets: [{ slug: "plan_shield", name: "商业护盾", state: "locked", tier: "plan" }],
  });
  await openWorkshop(page);
  await page.getByRole("button", { name: "需要商业授权" }).click();
  await expect(page.locator(".sw-window")).toHaveAttribute("data-pane", "plans");
});

// The category tabs of the library keep their words apart in every language: "Umgebung" and "Interagieren" once ran
// together because each tab was squeezed to a quarter of the row. The sizes are the default window, the smallest the
// desktop window can be (840 px, desktop/main.cjs) and a phone.
for (const [lang, name] of [["de", "德语"], ["ru", "俄语"]] as const) {
  for (const [width, height] of [[1440, 900], [840, 600], [390, 844]] as const) {
    test(`特效库的分类标签在${name}下不相互重叠，文字不溢出，窗口 ${width} 像素宽`, async ({ page }) => {
      await page.setViewportSize({ width, height });
      await page.addInitScript((l) => localStorage.setItem("assetstudio.locale", l), lang);
      await page.goto("/");
      const nav = page.locator(".wsnav button").nth(2);
      await expect(async () => {
        await nav.click({ timeout: 20_000 });
        await expect(nav).toHaveAttribute("aria-current", "page", { timeout: 10_000 });
      }).toPass({ timeout: 120_000 });
      if (width < 700) await page.locator("button.mobile-tab").first().click();
      const row = page.locator(".asset-filter-row").first();
      await expect(row).toBeVisible({ timeout: 60_000 });
      const tabs = await row.locator("button").evaluateAll((buttons) =>
        buttons.map((b) => {
          const r = b.getBoundingClientRect();
          return { text: b.textContent ?? "", x: r.x, y: r.y, w: r.width, h: r.height, clipped: b.scrollWidth > b.clientWidth };
        }),
      );
      expect(tabs).toHaveLength(4);
      for (const tab of tabs) expect(tab.clipped, `${tab.text} is wider than its tab`).toBe(false);
      for (let i = 0; i < tabs.length; i++)
        for (let j = i + 1; j < tabs.length; j++) {
          const a = tabs[i], b = tabs[j];
          const apart = a.x + a.w <= b.x || b.x + b.w <= a.x || a.y + a.h <= b.y || b.y + b.h <= a.y;
          expect(apart, `${a.text} and ${b.text} overlap`).toBe(true);
        }
      // Neighbours on one line keep a visible gap.
      for (let i = 0; i + 1 < tabs.length; i++)
        if (Math.abs(tabs[i].y - tabs[i + 1].y) < 2) expect(tabs[i + 1].x - (tabs[i].x + tabs[i].w)).toBeGreaterThanOrEqual(2);
      // And the row stays inside the panel.
      const panel = await page.locator(".asset-library").boundingBox();
      for (const tab of tabs) expect(tab.x + tab.w).toBeLessThanOrEqual(panel!.x + panel!.width + 0.5);
    });
  }
}
