import { test } from "@playwright/test";
import { expect, serveCatalogue, type CataloguePreset } from "./fixtures/vfxWorkshop";

// The left panel of the VFX workshop (src/AssetLibrary.tsx) in two short and two long languages: category tabs, filter buttons, tag chips, the price badge on a thumbnail, the unlock bar under a
// card, a card's name and tags. Long German and Russian words used to run together, be cut mid-word or stick out of
// their card. Nothing may extend beyond its parent's box or be clipped (scrollWidth, scrollHeight), and nothing is
// shortened with an ellipsis: what does not fit wraps. The tabs keep apart from each other. The widths are the default window, the smallest desktop
// window (840 px, desktop/main.cjs) and a phone. One card per state a preset can be in for the account.

const PANEL_PRESETS: CataloguePreset[] = [
  { slug: "free", name: "Kreuzhieb der Sturmklinge", state: "download", tags: ["Fliegendes Schwert", "Klingenwirbel"] },
  { slug: "credits", name: "Verheerende Feuerlawine", state: "locked", tier: "credits", price: 10, tags: ["Flächenschaden", "Feuer"] },
  { slug: "plan_credits", name: "Magiekreis der Ewigkeit", state: "locked", tier: "credits", access: "plan", price: 15, tags: ["Zauberkreis", "Ritual"] },
  { slug: "plan", name: "Himmelsspalter Nebelwand", state: "locked", tier: "plan", access: "plan", tags: ["Nebel", "Himmel"] },
  { slug: "unlocked", name: "Eisstachel Verwüstung", state: "download", tier: "credits", price: 10, access: "granted", unlocked: true, tags: ["Eisstacheln", "Frost"] },
  { slug: "expired", name: "Donnerhammer Erschütterung", state: "expired", tier: "credits", price: 10, access: "plan", unlocked: true, tags: ["Donner", "Aufprall"] },
  { slug: "online", name: "Rauchsäule Verpuffung", state: "online_required", tier: "credits", price: 10, access: "granted", unlocked: true, tags: ["Verpuffung", "Rauch"] },
];

/** What is wrong with the panel's layout right now, as readable lines (none when it is right). */
async function layoutProblems(page: import("@playwright/test").Page) {
  return page.evaluate(async () => {
    await new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn)));
    const checks: Array<[string, string]> = [
      [".asset-library-heading > *", ".asset-library-heading"],
      [".asset-filter-row button", ".asset-filter-row"],
      [".asset-filter-row button", ".asset-library"],
      [".asset-tag-chip", ".asset-tag-row"],
      [".as-vfx-price-badge", ".asset-tile-cover"],
      [".as-vfx-unlock-bar", ".as-vfx-tile-wrap"],
      [".asset-tile-caption strong", ".asset-tile"],
      [".asset-tile-meta", ".asset-tile"],
      [".asset-tile-tag", ".asset-tile"],
    ];
    const problems: string[] = [];
    const library = document.querySelector(".asset-library")!;
    for (const [selector, parentSelector] of checks) {
      for (const element of library.querySelectorAll<HTMLElement>(selector)) {
        const parent = element.closest<HTMLElement>(parentSelector);
        const text = (element.textContent ?? "").trim().replace(/\s+/g, " ");
        if (!parent) continue;
        const box = element.getBoundingClientRect();
        const outer = parent.getBoundingClientRect();
        if (box.width === 0 || box.height === 0) continue;
        // A row that scrolls up and down (the tag cloud) may hold chips below its visible part.
        const scrollsDown = ["auto", "scroll"].includes(getComputedStyle(parent).overflowY);
        const below = scrollsDown ? false : box.top < outer.top - 0.5 || box.bottom > outer.bottom + 0.5;
        if (box.left < outer.left - 0.5 || box.right > outer.right + 0.5 || below)
          problems.push(`${selector} "${text}" sticks out of ${parentSelector}`);
        if (element.scrollWidth > element.clientWidth + 1 || element.scrollHeight > element.clientHeight + 1)
          problems.push(`${selector} "${text}" is clipped (${element.scrollWidth}x${element.scrollHeight} in ${element.clientWidth}x${element.clientHeight})`);
        const style = getComputedStyle(element);
        if (style.textOverflow === "ellipsis" && element.scrollWidth > element.clientWidth)
          problems.push(`${selector} "${text}" is shortened with an ellipsis`);
      }
    }
    const tabs = [...library.querySelector(".asset-filter-row")!.querySelectorAll("button")].map((b) => ({ text: b.textContent, box: b.getBoundingClientRect() }));
    tabs.forEach((a, i) => tabs.slice(i + 1).forEach((b) => {
      const sameLine = a.box.top < b.box.bottom && b.box.top < a.box.bottom;
      const gap = Math.max(b.box.left - a.box.right, a.box.left - b.box.right);
      if (sameLine && gap < 2) problems.push(`the tabs "${a.text}" and "${b.text}" are ${gap} px apart`);
    }));
    const scroll = library.querySelector<HTMLElement>(".asset-library-scroll")!;
    if (scroll.scrollWidth > scroll.clientWidth + 1) problems.push("the card list scrolls sideways");
    return problems;
  });
}

for (const [lang, name] of [["zh-CN", "中文"], ["en", "英语"], ["de", "德语"], ["ru", "俄语"]] as const) {
  test(`特效库左侧面板在${name}下：标签、徽标、解锁条、名称和标签在三种窗口宽度里都不超出所在框、不被截断、不相互重叠`, async ({ page }) => {
    await serveCatalogue(page, { signedIn: true, presets: PANEL_PRESETS });
    await page.setViewportSize({ width: 1440, height: 900 });
    await page.addInitScript((l) => localStorage.setItem("assetstudio.locale", l), lang);
    await page.goto("/");
    // The navigation is redrawn while the language file loads: click again until the workshop is the current one.
    const nav = page.locator(".wsnav button").nth(2);
    await expect(async () => {
      await nav.click({ timeout: 20_000 });
      await expect(nav).toHaveAttribute("aria-current", "page");
    }).toPass({ timeout: 120_000 });
    await expect(page.locator(".asset-tile")).toHaveCount(PANEL_PRESETS.length, { timeout: 120_000 });
    await expect(page.locator(".as-vfx-price-badge")).toHaveCount(PANEL_PRESETS.length - 1);
    await page.evaluate(() => document.fonts.ready);
    for (const [width, height] of [[1440, 900], [840, 600], [390, 844]] as const) {
      await page.setViewportSize({ width, height });
      if (width < 700) await page.locator("button.mobile-tab").first().click();
      const tabs = page.locator(".asset-filter-row").first().locator("button");
      await expect(tabs).toHaveCount(4);
      await expect(tabs.first()).toBeVisible();
      await expect(page.locator(".asset-tile").first()).toBeVisible();
      // The words and the layout settle after the first paint (the language file, the pictures): wait for that.
      await expect.poll(() => layoutProblems(page), { message: `${width} px`, timeout: 20_000 }).toEqual([]);
    }
  });
}
