import { expect, test } from "@playwright/test";

/* The director's "generate by class" chips: the daemon renders a class sound only with an explicit material (for a
   class that has materials) and weight, so the chip asks for both and sends exactly those fields. */
test("按类别生成音效先选材质和轻重，请求体带齐 soundClass、material、weight", async ({ page }) => {
  const bodies: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { items: [], unreadable: [] } }));
  await page.route("**/__studio/api/production/sfx/status", (r) => r.fulfill({ json: { sources: ["recipe"] } }));
  await page.route("**/__studio/api/production/sfx/classes", (r) =>
    r.fulfill({
      json: {
        classes: [
          { id: "footstep", loop: false, materials: ["stone", "wood", "snow"], unavailableMaterials: ["snow"], lengthSec: [0.2, 0.6], loudness: -18 },
          { id: "explosion", loop: false, materials: [], unavailableMaterials: [], lengthSec: [1, 3], loudness: -10 },
        ],
      },
    }),
  );
  await page.route("**/__studio/api/production/sfx/synthesize", async (r) => {
    bodies.push(r.request().postDataJSON());
    await r.fulfill({ status: 503, json: { detail: "no source", code: "SFX_NO_SOURCE" } });
  });
  await page.addInitScript(() => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
  });

  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  await page.locator(".dr.sd .rail .rail-item", { hasText: "资产库" }).click();
  await page.locator(".dr.sd .drawer.assets button", { hasText: "音效" }).first().click();

  // A class with materials: material first, then weight.
  await page.locator(".dr.sd .drawer.assets .chips .chip", { hasText: "脚步" }).click();
  await expect(page.locator(".as-ctx-header")).toHaveText("材质");
  expect(bodies).toHaveLength(0);
  // A material no source can make is shown with the reason and cannot be opened.
  await expect(page.locator(".as-ctx-sub-wrap", { hasText: "雪地（还没有声音）" }).locator("button").first()).toBeDisabled();
  await page.locator(".as-ctx-sub-wrap", { hasText: "木头" }).hover();
  await page.locator(".as-ctx-submenu .as-ctx-item", { hasText: "重" }).click();
  await expect.poll(() => bodies.length).toBe(1);
  expect(bodies[0]).toEqual({ soundClass: "footstep", material: "wood", weight: "heavy", name: "脚步", variations: 1 });

  // A class without materials: only the weight is asked, and no material is sent.
  await page.locator(".dr.sd .drawer.assets .chips .chip", { hasText: "爆炸" }).click();
  await expect(page.locator(".as-ctx-header")).toHaveText("轻重");
  await page.locator(".as-ctx-item", { hasText: "轻" }).click();
  await expect.poll(() => bodies.length).toBe(2);
  expect(bodies[1]).toEqual({ soundClass: "explosion", weight: "light", name: "爆炸", variations: 1 });
});
