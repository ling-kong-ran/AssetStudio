import { expect, test, type Page } from "@playwright/test";

/** The size an image channel draws at: chosen next to its model, saved with the channel, offered for no other kind. */

// Set SHOTS_DIR to also write screenshots (reviewed by hand, not asserted).
const shotsDir = process.env.SHOTS_DIR;

const channel = (id: string, capability: string, name: string, model: string) => ({
  id, name, shortName: name, capability, kind: capability === "image" ? "image" : "llm", protocol: capability === "image" ? "openai_image" : "openai",
  requiresKey: true, configured: true, enabled: true, maskedKey: "sk-t...st", baseUrl: "https://api.example.com/v1",
  defaultBaseUrl: "https://api.example.com/v1", model, defaultModel: model, imageSize: "", cachedModels: [], placeholder: "sk-...",
  hint: "", builtin: true, isActive: true,
});

async function openChannels(page: Page, locale: string) {
  const saved: Record<string, unknown>[] = [];
  const providers = [channel("talk", "dialogue", "Talk", "talker"), channel("paint", "image", "Paint", "painter-2")];
  const answer = () => ({
    byokUnlimited: true, activeLlm: "talk", groups: [], templates: [], providers,
    imageSizes: ["1024x1024", "2048x2048", "4096x4096"],
  });
  await page.addInitScript((loc) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", loc);
    localStorage.removeItem("asset-studio.settings-pane");
  }, locale);
  await page.route("**/__studio/api/production/ai/keys", async (r) => {
    if (r.request().method() === "POST") {
      const body = r.request().postDataJSON() as Record<string, unknown>;
      saved.push(body);
      const row = providers.find((p) => p.id === body.providerId)!;
      if (body.imageSize !== undefined) row.imageSize = String(body.imageSize);
    }
    await r.fulfill({ json: answer() });
  });
  await page.goto("/");
  await expect
    .poll(async () => {
      await page.evaluate(() => {
        window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "ai" } }));
      });
      return page.locator('.sw-window[data-pane="ai"]').count();
    })
    .toBeGreaterThan(0);
  return { saved, pane: page.locator('.sw-window[data-pane="ai"]') };
}

test("生图渠道可以选图片尺寸，保存后仍是选过的，对话渠道没有这一项", async ({ page }) => {
  const { saved, pane } = await openChannels(page, "zh-CN");
  await expect(pane.locator(".as-cap-tab").first()).toBeVisible();
  await expect(pane.getByLabel("图片尺寸")).toHaveCount(0);
  await pane.locator(".as-cap-tab").nth(1).click();
  const size = pane.getByLabel("图片尺寸");
  await expect(size).toHaveValue("");
  await expect(size.locator("option")).toHaveText(["自动", "1024 × 1024", "2048 × 2048", "4096 × 4096"]);
  await size.selectOption("1024x1024");
  await size.scrollIntoViewIfNeeded();
  if (shotsDir) await page.screenshot({ path: `${shotsDir}/image-size-zh-CN.png` });
  await pane.getByRole("button", { name: "保存渠道配置" }).click();
  await expect.poll(() => saved.length).toBe(1);
  expect(saved[0]).toMatchObject({ providerId: "paint", imageSize: "1024x1024" });
  await expect(size).toHaveValue("1024x1024");
  // Another kind of channel is saved without a size.
  await pane.locator(".as-cap-tab").first().click();
  await expect(pane.getByLabel("图片尺寸")).toHaveCount(0);
});

test("德语界面里图片尺寸和旁边的设置一样排列", async ({ page }) => {
  const { pane } = await openChannels(page, "de");
  await pane.locator(".as-cap-tab").nth(1).click();
  const size = pane.getByLabel("Bildgröße");
  await size.scrollIntoViewIfNeeded();
  const [own, above] = await Promise.all([size.boundingBox(), pane.getByPlaceholder("https://api.example.com/v1").boundingBox()]);
  expect(own!.width).toBe(above!.width);
  expect(own!.height).toBe(above!.height);
  if (shotsDir) await page.screenshot({ path: `${shotsDir}/image-size-de.png` });
});
