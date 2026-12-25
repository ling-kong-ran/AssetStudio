import { expect, test, type Page } from "@playwright/test";

/** What the inputs of the picture tool of an MCP channel take: read from the tool, said by the person, kept with the channel. */

// Set SHOTS_DIR to also write screenshots (reviewed by hand, not asserted).
const shotsDir = process.env.SHOTS_DIR;

const NOTHING = { description: null, size: null, references: null, form: null };

const channel = (id: string, protocol: string, name: string, model: string) => ({
  id, name, shortName: name, capability: "image", protocol, requiresKey: protocol !== "mcp_image", configured: true, enabled: true,
  maskedKey: protocol === "mcp_image" ? null : "sk-t...st", baseUrl: protocol === "mcp_image" ? "http://127.0.0.1:8188/mcp" : "https://api.example.com/v1",
  defaultBaseUrl: "", model, defaultModel: model, imageSize: "", toolInputs: NOTHING as Record<string, unknown>, cachedModels: [] as string[],
  placeholder: "sk-...", hint: "", builtin: true, isActive: false,
});

// `odd`: an input called prompt is a number, and two texts could be the description. `plain` explains itself.
const TOOLS = [
  { name: "odd", settled: NOTHING, descriptions: ["title", "scene"], sizes: ["title", "scene"], numbers: ["prompt", "across", "down"],
    references: ["title", "scene", "after"], forms: {} },
  { name: "plain", settled: { ...NOTHING, description: "words", size: ["canvas"], references: "after" }, descriptions: ["words"], sizes: ["canvas"],
    numbers: [], references: ["after"], forms: { after: "path" } },
  { name: "bare", settled: { ...NOTHING, description: "words", size: [] }, descriptions: ["words"], sizes: [], numbers: [], references: [], forms: {} },
];

async function openChannels(page: Page, options: { locale?: string; unread?: boolean } = {}) {
  const saved: Record<string, unknown>[] = [];
  const tested: Record<string, unknown>[] = [];
  const providers = [channel("paint", "openai_image", "Paint", "painter-2"), channel("tools", "mcp_image", "Studio tools", "odd")];
  const listed = { ok: true, models: TOOLS.map((tool) => tool.name), tools: TOOLS, latencyMs: 12 };
  await page.addInitScript((loc) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", loc);
    localStorage.removeItem("asset-studio.settings-pane");
  }, options.locale ?? "zh-CN");
  await page.route("**/__studio/api/production/ai/keys", async (r) => {
    if (r.request().method() === "POST") {
      const body = r.request().postDataJSON() as Record<string, unknown>;
      saved.push(body);
      const row = providers.find((p) => p.id === body.providerId)!;
      row.model = String(body.model);
      row.toolInputs = (body.toolInputs as Record<string, unknown>) ?? NOTHING;
      row.cachedModels = (body.cachedModels as string[]) ?? row.cachedModels;
    }
    await r.fulfill({ json: { activeLlm: null, groups: [], templates: [], providers, imageSizes: ["1024x1024"] } });
  });
  await page.route("**/__studio/api/production/ai/keys/models", (r) => options.unread
    ? r.fulfill({ json: { ok: false, models: [], message: "no route to 127.0.0.1" } })
    : r.fulfill({ json: { ...listed, message: "3 tools" } }));
  await page.route("**/__studio/api/production/ai/keys/test", async (r) => {
    tested.push(r.request().postDataJSON() as Record<string, unknown>);
    await r.fulfill({ json: { ...listed, ok: false, message: "生图 MCP 的工具「odd」还没有选好「尺寸填到」" } });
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
  const pane = page.locator('.sw-window[data-pane="ai"]');
  await pane.locator(".as-cap-tab").nth(1).click();
  return { saved, tested, pane };
}

const FIELDS = ["画面描述填到", "尺寸填到", "参考图填到", "参考图的传法", "宽度填到", "高度填到"];

test("只有生图 MCP 渠道有工具输入项，选好后随渠道保存", async ({ page }) => {
  const { saved, tested, pane } = await openChannels(page);
  await expect(pane.getByLabel("图片尺寸")).toBeVisible();
  for (const field of FIELDS) await expect(pane.getByRole("combobox", { name: field, exact: true })).toHaveCount(0);

  await pane.getByRole("button", { name: /Studio tools/ }).click();
  const field = (name: string) => pane.getByRole("combobox", { name, exact: true });
  // Nothing is chosen for the person, also not where a name sounds right.
  await expect(field("画面描述填到").locator("option")).toHaveText(["请选择", "title", "scene"]);
  await expect(field("画面描述填到")).toHaveValue("");
  await expect(field("尺寸填到").locator("option")).toHaveText(["请选择", "title", "scene", "宽度和高度分开填", "这个工具不收尺寸"]);
  await expect(field("参考图的传法")).toHaveCount(0);

  await field("画面描述填到").selectOption("scene");
  await field("尺寸填到").selectOption({ label: "宽度和高度分开填" });
  await field("宽度填到").selectOption("across");
  await field("高度填到").selectOption("down");
  await field("参考图填到").selectOption("after");
  await field("参考图的传法").selectOption({ label: "图片数据（Base64）" });
  const said = { description: "scene", size: ["across", "down"], references: "after", form: "base64" };

  // The test tries what is in the form, before it is saved.
  await pane.getByRole("button", { name: "测试连通性" }).click();
  await expect(pane.locator(".as-status-box.err")).toContainText("还没有选好「尺寸填到」");
  expect(tested[0]).toMatchObject({ providerId: "tools", model: "odd", toolInputs: said });
  await pane.locator(".as-status-box.err").scrollIntoViewIfNeeded();
  if (shotsDir) await page.screenshot({ path: `${shotsDir}/tested-1440-zh-CN.png` });

  await pane.getByRole("button", { name: "保存渠道配置" }).click();
  await expect.poll(() => saved.length).toBe(1);
  expect(saved[0]).toMatchObject({ providerId: "tools", model: "odd", toolInputs: said });
  await expect(field("高度填到")).toHaveValue("down");

  // The inputs belong to the tool.
  await pane.locator(".as-model-chip", { hasText: "plain" }).click();
  await pane.locator(".as-model-chip", { hasText: "odd" }).click();
  await expect(field("画面描述填到")).toHaveValue("");
  await pane.getByRole("button", { name: "保存渠道配置" }).click();
  await expect.poll(() => saved.length).toBe(2);
  expect(saved[1].toolInputs).toEqual(NOTHING);

  // Another kind of channel is saved without them.
  await pane.getByRole("button", { name: /Paint/ }).click();
  await pane.getByRole("button", { name: "保存渠道配置" }).click();
  await expect.poll(() => saved.length).toBe(3);
  expect(saved[2]).not.toHaveProperty("toolInputs");
});

test("按类型能确定的输入项直接显示，并说明是怎么来的", async ({ page }) => {
  const { saved, pane } = await openChannels(page);
  await pane.getByRole("button", { name: /Studio tools/ }).click();
  const shown = (name: string) => pane.getByRole("combobox", { name, exact: true }).locator("option:checked");
  await pane.locator(".as-model-chip", { hasText: "plain" }).click();
  await expect(shown("画面描述填到")).toHaveText("words（按类型已确定）");
  await expect(shown("尺寸填到")).toHaveText("canvas（按类型已确定）");
  await expect(shown("参考图填到")).toHaveText("after（按类型已确定）");
  await expect(shown("参考图的传法")).toHaveText("文件路径（按类型已确定）");
  await pane.locator(".as-model-chip", { hasText: "bare" }).click();
  await expect(shown("尺寸填到")).toHaveText("不传尺寸（按类型已确定）");
  await expect(shown("参考图填到")).toHaveText("不收参考图（按类型已确定）");
  await expect(pane.getByRole("combobox", { name: "参考图填到", exact: true })).toBeDisabled();
  await pane.getByRole("button", { name: "保存渠道配置" }).click();
  await expect.poll(() => saved.length).toBe(1);
  expect(saved[0]).toMatchObject({ model: "bare", toolInputs: NOTHING });
});

test("读不到工具时说明原因，不显示空的选项", async ({ page }) => {
  const { pane } = await openChannels(page, { unread: true });
  await pane.getByRole("button", { name: /Studio tools/ }).click();
  await expect(pane.locator(".as-status-box.err")).toContainText("no route to 127.0.0.1");
  await expect(pane.getByRole("combobox", { name: "画面描述填到", exact: true })).toHaveCount(0);
});

const SHOTS = [
  { width: 1440, locale: "zh-CN" }, { width: 1100, locale: "zh-CN" }, { width: 1100, locale: "de" }, { width: 1440, locale: "ja" },
];
for (const { width, locale } of SHOTS) {
  test(`工具输入项在 ${width} 宽、${locale} 界面里排得整齐`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const { pane } = await openChannels(page, { locale });
    await pane.getByRole("button", { name: /Studio tools/ }).click();
    const grid = pane.locator(".as-field-grid-2").nth(1);
    const selects = grid.locator("select");
    await expect(selects).toHaveCount(3);
    await selects.nth(0).selectOption("scene");
    await selects.nth(1).selectOption("sides");
    await selects.nth(2).selectOption("across");
    await selects.nth(4).selectOption("after");
    await expect(selects).toHaveCount(6);
    await selects.last().scrollIntoViewIfNeeded();
    if (shotsDir) await page.screenshot({ path: `${shotsDir}/open-${width}-${locale}.png` });
    // Two columns of the same width, and no label or value is cut off or runs over.
    const boxes = await selects.evaluateAll((all) => all.map((one) => one.getBoundingClientRect().toJSON() as DOMRect));
    for (const [i, box] of boxes.entries()) {
      expect(Math.abs(box.width - boxes[0].width)).toBeLessThan(1);
      expect(Math.abs(box.top - boxes[i - (i % 2)].top)).toBeLessThan(1);
    }
    expect(await grid.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
    await pane.locator(".as-model-chip", { hasText: "plain" }).click();
    await selects.last().scrollIntoViewIfNeeded();
    if (shotsDir) await page.screenshot({ path: `${shotsDir}/settled-${width}-${locale}.png` });
  });
}
