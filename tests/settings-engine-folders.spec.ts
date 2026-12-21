import { expect, test, type Page } from "@playwright/test";

type Folder = { path: string; lastUsed: number };

const LONG =
  "/home/workspace/orca/projects/very-long-studio-name/clients/2026/winter-release/unity-projects/Assets/Characters/PlayerCharacter/Variants/HeroSet";
const THREE: Folder[] = [
  { path: "/home/workspace/games/UnityDemo", lastUsed: 1797400000 },
  { path: LONG, lastUsed: 1797300000 },
  { path: "D:\\Projects\\Godot\\Arena", lastUsed: 1797000000 },
];

// Set SHOTS_DIR to also write screenshots (reviewed by hand, not asserted).
const shotsDir = process.env.SHOTS_DIR;

const TEN: Folder[] = Array.from({ length: 10 }, (_, i) => ({
  path: `/home/workspace/games/Project${i + 1}`,
  lastUsed: 1797400000 - i * 86400,
}));

async function openAiPane(page: Page, locale: string, folders: Folder[]) {
  const removed: string[] = [];
  let current = [...folders];
  await page.addInitScript((loc) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", loc);
    localStorage.removeItem("asset-studio.settings-pane");
  }, locale);
  // The local Agent command-line box above the section, so the screenshots show both permission blocks.
  await page.route("**/__studio/api/production/agent-model/capabilities", (r) =>
    r.fulfill({
      json: {
        activeCli: "claude",
        activeCliLabel: "Claude Code",
        preferredCli: "auto",
        cliOrder: ["claude", "codex"],
        clis: {
          claude: { id: "claude", label: "Claude Code", binary: "claude", installed: true, path: "/usr/bin/claude", sandbox: "restricted" },
          codex: { id: "codex", label: "Codex CLI", binary: "codex", installed: true, path: "/usr/bin/codex", sandbox: "restricted" },
        },
        timeoutMinutes: 60,
      },
    }),
  );
  await page.route("**/__studio/api/production/agent-model/engine-folders", (r) =>
    r.fulfill({ json: { ok: true, folders: current } }),
  );
  await page.route("**/__studio/api/production/agent-model/engine-folders/remove", async (r) => {
    const { path } = r.request().postDataJSON() as { path: string };
    removed.push(path);
    current = current.filter((f) => f.path !== path);
    await r.fulfill({ json: { ok: true, removed: true, folders: current } });
  });
  await page.goto("/");
  // The app may still be mounting (a cold dev server, a locale loading): ask again until the window opens.
  await expect
    .poll(async () => {
      await page.evaluate(() => {
        window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "ai" } }));
      });
      return page.locator('.sw-window[data-pane="ai"]').count();
    }, { timeout: 20_000 })
    .toBeGreaterThan(0);
  const section = page.getByTestId("engine-folders");
  await section.scrollIntoViewIfNeeded();
  return { section, removed };
}

async function shot(page: Page, name: string, scrollTo = "engine-folders") {
  if (!shotsDir) return;
  await page.getByTestId(scrollTo).scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${shotsDir}/settings-engine-folders-${name}.png` });
}

test("工程目录列表：显示最近使用时间、可逐条移除，移除后立即生效", async ({ page }) => {
  const { section, removed } = await openAiPane(page, "zh-CN", THREE);
  const rows = section.getByTestId("engine-folder-row");
  await expect(rows).toHaveCount(3);
  await expect(page.getByText("Agent 可发布的引擎工程目录").first()).toBeVisible();
  await expect(page.getByText("Agent 只能把模型发布到其中", { exact: false })).toBeVisible();
  await expect(rows.first()).toContainText("最近使用");
  await expect(rows.first()).toContainText("UnityDemo");
  // The long path is shortened in the middle but the full value stays in the tooltip.
  await expect(rows.nth(1).locator(".sw-mtrunc")).toHaveAttribute("title", LONG);
  await shot(page, "three-entries");

  await rows.nth(1).getByRole("button", { name: "移除" }).click();
  await expect(rows).toHaveCount(2);
  expect(removed).toEqual([LONG]);
  await expect(section).not.toContainText("very-long-studio-name");

  await rows.first().getByRole("button", { name: "移除" }).click();
  await rows.first().getByRole("button", { name: "移除" }).click();
  await expect(rows).toHaveCount(0);
  await expect(section.getByTestId("engine-folders-empty")).toHaveText("还没有记住任何工程目录");
  expect(removed).toHaveLength(3);
});

test("工程目录列表：空列表", async ({ page }) => {
  const { section } = await openAiPane(page, "zh-CN", []);
  await expect(section.getByTestId("engine-folders-empty")).toBeVisible();
  await shot(page, "empty");
});

test("工程目录列表：窄窗口", async ({ page }) => {
  await page.setViewportSize({ width: 640, height: 820 });
  const { section } = await openAiPane(page, "zh-CN", THREE);
  await expect(section.getByTestId("engine-folder-row")).toHaveCount(3);
  // Nothing in the list pushes the window wider than the viewport.
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth);
  expect(overflow).toBe(false);
  await shot(page, "narrow");
});

test("工程目录列表：德语", async ({ page }) => {
  const { section } = await openAiPane(page, "de", THREE);
  await expect(page.getByText("Engine-Projektordner, in die Agenten veröffentlichen dürfen").first()).toBeVisible();
  await expect(section.getByTestId("engine-folder-row").first()).toContainText("Zuletzt verwendet");
  await expect(section.getByRole("button", { name: "Entfernen" }).first()).toBeVisible();
  await shot(page, "german");
});

test("工程目录列表：超过四条时先收起，可展开全部", async ({ page }) => {
  const { section, removed } = await openAiPane(page, "zh-CN", TEN);
  const rows = section.getByTestId("engine-folder-row");
  const toggle = page.getByTestId("engine-folders-toggle");
  await expect(rows).toHaveCount(4);
  await expect(rows.first()).toContainText("Project1");
  await expect(rows.nth(3)).toContainText("Project4");
  await expect(toggle).toHaveText("显示全部 10 个目录");
  await expect(toggle).toHaveAttribute("aria-expanded", "false");
  await shot(page, "ten-collapsed");

  await toggle.click();
  await expect(rows).toHaveCount(10);
  await expect(toggle).toHaveText("收起");
  await expect(toggle).toHaveAttribute("aria-expanded", "true");
  await shot(page, "ten-expanded", "engine-folders-toggle");

  await rows.nth(9).getByRole("button", { name: "移除" }).click();
  await expect(rows).toHaveCount(9);
  expect(removed).toEqual(["/home/workspace/games/Project10"]);
  await toggle.click();
  await expect(rows).toHaveCount(4);
  // Four or fewer left: no toggle.
  for (let i = 0; i < 5; i++) await rows.first().getByRole("button", { name: "移除" }).click();
  await expect(rows).toHaveCount(4);
  await expect(page.getByTestId("engine-folders-toggle")).toHaveCount(0);
});
