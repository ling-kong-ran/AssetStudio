import { expect as baseExpect, test, type Page } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import { design, fields } from "./fixtures/vfxDesigns";

/* What the user is told when something could not be read, and the choices auto-foley needs before it makes a sound. */

const expect = baseExpect.configure({ timeout: 20_000 });
const DIRECTOR_DRAFT = "asset-studio.v1.scene-director-draft";

/** The draft the director stores after these commands. */
function draftAfter(commands: WorkspaceCommand[]): string {
  const values = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (k) => values.get(k) ?? null, setItem: (k, v) => void values.set(k, v) }, { draftKey: DIRECTOR_DRAFT });
  for (const command of commands) expect(bus.dispatchCommand(command).error).toBeUndefined();
  return values.get(DIRECTOR_DRAFT)!;
}
const effect = (markers: Record<string, { phase: string; frame: number }> = {}): WorkspaceCommand => {
  const graph = design("shield");
  return {
    type: "item.add", assetId: "vfx.test_shield", vfx: { ...graph, design: { ...graph.design, markers } },
    preset: { ...fields("shield"), category: fields("shield").category as never, description: "" },
  };
};

async function start(page: Page, draft?: string) {
  test.setTimeout(240_000); // WebGL is drawn in software here
  page.setDefaultTimeout(60_000);
  await page.addInitScript(([key, value]) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (value) localStorage.setItem(key, value);
  }, [DIRECTOR_DRAFT, draft ?? ""] as const);
  await page.goto("/");
}
const openDirector = async (page: Page) => {
  await page.locator("button", { hasText: "导演台" }).first().click();
  await expect(page.locator(".dr.sd .timeline")).toBeVisible({ timeout: 60_000 });
};

test("损坏的本地记录：启动后提示一次，在运行环境里逐个列出文件和原因", async ({ page }, info) => {
  const path = "/library/agent_turns/turn_1/turn.json";
  await page.route("**/__studio/api/production/status", async (r) => {
    const real = await (await r.fetch()).json();
    await r.fulfill({ json: { ...real, damagedRecords: [{ path, detail: "Expecting value: line 1 column 1" }] } });
  });
  await start(page);
  const notice = page.locator(".toast", { hasText: "有 1 条本地记录已损坏" });
  await expect(notice).toBeVisible({ timeout: 60_000 });
  // Closed is closed: another workshop does not bring the same notice back.
  await notice.getByRole("button").click();
  await openDirector(page);
  await expect(notice).toHaveCount(0);
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "env" } })));
  const pane = page.locator('.sw-window[data-pane="env"]');
  await expect(pane).toContainText("已损坏的本地记录");
  await expect(pane).toContainText(path);
  await expect(pane).toContainText("Expecting value");
  await pane.getByText(path).scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("environment.png") });
});

test("打开保存的场景时，读不出的条目被点名，其余照常打开", async ({ page }, info) => {
  const scene = {
    name: "港口", items: [],
    actors: [],
    audioClips: [
      { id: "c1", audioId: "a1", name: "海浪", url: "/x.wav", startFrame: 10, durationSec: 1.5, category: "ambient" },
      { id: "c2", audioId: "a2", name: "钟声", url: "/x.wav", startFrame: 40, durationSec: 1, category: "music" },
    ],
  };
  const row = { id: "scene-1", name: "港口", description: "", actorCount: 0, vfxCount: 0, audioCount: 2, createdAt: 1, updatedAt: 1 };
  await page.route(/\/__studio\/api\/scenes(\?.*)?$/, (r) => r.request().method() === "GET" ? r.fulfill({ json: { ok: true, scenes: [row] } }) : r.fallback());
  await page.route("**/__studio/api/scenes/scene-1", (r) => r.fulfill({ json: { ok: true, scene: { ...row, scene } } }));
  await start(page);
  await openDirector(page);
  await page.locator(".dr.sd .stage-head").getByRole("button", { name: /场景/ }).first().click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("港口");
  await page.screenshot({ path: info.outputPath("scene-dialog.png") });
  await dialog.getByText("港口").first().click();
  await expect(page.getByText(/场景里有 1 项无法读取.*钟声/).first()).toBeVisible();
  await page.screenshot({ path: info.outputPath("scene-skipped.png") });
  await expect(page.locator(".dr.sd .tl-lane .clip.sfx")).toHaveCount(1);
});

test("特效的配音：选齐类别、材质、轻重后才写进场景，自动卡点带着它发送，提示逐条显示", async ({ page }, info) => {
  const bodies: Array<Record<string, unknown>> = [];
  await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { items: [], unreadable: [] } }));
  await page.route("**/__studio/api/production/sfx/status", (r) => r.fulfill({ json: { sources: ["recipe"] } }));
  await page.route("**/__studio/api/production/sfx/classes", (r) => r.fulfill({ json: { classes: [
    { id: "footstep", loop: false, materials: ["stone", "snow"], unavailableMaterials: ["snow"], lengthSec: [0.2, 0.6], loudness: -18 },
    { id: "explosion", loop: false, materials: [], unavailableMaterials: [], lengthSec: [1, 3], loudness: -10 },
  ] } }));
  await page.route("**/__studio/api/production/sfx/auto-foley", async (r) => {
    bodies.push(r.request().postDataJSON());
    await r.fulfill({ json: { ok: true, summary: "已安排 0 个拟音点", clips: [], cues: [], notes: [], warnings: ["角色还没有选脚步的地面"] } });
  });
  await start(page, draftAfter([effect({ impact: { phase: "hold", frame: 10 } })]));
  await openDirector(page);
  // The effect that was just added is the selected one.
  const inspector = page.locator(".dr.sd");
  const sound = inspector.getByLabel("声音类别");
  await expect(sound).toHaveValue("");
  await sound.selectOption("footstep");
  const material = inspector.getByLabel("材质", { exact: true });
  await expect(material.locator("option", { hasText: "还没有声音" })).toBeDisabled();
  await material.selectOption("stone");
  await expect(inspector.getByText("选齐后才会生效。")).toBeVisible();
  await material.scrollIntoViewIfNeeded();
  await page.screenshot({ path: info.outputPath("sound-fields.png") });

  // Not complete yet: auto-foley gets no sound for the effect.
  const run = page.getByRole("button", { name: "AI 自动卡点" }).first();
  await run.click();
  await expect.poll(() => bodies.length).toBe(1);
  expect((bodies[0].items as Array<Record<string, unknown>>)[0].sound).toBeUndefined();
  await expect(page.getByText(/已安排 0 个拟音点 · 角色还没有选脚步的地面/).first()).toBeVisible();

  await inspector.getByLabel("轻重", { exact: true }).selectOption("heavy");
  await expect(inspector.getByText("选齐后才会生效。")).toHaveCount(0);
  await run.click();
  await expect.poll(() => bodies.length).toBe(2);
  expect((bodies[1].items as Array<Record<string, unknown>>)[0].sound).toEqual({ soundClass: "footstep", material: "stone", weight: "heavy" });

  // It plays when the effect starts, or at a moment the design names; changing the weight keeps that moment.
  const moment = inspector.getByLabel("播放时刻");
  await expect(moment).toHaveValue("");
  await moment.selectOption("impact");
  await inspector.getByLabel("轻重", { exact: true }).selectOption("light");
  await run.click();
  await expect.poll(() => bodies.length).toBe(3);
  expect((bodies[2].items as Array<Record<string, unknown>>)[0].sound).toEqual({ soundClass: "footstep", material: "stone", weight: "light", marker: "impact" });

  await sound.selectOption("");
  await run.click();
  await expect.poll(() => bodies.length).toBe(4);
  expect((bodies[3].items as Array<Record<string, unknown>>)[0].sound).toBeUndefined();
});
