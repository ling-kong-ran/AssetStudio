import { expect, test, type Page } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import { blank } from "../src/scene/format";
import { loadTables } from "./fixtures/sceneFormat";
import { openDirector } from "./fixtures/vfxWorkshop";

/* What the user is told when something could not be read, and the sounds of the time line. */

const DIRECTOR_DRAFT = "asset-studio.v1.scene-director-draft";

test.beforeAll(({ request }) => loadTables(request));

/** The draft the director stores after these commands. */
function draftAfter(commands: WorkspaceCommand[]): string {
  const values = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (k) => values.get(k) ?? null, setItem: (k, v) => void values.set(k, v) }, { draftKey: DIRECTOR_DRAFT });
  for (const command of commands) expect(bus.dispatchCommand(command).error).toBeUndefined();
  return values.get(DIRECTOR_DRAFT)!;
}

async function start(page: Page, draft?: string) {
  await page.addInitScript(([key, value]) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (value) localStorage.setItem(key, value);
  }, [DIRECTOR_DRAFT, draft ?? ""] as const);
  await page.goto("/");
}

test("损坏的本地记录：启动后提示一次，在运行环境里逐个列出文件和原因", async ({ page }, info) => {
  const path = "/library/agent_turns/turn_1/turn.json";
  await page.route("**/__studio/api/production/status", async (r) => {
    const real = await (await r.fetch()).json();
    await r.fulfill({ json: { ...real, damagedRecords: [{ path, detail: "Expecting value: line 1 column 1" }] } });
  });
  await start(page);
  const notice = page.locator(".toast", { hasText: "有 1 条本地记录已损坏" });
  await expect(notice).toBeVisible();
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
  const sound = { url: "/x.wav", durationSec: 1.5, volume: 1, muted: false, category: "ambient" };
  const scene = {
    ...blank("港口"),
    audioClips: [
      { ...sound, id: "c1", audioId: "a1", name: "海浪", startFrame: 10 },
      { ...sound, id: "c2", audioId: "a2", name: "钟声", startFrame: 40, category: "music" },
    ],
  };
  const row = { id: "scene-1", name: "港口", description: "", actorCount: 0, vfxCount: 0, audioCount: 2, createdAt: 1, updatedAt: 1, revision: 1 };
  await page.route(/\/__studio\/api\/scenes(\?.*)?$/, (r) => r.request().method() === "GET" ? r.fulfill({ json: { ok: true, scenes: [row] } }) : r.fallback());
  await page.route("**/__studio/api/scenes/scene-1", (r) => r.fulfill({ json: { ok: true, scene: { ...row, scene, notes: [] } } }));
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
            waveform: [0.2, 0.9, 0.6, 0.3],
          },
          // One sound the timeline could not use: it is named, the others stay.
          { id: "sfx_broken", name: "坏掉的音效", url: "/x.wav", durationSec: 1, category: "music", waveform: [] },
        ],
      },
    }),
  );

  // A sound that is put into the scene is heard once: ten samples of silence.
  const silence = Buffer.concat([Buffer.from("RIFF\x38\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x44\xac\0\0\x88\x58\x01\0\x02\0\x10\0data\x14\0\0\0", "latin1"), Buffer.alloc(20)]);
  await page.route("**/__studio/api/production/sfx/sfx_sword_1/audio", (r) => r.fulfill({ body: silence, contentType: "audio/wav" }));

  const clip = { url: "/x.wav", volume: 0.9, muted: false, category: "sfx" as const, waveform: [0.4, 0.8] };
  await start(page, draftAfter([
    { type: "audio.add", audio: { ...clip, audioId: "a1", name: "石板脚步", startFrame: 12, durationSec: 1.5 } },
    { type: "audio.add", audio: { ...clip, audioId: "sfx_broken", name: "极短脚步", startFrame: 140, durationSec: 0.15 } },
    { type: "audioCue.merge", cues: [
      { startFrame: 18, name: "金属招架撞击", request: "刀刃撞上铁盾" }, { startFrame: 42, name: "骑士·脚步 #2", request: "靴子踩石板" },
      { startFrame: 102, name: "地牢氛围循环", request: "滴水的地牢" }, { startFrame: 171, name: "末帧挥剑收招", request: "剑收回鞘里" },
    ] },
  ]));
  await page.locator("button", { hasText: "导演台" }).first().click();
  await page.waitForSelector(".dr.sd .timeline");

  // Only the clip whose sound is gone from the library says so.
  await expect(page.locator(".dr.sd .clip.sfx.is-gone")).toHaveText("石板脚步");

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

  // However far the volume of a clip is pulled, one step takes it back.
  await page.locator(".dr.sd .clip.sfx:not(.is-cue)", { hasText: "石板脚步" }).click();
  const volume = page.locator(".dr.sd .insp").getByRole("slider", { name: /^音量/ });
  await expect(volume).toHaveValue("0.9");
  // In one go: between two key presses a busy computer takes longer than the rest that ends a pull.
  await volume.evaluate((handle: HTMLInputElement) => {
    const put = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
    for (const value of ["0.85", "0.8", "0.75", "0.7"]) {
      put.call(handle, value);
      handle.dispatchEvent(new Event("input", { bubbles: true }));
    }
  });
  await expect(volume).toHaveValue("0.7");
  await page.waitForTimeout(500);
  await page.locator('.dr.sd .stage-head button[aria-label*="撤销"], .dr.sd .stage-head button[title*="撤销"]').first().click();
  await expect(volume).toHaveValue("0.9");
});

test("读不出的音效单独列出并能删除，其余音效照常显示", async ({ page }, info) => {
  const deleted: string[] = [];
  const good = { id: "aaaaaaaaaaaa", name: "木门", prompt: "", source: "imported", url: "/x.wav", fileRoute: "/x.wav", durationSec: 1, sampleRate: 44100, size: 10, category: "sfx", waveform: [0.5], spectrum: [], tags: [], warnings: [], seed: 0, createdAt: 1, loop: false, designed: false, group: "" };
  const bad = { id: "bbbbbbbbbbbb", name: "旧铃声", detail: "unknown source" };
  await page.route("**/__studio/api/production/sfx/library", (r) => r.fulfill({ json: { items: [good], unreadable: deleted.length ? [] : [bad] } }));
  await page.route("**/__studio/api/production/sfx/bbbbbbbbbbbb/usage", (r) => r.fulfill({ json: { scenes: [], unreadable: 0 } }));
  await page.route("**/__studio/api/production/sfx/bbbbbbbbbbbb", (r) => {
    deleted.push(r.request().method());
    return r.fulfill({ json: { ok: true, id: bad.id } });
  });
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  await page.goto("/");
  await page.getByRole("button", { name: "音效工坊", exact: true }).click();
  await page.locator(".sfx-root .rail button", { hasText: "我的音效" }).click();
  const drawer = page.locator(".sfx-drawer");
  await expect(drawer.locator(".sfx-lib-row")).toHaveCount(1);
  await expect(drawer.locator(".sfx-unreadable")).toContainText("旧铃声");
  await page.screenshot({ path: info.outputPath("unreadable.png") });
  await drawer.locator(".sfx-unreadable").getByRole("button", { name: "删除「旧铃声」" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "删除" }).click();
  await expect(drawer.locator(".sfx-unreadable")).toHaveCount(0);
  expect(deleted).toEqual(["DELETE"]);
  await expect(drawer.locator(".sfx-lib-row")).toHaveCount(1);
});
