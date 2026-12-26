import { readFileSync } from "node:fs";
import { expect, test, type APIRequestContext, type Page, type Request } from "@playwright/test";
import { soundField, soundOption } from "../src/sfx/labels";
import type { SoundDesign, SoundFormat } from "../src/sfx/model";
import type { FieldSpecs } from "../src/shell/FormatFields";
import type { Scene, SceneActor } from "../src/types";
import { WorkspaceBus } from "../src/commandBus";
import { loadTables } from "./fixtures/sceneFormat";
import { openDirector } from "./fixtures/vfxWorkshop";

/* The sound workshop with the real daemon, and the sounds of a scene: what a rule or an open place asks for, and where the
   sound goes that is made or found for it. */

const API = "/__studio/api", HEADERS = { "X-Studio-Client": "workspace" };
const DRAFT = "asset-studio.v1.scene-director-draft";

/** A struck plate with dust falling after it: two layers that sound different. */
const PLATE: SoundDesign = {
  seconds: 0.6, loop: false, loudness: -24,
  layers: [
    { name: "plate", gain: 0, source: { type: "hits", events: [{ t: 0 }], strike: 0.2, modes: [{ freq: 700, gain: 0, ring: 0.3 }] } },
    { name: "dust", start: 0.1, seconds: 0.4, gain: -6, source: { type: "noise", slope: -3 } },
  ],
};

/** A third of a second of a low tone, as a recording a person brings. */
function hum(): Buffer {
  const rate = 8000, samples = Int16Array.from({ length: rate * 0.3 }, (_, i) => 9000 * Math.sin((2 * Math.PI * 180 * i) / rate));
  const head = Buffer.from("RIFF    WAVEfmt                     data    ", "latin1");
  [[4, 36 + samples.byteLength], [16, 16], [24, rate], [28, rate * 2], [40, samples.byteLength]].forEach(([at, value]) => head.writeUInt32LE(value, at));
  [[20, 1], [22, 1], [32, 2], [34, 16]].forEach(([at, value]) => head.writeUInt16LE(value, at));
  return Buffer.concat([head, Buffer.from(samples.buffer)]);
}

async function begin(page: Page, draft?: string) {
  await page.addInitScript(([key, value]) => {
    localStorage.setItem("asset-studio.theme", "dark");
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (value && !localStorage.getItem(key)) localStorage.setItem(key, value);
  }, [DRAFT, draft ?? ""] as const);
}

const bring = (request: APIRequestContext, name: string) =>
  request.post(`${API}/production/sfx/import?${new URLSearchParams({ name, category: "voice" })}`, { headers: HEADERS, data: hum() });

test("声音方案的每个字段和选项在界面里都有名字", async ({ request }) => {
  const format = (await (await request.get(`${API}/production/sfx/format`, { headers: HEADERS })).json()) as SoundFormat;
  const bare: string[] = [];
  const walk = (owner: string, fields: FieldSpecs) => {
    for (const [name, spec] of Object.entries(fields)) {
      if (soundField(owner, name) === name) bare.push(`${owner}.${name}`);
      if (Array.isArray(spec.options)) bare.push(...spec.options.filter((one) => soundOption(one) === one));
      else for (const [kind, own] of Object.entries(spec.options ?? {})) {
        if (soundOption(kind) === kind) bare.push(kind);
        walk(kind, own);
      }
      if (spec.fields) walk(name, spec.fields);
    }
  };
  walk("design", format.fields);
  // The layers are not a field, they are the desk.
  expect(bare.filter((one) => one !== "design.layers")).toEqual([]);
});

test("改一层能马上重新听到，存下之前音效库不变；存下的几条变体算一组，删掉用过的录音也不受影响", async ({ page, request }) => {
  const post = (route: string, data: object) => request.post(API + route, { headers: HEADERS, data });
  const name = `铁板-${Date.now()}`;
  const saved = await post("/production/sfx/save", { design: PLATE, clips: {}, seed: 3, name, category: "sfx", prompt: "", takes: [0] });
  expect(saved.status(), await saved.text()).toBe(200);
  const entry = ((await saved.json()) as { audio: { id: string }[] }).audio[0].id, made = [entry];
  const voice = `喊声-${Date.now()}`, brought = await bring(request, voice);
  expect(brought.status(), await brought.text()).toBe(200);
  const recording = ((await brought.json()) as { audio: { id: string } }).audio.id;
  made.push(recording);
  const sent: { route: string; body: any }[] = [];
  page.on("request", (r: Request) => {
    const route = new URL(r.url()).pathname.replace(API, "");
    if (r.method() === "POST" && route.startsWith("/production/sfx/")) sent.push({ route, body: r.postDataJSON() });
  });
  const of = (route: string) => sent.filter((one) => one.route === route).map((one) => one.body);
  try {
    await begin(page);
    await page.goto("/");
    await page.getByRole("button", { name: "音效工坊", exact: true }).click();
    await page.locator(".sfx-root .rail button", { hasText: "我的音效" }).click();
    await page.locator(".sfx-lib-row", { hasText: name }).locator(".row-main").click();
    const desk = page.getByRole("region", { name: "图层" }), inspector = page.locator(".sfx-insp");
    await expect(desk.locator(".sfx-track")).toHaveCount(2);

    // One layer is changed: it is rendered by itself, the other layer as it was.
    await desk.getByRole("button", { name: /^dust/ }).click();
    const answer = page.waitForResponse((r) => r.url().endsWith("/production/sfx/render") && r.request().postDataJSON().design.layers[1]?.source.slope === -9);
    const slope = inspector.getByRole("textbox", { name: "高频多少" });
    await slope.fill("-9");
    await slope.press("Enter");
    expect((await answer).status()).toBe(200);
    expect(of("/production/sfx/render").at(-1).design.layers[0]).toEqual(PLATE.layers[0]);
    // Listening to a single layer is no change to the sound.
    await desk.getByRole("button", { name: "只听「dust」" }).click();
    await expect.poll(() => of("/production/sfx/render").at(-1).design.layers.map((one: { name: string }) => one.name)).toEqual(["dust"]);
    await desk.getByRole("button", { name: "只听「dust」" }).click();
    const listed = async () => ((await (await request.get(`${API}/production/sfx/library`, { headers: HEADERS })).json()) as { items: { id: string; name: string; group: string }[] }).items.filter((one) => one.name.startsWith(name));
    expect(of("/production/sfx/save")).toEqual([]);
    expect(await listed()).toHaveLength(1);
    // A recording of one's own comes in as a layer.
    const row = page.locator(".sfx-lib-row", { hasText: voice });
    await row.hover();
    await row.getByRole("button", { name: /加进当前声音/ }).click();
    await expect(desk.locator(".sfx-track")).toHaveCount(3);

    // Two takes are kept. They are stored as they were heard, and the sound it came from stays.
    await inspector.locator(".sfx-takes .check-row").nth(1).click();
    await inspector.getByRole("button", { name: "存下 2 条" }).click();
    const dialog = page.getByRole("dialog", { name: "存为我的音效" });
    await dialog.getByLabel("名称").fill(`${name} 新`);
    await dialog.getByRole("button", { name: "保存" }).click();
    await expect(dialog).toHaveCount(0);
    const now = await listed();
    made.push(...now.map((one) => one.id).filter((id) => id !== entry));
    expect(of("/production/sfx/save")).toMatchObject([{ takes: [0, 1], design: { layers: [{ name: "plate" }, { name: "dust", source: { slope: -9 } }, { name: voice }] } }]);
    expect(now).toHaveLength(3);
    expect(new Set(now.filter((one) => one.id !== entry).map((one) => one.group)).size).toBe(1);

    // What was saved is whole by itself: work goes on, and back, when the recording it was made with is gone.
    await request.delete(`${API}/production/sfx/${recording}`, { headers: HEADERS });
    const heard = () => page.waitForResponse((r) => r.url().endsWith("/production/sfx/render"));
    await desk.getByRole("button", { name: /^dust/ }).click();
    const changed = heard();
    await slope.fill("-6");
    await slope.press("Enter");
    expect((await changed).status()).toBe(200);
    const back = heard();
    await page.locator(".sfx-root").getByRole("button", { name: /^撤销/ }).click();
    expect((await back).status()).toBe(200);
  } finally {
    for (const id of made) await request.delete(`${API}/production/sfx/${id}`, { headers: HEADERS });
  }
});

test("名字很长又带表情的录音能加进声音两次；几条一起删时断了一次，剩下的再删一次就好", async ({ page, request }) => {
  const post = (route: string, data: object) => request.post(API + route, { headers: HEADERS, data });
  const name = `石板-${Date.now()}`, voice = `${Date.now()}`.padEnd(39, "啊") + "🥁🥁", made: string[] = [];
  try {
    const saved = await post("/production/sfx/save", { design: PLATE, clips: {}, seed: 3, name, category: "sfx", prompt: "", takes: [0, 1, 2] });
    expect(saved.status(), await saved.text()).toBe(200);
    made.push(...((await saved.json()) as { audio: { id: string }[] }).audio.map((one) => one.id));
    const brought = await bring(request, voice);
    made.push(((await brought.json()) as { audio: { id: string } }).audio.id);
    await begin(page);
    await page.goto("/");
    await page.getByRole("button", { name: "音效工坊", exact: true }).click();
    await page.locator(".sfx-root .rail button", { hasText: "我的音效" }).click();
    const group = page.locator(".sfx-takes-row", { hasText: name }), takes = group.locator(".is-take"), inspector = page.locator(".sfx-insp");
    await group.locator(".sfx-takes-head").click();
    await takes.nth(1).locator(".row-main").click();
    // The sound is called what it was called when it was made, without the number of the take.
    await expect(page.locator(".sfx-status").first()).toContainText(`已打开 ${name} ·`);
    // Clicked again while another take is on the desk, the entry comes back.
    await inspector.getByRole("button", { name: "听变体 1" }).click();
    await takes.nth(1).locator(".row-main").click();
    await expect(inspector.getByRole("button", { name: "听变体 2" })).toHaveAttribute("aria-pressed", "true");

    const row = page.locator(`.sfx-lib-row[title^="${voice}"]`);
    for (const count of [3, 4]) {
      const heard = page.waitForResponse((r) => r.url().endsWith("/production/sfx/render") && r.request().postDataJSON().design.layers.length === count);
      await row.hover();
      await row.getByRole("button", { name: /加进当前声音/ }).click();
      expect((await heard).status()).toBe(200);
    }

    // The second of three cannot be deleted at first.
    let refuse = true;
    await page.route(`**${API}/production/sfx/${made[1]}`, (r) => (refuse && r.request().method() === "DELETE" ? r.fulfill({ status: 503, json: { detail: "服务正在重启" } }) : r.fallback()));
    await group.locator(".sfx-takes-head").click({ button: "right" });
    await page.getByText("删除全部 3 条变体").click();
    const dialog = page.getByRole("dialog");
    await dialog.getByRole("button", { name: "删除", exact: true }).click();
    await expect(dialog.getByRole("alert")).toContainText("服务正在重启");
    await expect(takes).toHaveCount(2);
    refuse = false;
    // Meanwhile another window has deleted the last one.
    expect((await request.delete(`${API}/production/sfx/${made[2]}`, { headers: HEADERS })).ok()).toBe(true);
    await dialog.getByRole("button", { name: "删除", exact: true }).click();
    await expect(dialog).toHaveCount(0);
    await expect(group).toHaveCount(0);
  } finally {
    for (const id of made) await request.delete(`${API}/production/sfx/${id}`, { headers: HEADERS });
  }
});

/* ---------- sounds of the scene ---------- */
const sound = (id: string, name: string) => ({
  id, name, prompt: "", category: "sfx", durationSec: 0.4, sampleRate: 44100, size: 10, waveform: [0.2, 0.9, 0.4], spectrum: [], createdAt: 1, loop: false, designed: true,
  group: "", seed: 1, tags: [], source: "design", warnings: [], url: `${API}/production/sfx/file/${id}`, fileRoute: `/production/sfx/file/${id}`,
});
const BOOT = sound("b0b0b0b0b0b0b0b0", "靴子落地"), GATE = sound("a1a1a1a1a1a1a1a1", "铁门关上");
const silence = Buffer.concat([Buffer.from("RIFF\x2c\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x44\xac\0\0\x88\x58\x01\0\x02\0\x10\0data\x08\0\0\0", "latin1"), Buffer.alloc(8)]);

/** The library as a test wants it. What is pushed to it is there the next time it is asked for. */
async function serveSounds(page: Page, items: object[]) {
  await page.route(`**${API}/production/sfx/library`, (r) => r.fulfill({ json: { items, unreadable: [] } }));
  await page.route(`**${API}/production/sfx/file/*`, (r) => r.fulfill({ body: silence, contentType: "audio/wav" }));
}
async function draftWith(request: Parameters<typeof loadTables>[0], actor?: object) {
  await loadTables(request);
  const kept = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (k) => kept.get(k) ?? null, setItem: (k, v) => void kept.set(k, v) }, { draftKey: DRAFT });
  expect(bus.dispatchCommand(actor ? { type: "actor.add", actor: actor as Partial<SceneActor> & { assetId: string } } : { type: "scene.rename", name: "门厅" }).error).toBeUndefined();
  return kept.get(DRAFT)!;
}
const clips = (page: Page) => page.locator(".dr.sd .tl-lane .clip.sfx:not(.is-cue)"), missing = (page: Page) => page.locator(".dr.sd .tl-lane .clip.sfx.is-cue");
/** Deals the first sound of the first actor to the contacts `feet` answers, or says that its skeleton is not mapped; words are why it fails. */
async function serveDeal(page: Page, feet: () => number[] | string | null) {
  const asked: { scene: Scene; row?: string }[] = [];
  await page.route(`**${API}/production/scene/sounds/deal`, (r) => {
    const body = r.request().postDataJSON() as { scene: Scene; row?: string }, [actor] = body.scene.actors, [rule] = actor.sounds!, frames = feet();
    asked.push(body);
    const place = { row: actor.id, sound: rule.id };
    if (typeof frames === "string") return r.fulfill({ status: 503, json: { detail: frames } });
    if (!frames) return r.fulfill({ json: { audioClips: body.scene.audioClips, timeline: [], open: [], notes: [{ ...place, code: "RIG_MAP_REQUIRED", text: "先给模型对应骨架", assetId: actor.assetId, missing: ["foot_l"] }] } });
    return r.fulfill({ json: { open: [], notes: [], timeline: frames.map((frame) => ({ ...place, clip: `deal-${frame}`, frame: actor.startFrame + frame, eventFrame: actor.startFrame + frame, slot: "left_foot", motionSeconds: frame / body.scene.fps })), audioClips: frames.map((frame) => ({ id: `deal-${frame}`, audioId: BOOT.id, name: BOOT.name, url: BOOT.url, startFrame: actor.startFrame + frame, durationSec: 0.4, volume: rule.volume, muted: false, category: "sfx", by: place })) } });
  });
  return asked;
}
const undo = (page: Page) => page.locator(".dr.sd .stage-head").getByRole("button", { name: /^撤销/ }).click();

test("角色的声音配在每次脚落地：缺骨架会说明去哪里补，没排成能重试，排好的跟着角色走，一次撤销全部收回", async ({ page, request }) => {
  let feet: number[] | string | null = null;
  await serveSounds(page, [BOOT]);
  const asked = await serveDeal(page, () => feet);
  await begin(page, await draftWith(request, { assetId: "walker", name: "旅人", role: "character" }));
  await openDirector(page);
  await page.locator(".dr.sd .drawer").getByText("旅人").first().click();
  const section = page.locator(".dr.sd .insp .section", { has: page.getByRole("button", { name: "加一个声音", exact: true }) });
  await section.getByRole("button", { name: "加一个声音", exact: true }).last().click();
  // Without words or a sound there is nothing to keep yet.
  expect(asked).toHaveLength(0);
  await section.getByRole("button", { name: "从音效库选" }).click();
  await section.getByRole("option", { name: "靴子落地" }).click();
  await section.getByLabel("什么时候").selectOption("contacts");
  await expect.poll(() => asked.at(-1)?.scene.actors[0].sounds).toMatchObject([{ audioIds: [BOOT.id], when: { type: "contacts" } }]);
  await expect(section.getByRole("alert")).toContainText("先给模型对应骨架");
  await expect(section.getByRole("button", { name: "去补骨架" })).toBeVisible();

  feet = "服务正在重启";
  await section.getByRole("button", { name: "重试" }).click();
  await expect(section.getByRole("alert")).toContainText("服务正在重启");
  feet = [6, 21, 36];
  await section.getByRole("button", { name: "重试" }).click();
  await expect(clips(page)).toHaveCount(3);
  await section.getByText("事件预演", { exact: false }).click();
  await expect(section.locator("details").getByRole("button", { name: /→ F/ })).toHaveCount(3);
  await expect(section.getByRole("alert")).toHaveCount(0);
  // The actor begins later, and its steps with it. Undone, both are where they were.
  const at = () => clips(page).evaluateAll((all) => all.map((one) => /F(\d+)/.exec(one.getAttribute("title") ?? "")?.[1]).sort());
  expect(await at()).toEqual(["006", "021", "036"]);
  const start = page.locator(".dr.sd .insp").getByRole("textbox", { name: "起始帧" });
  await start.fill("10");
  await start.press("Enter");
  await expect.poll(at).toEqual(["016", "031", "046"]);
  await undo(page);
  await expect.poll(at).toEqual(["006", "021", "036"]);
});

test("窗口在排好之前关掉的场景：再打开时补上声音，已有声音的不动，这一步能撤销", async ({ page, request }) => {
  await serveSounds(page, [BOOT]);
  await serveDeal(page, () => [6, 21]);
  await begin(page, await draftWith(request, { assetId: "walker", name: "旅人", role: "character", sounds: [{ id: "steps", audioIds: [BOOT.id], when: { type: "contacts" }, volume: 1, spread: 0, seed: 1 }] }));
  await openDirector(page);
  await expect(clips(page)).toHaveCount(2);
  await undo(page);
  await expect(clips(page)).toHaveCount(0);
});

test("写一句话要一个声音：先占住这一帧，做好并留下后自己放进去", async ({ page, request }) => {
  const library = [BOOT] as object[], run = { id: "run-gate", title: "铁门", status: "running", pending: 0, error: null as string | null, digest: null as object | null };
  const started: { workflow: string; input: Record<string, unknown> }[] = [];
  await serveSounds(page, library);
  await page.route(`**${API}/workflow/runs`, (r) => {
    if (r.request().method() !== "POST") return r.fallback();
    started.push(r.request().postDataJSON());
    return r.fulfill({ json: { run } });
  });
  await page.route(`**${API}/workflow/runs/run-gate`, (r) => r.fulfill({ json: { run } }));
  await begin(page, await draftWith(request));
  await openDirector(page);
  await page.locator(".dr.sd .timeline").getByRole("button", { name: "在这一帧加一个声音" }).click();
  const box = page.getByRole("dialog", { name: "在这一帧加一个声音" });
  await box.getByLabel("想听到什么").fill("铁门在身后重重关上");
  await box.getByRole("button", { name: "做这个声音" }).click();
  await expect(missing(page)).toHaveCount(1);
  const place = /F\d+/.exec((await missing(page).getAttribute("aria-label")) ?? "")![0];
  await expect.poll(() => started.map((one) => one.input.prompt)).toEqual(["铁门在身后重重关上"]);
  // What is seen at that moment goes along, and the time line stays where it was.
  const [seen] = started[0].input.attachments as { kind: string; name: string; path: string }[];
  expect([seen.kind, seen.name]).toEqual(["image", `F${Number(place.slice(1))}.png`]);
  expect(readFileSync(seen.path).subarray(1, 4).toString()).toBe("PNG");
  const inspector = page.locator(".dr.sd .insp");
  await expect(inspector.getByRole("status")).toContainText("正在做");
  run.pending = 1;
  await expect(inspector.getByRole("button", { name: "去试听" })).toBeVisible();

  // The window is opened again in between: the place is remembered.
  await page.reload();
  await openDirector(page);
  await expect(missing(page)).toHaveClass(/is-waiting/);
  library.push(GATE);
  Object.assign(run, { status: "completed", pending: 0, digest: { assetId: GATE.id, audioIds: [GATE.id], passed: true, summary: "" } });
  await expect(clips(page)).toHaveCount(1);
  await expect(clips(page)).toHaveAttribute("title", new RegExp(`铁门关上 · ${place}`));
  await expect(missing(page)).toHaveCount(0);
});

test("发送到引擎工程：一组变体一起送，工程里已有时更新它，包里的提醒显示出来", async ({ page }) => {
  const takes = [1, 2].map((n) => ({ ...sound(`c${n}c${n}c${n}c${n}c${n}c${n}c${n}c${n}`, `石板 ${n}`), group: "stone" })), bodies: object[] = [];
  await serveSounds(page, takes);
  await page.route(`**${API}/production/sfx/*/design`, (r) => r.fulfill({ json: { design: PLATE, clips: {}, seed: 1, take: 0 } }));
  await page.route(`**${API}/production/placed/godot?*`, (r) => r.fulfill({ json: { delivered: bodies.length > 0, updatable: [], unreadable: [] } }));
  await page.route(`**${API}/production/sfx/send/godot`, (r) => {
    bodies.push(r.request().postDataJSON());
    return r.fulfill({ json: { path: "res://sfx/stone", reused: false, updated: bodies.length > 1, notes: ["在 AudioStreamPlayer3D 里使用"] } });
  });
  await begin(page);
  await page.addInitScript(() => localStorage.setItem("asset-studio.model.engine-folders", JSON.stringify({ godot: "D:/games/quarry" })));
  await page.goto("/");
  await page.getByRole("button", { name: "音效工坊", exact: true }).click();
  await page.locator(".sfx-root .rail button", { hasText: "我的音效" }).click();
  await page.locator(".sfx-lib-row .row-main", { hasText: "石板" }).first().click();
  await page.getByRole("button", { name: "导出与发送" }).click();
  const dialog = page.getByRole("dialog", { name: "导出与发送" });
  await dialog.getByRole("radio", { name: "Godot" }).click();
  await expect(dialog).toContainText("quarry");
  await dialog.getByRole("button", { name: "发送到工程" }).click();
  await expect(dialog.getByRole("status")).toContainText("已发送到 Godot 工程：res://sfx/stone");
  await expect(dialog.getByRole("status")).toContainText("在 AudioStreamPlayer3D 里使用");
  await dialog.getByRole("button", { name: "发送到工程" }).click();
  await expect(dialog.getByRole("status")).toContainText("已更新 Godot 工程里的声音");
  expect(bodies).toEqual([1, 2].map(() => ({ ids: takes.map((one) => one.id), projectPath: "D:/games/quarry" })));
});
