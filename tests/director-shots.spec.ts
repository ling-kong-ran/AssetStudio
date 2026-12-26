import { readFileSync } from "node:fs";
import { test, type Page } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import { timeScale } from "../src/director/model";
import type { CameraTrack, Shot } from "../src/types";
import { expect, SLOW } from "./fixtures/vfxWorkshop";

const DRAFT = "asset-studio.v1.scene-director-draft";

/* The shots of a scene on the time line, in the inspector and on the stage. Real daemon, real model, software WebGL. */
test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(60_000));

/** The director with one person in it. The scene is there from the start: with software WebGL every command would wait for several pictures. */
async function openDirector(page: Page, commands: WorkspaceCommand[] = []) {
  const body = readFileSync(new URL("../bridges/mannequins/male_mannequin.glb", import.meta.url));
  const made = await page.request.post("/__studio/api/assets?name=figure.glb", { data: body, headers: { "Content-Type": "model/gltf-binary", "X-Studio-Client": "workspace" } });
  expect(made.ok(), await made.text()).toBe(true);
  const assetId = (await made.json()).id as string;
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => void stored.set(key, value) }, { draftKey: DRAFT });
  for (const command of [{ type: "actor.add", actor: { assetId, name: "人偶", role: "character", x: 1 } } as WorkspaceCommand, ...commands])
    expect(bus.dispatchCommand(command).error).toBeUndefined();
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (!localStorage.getItem(key)) localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  await expect(page.locator(".dr.sd .rail")).toBeVisible({ timeout: SLOW * 2 });
  await expect(page.locator(".picture-area")).toHaveAttribute("data-through", "true", { timeout: SLOW });
}
/** The scene as the draft keeps it. */
const scene = async (page: Page) => {
  const draft = await page.evaluate((key) => localStorage.getItem(key)!, DRAFT);
  return new WorkspaceBus({ getItem: () => draft, setItem: () => {} }).readWorkspace().scene;
};
const starts = async (page: Page) => (await scene(page)).shots.map((shot) => shot.from);
/** The cameras the daemon works out for the shots as they are after `act`. */
async function baked(page: Page, act: () => Promise<unknown>, wanted: (shots: Shot[]) => boolean): Promise<CameraTrack> {
  const answer = page.waitForResponse((r) => r.url().includes("/production/scene/shots/bake") && r.ok() && wanted(r.request().postDataJSON().scene.shots), { timeout: SLOW });
  await act();
  return (await answer).json();
}
const lane = (page: Page) => page.getByTestId("shot-lane");
const clickAt = async (page: Page, frame: number) => {
  const ruler = page.locator(".tl-ruler"), box = (await ruler.boundingBox())!, { fps, frames } = await scene(page);
  await ruler.click({ position: { x: (box.width * timeScale(fps, frames).x(frame + 0.5)) / 100, y: 8 } });
  await expect(page.getByTestId("stage-readout")).toContainText(`F${String(frame).padStart(3, "0")}`);
};
const cameraOf = (track: CameraTrack, frame: number) => track.position.slice(frame * 3, frame * 3 + 3);

test("镜头轨：切开、改取景、拖动边界、用自由视图定机位、删除，画面和格式里的镜头一致", async ({ page }, info) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await openDirector(page);
  const clips = lane(page).locator(".clip.shot"), readout = page.getByTestId("stage-readout");
  await expect(clips).toHaveCount(1);
  await page.screenshot({ path: info.outputPath("one.png") });

  await clickAt(page, 60);
  await page.getByRole("button", { name: "在播放头切开镜头" }).click();
  await expect.poll(() => starts(page)).toEqual([0, 60]);
  await expect(clips.nth(1)).toHaveAttribute("aria-pressed", "true");

  // A ready framing writes the fields of the shot, and only that shot's camera changes.
  const before = (await scene(page)).shots;
  const track = await baked(page, () => page.getByRole("button", { name: "特写", exact: true }).click(), (shots) => shots[1]?.frame?.height?.[0] === 0.85);
  const [first, second] = (await scene(page)).shots;
  expect(first).toEqual(before[0]);
  expect(second.frame).toMatchObject({ height: [0.85, 1], side: before[1].frame!.side });
  expect(cameraOf(track, 59)).not.toEqual(cameraOf(track, 60));
  expect(track.shots.map(({ from, to }) => [from, to])).toEqual([[0, 59], [60, track.frames - 1]]);
  await page.waitForTimeout(800); // the picture is drawn on the next frames
  await page.screenshot({ path: info.outputPath("close.png") });

  // The fields stand as the format has them: a number goes straight into the shot.
  const mm = page.getByRole("textbox", { name: "焦距", exact: false }).first();
  await mm.fill("85");
  await mm.press("Enter");
  await expect.poll(async () => (await scene(page)).shots[1].lens.mm).toBe(85);
  await expect(readout).toContainText("85 mm");

  // Where a shot begins counts once the field is left: its first digits would already push the cut about.
  const begins = page.getByRole("textbox", { name: "镜头起始帧" });
  await begins.fill("72");
  expect(await starts(page)).toEqual([0, 60]);
  await begins.press("Escape");
  await expect(begins).toHaveValue("60");
  expect(await starts(page)).toEqual([0, 60]);
  await begins.fill("72");
  await begins.press("Enter");
  await expect.poll(() => starts(page)).toEqual([0, 72]);
  await begins.press("ArrowDown");
  await expect.poll(() => starts(page)).toEqual([0, 71]);
  await begins.fill("60");
  await begins.press("Enter");
  await expect.poll(() => starts(page)).toEqual([0, 60]);

  // Trimming moves the cut; the frames go to the neighbour.
  const edge = clips.nth(1).locator(".shot-edge"), from = (await edge.boundingBox())!, wide = (await lane(page).boundingBox())!.width;
  await page.mouse.move(from.x + 3, from.y + 10);
  await page.mouse.down();
  await page.mouse.move(from.x + 3 + (wide * 20) / 90, from.y + 10, { steps: 4 });
  await page.mouse.up();
  await expect.poll(async () => (await starts(page))[1]).toBeGreaterThan(70);

  // The free view changes nothing until it is written into the shot at the playhead.
  const kept = (await scene(page)).shots, trimmed = kept[1].from;
  await clickAt(page, 10);
  await page.getByRole("radio", { name: "自由视图" }).click();
  await expect(page.locator(".picture-area")).toHaveAttribute("data-through", "false");
  const stage = (await page.locator(".three-viewport canvas").first().boundingBox())!;
  await page.mouse.move(stage.x + stage.width * 0.25, stage.y + stage.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(stage.x + stage.width * 0.4, stage.y + stage.height * 0.35, { steps: 4 });
  await page.mouse.up();
  await page.screenshot({ path: info.outputPath("free.png") });
  expect((await scene(page)).shots).toEqual(kept);
  const posed = await baked(page, () => page.getByRole("button", { name: "用作镜头" }).click(), (shots) => !!shots[0].pose);
  const [fixed, other] = (await scene(page)).shots;
  expect(fixed.frame).toBeUndefined();
  cameraOf(posed, 10).forEach((v, i) => expect(v).toBeCloseTo(fixed.pose!.position[i], 3));
  expect(other).toEqual(kept[1]);
  await expect(page.getByRole("radio", { name: "镜头视图" })).toHaveAttribute("aria-checked", "true");

  // The first shot is gone: the next one begins the scene.
  await clips.first().focus();
  await page.keyboard.press("Delete");
  await expect.poll(async () => (await scene(page)).shots.map((shot) => [shot.id, shot.from])).toEqual([[kept[1].id, 0]]);
  expect(trimmed).toBeGreaterThan(0);

  // The stage shows the picture that is exported, whatever its shape.
  await page.getByRole("button", { name: "画面尺寸" }).click();
  await page.locator(".as-ctx-item", { hasText: "9:16" }).click();
  await expect.poll(async () => {
    const area = (await page.locator(".picture-area").boundingBox())!;
    return area.width / area.height;
  }).toBeCloseTo(9 / 16, 2);
  await page.waitForTimeout(800);
  await page.screenshot({ path: info.outputPath("tall.png") });
  expect(errors).toEqual([]);
});

test("起伏的地面：站到地面就是站在坡上，镜头检查说的也是同一个高度", async ({ page }) => {
  test.setTimeout(400_000);
  const grey = { color: "#9b9ea2", rough: 0.85, metal: 0 };
  const set = {
    sky: { type: "colors", top: "#d3d7dc", horizon: "#c2c7cd", ground: "#8b8e92", strength: 250 }, lights: [], finish: { exposure: 8.5 },
    ground: { material: grey, size: 60, relief: { flat: 0, height: 2, scale: 6, sharp: 0.3, seed: 5 } },
  };
  const sunk = async (y: (height: number) => boolean) => {
    const answer = await page.waitForResponse((r) => r.url().includes("/production/scene/shots/bake") && r.ok() && y(r.request().postDataJSON().scene.actors[0].y), { timeout: SLOW * 2 });
    return ((await answer.json()) as CameraTrack).findings.filter(({ code }) => code === "SUNK").map(({ what }) => what);
  };
  const before = sunk((y) => y === 0), after = sunk((y) => y > 0);
  await openDirector(page, [{ type: "scene.update", patch: { set } } as WorkspaceCommand]);
  const [said] = await before;
  await page.locator(".outline .row", { hasText: "人偶" }).click();
  // The button works as soon as the hills are on the stage.
  await expect(async () => {
    await page.getByRole("button", { name: "站到地面" }).click();
    expect((await scene(page)).actors[0].y).toBeGreaterThan(0.1);
  }).toPass({ timeout: SLOW });
  const { y } = (await scene(page)).actors[0];
  expect(Math.abs(Number(/改成 (-?[\d.]+)/.exec(said)![1]) - y)).toBeLessThan(0.15);
  expect(await after).toEqual([]);
});

test("界面缺的图片补上以后，导演台不再说它缺", async ({ page }) => {
  test.setTimeout(400_000);
  const gone = "0123456789abcdef.png", headers = { "X-Studio-Client": "workspace" };
  const ask = async (way: "post" | "put", path: string, data: unknown) => {
    const answer = await page.request[way](`/__studio/api/ui${path}`, { headers, data });
    expect(answer.ok(), await answer.text()).toBe(true);
    return (await answer.json()).document;
  };
  const empty = await ask("post", "/projects", { name: "缺图", width: 320, height: 180 });
  const [board] = empty.artboards, projectId = empty.projectId;
  const whole = await ask("put", "/document", { projectId, document: { ...empty, artboards: [{ ...board, root: { ...board.root, children: [{ id: "face", type: "image", width: 64, height: 64, fit: "cover", asset: gone }] } }] } });
  await openDirector(page, [{ type: "scene.update", patch: { ui: [{ id: "menu", projectId, artboardId: board.id, from: 0, to: 60, order: 0 }] } } as WorkspaceCommand]);
  const said = page.locator(".dir-stage").getByText(gone);
  await expect(said).toBeVisible({ timeout: SLOW * 2 });
  await ask("put", "/document", { projectId, document: { ...whole, artboards: empty.artboards } });
  await page.evaluate(() => window.dispatchEvent(new CustomEvent("studio-ui-changed")));
  await expect(said).toHaveCount(0);
  // Somebody changes it in the workshop beside the scene.
  await page.keyboard.press("Control+\\");
  await page.getByRole("button", { name: "UI 矢量", exact: true }).click({ timeout: SLOW });
  await page.locator(".uiv-root").getByRole("button", { name: "撤销", exact: true }).click({ timeout: SLOW });
  await expect(said).toBeVisible();
});

test("保存更新同一个场景，另存为才多出一个", async ({ page }) => {
  test.setTimeout(400_000);
  await openDirector(page);
  const name = `镜头测试 ${Date.now()}`;
  const mine = async () => {
    const rows = (await (await page.request.get("/__studio/api/scenes", { headers: { "X-Studio-Client": "workspace" } })).json()).scenes as { id: string; name: string; revision: number }[];
    return Object.fromEntries(rows.filter((row) => row.name.startsWith(name)).map(({ name, revision }) => [name, revision]));
  };
  const save = page.locator(".dr.sd").getByRole("button", { name: "保存", exact: true });
  await save.click();
  await page.getByLabel("场景名称").fill(name);
  await page.locator(".scene-dialog").getByRole("button", { name: "保存", exact: true }).click();
  await expect.poll(mine).toEqual({ [name]: 1 });
  await expect(page.locator(".unsaved")).toHaveCount(0);

  await clickAt(page, 30);
  await page.getByRole("button", { name: "在播放头切开镜头" }).click();
  await expect(page.locator(".unsaved")).toHaveCount(1);
  await save.click();
  await expect.poll(mine).toEqual({ [name]: 2 });
  await expect(page.locator(".unsaved")).toHaveCount(0);

  await page.getByRole("button", { name: "另存为" }).click();
  await page.getByLabel("场景名称").fill(`${name} 二`);
  await page.locator(".scene-dialog").getByRole("button", { name: "保存", exact: true }).click();
  await expect.poll(mine).toEqual({ [name]: 2, [`${name} 二`]: 1 });
});
