import { readFileSync, writeFileSync } from "node:fs";
import { expect, test, type Page } from "@playwright/test";
import { WorkspaceBus } from "../src/commandBus";
import { anotherFile } from "./fixtures/motionClip";
import { goTo, openIn } from "./fixtures/workshop";
import { openDesign, openDirector, runCommand } from "./fixtures/vfxWorkshop";
import { apart, forget, headers, jobAsset, library, openMotion, posable, still } from "./motion-stage";

const DRAFT = "asset-studio.v1.scene-director-draft";
const PENDING = "asset-studio.pending.motion";

async function pending(page: Page) {
  return page.evaluate((key) => JSON.parse(sessionStorage.getItem(key) ?? "null"), PENDING);
}

async function scene(page: Page) {
  const draft = await page.evaluate((key) => localStorage.getItem(key), DRAFT);
  const bus = new WorkspaceBus({ getItem: (key) => key === DRAFT ? draft : null, setItem: () => {} }, { draftKey: DRAFT });
  return bus.readWorkspace().scene;
}

test("单次动作绑定时保留收势，从动作工坊送到导演台后保持末帧", async ({ page }, info) => {
  test.setTimeout(400_000);
  const before = await library(page);
  try {
    await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
    const posted = await page.request.post("/__studio/api/assets?category=rigged_char&name=subject.glb", {
      headers: { ...headers, "Content-Type": "model/gltf-binary" },
      data: anotherFile(readFileSync("bridges/mannequins/female_mannequin.glb")),
    });
    expect(posted.ok(), await posted.text()).toBe(true);
    const { id: subject } = await posted.json();
    const mapped = await page.request.post("/__studio/api/production/motion/rig-map/" + subject, {
      headers, data: { boneMap: {}, skeletonStandard: "assetstudio_mannequin" },
    });
    expect(mapped.ok(), await mapped.text()).toBe(true);
    const clip = await jobAsset(page, "/production/motion/preset", { presetId: "arc_bound", targetModelId: null });
    await openIn(page, "动作工坊");
    const row = page.locator(".mo-lib-row.is-selected");
    await expect(row).toHaveCount(1);
    const send = async () => {
      await row.click({ button: "right" });
      await page.getByText("加入场景合成（留在本页）", { exact: true }).click();
    };
    const path = "**/__studio/api/production/motion/playback/" + clip + "?clipIndex=0";
    await page.route(path, (route) => route.fulfill({ status: 422, json: { detail: "动作播放设置暂时不可用" } }), { times: 1 });
    await send();
    await expect(page.getByText("动作播放设置暂时不可用", { exact: false }).first()).toBeVisible();
    expect((await scene(page)).actors).toHaveLength(0);
    await send();
    const save = page.getByRole("button", { name: "绑定并加入场景" });
    await expect(save).toBeDisabled();
    expect((await scene(page)).actors).toHaveLength(0);
    await page.getByRole("button", { name: "取消", exact: true }).click();
    await expect(page.getByRole("button", { name: "保存到 3D 模型库" })).toBeVisible();
    await send();
    await page.getByLabel("选择目标角色模型").selectOption(subject);
    const bound = page.waitForRequest("**/__studio/api/production/motion/retarget/" + clip);
    // The binding really runs. Keep its result pending in this tab while the user edits the same scene.
    const jobs = "**/__studio/api/production/jobs/*";
    await page.route(jobs, (route) => route.fulfill({ status: 200, json: { status: "running" } }));
    await save.click();
    expect((await bound).postDataJSON()).toMatchObject({ modelId: subject, loopBlendFrames: 0 });
    await expect.poll(() => pending(page)).toMatchObject({ after: { kind: "addActor", open: false } });
    const task = await pending(page);
    await goTo(page, "特效工坊");
    await runCommand(page, { type: "scene.update", patch: { frames: 182 } });
    await page.unroute(jobs);
    await goTo(page, "动作工坊");
    await expect.poll(async () => (await scene(page)).actors).toMatchObject([{ loop: false }]);
    expect(await pending(page)).toBeNull();
    expect((await scene(page)).frames).toBe(182);
    const [actor] = (await scene(page)).actors;
    expect([clip, subject]).not.toContain(actor.assetId);
    expect(await library(page)).toContain(actor.assetId);
    await expect(page.getByRole("button", { name: "动作工坊", exact: true })).toHaveAttribute("aria-current", "page");

    // Add a design through the VFX workshop, explicitly attach it and place it on the landing.
    await goTo(page, "特效工坊");
    await openDesign(page, "melee_slash", "落地试片");
    await page.getByRole("button", { name: "发送到场景" }).click();
    await openDirector(page);
    const panel = page.locator(".dr.sd .insp");
    await panel.getByRole("combobox", { name: "目标角色" }).selectOption(actor.id);
    const bone = panel.getByRole("combobox", { name: "绑定骨骼插槽" });
    await expect(bone).toHaveValue("");
    expect((await scene(page)).items[0].socketBinding).toBeUndefined();
    await bone.selectOption("RightToeBase");
    const start = panel.getByRole("textbox", { name: /^起始帧/ });
    await start.fill("64");
    await start.press("Enter");
    const target = { actorId: actor.id, boneName: "RightToeBase", mode: "follow" };
    await expect.poll(async () => (await scene(page)).items).toMatchObject([{ startFrame: 64, socketBinding: target }]);
    const y = panel.getByRole("textbox", { name: "Y 高度" });
    await y.fill("0.2");
    await y.press("Enter");
    await panel.getByRole("radio", { name: /开始后留在原地/ }).click();
    const placed = { startFrame: 64, y: .2, socketBinding: { ...target, mode: "detach_at_start" } };
    await expect.poll(async () => (await scene(page)).items).toMatchObject([placed]);
    const shot = async (frame: number, name: string) => {
      const { data } = await runCommand(page, { type: "viewport.capture", target: "scene", frame, maxWidth: 640 });
      expect(data.problems).toBeUndefined();
      expect(Number(data.frame)).toBe(frame);
      expect(data.imageDataUrl).toMatch(/^data:image\/png;base64,/);
      const bytes = Buffer.from(data.imageDataUrl.split(",")[1], "base64");
      writeFileSync(info.outputPath(name + ".png"), bytes);
      return bytes;
    };
    // A shot framing the entire scene would also move when a visible effect is hidden.
    const { id, name, from, lens } = (await scene(page)).shots[0];
    const pose = { position: [3.5, 1.52, 8.4], target: [1.05, .85, 4.89] };
    await runCommand(page, { type: "shots.set", shots: [{ id, name, from, lens, pose }] });
    const beforeHit = await shot(63, "before");
    const hit = await shot(70, "after");
    const effect = (await scene(page)).items[0].id;
    const show = (visible: boolean) => runCommand(page, { type: "item.update", target: "scene", id: effect, patch: { visible } });
    await show(false);
    expect((await shot(63, "before-hidden")).equals(beforeHit)).toBe(true);
    expect((await shot(70, "after-hidden")).equals(hit)).toBe(false);
    const last = await shot(114, "end");
    expect((await shot(128, "held")).equals(last)).toBe(true);
    await show(true);
    await page.reload();
    await openDirector(page);
    expect((await scene(page)).actors).toMatchObject([{ id: actor.id, assetId: actor.assetId, loop: false }]);
    expect((await scene(page)).items).toMatchObject([placed]);

    // A stale task from another project must not add a duplicate even if it happens to name this same document.
    const reopen = async (after: Record<string, unknown>) => {
      await page.evaluate(([key, data]) => sessionStorage.setItem(key, data), [PENDING, JSON.stringify({ ...task, after })] as const);
      await goTo(page, "动作工坊");
      await expect(page.getByText("场景或项目已切换，未添加角色", { exact: false }).first()).toBeVisible();
      expect(await pending(page)).toBeNull();
    };
    await reopen({ ...task.after, projectId: task.after.projectId + "-other" });
    expect((await scene(page)).actors).toHaveLength(1);
    await goTo(page, "特效工坊");
    await runCommand(page, { type: "scene.new", target: "scene" });
    expect((await scene(page)).actors).toHaveLength(0);
    await reopen(task.after);
    expect((await scene(page)).actors).toHaveLength(0);
    expect(await library(page)).toContain(actor.assetId);
  } finally {
    await forget(page, before);
  }
});

test("内置动作的手动关键帧可保存、重开和继续调整", async ({ page }) => {
  const before = await library(page);
  try {
    await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
    await jobAsset(page, "/production/motion/preset", { presetId: "arc_bound", targetModelId: null });
    const head = page.getByLabel("关节", { exact: true });
    const pose = async () => {
      await openMotion(page);
      await posable(page);
      await page.getByRole("button", { name: "暂停", exact: true }).click();
      const ruler = (await page.locator(".mo-lanes .tl-ruler .mo-lane-in").boundingBox())!;
      const last = Number((await page.locator(".timecode .d").innerText()).replace("/", ""));
      await page.mouse.click(ruler.x + (ruler.width * 55) / last, ruler.y + 3);
      await expect(page.locator(".timecode .f")).toHaveText("F055");
      await head.selectOption("head");
      return still(page);
    };
    const original = await pose();
    await page.getByLabel("Y°", { exact: true }).fill("24");
    await page.keyboard.press("Tab");
    const changed = await still(page);
    expect(apart(original, changed).degrees).toBeGreaterThan(10);
    await page.getByRole("button", { name: /^应用 · / }).click();
    await expect(page.getByRole("button", { name: "应用", exact: true })).toBeDisabled();
    const again = await pose();
    expect(apart(changed, again).degrees).toBeLessThan(.05);
    expect(apart(changed, again).centimetres).toBeLessThan(.05);
    await page.locator('.mo-joint-lane .key[data-frame="55"]').click();
    await page.keyboard.press("Delete");
    await expect(page.locator('.mo-joint-lane .key[data-frame="55"]')).toHaveCount(0);
    expect(apart(original, await still(page)).degrees).toBeLessThan(.05);
  } finally {
    await forget(page, before);
  }
});
