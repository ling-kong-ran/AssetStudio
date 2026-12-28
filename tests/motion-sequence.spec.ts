import { expect, test } from "@playwright/test";
import { openIn } from "./fixtures/workshop";
import { forget, headers, jobAsset, library } from "./motion-stage";

test("多段动作按选择的片段、速度和过渡帧拼接，源动作相同只读一次目录", async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
  const assetId = "pair";
  const asset = { id: assetId, name: "双轨.glb", category: "motion_clip", motionCategory: "locomotion", source: "local" };
  await page.route("**/__studio/api/assets", (route) => route.fulfill({ json: { assets: [asset] } }));
  let reads = 0;
  let release!: () => void;
  const pending = new Promise<void>((resolve) => { release = resolve; });
  await page.route("**/__studio/api/production/motion/clips/pair", async (route) => {
    reads++;
    if (reads === 1) return route.fulfill({ status: 422, json: { detail: "目录暂时不可用" } });
    await pending;
    return route.fulfill({ json: { fps: 30, clips: [{ name: "段", duration: 1 }, { name: "段", duration: 2 }, { name: "坏", error: "没有时间戳" }] } });
  });
  await page.route("**/__studio/api/production/motion/sequence", (route) =>
    route.fulfill({ status: 422, json: { detail: "结束测试" } }));
  await openIn(page, "动作工坊");
  const row = page.locator(".mo-lib-row").filter({ hasText: "双轨" });
  await row.hover();
  await row.getByRole("button", { name: "加入动作拼接" }).click();
  await expect(page.locator(".mo-seq")).toContainText("目录暂时不可用");
  await page.locator(".mo-seq").getByRole("button", { name: "重试" }).click();
  await expect(page.locator(".mo-seq")).toContainText("正在读取片段");
  await expect(page.locator(".mo-seq")).not.toContainText("目录暂时不可用");
  release();
  const one = page.getByRole("button", { name: "拼接生成（1 段）" });
  await expect(one).toBeDisabled();
  await page.getByLabel("第 1 段的片段").selectOption("1");
  await expect(one).toBeEnabled();
  await page.getByLabel("第 1 段的片段").selectOption("");
  await page.getByLabel("添加动作到拼接序列").selectOption(assetId);
  const run = page.getByRole("button", { name: "拼接生成（2 段）" });
  await expect(run).toBeDisabled();
  await page.getByLabel("第 1 段的片段").selectOption("1");
  await page.getByLabel("第 2 段的片段").selectOption("2");
  await expect(page.locator(".mo-seq")).toContainText("没有时间戳");
  await expect(run).toBeDisabled();
  await page.getByLabel("第 2 段的片段").selectOption("0");
  const speed = page.locator(".mo-seq").getByLabel("速度", { exact: true });
  await speed.nth(0).fill("0.25");
  await speed.nth(1).fill("3");
  const blend = page.getByLabel("过渡帧", { exact: true });
  await blend.fill("12");
  await expect(page.locator(".mo-seq")).toContainText("变速后最多重叠 11 帧");
  await expect(run).toBeDisabled();
  await blend.fill("11");
  await expect(page.locator(".mo-seq-panel")).toContainText("合计 241 帧，时长 8.00 秒");
  await page.locator(".mo-seq-panel .check-row").filter({ hasText: "首尾无缝循环" }).click();
  await page.getByLabel("循环过渡帧").fill("241");
  await expect(run).toBeDisabled();
  await page.getByLabel("循环过渡帧").fill("71");
  const sent = page.waitForRequest("**/__studio/api/production/motion/sequence");
  await run.click();
  expect((await sent).postDataJSON()).toMatchObject({
    clips: [{ assetId, clipIndex: 1, speed: 0.25 }, { assetId, clipIndex: 0, speed: 3, blendFrames: 11 }],
    loopBlendFrames: 71,
  });
  expect(reads).toBe(2);
});

test("裁切可以另存单次动作，过渡按可用帧校验，保存后原动作仍在", async ({ page }) => {
  const before = await library(page);
  try {
    await page.addInitScript(() => localStorage.setItem("assetstudio.locale", "zh-CN"));
    const asset = await jobAsset(page, "/production/motion/preset", { presetId: "arc_bound", targetModelId: null });
    await openIn(page, "动作工坊");
    const edit = page.getByRole("button", { name: "裁切与循环" });
    await expect(edit).toBeEnabled();
    await edit.click();
    const panel = page.getByRole("dialog", { name: "裁切与循环" });
    await panel.getByLabel("从第几帧").fill("45");
    await panel.getByLabel("到第几帧").fill("57");
    const blend = panel.getByLabel("循环过渡帧");
    await expect(blend).toHaveValue("0");
    await blend.fill("13");
    const save = panel.getByRole("button", { name: "另存副本" });
    await expect(panel.getByRole("alert")).toContainText("12");
    await expect(save).toBeDisabled();
    await blend.fill("10");
    await expect(save).toBeEnabled();
    await expect(panel.getByText("保留水平位移")).toBeVisible();
    await blend.fill("0");
    const posted = page.waitForRequest("**/__studio/api/production/motion/trim/" + asset);
    await save.click();
    expect((await posted).postDataJSON()).toEqual({
      startFrame: 45, endFrame: 57, loopBlendFrames: 0, preserveRootMotion: true, replaceSource: false, clipIndex: 0,
    });
    await expect.poll(async () => (await library(page)).length).toBe(before.length + 2);
    const ids = await library(page);
    expect(ids).toContain(asset);
    const other = ids.find((id) => id !== asset && !before.includes(id));
    const info = await page.request.get("/__studio/api/production/motion/analyze/" + other, { headers });
    expect(await info.json()).toMatchObject({ frameCount: 13 });
    const play = await page.request.get("/__studio/api/production/motion/playback/" + other, { headers });
    expect(await play.json()).toMatchObject({ loop: false });
  } finally {
    await forget(page, before);
  }
});
