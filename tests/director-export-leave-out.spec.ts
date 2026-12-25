import { test } from "@playwright/test";
import { WorkspaceBus } from "../src/commandBus";
import { expect, openDirector, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

const DRAFT = "asset-studio.v1.scene-director-draft";
const REASON = "Blender 放不了这些特效：两点连线。";

/* A package that cannot hold everything is made only after the person has seen what is missing and agreed. */
test("放不下的内容先列出来问一次，同意后才带着这份清单重新导出", async ({ page }) => {
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => void stored.set(key, value) }, { draftKey: DRAFT });
  expect(bus.dispatchCommand({
    type: "item.add", assetId: "vfx.test_held_lines", vfx: design("held_lines"),
    preset: { ...fields("held_lines"), category: fields("held_lines").category as never, description: "" },
  }).error).toBeUndefined();
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);

  // The same question for the direct export and for the start of the review workflow.
  const sent: Record<"direct" | "review", unknown[]> = { direct: [], review: [] };
  const refuse = { status: 422, json: { detail: REASON, code: "SCENE_INCOMPLETE", leaveOut: ["effects"], effects: [{ id: "a", name: "两点连线" }] } };
  await page.route("**/__studio/api/production/scene/export", async (r) => {
    const body = r.request().postDataJSON();
    sent.direct.push(body.leaveOut);
    expect([body.target, body.format]).toEqual(["blender", "project"]);
    await r.fulfill(body.leaveOut ? { json: { target: "blender", path: "/tmp/scene", open: "/tmp/scene/scene.blend", counts: { models: 0, audio: 0, vfx: 0, interfaces: 0, shots: 1 }, notes: [REASON] } } : refuse);
  });
  await page.route(/\/__studio\/api\/workflow\/runs$/, async (r) => {
    if (r.request().method() !== "POST") return r.fallback();
    sent.review.push(r.request().postDataJSON().input.leaveOut);
    await r.fulfill(refuse);
  });
  const asked: string[] = [];
  let answer = false;
  page.on("dialog", async (dialog) => {
    asked.push(dialog.message());
    await (answer ? dialog.accept() : dialog.dismiss());
  });

  await openDirector(page);
  const panel = page.locator(".dr.sd .insp");
  await panel.getByRole("tab", { name: "导出" }).click();
  await panel.getByRole("radio", { name: "Blender" }).click();
  const direct = panel.getByRole("button", { name: "导出", exact: true });
  await expect(direct).toBeEnabled({ timeout: SLOW });

  await direct.click();
  await expect.poll(() => asked.length).toBe(1);
  expect(asked[0]).toContain(REASON);
  await expect(direct).toBeEnabled();
  expect(sent.direct).toEqual([undefined]);
  await expect(page.locator(".export-result")).toHaveCount(0);

  await panel.getByRole("button", { name: "先审阅再导出" }).click();
  await expect.poll(() => asked.length).toBe(2);
  expect(asked[1]).toContain(REASON);
  expect(sent.review).toEqual([undefined]);

  answer = true;
  await direct.click();
  await expect.poll(() => sent.direct).toEqual([undefined, undefined, ["effects"]]);
  await expect(page.locator(".export-result")).toContainText(REASON);
  await expect(page.locator(".export-result")).toContainText("/tmp/scene/scene.blend");
  await panel.getByRole("button", { name: "先审阅再导出" }).click();
  await expect.poll(() => sent.review).toEqual([undefined, undefined, ["effects"]]);
  expect(asked).toHaveLength(4);
});
