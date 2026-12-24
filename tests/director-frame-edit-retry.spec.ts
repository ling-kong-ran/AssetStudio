import { test } from "@playwright/test";
import { WorkspaceBus } from "../src/commandBus";
import { expect, openDirector, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

const DRAFT = "asset-studio.v1.scene-director-draft";
const NOTE = "亮一点，再加一声挥剑";

/* The edit was planned when the sound after it failed: the same click again goes on with that plan, another request does not. */
test("规划好的修改在音效失败后再点一次时带着原来的方案，换了指令才重新规划", async ({ page }) => {
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => void stored.set(key, value) }, { draftKey: DRAFT });
  const placed = bus.dispatchCommand({
    type: "item.add", assetId: "vfx.test_held_lines", vfx: design("held_lines"),
    preset: { ...fields("held_lines"), category: fields("held_lines").category as never, description: "" },
  });
  expect(placed.error).toBeUndefined();
  const { id } = placed.data as { id: string };
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);

  const patches = [{ targetId: id, field: "intensity", op: "set", value: 1.5 }, { addSound: { soundClass: "swing", name: "Whoosh" } }];
  const sent: Array<{ instruction: string; patches?: unknown }> = [];
  let broken = true;
  await page.route("**/__studio/api/production/scene/ai-frame-edit", async (r) => {
    const { instruction, patches: given } = r.request().postDataJSON();
    sent.push(given ? { instruction, patches: given } : { instruction });
    await r.fulfill(broken
      ? { status: 503, json: { detail: "试听评分没有结果", code: "SFX_JUDGE_FAILED", patches } }
      : { json: { ok: true, vfxPatches: [{ id, intensity: 1.5 }], summary: "改好了" } });
  });

  await openDirector(page);
  const inspector = page.locator(".dr.sd .insp");
  await inspector.getByRole("tab", { name: "AI 编导" }).click();
  const text = inspector.locator("textarea").first();
  const run = inspector.getByRole("button", { name: "执行并记入帧批注" });
  const ask = async (count: number) => {
    await run.click();
    await expect.poll(() => sent.length, { timeout: SLOW }).toBe(count);
  };

  await text.fill(NOTE);
  await ask(1);
  await expect(page.getByText("试听评分没有结果").first()).toBeVisible();
  await expect(text).toHaveValue(NOTE);
  await ask(2);
  await expect(run).toBeEnabled({ timeout: SLOW });
  await text.fill("暗一点");
  await ask(3);
  await expect(run).toBeEnabled({ timeout: SLOW });
  broken = false;
  await ask(4);
  await expect(text).toHaveValue("", { timeout: SLOW });
  await text.fill("暗一点");
  await ask(5);
  expect(sent).toEqual([
    { instruction: NOTE }, { instruction: NOTE, patches }, { instruction: "暗一点" }, { instruction: "暗一点", patches }, { instruction: "暗一点" },
  ]);
});
