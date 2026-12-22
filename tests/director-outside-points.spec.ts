import { readFileSync } from "node:fs";
import { test } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import { expect, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

const DRAFT = "asset-studio.v1.scene-director-draft";

/* The director lets bones of actors move the outside points of an effect. Real daemon, real model, software WebGL. */
test.use({ locale: "zh-CN" });
test.beforeEach(({ page }) => page.setDefaultTimeout(60_000));

test("外部点：选角色和骨骼、写偏移，画面跟着走；删掉角色后回到预览运动", async ({ page }, info) => {
  test.setTimeout(400_000);
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const body = readFileSync(new URL("../bridges/mannequins/male_mannequin.glb", import.meta.url));
  const made = await page.request.post("/__studio/api/assets?name=figure.glb", { data: body, headers: { "Content-Type": "model/gltf-binary", "X-Studio-Client": "workspace" } });
  expect(made.ok(), await made.text()).toBe(true);
  const assetId = (await made.json()).id as string;
  // The scene is there from the start: with software WebGL every command would wait for several pictures.
  const stored = new Map<string, string>();
  const bus = new WorkspaceBus({ getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => void stored.set(key, value) }, { draftKey: DRAFT });
  const run = (command: WorkspaceCommand) => {
    const done = bus.dispatchCommand(command);
    expect(done.error).toBeUndefined();
    return (done.data as { id: string }).id;
  };
  const actor = run({ type: "actor.add", actor: { assetId, name: "人偶", role: "character", x: 1 } });
  const effect = run({ type: "item.add", assetId: "vfx.test_held_lines", vfx: design("held_lines"), preset: { ...fields("held_lines"), category: fields("held_lines").category as never, description: "" } });
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (!localStorage.getItem(key)) localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);
  /** The effect as the draft keeps it. */
  const item = async () => {
    const draft = await page.evaluate((key) => localStorage.getItem(key)!, DRAFT);
    return new WorkspaceBus({ getItem: () => draft, setItem: () => {} }).readWorkspace().items.find((i) => i.id === effect);
  };
  await page.setViewportSize({ width: 1440, height: 800 });
  await page.goto("/");
  await page.locator("button", { hasText: "导演台" }).first().click();
  await expect(page.locator(".dr.sd .rail")).toBeVisible({ timeout: SLOW * 2 });

  const a = page.getByRole("group", { name: "外部点 a" }), b = page.getByRole("group", { name: "外部点 b" });
  await expect(a.getByRole("combobox", { name: "带动外部点 a 的角色" })).toHaveValue("", { timeout: SLOW });
  await a.getByRole("combobox", { name: "带动外部点 a 的角色" }).selectOption({ label: "人偶" });
  await expect.poll(async () => (await item())?.pointBindings).toEqual([{ point: "a", actorId: actor, boneName: "Root" }]);
  const bone = a.getByRole("combobox", { name: "带动外部点 a 的骨骼" });
  await expect(bone.locator("option", { hasText: "RightHand" }).first()).toBeAttached({ timeout: SLOW });
  await bone.selectOption("RightHand");
  const offset = a.getByRole("textbox", { name: "外部点 a 沿骨骼 Y 轴的偏移（米）" });
  await offset.fill("0.5");
  await offset.press("Enter");
  await b.getByRole("combobox", { name: "带动外部点 b 的角色" }).selectOption({ label: "人偶" });
  await expect.poll(async () => (await item())?.pointBindings).toEqual([
    { point: "a", actorId: actor, boneName: "RightHand", offset: [0, 0.5, 0] },
    { point: "b", actorId: actor, boneName: "Root" },
  ]);
  await expect(page.getByText("当前角色不含骨骼")).toHaveCount(0);
  await page.waitForTimeout(1500); // the picture is drawn on the next frames
  await page.screenshot({ path: info.outputPath("bound.png") });

  await page.locator(".dr.sd").getByText("人偶", { exact: true }).first().click({ button: "right" });
  await page.locator(".as-ctx-item", { hasText: "移除角色" }).first().click();
  await expect.poll(async () => (await item())?.pointBindings).toBeUndefined();
  await page.locator(".dr.sd").getByText("两点连线", { exact: true }).first().click();
  await expect(a.getByRole("combobox", { name: "带动外部点 a 的角色" })).toHaveValue("");
  expect(errors).toEqual([]);
});
