import { readFileSync } from "node:fs";
import { test } from "@playwright/test";
import { WorkspaceBus, type WorkspaceCommand } from "../src/commandBus";
import { expect, openDirector, SLOW } from "./fixtures/vfxWorkshop";
import { design, fields } from "./fixtures/vfxDesigns";

const DRAFT = "asset-studio.v1.scene-director-draft";

/* The director lets actors be the outside models of an effect. Real daemon, real model, software WebGL. */
test.use({ locale: "zh-CN" });

test("外部模型：选角色后图层贴到它身上，换回替身，删掉角色后绑定也没有了", async ({ page }, info) => {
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
  const actor = run({ type: "actor.add", actor: { assetId, name: "人偶", role: "character", x: -1 } });
  const effect = run({ type: "item.add", assetId: "vfx.test_on_a_body", vfx: design("on_a_body"), preset: { ...fields("on_a_body"), category: fields("on_a_body").category as never, description: "" } });
  await page.addInitScript(([key, draft]) => {
    localStorage.setItem("assetstudio.locale", "zh-CN");
    if (!localStorage.getItem(key)) localStorage.setItem(key, draft);
  }, [DRAFT, stored.get(DRAFT)!] as const);
  /** The effect as the draft keeps it. */
  const item = async () => {
    const draft = await page.evaluate((key) => localStorage.getItem(key)!, DRAFT);
    return new WorkspaceBus({ getItem: () => draft, setItem: () => {} }).readWorkspace().scene.items.find((i) => i.id === effect);
  };
  await page.setViewportSize({ width: 1440, height: 800 });
  await openDirector(page);
  await expect(page.locator(".dr.sd .rail")).toBeVisible({ timeout: SLOW * 2 });

  const who = (name: string) => page.getByRole("group", { name: `外部模型 ${name}` }).getByRole("combobox", { name: `作为外部模型 ${name} 的角色` });
  await expect(who("a")).toHaveValue("", { timeout: SLOW });
  /** The picture of the scene, once two in a row are the same. */
  const picture = async (name: string) => {
    await expect(page.getByText("无法显示三维画面")).toHaveCount(0);
    let last = Buffer.alloc(0);
    await expect.poll(async () => {
      const next = await page.locator(".dr.sd canvas").first().screenshot(), same = next.equals(last);
      last = next;
      return same;
    }, { intervals: [1500], timeout: SLOW }).toBe(true);
    await page.screenshot({ path: info.outputPath(`${name}.png`) });
    return last;
  };
  const standIn = await picture("stand-in");
  await who("a").selectOption({ label: "人偶" });
  await expect.poll(async () => (await item())?.bodyBindings).toEqual([{ body: "a", actorId: actor }]);
  expect((await picture("bound")).equals(standIn), "the layer is somewhere else now").toBe(false);
  await who("b").selectOption({ label: "人偶" });
  await expect.poll(async () => (await item())?.bodyBindings).toEqual([{ body: "a", actorId: actor }, { body: "b", actorId: actor }]);
  await who("a").selectOption("");
  await expect.poll(async () => (await item())?.bodyBindings).toEqual([{ body: "b", actorId: actor }]);

  await page.locator(".dr.sd").getByText("人偶", { exact: true }).first().click({ button: "right" });
  await page.locator(".as-ctx-item", { hasText: "移除角色" }).first().click();
  await expect.poll(async () => (await item())?.bodyBindings).toBeUndefined();
  await page.locator(".dr.sd").getByText("模型表面", { exact: true }).first().click();
  await expect(who("b")).toHaveValue("");
  expect(errors).toEqual([]);
});
