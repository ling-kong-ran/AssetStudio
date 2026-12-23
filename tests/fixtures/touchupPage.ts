import { expect, type Page } from "@playwright/test";
import type { EditOp } from "../../src/workflow/types";
import { touchupGlb } from "./touchupGlb";

// The hand touch-up opened against a faked daemon, and where things are in it.

export interface Fake { edits: EditOp[]; saves: number; applied: number; layers: string[] }

export async function open(page: Page, texture = 256, theme: "dark" | "light" = "dark", before: (fake: Fake) => Promise<void> = async () => {}): Promise<Fake> {
  const fake: Fake = { edits: [], saves: 0, applied: 0, layers: [] };
  await page.addInitScript((th) => {
    localStorage.setItem("asset-studio.theme", th);
    localStorage.setItem("assetstudio.locale", "zh-CN");
    sessionStorage.removeItem("asset-studio.workflow.dismissed");
  }, theme);
  const glb = touchupGlb(texture);
  await page.route("**/__studio/api/workflow/**", (r) => r.fulfill({ json: { runs: [], definitions: [] } }));
  await page.route("**/__studio/api/workflow/edits/layer", async (r) => {
    fake.layers.push(JSON.parse(r.request().postData() ?? "{}").dataUrl);
    await r.fulfill({ json: { layerPath: `workflow_edits/layer${fake.layers.length}.png` } });
  });
  await page.route("**/__studio/api/assets/hp/file", (r) => r.fulfill({ body: glb, contentType: "model/gltf-binary" }));
  await page.route("**/__studio/api/assets/hp/joints", (r) => r.fulfill({ json: { joints: [] } }));
  await page.route("**/__studio/api/assets/hp/edits/apply", async (r) => { fake.applied++; await r.fulfill({ json: { assetId: "hp2", applied: fake.edits.map((e) => e.id), reconfirm: [], notes: [] } }); });
  await page.route("**/__studio/api/assets/hp/edits", async (r) => {
    if (r.request().method() === "PUT") { fake.edits = JSON.parse(r.request().postData() ?? "{}").edits; fake.saves++; }
    await r.fulfill({ json: { edits: fake.edits, rerunFrom: null } });
  });
  await page.route("**/__studio/api/assets", (r) => r.fulfill({ json: { assets: [{ id: "hp", name: "Tower", source: "agent" }] } }));
  await before(fake);
  await page.goto("/");
  await page.getByRole("button", { name: "3D 模型", exact: true }).click();
  await expect(page.locator(".ms-root")).toBeVisible({ timeout: 90_000 });
  await page.getByRole("button", { name: "微调", exact: true }).click({ timeout: 60_000 });
  await expect(page.locator(".tu-3d canvas")).toBeVisible({ timeout: 90_000 });
  await page.waitForFunction(() => Boolean((window as never as { __touchup?: unknown }).__touchup), undefined, { timeout: 60_000 });
  return fake;
}

export const tool = (page: Page, name: string) => page.getByRole("tab", { name, exact: true }).click();

/** Screen position of a model-space point, in page pixels. */
export const screen = (page: Page, p: [number, number, number]) =>
  page.evaluate(([x, y, z]) => {
    const v = window.__touchup!.viewer;
    const THREE_V = v.camera.position.clone().set(x, y, z);
    return v.project(THREE_V);
  }, p);

/** Model-space point and map position of a spot on the shared colour map. */
export const spot = (page: Page, u: number, v: number) =>
  page.evaluate(([uu, vv]) => {
    const w = window.__touchup!.viewer;
    const hit = w.targets[0].atUv(uu, vv);
    return hit ? { pos: hit.pos, uv: hit.uv } : null;
  }, [u, v]);
