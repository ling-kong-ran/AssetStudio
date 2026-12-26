import { expect, type Page } from "@playwright/test";

export interface JointSeen {
  /** Where it is drawn, in pixels of the page. */
  x: number;
  y: number;
  /** Its place in the world in metres, and its turn. */
  at: number[];
  turn: number[];
}

export const headers = { "X-Studio-Client": "workspace" };

async function openTab(page: Page) {
  await page.goto("/");
  await page.getByRole("button", { name: "动作工坊", exact: true }).click();
}

/** Opens the motion workshop and notes the figure that is drawn, so that `joints` can read it. */
export async function openMotion(page: Page, open: () => Promise<unknown> = () => openTab(page)) {
  await page.addInitScript(() => performance.setResourceTimingBufferSize(10_000));
  await open();
  await expect.poll(() => page.evaluate(async () => {
    // The copy the app has loaded: once a file has changed, the dev server serves what imports it at another address.
    const source = performance.getEntriesByType("resource").map((entry) => entry.name).filter((name) => new URL(name).pathname === "/src/poseGizmo.ts").pop();
    if (!source) return false;
    const { PoseRigController } = await import(/* @vite-ignore */ source);
    const drawn = PoseRigController.prototype.syncAfterFrame;
    PoseRigController.prototype.syncAfterFrame = function (...args: unknown[]) {
      Object.assign(window, { figure: this });
      return drawn.apply(this, args);
    };
    return true;
  })).toBe(true);
}

/** Waits until the chosen motion is on the stage and can be posed, and `joint` has its handles. */
export const posable = (page: Page, joint: string | null = null) => expect.poll(() => page.evaluate((slot) => {
  const { figure } = window as unknown as { figure?: any };
  return Boolean(figure?.root && figure.options.enabled) && (!slot || (figure.options.selected === slot && figure.handle.attached));
}, joint)).toBe(true);

/** The joints of the figure on the stage, as it is drawn now. */
export function joints(page: Page): Promise<Record<string, JointSeen>> {
  return page.evaluate(() => {
    const { root, bones, camera, domElement } = (window as unknown as { figure: any }).figure;
    root.updateWorldMatrix(true, true);
    camera.updateMatrixWorld();
    const box = domElement.getBoundingClientRect();
    return Object.fromEntries([...bones].map(([slot, bone]: [string, any]) => {
      const at = bone.position.clone().setFromMatrixPosition(bone.matrixWorld), seen = at.clone().project(camera);
      return [slot, {
        x: box.left + ((seen.x + 1) / 2) * box.width, y: box.top + ((1 - seen.y) / 2) * box.height,
        at: at.toArray(), turn: bone.getWorldQuaternion(bone.quaternion.clone()).toArray(),
      }];
    }));
  });
}

/** The largest difference between two poses over all joints: degrees, and centimetres. */
export function apart(a: Record<string, JointSeen>, b: Record<string, JointSeen>) {
  let degrees = 0, centimetres = 0;
  const unit = (turn: number[]) => turn.map((v) => v / Math.hypot(...turn));
  for (const slot of Object.keys(a)) {
    // By the distance of the quaternions, not by their product: that one cannot tell turns below a few thousandths of a degree.
    const one = unit(a[slot].turn), other = unit(b[slot].turn);
    const away = Math.min(...[1, -1].map((sign) => Math.hypot(...one.map((v, i) => v - sign * other[i]))));
    degrees = Math.max(degrees, (4 * Math.asin(Math.min(1, away / 2)) * 180) / Math.PI);
    centimetres = Math.max(centimetres, 100 * Math.hypot(...a[slot].at.map((v, i) => v - b[slot].at[i])));
  }
  return { degrees, centimetres };
}

/** The pose once two pictures in a row have the same one. */
export async function still(page: Page) {
  await posable(page);
  let last = await joints(page);
  await expect.poll(async () => {
    const now = await joints(page), same = apart(last, now).degrees < 1e-3;
    last = now;
    return same;
  }, { intervals: [200] }).toBe(true);
  return last;
}

export const library = async (page: Page): Promise<string[]> =>
  (await (await page.request.get("/__studio/api/assets?project=all", { headers })).json()).assets.map((asset: { id: string }) => asset.id);

/** Deletes what came into the library after `before` was read. */
export async function forget(page: Page, before: string[]) {
  const ids = (await library(page)).filter((id) => !before.includes(id));
  if (ids.length) expect((await page.request.post("/__studio/api/assets/batch-delete", { headers, data: { ids } })).ok()).toBe(true);
}

export async function jobAsset(page: Page, path: string, data: unknown): Promise<string> {
  const started = await page.request.post("/__studio/api" + path, { headers, data });
  if (!started.ok()) throw new Error(await started.text());
  const { jobId } = await started.json();
  for (;;) {
    const job = await (await page.request.get("/__studio/api/production/jobs/" + jobId, { headers })).json();
    if (job.status === "succeeded") return job.asset.id;
    if (job.status === "failed") throw new Error(job.error);
    await page.waitForTimeout(200);
  }
}
