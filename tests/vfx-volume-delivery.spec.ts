import { expect, test, type Page } from "@playwright/test";

// A volume that is a cloud preset (src/vfxVolume.ts): when this account cannot load it, the workshop draws the
// basic volume of the same kind and says so; when it can, it draws the real one.
const [x, y, z, frames] = [6, 10, 4, 3];

async function tinyPng(page: Page) {
  return page.evaluate(
    ([x, y, z, frames]) => {
      const canvas = document.createElement("canvas");
      canvas.width = x * z;
      canvas.height = y * frames;
      const ctx = canvas.getContext("2d")!;
      const image = ctx.createImageData(canvas.width, canvas.height);
      for (let f = 0; f < frames; f++)
        for (let j = 0; j < y; j++)
          for (let k = 0; k < z; k++)
            for (let i = 0; i < x; i++) {
              const r2 = ((i - 2.5) / 2.5) ** 2 + ((j - 4 - f) / 4) ** 2 + ((k - 1.5) / 1.5) ** 2;
              const gas = Math.max(0, 1 - r2);
              image.data.set([255 * gas, 255 * gas, 200 * gas, 255], 4 * ((f * y + j) * x * z + k * x + i));
            }
      ctx.putImageData(image, 0, 0);
      return canvas.toDataURL("image/png").split(",")[1];
    },
    [x, y, z, frames],
  );
}

type Mode = { state: string; png: "ok" | "offline" };

async function setup(page: Page, mode: Mode) {
  await page.route("**/volume-delivery-test", (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><html></html>" }),
  );
  await page.goto("/volume-delivery-test");
  const png = Buffer.from(await tinyPng(page), "base64");
  await page.route("**/__studio/api/production/vfx/volumes", (route) =>
    route.fulfill({
      json: {
        volumes: [
          { name: "tiny", bundled: false, state: mode.state, entry: { file: "tiny.png", size: [x, y, z], frames, fps: 30, burst: false, fire: true, smoke: [1, 1, 1] } },
        ],
      },
    }),
  );
  await page.route(/\/__studio\/api\/production\/vfx\/volumes\/tiny\/png(?:\?|$)/, (route) =>
    mode.png === "ok"
      ? route.fulfill({ contentType: "image/png", body: png })
      : route.fulfill({ status: 503, json: { detail: "offline", code: "OFFLINE_NOT_CACHED" } }),
  );
}

// Draws `tiny` on a looping fire layer and reports what the volume group says and which grid it uploaded.
function drawn(page: Page, waitForReal = false) {
  return page.evaluate(async (waitForReal) => {
    const { createVolume, onVolumeNotice } = await import("/src/vfxVolume.ts");
    const heard: string[] = [];
    onVolumeNotice((text) => heard.push(text));
    const T = await import("/node_modules/three/build/three.module.js");
    const renderer = new T.WebGLRenderer();
    const node = { params: { size: 1, count: 1, opacity: 1, speed: 1, spin: 0 }, keys: {} };
    const fire = { id: "fire", shape: "flame", motion: "burn", layout: "center", visible: true, nodes: [node], volume: "tiny" };
    const graph = { design: { frames: 60, radius: 1, seed: 5, loop: true }, layers: [fire] };
    const volume = createVolume();
    const grid = () => {
      const mesh = volume.group.children[0] as unknown as { material: { uniforms: { first: { value: { image: { width: number; height: number; depth: number } } } } } };
      const size = mesh?.material.uniforms.first.value.image;
      return size ? [size.width, size.height, size.depth] : null;
    };
    const started = performance.now();
    let replaced: string[] = [];
    for (;;) {
      replaced = volume.update(graph, 0, "#ff7a30", 1);
      const done = !volume.group.userData.loading && (!waitForReal || !volume.group.userData.notice);
      if (done || performance.now() - started > 20000) break;
      await new Promise((r) => setTimeout(r, 100));
    }
    const result = { replaced, notice: volume.group.userData.notice ?? null, error: volume.group.userData.error ?? null, grid: grid(), heard };
    volume.dispose();
    renderer.dispose();
    return result;
  }, waitForReal);
}

test("未登录时用基础体积代替并提示，登录后自动换回真体积", async ({ page }) => {
  const mode: Mode = { state: "login", png: "ok" };
  await setup(page, mode);
  const first = await drawn(page);
  expect(first.error).toBeNull();
  // The basic volume of the same kind (a loop: rise, 64 x 96 x 64) is on screen, and the notice names both.
  expect(first.replaced).toEqual(["fire"]);
  expect(first.grid).toEqual([64, 64, 96]);
  expect(first.notice).toContain("tiny");
  expect(first.notice).toContain("rise");
  expect(first.heard).toEqual([first.notice]);
  // The account signs in: within a few seconds the real volume replaces it and the notice goes away.
  mode.state = "available";
  const second = await page.evaluate(async () => {
    const { createVolume } = await import("/src/vfxVolume.ts");
    const node = { params: { size: 1, count: 1, opacity: 1, speed: 1, spin: 0 }, keys: {} };
    const graph = {
      design: { frames: 60, radius: 1, seed: 5, loop: true },
      layers: [{ id: "fire", shape: "flame", motion: "burn", layout: "center", visible: true, nodes: [node], volume: "tiny" }],
    };
    const volume = createVolume();
    const started = performance.now();
    let notice: string | null = null;
    for (;;) {
      volume.update(graph, 0, "#ff7a30", 1);
      notice = volume.group.userData.notice ?? null;
      const mesh = volume.group.children[0] as unknown as { material: { uniforms: { first: { value: { image: { width: number; height: number; depth: number } } | null } } } } | undefined;
      const image = mesh?.material.uniforms.first.value?.image;
      if ((!volume.group.userData.loading && !notice && image && image.depth === 10) || performance.now() - started > 20000) {
        const grid = image ? [image.width, image.height, image.depth] : null;
        volume.dispose();
        return { notice, grid };
      }
      await new Promise((r) => setTimeout(r, 200));
    }
  });
  expect(second.notice).toBeNull();
  expect(second.grid).toEqual([x, z, y]);
});

test("已登录但离线、体积没下载过：下载失败也改用基础体积并说明原因", async ({ page }) => {
  await setup(page, { state: "available", png: "offline" });
  const result = await drawn(page);
  expect(result.error).toBeNull();
  expect(result.replaced).toEqual(["fire"]);
  expect(result.grid).toEqual([64, 64, 96]);
  expect(result.notice).toContain("tiny");
  expect(result.notice).toContain("rise");
  expect(result.notice).not.toEqual("");
});
