import { expect, test, type Page } from "@playwright/test";
import type { SetLight } from "../src/scene/picture/set";
import type { Plain, View } from "./fixtures/scenePicture";

/* The picture of a scene (src/scene/picture) against light that is worked out by hand, and the view against the stills. */

type Fixture = typeof import("./fixtures/scenePicture");
async function run<K extends "still" | "view" | "playing" | "field" | "land" | "arm">(page: Page, name: K, ...input: Parameters<Fixture[K]>): Promise<Awaited<ReturnType<Fixture[K]>>> {
  return page.evaluate(async ([name, input]) => {
    const made = await import(/* @vite-ignore */ "/tests/fixtures/scenePicture.ts" as string);
    return made[name](...input);
  }, [name, input] as const);
}
test.beforeEach(async ({ page, baseURL }) => {
  test.setTimeout(600_000);
  // Nothing of the app is needed, only its modules.
  await page.route(`${baseURL}/blank`, (route) => route.fulfill({ contentType: "text/html", body: "<!doctype html><body></body>" }));
  await page.addInitScript(() => {
    // The view gives up on finer pictures when the computer is slow; here time is short.
    const real = performance.now.bind(performance);
    performance.now = () => real() / 1000;
  });
  await page.goto("/blank");
});

const ALBEDO = 0.5, WIDE = 96, HIGH = 64;
/** What light of L cd/m2 looks like: exposure as EV at ISO 100, the ACES fit by Hill, sRGB. */
function screen(light: number, ev: number) {
  const x = light / (1.2 * 2 ** ev) / 0.6;
  // Grey stays grey: every row of both matrices adds up to 1.
  const curve = Math.min(1, (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.432951) + 0.238081));
  return 255 * (curve <= 0.0031308 ? curve * 12.92 : 1.055 * curve ** (1 / 2.4) - 0.055);
}
const level = (rgba: number[], x: number, y: number, wide = WIDE) => rgba[(y * wide + x) * 4 + 1];
const sun = (strength: number, more: Partial<SetLight> = {}): SetLight => ({ id: "sun", type: "sun", color: [1, 1, 1], strength, at: [100, 100, 0], to: [0, 0, 0], size: 1, shadow: true, ...more });
const lamp = (type: SetLight["type"], more: Partial<SetLight>): SetLight => ({ id: type, type, color: [1, 1, 1], strength: 100, at: [0, 2, 0], shadow: true, ...more });
const ABOVE: View = [[0, 3, 0], [0, 0, 0]];

const LIT: [string, Plain, number][] = [
  ["一片均匀的天空", { sky: 250, exposure: 7 }, ALBEDO * 250],
  ["斜照的太阳", { sky: 0, exposure: 7, lights: [sun(1000)] }, (ALBEDO * 1000 * Math.SQRT1_2) / Math.PI],
  ["头顶两米的灯", { sky: 0, exposure: 2, lights: [lamp("point", { size: 0.05 })] }, (ALBEDO * 100) / 4 / Math.PI],
  ["斜着照的聚光灯", { sky: 0, exposure: 2, lights: [lamp("spot", { at: [0, 2, 2], to: [0, 0, 0], angle: 60, size: 0.05 })] }, (ALBEDO * 100 * Math.SQRT1_2) / 8 / Math.PI],
  ["发光的面", { sky: 0, exposure: 2, lights: [lamp("area", { to: [0, 0, 0], size: 0.2 })] }, (ALBEDO * 100) / 4 / Math.PI],
];
test("地面有多亮，和按光度算出来的一样", async ({ page }) => {
  for (const [name, plain, light] of LIT) {
    const shot = await run(page, "still", plain, ABOVE, WIDE, HIGH);
    expect(Math.abs(level(shot, WIDE / 2, HIGH / 2) - screen(light, plain.exposure)), `${name}: ${level(shot, WIDE / 2, HIGH / 2)}`).toBeLessThan(6);
  }
});

test("影子的软硬由灯的大小决定，每种灯都投影", async ({ page }) => {
  // A roof one metre over the floor ends at x = 0. The camera looks past its edge straight down at 2.4 m of the floor.
  const wide = 240, metres = 2.4, fov = (360 / Math.PI) * Math.atan((metres * 16) / wide / 2 / 4);
  const edge = async (light: SetLight, x: number) => {
    const roofed: Plain = { sky: 0, exposure: light.type === "sun" ? 7 : 3, lights: [light], boxes: [{ at: [-1.5, 1.01, 0], size: [3, 0.02, 6], albedo: 0.01 }] };
    const shot = await run(page, "still", roofed, [[x, 4, 0], [x, 0, 0], fov], wide, 16);
    // Where the floor gets a tenth, half and nine tenths of the light.
    const seen = Array.from({ length: wide }, (_, i) => (level(shot, i, 6, wide) + level(shot, i, 9, wide)) / 2), most = Math.max(...seen);
    let all = 0;
    while (screen(all, roofed.exposure) < most) all += 0.02;
    return [0.1, 0.5, 0.9].map((share) => x + ((seen.findIndex((v) => v > screen(all * share, roofed.exposure)) + 0.5) / wide - 0.5) * metres);
  };
  // A round sun that is s wide: between a tenth and nine tenths of it are seen over 0.687 s for each metre under the edge.
  for (const size of [0.02, 0.4]) {
    const [begin, half, end] = await edge(sun(1000, { at: [0, 100, 0], size: size * 100 }), 0.8);
    expect(Math.abs(half), `${size}: ${half}`).toBeLessThan(0.03);
    expect(Math.abs(end - begin - 0.687 * size), `${size}: ${end - begin}`).toBeLessThan(0.02 + 0.1 * size);
  }
  for (const type of ["point", "spot", "area"] as const) {
    // Three metres over the floor, so that the edge falls on it half a metre outside of the roof.
    const [begin, half, end] = await edge(lamp(type, { at: [-1, 3, 0], strength: 400, size: 0.3, ...(type === "point" ? {} : { to: [0.5, 0, 0] }), ...(type === "spot" ? { angle: 100 } : {}) }), 1);
    expect(Math.abs(half - 0.5), `${type}: ${half}`).toBeLessThan(0.05);
    expect(Math.abs(end - begin - (0.687 * 0.3) / 2), `${type}: ${end - begin}`).toBeLessThan(0.05);
  }
});

test("影子从物体贴着地面的地方开始，不留一道亮边", async ({ page }) => {
  // A box on the floor, lit from the left. The camera looks straight down at the first centimetres beside its right side.
  const box = { at: [-0.5, 0.5, 0] as [number, number, number], size: [1, 1, 2] as [number, number, number], albedo: 0.01 };
  for (const light of [lamp("area", { at: [-4, 4, 0], to: [0, 0, 0], size: 0.3 }), lamp("spot", { at: [-4, 4, 0], to: [0, 0, 0], angle: 70, size: 0.05 }), sun(1000, { at: [-100, 100, 0] })]) {
    const plain: Plain = { sky: 0, exposure: light.type === "sun" ? 7 : 0, lights: [light] };
    const view: View = [[0.04, 2, 0], [0.04, 0, 0], (360 / Math.PI) * Math.atan(0.03 / 2)];
    const [open, beside] = [await run(page, "still", plain, view, WIDE, HIGH), await run(page, "still", { ...plain, boxes: [box] }, view, WIDE, HIGH)];
    // The picture is nine centimetres wide, the box ends half a centimetre from its left edge.
    const lit = level(open, WIDE / 2, HIGH / 2), seen = Array.from({ length: WIDE - 10 }, (_, i) => level(beside, i + 8, HIGH / 2));
    expect(lit, light.type).toBeGreaterThan(60);
    expect(Math.max(...seen), light.type).toBeLessThan(lit * 0.25);
  }
});

test("背着灯的一面是暗的，凹凸朝着灯也一样", async ({ page }) => {
  // Seen from the front, lit from above behind.
  for (const light of [sun(1000, { at: [0, 100, -30] }), lamp("point", { at: [0, 6, -3], strength: 20_000 })]) {
    const wall = (lean?: number): Plain => ({ sky: 0, exposure: 7, lights: [light], boxes: [{ at: [0, 1.5, 0], size: [4, 3, 0.4], lean }] });
    const [even, bumpy] = [await run(page, "still", wall(), [[0, 1.5, 6], [0, 1.5, 0], 10], WIDE, HIGH), await run(page, "still", wall(45), [[0, 1.5, 6], [0, 1.5, 0], 10], WIDE, HIGH)];
    // Up there is only the black sky, so the bumps get less of what the floor sends back.
    expect(level(bumpy, WIDE / 2, HIGH / 2), light.type).toBeLessThanOrEqual(level(even, WIDE / 2, HIGH / 2) + 2);
  }
});

test("雾按距离盖住东西，接触的地方更暗", async ({ page }) => {
  const haze = { color: [0.8, 0.8, 0.8] as [number, number, number], sky: false, density: 0.05, falloff: 0 };
  const wall: Plain = { sky: 250, exposure: 7, haze, boxes: [{ at: [0, 2, -10.5], size: [8, 4, 1], albedo: 0.02 }] };
  const shot = await run(page, "still", wall, [[0, 2, 0], [0, 2, -10], 20], WIDE, HIGH);
  // Four in a hundred of a black wall's light come back from its surface.
  const through = Math.exp(-0.05 * 10), seen = level(shot, WIDE / 2, HIGH / 2);
  expect(seen).toBeGreaterThan(screen(80 * (1 - through), 7) - 4);
  expect(seen).toBeLessThan(screen(80 * (1 - through) + 250 * 0.08 * through, 7) + 4);

  // The lower half of the picture is floor. Half of the sky is behind the box where it begins, and the box sends something back.
  const box: Plain = { sky: 250, exposure: 8, boxes: [{ at: [0, 0.5, -0.5], size: [2, 1, 1] }] };
  const corner = await run(page, "still", box, [[0, 1.5, 4], [0, 0, 0], 8], WIDE, HIGH);
  const floor = Array.from({ length: HIGH / 2 - 1 }, (_, y) => level(corner, WIDE / 2, HIGH / 2 + 1 + y)), darkest = Math.min(...floor);
  expect(floor.indexOf(darkest), "where the box meets the floor").toBeLessThan(3);
  expect(darkest).toBeLessThan(screen(ALBEDO * 250 * 0.92, 8));
  expect(darkest).toBeGreaterThan(screen(ALBEDO * 250 * 0.45, 8));
});

const SCENE: Plain = {
  sky: 120, exposure: 6.4, bloom: 0.8, haze: { color: [0.9, 0.9, 1], sky: true, density: 0.01, falloff: 0.1 },
  lights: [sun(500, { at: [60, 100, 50], size: 6 }), lamp("spot", { at: [-2, 3, 2], to: [0, 0.5, 0], angle: 70, strength: 900, size: 0.3, color: [1.4, 0.9, 0.6] })],
  boxes: [{ at: [0, 0.5, 0], size: [1, 1, 1] }, { at: [1.3, 1, -1.5], size: [0.8, 2, 0.8], albedo: 0.2 }, { at: [-1.3, 0.3, 0.4], size: [0.25, 0.25, 0.25], glow: 9 }],
};
const FROM: View = [[2.4, 1.5, 4.2], [0, 0.7, 0], 34, 1.4];
const apart = (a: number[], b: number[]) => {
  const all = a.map((v, i) => Math.abs(v - b[i])).filter((_, i) => i % 4 !== 3).sort((x, y) => x - y);
  return { mean: all.reduce((n, v) => n + v, 0) / all.length, most: all[Math.floor(all.length * 0.995)] };
};
test("导演台里看到的、留下来的和后台出的是同一张图", async ({ page }) => {
  const wide = 240, high = 136, still = await run(page, "still", SCENE, FROM, wide, high);
  const fine = await run(page, "view", SCENE, FROM, wide, high, 20, "fine");
  const fast = await run(page, "view", SCENE, FROM, wide, high, 0, "fast");
  // More of the scene is around the picture in the view, and what lies there shines in.
  expect(apart(still, fine.live)).toEqual({ mean: expect.closeTo(0, 0), most: expect.any(Number) });
  expect(apart(still, fine.live).most).toBeLessThan(10);
  for (const { kept } of [fine, fast]) {
    expect(apart(still, kept).mean).toBeLessThan(0.3);
    expect(apart(still, kept).most).toBeLessThan(3);
  }
  // Without the fine shadows it is still that picture.
  expect(apart(still, fast.live).mean).toBeLessThan(4);
});

test("放映时显卡跟不上就画得粗一些，停下来还是原来的清晰度", async ({ page }) => {
  expect(await run(page, "playing", true, SCENE, FROM, 160, 90)).toEqual({ played: 80, stood: 160 });
  expect(await run(page, "playing", false, SCENE, FROM, 160, 90)).toEqual({ played: 160, stood: 160 });
});

test("铺开的许多份离得越远用的三角形越少，看上去还是那张图", async ({ page }) => {
  const from: View = [[0, 1.7, 9], [0, 0.4, 0], 34], wide = 320, high = 180;
  const both = async (kind: "stone" | "grass") => [await run(page, "field", kind, false, { ...SCENE, boxes: [] }, from, wide, high), await run(page, "field", kind, true, { ...SCENE, boxes: [] }, from, wide, high)];
  const [stones, fewer] = await both("stone");
  expect(fewer.triangles).toBeLessThan(stones.triangles / 2);
  expect(apart(stones.shot, fewer.shot).mean).toBeLessThan(0.75);
  // Blades are thinner than the grid from which stones are made simpler: they stay what they are.
  const [grass, same] = await both("grass");
  expect(apart(grass.shot, same.shot).mean).toBeLessThan(0.5);
});

test("很大的地面只画看得到的那几块，画面不变", async ({ page }) => {
  // One map of the sun shows all of the land anyway.
  const from: View = [[0, 6, 20], [0, 2, 0], 12], wide = 320, high = 180, plain = { ...SCENE, boxes: [] };
  const whole = await run(page, "land", false, plain, from, wide, high), parts = await run(page, "land", true, plain, from, wide, high);
  expect(parts.triangles).toBeLessThan(whole.triangles / 2);
  expect(apart(whole.shot, parts.shot)).toEqual({ mean: expect.closeTo(0, 1), most: 0 });
});

test("没有灯照到的角色不用画：围着它的球跟着姿势走", async ({ page }) => {
  for (const [bend, grown] of [[0, 1], [2.4, 1], [-1.2, 3]]) {
    const { farthest, radius } = await run(page, "arm", bend, grown);
    expect(farthest).toBeLessThanOrEqual(radius + 1e-6);
    expect(radius, `${bend} ${grown}`).toBeLessThan(farthest * 2.5);
  }
});

test("光晕和暗角在小图里和大图里一样宽", async ({ page }) => {
  const [small, large] = [await run(page, "still", SCENE, FROM, 160, 90), await run(page, "still", SCENE, FROM, 640, 360)];
  const less = small.map((_, i) => {
    const pixel = Math.floor(i / 4), x = (pixel % 160) * 4, y = Math.floor(pixel / 160) * 4;
    let sum = 0;
    for (let dy = 0; dy < 4; dy++) for (let dx = 0; dx < 4; dx++) sum += large[((y + dy) * 640 + x + dx) * 4 + (i % 4)];
    return sum / 16;
  });
  expect(apart(small, less).mean).toBeLessThan(2);
});
