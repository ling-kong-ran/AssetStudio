import { expect, test } from "@playwright/test";

test("爆燃在三视图中保留高温区，烟层遮光可调且跳帧可重现", async ({ page }) => {
  await page.route("**/blast-test", route => route.fulfill({
    contentType: "text/html",
    body: "<!doctype html><html></html>",
  }));
  await page.goto("/blast-test");
  const samples = await page.evaluate(async () => {
    const { createVolume } = await import("/src/vfxVolume.ts");
    const T = await import("/node_modules/three/build/three.module.js");
    const renderer = new T.WebGLRenderer({ alpha: true });
    const side = 192;
    renderer.setSize(side, side);
    const gl = renderer.getContext();
    const scene = new T.Scene();
    const camera = new T.PerspectiveCamera(36, 1, 0.02, 100);
    const volume = createVolume();
    scene.add(volume.group);
    function layer(shape: string, count: number, size: number, speed: number) {
      return {
        id: shape, shape, visible: true, motion: "billow", layout: "radial", volume: "blast",
        tone: shape === "mist" ? "deep" : "base",
        ...(shape === "mist" ? { ignition: 0.7 } : { smokeCover: 1 }),
        nodes: [{ params: { size, count, speed, opacity: 1, spin: 0 }, keys: {} }],
      };
    }
    const mist = layer("mist", 6, 1.15, 1);
    const flame = layer("flame", 7, 0.85, 2);
    const graph = {
      design: { frames: 60, event: 8, loop: false, radius: 1, seed: 17 },
      layers: [mist, flame],
    };
    const update = (frame: number) => volume.update(graph, frame, "#ff882d", 1);
    update(15);
    while (volume.group.userData.loading) await new Promise(requestAnimationFrame);
    if (volume.group.userData.error) throw Error(volume.group.userData.error);
    function sample(frame: number, yaw = 0, pitch = 0.16) {
      update(frame);
      camera.position.set(
        4.3 * Math.cos(pitch) * Math.sin(yaw),
        0.82 + 4.3 * Math.sin(pitch),
        4.3 * Math.cos(pitch) * Math.cos(yaw),
      );
      camera.lookAt(0, 0.82, 0);
      renderer.render(scene, camera);
      const data = new Uint8Array(side * side * 4);
      gl.readPixels(0, 0, side, side, gl.RGBA, gl.UNSIGNED_BYTE, data);
      let hot = 0, deep = 0;
      for (let i = 0; i < data.length; i += 4) {
        if (data[i] > 205 && data[i + 1] > 145) hot++;
        if (data[i] < 95 && data[i + 3] > 128) deep++;
      }
      return { hot, deep, data };
    }
    try {
      const peak = sample(15);
      const views = [peak, sample(15, 1.57), sample(15, 0, 1.49)];
      const late = sample(37);
      mist.nodes[0].params.opacity = 0;
      flame.smokeCover = 0;
      const clear = sample(15);
      mist.nodes[0].params.opacity = 1;
      flame.smokeCover = 1;
      const replay = sample(15);
      return {
        views: views.map(v => v.hot), cooled: late.hot, smoke: late.deep,
        clear: clear.hot, same: replay.data.every((c, i) => c === peak.data[i]),
        error: gl.getError(),
      };
    } finally {
      volume.dispose();
      renderer.dispose();
    }
  });
  expect(samples.error).toBe(0);
  expect(samples.same).toBe(true);
  for (const hot of samples.views) expect(hot).toBeGreaterThan(50);
  expect(samples.clear).toBeGreaterThan(samples.views[0]);
  expect(samples.cooled).toBeLessThan(samples.views[0] * 0.25);
  expect(samples.smoke).toBeGreaterThan(100);
});
