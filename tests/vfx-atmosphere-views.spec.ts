import { expect, test } from "@playwright/test";

// The ambient particles of fire and smoke designs (src/vfxAtmosphere.ts) are drawn in
// the engines as axial quads along their travel whose length foreshortens toward the
// width as the travel turns to the camera (facing 1). The workshop used to keep the full
// length along the projected travel, so the explosion's flash (1.5 wide, 1 long, rising)
// was a flat ellipse from above while Godot and Unity drew it round.
test("氛围粒子的长度随行进方向透视缩短，闪光从上方看是圆的", async ({ page }) => {
  await page.route("**/atmosphere-views", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.goto("/atmosphere-views");
  const result = await page.evaluate(async () => {
    const moduleAt = (path: string) => import(path);
    const T: typeof import("three") = await moduleAt("/@id/three");
    const { createAtmosphere }: typeof import("../src/vfxAtmosphere") =
      await moduleAt("/src/vfxAtmosphere.ts");
    const layer = (id: string, shape: string, motion: string, atmosphere?: string) => ({
      id,
      name: shape,
      visible: true,
      shape,
      motion,
      ...(atmosphere ? { atmosphere } : {}),
      layout: "center",
      order: "all",
      tone: "base",
      nodes: [
        {
          id,
          name: shape,
          kind: "form",
          params: { count: 1, size: 4, speed: 1, spin: 0, opacity: 1 },
          keys: {},
        },
      ],
    });
    const graph = {
      version: 1,
      design: { version: 1, frames: 60, event: 10, loop: false, radius: 1, seed: 17 },
      layers: [layer("flash", "flare", "hit", "flash"), layer("fire", "flame", "billow")],
    };
    const side = 256;
    const renderer = new T.WebGLRenderer({ alpha: true });
    renderer.setSize(side, side, false);
    const camera = new T.PerspectiveCamera(40, 1, 0.02, 100);
    const scene = new T.Scene();
    const atmosphere = createAtmosphere();
    scene.add(atmosphere.group);
    const batches = [
      { visible: true, count: 1, material: { opacity: 1 } },
      { visible: false, count: 0, material: { opacity: 1 } },
    ];
    atmosphere.update(graph as never, 10, "#ff8833", batches as never);
    function aspect(elevation: number) {
      const e = (elevation * Math.PI) / 180;
      camera.position.set(0, 0.3 + 9 * Math.sin(e), 9 * Math.cos(e));
      camera.lookAt(0, 0.3, 0);
      renderer.render(scene, camera);
      const gl = renderer.getContext();
      const pixels = new Uint8Array(side * side * 4);
      gl.readPixels(0, 0, side, side, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      let x0 = side, x1 = -1, y0 = side, y1 = -1;
      for (let y = 0; y < side; y++)
        for (let x = 0; x < side; x++)
          if (pixels[(y * side + x) * 4 + 3] > 20) {
            x0 = Math.min(x0, x);
            x1 = Math.max(x1, x);
            y0 = Math.min(y0, y);
            y1 = Math.max(y1, y);
          }
      return x1 < 0 ? 0 : (x1 - x0 + 1) / (y1 - y0 + 1);
    }
    return { side: aspect(0), high: aspect(75), top: aspect(89) };
  });
  // 1.5 : 1 seen across the travel; from above the length foreshortens toward the
  // width (1.5 / mix(1.5, 1, cos 75 deg) = 1.09 at the sheets' top camera).
  expect(result.side).toBeGreaterThan(1.35);
  expect(result.high).toBeLessThan(1.2);
  expect(result.top).toBeGreaterThan(0.85);
  expect(result.top).toBeLessThan(1.15);
});
