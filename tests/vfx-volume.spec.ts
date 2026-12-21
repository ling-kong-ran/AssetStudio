import { expect, test } from "@playwright/test";

test("体积烟火能换视角、跳帧和共用数据，贴图及加载失败保留原层", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("Shader Error")) errors.push(message.text());
  });
  await page.route("**/volume-test", (route) =>
    route.fulfill({
      contentType: "text/html",
      body: "<!doctype html><html></html>",
    }),
  );
  let requests = 0;
  await page.route("**/vfx/volume/rise.png", (route) => {
    requests++;
    return route.continue();
  });
  await page.route("**/vfx/volume/blast.png", (route) => route.abort());
  await page.goto("/volume-test");
  const result = await page.evaluate(async () => {
    const { createVolume, volumeLayer } = await import("/src/vfxVolume.ts");
    const T = await import("/node_modules/three/build/three.module.js");
    const renderer = new T.WebGLRenderer();
    renderer.setSize(192, 192);
    const camera = new T.PerspectiveCamera(36, 1, 0.02, 100);
    const gl = renderer.getContext();
    const scene = new T.Scene();
    const layer = {
      shape: "flame",
      motion: "burn",
      id: "fire",
      layout: "center",
      volume: "rise",
      visible: true,
      nodes: [
        {
          params: { size: 1.3, count: 1, opacity: 1, speed: 2, spin: 0 },
          keys: {},
        },
      ],
    };
    const design = { frames: 60, radius: 1, seed: 17, loop: true, event: 8 };
    const graph = { layers: [layer], design };
    const custom = { ...layer, texture: { url: "custom.png" } };
    const fallback =
      !volumeLayer(custom) && !volumeLayer({ ...layer, layout: "scatter" });
    let calls = 0;
    const a = createVolume(() => calls++);
    const b = createVolume(() => calls++);
    const pending = a.update(graph, 24, "#ff882d", 1).length;
    b.update(graph, 0, "#00aaff", 1);
    while (a.group.userData.loading) await new Promise(requestAnimationFrame);
    const ready = a.update(graph, 24, "#ff882d", 1);
    b.update(graph, 11, "#00aaff", 1);
    scene.add(a.group);
    function capture(
      frame: number,
      yaw = 0,
      color = "#ff882d",
      focus?: string,
    ) {
      a.update(graph, frame, color, 1, focus);
      camera.position.set(3.2 * Math.sin(yaw), 1.04, 3.2 * Math.cos(yaw));
      camera.lookAt(0, 0.67, 0);
      renderer.render(scene, camera);
      const pixels = new Uint8Array(192 * 192 * 4);
      gl.readPixels(0, 0, 192, 192, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      let red = 0,
        blue = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        red += pixels[i];
        blue += pixels[i + 2];
      }
      return { red, blue, pixels };
    }
    const front = capture(24),
      side = capture(24, Math.PI / 2);
    const difference = front.pixels.filter(
      (c, i) => c !== side.pixels[i],
    ).length;
    const cold = capture(12, 0.2, "#3388ff");
    const dim = capture(24, 0, "#ff882d", "other");
    b.dispose();
    const replay = capture(84);
    const identical = replay.pixels.every(
      (pixel, i) => pixel === front.pixels[i],
    );
    function band(layout: string, count: number) {
      layer.layout = layout;
      layer.nodes[0].params.count = count;
      layer.nodes[0].params.size = 0.94;
      const profile = capture(24, Math.PI / 2);
      const calls = renderer.info.render.calls;
      const sources = a.group.children.reduce(
        (sum, mesh) => sum + mesh.count,
        0,
      );
      return { red: profile.red, calls, sources };
    }
    const ring = band("radial", 14);
    const wall = band("grid", 7);
    const hidden = a.update(
      { design, layers: [{ ...layer, visible: false }] },
      4,
      "#ff882d",
      1,
    );
    const blast = { design, layers: [{ ...layer, motion: "billow", volume: "blast" }] };
    a.update(blast, 14, "#ff882d", 1);
    while (a.group.userData.loading) await new Promise(requestAnimationFrame);
    const failed = a.update(blast, 14, "#ff882d", 1);
    const error = a.group.userData.error;
    a.dispose();
    const textures = renderer.info.memory.textures;
    const glError = gl.getError();
    renderer.dispose();
    return {
      pending,
      ready,
      calls,
      fallback,
      difference,
      identical,
      hidden,
      failed,
      error,
      textures,
      glError,
      ring,
      wall,
      front: front.red,
      side: side.red,
      cool: cold.blue > cold.red,
      dim: dim.red,
    };
  });
  expect(errors).toEqual([]);
  expect(requests).toBe(1);
  expect(result).toMatchObject({
    pending: 0,
    ready: ["fire"],
    calls: 3,
    fallback: true,
    identical: true,
    hidden: [],
    failed: [],
    error: expect.stringContaining("blast.png"),
    glError: 0,
    textures: 0,
    cool: true,
  });
  expect(result.front).toBeGreaterThan(75000);
  expect(result.side).toBeGreaterThan(result.front * 0.38);
  expect(result.difference).toBeGreaterThan(1000);
  expect(result.dim).toBeLessThan(result.front * 0.5);
  expect(result.wall.sources).toBe(7);
  expect(result.ring.sources).toBe(14);
  for (const band of [result.wall, result.ring]) {
    expect(band.red).toBeGreaterThan(50000);
    expect(band.calls).toBeLessThanOrEqual(6);
  }
});
