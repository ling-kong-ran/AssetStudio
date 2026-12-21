import { expect, test } from "@playwright/test";

// A volume added through the manifest alone: 6 x 10 x 4 voxels, 3 frames.
// Nothing in the workshop may assume 64 wide, 64 or 96 high, or 32 frames.
test("清单里新增的小体积按自身尺寸解码并绘制", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.text().includes("Shader Error")) errors.push(message.text());
  });
  await page.route("**/volume-manifest-test", (route) =>
    route.fulfill({ contentType: "text/html", body: "<!doctype html><html></html>" }),
  );
  await page.goto("/volume-manifest-test");
  const [x, y, z, frames] = [6, 10, 4, 3];
  // Rows are Y slices holding Z sections of X; frames stack vertically.
  const png = await page.evaluate(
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
              const o = 4 * ((f * y + j) * x * z + k * x + i);
              image.data.set([255 * gas, 255 * gas, 200 * gas, 255], o);
            }
      ctx.putImageData(image, 0, 0);
      return canvas.toDataURL("image/png").split(",")[1];
    },
    [x, y, z, frames],
  );
  const manifest = await (await page.request.get("/vfx/volume/manifest.json")).json();
  manifest.volumes.tiny = { file: "tiny.png", size: [x, y, z], frames, fps: 30, burst: false, fire: true };
  await page.route("**/vfx/volume/manifest.json", (route) => route.fulfill({ json: manifest }));
  await page.route("**/vfx/volume/tiny.png", (route) =>
    route.fulfill({ contentType: "image/png", body: Buffer.from(png, "base64") }),
  );
  const result = await page.evaluate(async () => {
    const { createVolume, volumeKind } = await import("/src/vfxVolume.ts");
    const T = await import("/node_modules/three/build/three.module.js");
    const renderer = new T.WebGLRenderer();
    renderer.setSize(128, 128);
    const gl = renderer.getContext();
    const camera = new T.PerspectiveCamera(36, 1, 0.02, 100);
    const scene = new T.Scene();
    const node = { params: { size: 1, count: 1, opacity: 1, speed: 1, spin: 0 }, keys: {} };
    const layer = (id: string, shape: string, motion: string, volume?: string) => ({
      id, shape, motion, layout: "center", visible: true, nodes: [node], ...(volume ? { volume } : {}),
    });
    const design = { frames: 60, radius: 1, seed: 5, loop: true };
    const graph = { design, layers: [layer("smoke", "mist", "updraft", "tiny"), layer("fire", "flame", "burn", "tiny")] };
    const kinds = graph.layers.map(volumeKind).concat(volumeKind(layer("x", "mist", "billow")));
    const volume = createVolume();
    scene.add(volume.group);
    volume.update(graph, 0, "#ff7a30", 1);
    while (volume.group.userData.loading) await new Promise(requestAnimationFrame);
    const shots = [];
    for (const frame of [0, 10, 20, 30, 59]) {
      const replaced = volume.update(graph, frame, "#ff7a30", 1);
      camera.position.set(0, 0.9, 3.2);
      camera.lookAt(0, 0.8, 0);
      renderer.render(scene, camera);
      const pixels = new Uint8Array(128 * 128 * 4);
      gl.readPixels(0, 0, 128, 128, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      let lit = 0;
      for (let i = 0; i < pixels.length; i += 4) if (pixels[i] + pixels[i + 1] + pixels[i + 2] > 30) lit++;
      shots.push({ replaced, lit });
    }
    // Texture sizes come from the manifest: X and Z across, Y deep.
    const mesh = volume.group.children[0] as unknown as { material: { uniforms: { first: { value: { image: { width: number; height: number; depth: number } } } } } };
    const size = mesh.material.uniforms.first.value.image;
    const error = volume.group.userData.error ?? null;
    volume.dispose();
    renderer.dispose();
    return { kinds, shots, size: [size.width, size.height, size.depth], error, glError: gl.getError() };
  });
  expect(errors).toEqual([]);
  expect(result.error).toBeNull();
  expect(result.glError).toBe(0);
  // Explicit volume selection is required; a layer that omits `volume` is no longer guessed from `motion`.
  expect(result.kinds).toEqual(["tiny", "tiny", undefined]);
  expect(result.size).toEqual([x, z, y]);
  for (const shot of result.shots) {
    expect(shot.replaced).toEqual(["smoke", "fire"]);
    expect(shot.lit).toBeGreaterThan(200);
  }
});
