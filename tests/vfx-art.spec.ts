import { expect, test } from "@playwright/test";
import type { VfxGraph, VfxLayer } from "../src/vfx";

type Part = [
  shape: string,
  motion: string,
  size: number,
  art: string,
  count?: number,
  layout?: string,
];

function scene(...parts: Part[]): VfxGraph {
  return {
    version: 1,
    design: {
      version: 1,
      surface: "flow",
      spatial: true,
      radius: 2,
      seed: 17,
      frames: 60,
      event: 23,
      loop: true,
    },
    layers: parts.map(
      ([shape, motion, size, art, count = 1, layout = "center"], i) => {
        const id = "form" + i;
        return {
          id,
          name: shape,
          visible: true,
          shape,
          motion,
          art,
          layout,
          order: "all",
          tone: "base",
          nodes: [
            {
              id,
              name: shape,
              kind: "form",
              params: { count, size, speed: 1, spin: 0, opacity: 1 },
              keys: {},
            },
          ],
        };
      },
    ),
  };
}

test("立体特效在 WebGL 多角度渲染，支持关键帧、回拖和原图层编辑", async ({
  page,
}) => {
  test.setTimeout(90000);
  const faults: string[] = [];
  page.on("pageerror", (error) => faults.push(error.message));
  page.on("console", (message) => {
    if (
      /Shader Error|INVALID_OPERATION|VALIDATE_STATUS false/.test(
        message.text(),
      )
    )
      faults.push(message.text());
  });
  await page.route("**/vfx-art-check", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.goto("/vfx-art-check");
  const graphs = [
    scene(
      ["wave", "pulse", 0.78, "ground"],
      ["lens", "front", 1.56, "lens"],
      ["cell", "front", 1.2, "plates", 19, "grid"],
    ),
    scene(
      ["flake", "pulse", 0.96, "frost"],
      ["ice", "eruption", 1, "cluster", 7, "radial"],
      ["wave", "wave", 1, "ground"],
    ),
    scene(
      ["coil", "front", 1.34, "throat"],
      ["halo", "front", 1.43, "gate"],
      ["ring", "front", 1.49, "outer"],
      ["star", "drift", 0.12, "star", 14, "scatter"],
    ),
    scene(
      ["coil", "orbit", 1.68, "disc"],
      ["wake", "orbit", 1.56, "ribbons", 2],
      ["shard", "helix", 0.24, "debris", 17, "radial"],
      ["mist", "helix", 0.24, "dust", 8, "radial"],
    ),
  ];
  const result = await page.evaluate(async (graphs) => {
    const moduleAt = (path: string) => import(path);
    const T: typeof import("three") = await moduleAt("/@id/three");
    const { createDesignView }: typeof import("../src/vfxDesign") =
      await moduleAt("/src/vfxDesign.ts");
    const { artLayer }: typeof import("../src/vfxArt") =
      await moduleAt("/src/vfxArt.ts");
    const renderer = new T.WebGLRenderer({ alpha: true });
    renderer.setSize(192, 160, false);
    const camera = new T.PerspectiveCamera(40, 1.2, 0.02, 500);
    const scene = new T.Scene();
    const view = createDesignView();
    scene.add(view.group);
    async function sample(
      graph: VfxGraph,
      frame: number,
      angle = 0,
      color = "#3897ff",
      focus?: string,
    ) {
      for (let i = 0; i < 800; i++) {
        view.render(graph, frame, color, 1, focus);
        if (!view.group.userData.loading) break;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      if (view.group.userData.loading || view.group.userData.spatialError)
        throw Error(
          view.group.userData.spatialError || "Material load timeout",
        );
      camera.position.set(6.7 * Math.sin(angle), 3.7, 6.7 * Math.cos(angle));
      camera.lookAt(0, 1.28, 0);
      renderer.render(scene, camera);
      const gl = renderer.getContext();
      const pixels = new Uint8Array(192 * 160 * 4);
      gl.readPixels(0, 0, 192, 160, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      let hash = 0,
        visible = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        if (pixels[i + 3] > 30) visible++;
        hash = Math.imul(
          hash ^ (pixels[i] + pixels[i + 1] * 257 + pixels[i + 2] * 65537),
          16777619,
        );
      }
      return {
        visible,
        hash,
        replaced: [...view.group.userData.spatialLayers],
      };
    }
    const checks = [];
    for (const graph of graphs) {
      const front = await sample(graph, 34);
      const side = await sample(graph, 34, 1.05);
      const active = await sample(graph, 26);
      const seek = await sample(graph, 94);
      checks.push({
        visible: Math.min(front.visible, side.visible),
        complete: front.replaced.length === graph.layers.length,
        changes: front.hash !== side.hash && front.hash !== active.hash,
        repeat: front.hash === seek.hash,
      });
    }
    const group = graphs[0];
    const blue = await sample(group, 30);
    const green = await sample(group, 30, 0, "#55ff99");
    group.layers[0].visible = false;
    group.layers[2].nodes[0].keys.opacity = [{ frame: 30, value: 0.52 }];
    const focused = await sample(group, 30, 0, "#3897ff", "form1");
    // The shield plates draw with the effect material (src/vfxArt/material.ts).
    const mesh = view.group.getObjectByName(
      "VFX effect plates",
    ) as import("three").Mesh<
      import("three").BufferGeometry,
      import("three").ShaderMaterial
    >;
    const alpha = mesh.material.uniforms.alpha.value;
    const sheet = document.createElement("canvas");
    sheet.width = sheet.height = 8;
    group.layers[1].texture = {
      url: sheet.toDataURL(),
      strength: 1,
      tile: 1,
      alphaFromLuma: false,
    };
    const custom = await sample(group, 30);
    const { art: _dropped, ...plainLayer } = graphs[1].layers[1];
    const excluded =
      !artLayer(plainLayer as VfxLayer, graphs[1]) &&
      !artLayer({ ...graphs[1].layers[1], texture: group.layers[1].texture } as VfxLayer, graphs[1]);
    group.design!.spatial = false;
    const classic = await sample(group, 30);
    view.dispose();
    renderer.dispose();
    return {
      checks,
      alpha,
      excluded,
      color: blue.hash !== green.hash,
      focused,
      custom,
      classic,
    };
  }, graphs);
  expect(faults).toEqual([]);
  for (const check of result.checks) {
    expect(check.visible).toBeGreaterThan(400);
    expect(check).toMatchObject({
      complete: true,
      changes: true,
      repeat: true,
    });
  }
  expect(result.excluded).toBeTruthy();
  expect(result.color).toBeTruthy();
  expect(result.alpha).toBeCloseTo(0.13);
  expect(result.focused.replaced).toEqual(["form1", "form2"]);
  expect(result.custom.replaced).toEqual(["form2"]);
  expect(result.classic.replaced).toEqual([]);
});

test("立体材质载入失败时保留该图层的原始动画并报告失败", async ({ page }) => {
  await page.route("**/vfx-art-check", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.route("**/vfx/art/cleavage.png", (route) => route.abort());
  await page.goto("/vfx-art-check");
  const result = await page.evaluate(
    async (graph) => {
      const moduleAt = (path: string) => import(path);
      const { createDesignView }: typeof import("../src/vfxDesign") =
        await moduleAt("/src/vfxDesign.ts");
      const view = createDesignView();
      for (let i = 0; i < 800; i++) {
        view.render(graph, 34, "#22ddff", 1);
        if (!view.group.userData.loading) break;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      const result = {
        error: view.group.userData.spatialError,
        loading: view.group.userData.loading,
        replaced: view.group.userData.spatialLayers,
        fallback: view.group.children.some(
          (item) => item.visible && item.userData.vfxLayerId === "form0",
        ),
      };
      view.dispose();
      return result;
    },
    scene(["ice", "eruption", 1, "cluster", 7, "radial"], ["wave", "wave", 1, "ground"]),
  );
  expect(result).toMatchObject({
    loading: false,
    replaced: ["form1"],
    fallback: true,
  });
  expect(result.error).toContain("cleavage.png");
});

test("立体粒子图片载入失败时报告失败，不会一直处于载入中", async ({ page }) => {
  await page.route("**/vfx-art-check", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.route("**/vfx/art/star.png", (route) => route.abort());
  await page.goto("/vfx-art-check");
  const result = await page.evaluate(
    async (graph) => {
      const moduleAt = (path: string) => import(path);
      const { createDesignView }: typeof import("../src/vfxDesign") =
        await moduleAt("/src/vfxDesign.ts");
      const view = createDesignView();
      for (let i = 0; i < 800; i++) {
        view.render(graph, 34, "#22ddff", 1);
        if (!view.group.userData.loading) break;
        await new Promise((resolve) => setTimeout(resolve, 25));
      }
      const result = {
        error: view.group.userData.spatialError,
        loading: view.group.userData.loading,
      };
      view.dispose();
      return result;
    },
    scene(
      ["coil", "front", 1.34, "throat"],
      ["halo", "front", 1.43, "gate"],
      ["ring", "front", 1.49, "outer"],
      ["star", "drift", 0.12, "star", 14, "scatter"],
    ),
  );
  expect(result.loading).toBe(false);
  expect(result.error).toContain("star.png");
});
