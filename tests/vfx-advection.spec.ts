import { expect, test } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import { normalizeGraph, type VfxGraph } from "../src/vfx";
import { advect } from "../src/vfxAdvection";

test("水平收束不改变地面，单次反弹后粒子停止竖直运动", () => {
  const design = {
    version: 1 as const,
    radius: 1,
    frames: 60,
    seed: 0,
    loop: false,
  };
  const emitter = {
    path: [[0.18, 1, 0]],
    velocity: [4, 0, 1],
    acceleration: [0, -8, 0],
    turbulence: 0,
    drag: 0,
    radius: 0,
    spread: 0,
    life: 2,
    bounce: 0.5,
    maxBounces: 1,
    contain: true,
  };
  const layer = {
    id: "form0",
    name: "test",
    visible: true,
    nodes: [],
    motion: "advect",
    emitter,
  };
  const at = (t: number) =>
    advect(layer, design, 0, 1, t / 2, t / 2, 0, 0.12, 0.015);
  for (let i = 1; i < 480; i++) {
    const t = i / 240;
    const [x, y, z] = at(t);
    const expected =
      t < 0.5 ? 1 - 4 * t * t : t < 1 ? 2 * (t - 0.5) - 4 * (t - 0.5) ** 2 : 0;
    expect(Math.hypot(x, z)).toBeLessThanOrEqual(1.000001);
    expect(y).toBeCloseTo(expected + 0.015, 9);
  }
  emitter.velocity = [0.2, 4, 0];
  expect(at(0.5)[1]).toBeLessThan(1.8);
  expect(at((4 + Math.sqrt(32)) / 8)[1]).toBeCloseTo(0.015, 9);
});

type Proof = {
  graph: VfxGraph;
  color: string;
  frame: number;
  probes: { id: string; count: number; rows: number[][]; azimuth: number[] }[];
};

function examples(): Proof[] {
  const python =
    process.platform === "win32"
      ? ".venv/Scripts/python.exe"
      : ".venv/bin/python";
  const code = `
from core_daemon import vfx_design, vfx_native
import json
path = [[-.85,.3,-.31],[-.45,1,.12],[.04,.8,.45],[.41,.25,-.01],[.8,.76,-.44]]
specs = [
    ("sparks", "#ff8535", dict(version=1, seed=17, surface="flow", frames=60, radius=2, loop=True), [
        vfx_design.part("comet", "scatter", "advect", 36, .14, opacity=.9,
                        emitter=dict(mode="flow", velocity=[0, 2.6, 0], acceleration=[0, -4.5, 0],
                                     swirl=2.4, bounce=.55, maxBounces=2, stretch=.18)),
        vfx_design.part("star", "scatter", "advect", 28, .11, tone="gold",
                        emitter=dict(mode="flow", velocity=[0, 2.2, 0], acceleration=[0, -4.0, 0],
                                     swirl=1.8, bounce=.45, maxBounces=1, spread=.5)),
    ], 21),
    ("shockwave", "#a075ff", dict(version=1, seed=23, surface="flow", frames=60, radius=2, loop=False, event=12), [
        vfx_design.part("streak", "scatter", "advect", 42, .16, opacity=.92,
                        emitter=dict(mode="burst", velocity=[0, 1.4, 0], drag=1.1, spread=1.4, stretch=.24)),
        vfx_design.part("glow", "scatter", "advect", 24, .18, tone="light",
                        emitter=dict(mode="burst", velocity=[0, 0.9, 0], drag=.8, spread=1.1)),
    ], 31),
    ("beam", "#37dafa", dict(version=1, seed=29, surface="flow", frames=60, radius=2, loop=True), [
        vfx_design.part("streak", "scatter", "advect", 40, .15, opacity=.9,
                        emitter=dict(mode="flow", velocity=[0, 0, 3.2], spread=.25, stretch=.3)),
        vfx_design.part("star", "scatter", "advect", 28, .1, tone="light",
                        emitter=dict(mode="flow", velocity=[0, 0, 2.4], spread=.35, turbulence=.9)),
    ], 33),
    ("trail", "#59f8cf", dict(version=1, seed=31, surface="flow", frames=60, radius=2, loop=False, event=10), [
        vfx_design.part("glow", "scatter", "advect", 48, .19, opacity=.39,
                        emitter=dict(mode="trail", path=path, lag=.62)),
        vfx_design.part("streak", "scatter", "advect", 56, .128,
                        emitter=dict(mode="trail", path=path, lag=.62, stretch=.28)),
        vfx_design.part("star", "scatter", "advect", 52, .12, tone="gold",
                        emitter=dict(mode="trail", path=path, lag=.73, spread=.38, turbulence=1.4, stretch=.03)),
    ], 49),
]
plans = [(dict(kind=kind, color=color, graph=vfx_design.assemble(d, parts)), frame)
         for kind, color, d, parts, frame in specs]
proof = []
for result, frame in plans:
    g = result["graph"]
    probes = []
    for layer in vfx_native.scene(result)["layers"]:
        if layer["motion"] != "advect": continue
        n = layer["count"]
        rows = [layer["samples"][6*i:6*(i+1)] for i in range(frame*n, (frame+1)*n)]
        probes.append(dict(id=layer["id"],count=n,rows=rows,azimuth=layer["azimuth"][frame*n:(frame+1)*n]))
    proof.append(dict(graph=g,color=result["color"],frame=frame,probes=probes))
print(json.dumps(proof))
`;
  return JSON.parse(
    execFileSync(existsSync(python) ? python : process.env.PYTHON || "python3", ["-c", code], {
      encoding: "utf8",
      maxBuffer: 8 * 1024 * 1024,
    }),
  );
}

test("三类模拟时钟的原生姿态、WebGL 方向、三视图和反向定位", async ({
  page,
}) => {
  test.setTimeout(90000);
  const proofs = examples();
  for (const p of proofs)
    expect(normalizeGraph(p.graph, "sparks")).toEqual(p.graph);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (m) => {
    if (/Shader Error|INVALID_OPERATION/.test(m.text())) errors.push(m.text());
  });
  await page.route("**/advection-check", (route) =>
    route.fulfill({ contentType: "text/html", body: "<body></body>" }),
  );
  await page.goto("/advection-check");
  const results = await page.evaluate(async (proofs) => {
    const load = (p: string) => import(p);
    const T: typeof import("three") = await load("/@id/three");
    const { createDesignView }: typeof import("../src/vfxDesign") =
      await load("/src/vfxDesign.ts");
    const renderer = new T.WebGLRenderer({
      alpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    const side = 352;
    renderer.setSize(side, side);
    const scene = new T.Scene(),
      view = createDesignView();
    const cam = new T.PerspectiveCamera(40, 1, 0.01, 50);
    scene.add(view.group);
    const sheet = document.createElement("canvas");
    sheet.width = side * 3;
    sheet.height = side * proofs.length;
    const ctx = sheet.getContext("2d")!;
    const gl = renderer.getContext(),
      pixels = new Uint8Array(side * side * 4);
    let diff = 0,
      poses = 0;
    const coverage: number[][] = [],
      replay: number[] = [];
    async function draw(
      p: (typeof proofs)[number],
      frame: number,
      a = 0,
      e = 0.12,
    ) {
      for (let i = 0; i < 120; i++) {
        view.render(p.graph, frame, p.color, 1);
        if (!view.group.userData.loading) break;
        await new Promise(requestAnimationFrame);
      }
      if (view.group.userData.loading) throw Error("Texture load failed");
      view.group.scale.setScalar(1);
      cam.position.set(
        3.45 * Math.sin(a) * Math.cos(e),
        0.67 + 3.45 * Math.sin(e),
        3.45 * Math.cos(a) * Math.cos(e),
      );
      cam.lookAt(0, 0.67, 0);
      renderer.setClearColor(0x08121d, 1);
      renderer.render(scene, cam);
      gl.readPixels(0, 0, side, side, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
      return pixels.slice();
    }
    try {
      for (const [index, p] of proofs.entries()) {
        const first = await draw(p, p.frame);
        for (const probe of p.probes) {
          const batch = view.group.children.find(
            (o) => o.userData.vfxLayerId === probe.id,
          ) as import("three").InstancedMesh;
          const saved = new T.Matrix4(),
            actual = new T.Matrix4();
          const axis = new T.Vector3(0, 1, 0);
          const orient = new T.Quaternion(),
            fan = new T.Quaternion();
          probe.rows.forEach(([x, y, z, angle, w, h], i) => {
            batch.getMatrixAt(i, actual);
            orient.setFromEuler(new T.Euler(Math.PI / 2, angle, 0, "XYZ"));
            orient.premultiply(fan.setFromAxisAngle(axis, probe.azimuth[i]));
            saved.compose(
              new T.Vector3(x, y, z),
              orient,
              new T.Vector3(Math.max(0.00001, w), 1, Math.max(0.00001, h)),
            );
            saved.elements.forEach((v, k) => {
              diff = Math.max(diff, Math.abs(v - actual.elements[k]));
            });
            poses++;
          });
        }
        const row: number[] = [];
        for (const [col, [a, e]] of [
          [0, 0.12],
          [1.15, 0.31],
          [0, 1.52],
        ].entries()) {
          const img = await draw(p, p.frame, a, e);
          ctx.drawImage(renderer.domElement, col * side, index * side);
          let seen = 0;
          for (let i = 0; i < img.length; i += 4)
            if (img[i] > 38 || img[i + 1] > 48 || img[i + 2] > 59) seen++;
          row.push(seen);
        }
        await draw(p, 5);
        const next = await draw(p, p.frame);
        replay.push(
          next.reduce((m, v, i) => Math.max(m, Math.abs(v - first[i])), 0),
        );
        coverage.push(row);
      }
      return {
        diff,
        poses,
        coverage,
        replay,
        error: gl.getError(),
        png: sheet.toDataURL("image/png").split(",")[1],
      };
    } finally {
      view.dispose();
      renderer.dispose();
    }
  }, proofs);
  const { png, ...report } = results;
  mkdirSync(".review/vfx-advection", { recursive: true });
  writeFileSync(".review/vfx-advection/views.png", Buffer.from(png, "base64"));
  writeFileSync(
    ".review/vfx-advection/report.json",
    JSON.stringify(report, null, 2),
  );
  expect(errors).toEqual([]);
  expect(report.error).toBe(0);
  expect(report.poses).toBeGreaterThan(200);
  expect(report.diff).toBeLessThan(0.00002);
  expect(Math.max(...report.replay)).toBeLessThanOrEqual(1);
  for (const row of report.coverage)
    expect(Math.min(...row)).toBeGreaterThan(50);
});
