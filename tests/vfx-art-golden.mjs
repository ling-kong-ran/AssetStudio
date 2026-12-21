#!/usr/bin/env node
// Golden vectors for the art meshes the engine export builds in Python
// (core_daemon/vfx_art.py): geometry of src/vfxArt/geometry.ts and the per-instance
// transforms of artInstance() in src/vfxArt.ts. tests/backend/test_vfx_art.py checks them.
//
//   node tests/vfx-art-golden.mjs            check the TypeScript still gives the fixture
//   node tests/vfx-art-golden.mjs --write    rewrite it
import { build } from "esbuild";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { tmpdir } from "node:os";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const fixture = join(root, "tests/backend/fixtures/vfx_art_golden.json");
const bundle = await build({
  stdin: {
    contents: `export * from "./src/vfxArt/geometry"; export { artInstance } from "./src/vfxArt"; export * from "./src/vfxArt/particles"; export * as T from "three";`,
    resolveDir: root,
    loader: "ts",
  },
  bundle: true,
  write: false,
  platform: "node",
  format: "esm",
  loader: { ".json": "json", ".png": "dataurl", ".css": "empty" },
  logLevel: "error",
});
const file = join(tmpdir(), `vfx-art-golden-${process.pid}.mjs`);
writeFileSync(file, bundle.outputFiles[0].text);
const m = await import(pathToFileURL(file).href);
const T = m.T;
const round = (x) => Math.round(x * 1e6) / 1e6;

function summary(g) {
  const out = {};
  for (const name of ["position", "uv", "detail"]) {
    const a = g.getAttribute(name);
    if (!a) continue;
    const v = Array.from(a.array);
    out[name] = {
      count: a.count,
      sum: round(v.reduce((s, x) => s + x, 0)),
      squares: round(v.reduce((s, x) => s + x * x, 0)),
      every101: v.filter((_, i) => Math.floor(i / a.itemSize) % 101 === 0).map(round),
    };
  }
  return out;
}
const geometry = {
  cluster: summary(m.crystal(true)),
  throat: summary(m.throat()),
  disc: summary(m.disc()),
  gate: summary(m.gate(false)),
  outer: summary(m.gate(true)),
  aura: summary(new T.SphereGeometry(0.7, 48, 24).scale(1, 1, 0.45).toNonIndexed()),
  ice: summary(m.crystal(false)),
  lens: summary(new T.SphereGeometry(0.5, 56, 36).toNonIndexed()),
  air: summary(new T.SphereGeometry(0.595, 56, 36).toNonIndexed()),
  horizon: summary(new T.SphereGeometry(0.157, 56, 36).toNonIndexed()),
  frost: summary(new T.PlaneGeometry(1, 1).toNonIndexed()),
  plates2: summary(m.shieldPlates(2)),
  plates3: summary(m.shieldPlates(3)),
  plates5: summary(m.shieldPlates(5)),
  rock: summary(m.rock()),
  blade: summary(m.blade()),
};
// Design quads posed as src/vfxDesign.ts does (Euler XYZ upright/yaw, scale w, 1, h).
const poses = [
  [0.3, 0.6, -0.2, 0.4, 0.8, 1.1],
  [-0.1, 0.2, 0.4, -1.3, 0.5, 0.9],
  [0.0, 0.76, 0.0, 0.0, 1.0, 1.0],
  [0.45, 0.01, -0.3, 2.2, 0.56, 1.2],
];
const transforms = [];
const object = new T.Object3D();
const out = new T.Matrix4();
for (const pass of ["cluster", "gate", "throat", "outer", "aura", "plates3", "ice", "disc", "horizon", "ribbons", "debris", "trail", "dust", "lens", "frost", "rock", "blade"])
  for (const vertical of [false, true])
    for (const direction of [undefined, 0.7])
      poses.forEach((p, i) => {
        object.position.set(p[0], p[1], p[2]);
        object.rotation.set(vertical ? Math.PI / 2 : 0, p[3], 0, "XYZ");
        // An advect particle's quad is turned about world Y by its travel azimuth (src/vfxDesign.ts).
        if (direction !== undefined)
          object.quaternion.premultiply(new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 1, 0), direction));
        object.scale.set(p[4], 1, p[5]);
        object.updateMatrix();
        m.artInstance(pass.startsWith("plates") ? "plates" : pass, object.matrix, i, 17, 1.3, 0.3, out);
        transforms.push({ pass, vertical, direction, i, pose: p, matrix: out.elements.map(round) });
      });
// Particle passes: grains around gates, sparkles, debris trails (src/vfxArt/particles.ts).
const piecesOf = (pass) =>
  poses.map((p, i) => {
    object.position.set(p[0], p[1], p[2]);
    object.rotation.set(0, p[3], 0, "XYZ");
    object.scale.set(p[4], 1, p[5]);
    object.updateMatrix();
    return m.artInstance(pass, object.matrix, i, 17, 1, 0.3, new T.Matrix4());
  });
const particles = {
  motes: m.moteSprites(0.3, piecesOf("gate")).filter((_, k) => k % 37 === 0).map((r) => r.map(round)),
  stars: m.pieceSprites("star", piecesOf("star"), 0.3, 17).map((r) => r.map(round)),
  trails: piecesOf("trail").map((t, i) => {
    const { points, width } = m.debrisTrail(t, i, 17, 2.5);
    return { points: points.filter((_, k) => k % 4 === 0).map((p) => p.map(round)), width: width.map(round) };
  }),
};
const result = { geometry, transforms, particles };
if (process.argv.includes("--write")) {
  writeFileSync(fixture, JSON.stringify({ about: "Written by tests/vfx-art-golden.mjs; checked by tests/backend/test_vfx_art.py.", ...result }) + "\n");
  console.log("wrote", fixture);
} else {
  const expected = JSON.parse(readFileSync(fixture, "utf8"));
  const same = JSON.stringify(result.geometry) === JSON.stringify(expected.geometry) &&
    JSON.stringify(result.transforms) === JSON.stringify(expected.transforms) &&
    JSON.stringify(result.particles) === JSON.stringify(expected.particles);
  console.log(same ? "ok: TypeScript matches the art golden vectors" : "FAIL: art golden vectors differ");
  process.exitCode = same ? 0 : 1;
}
