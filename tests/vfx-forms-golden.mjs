#!/usr/bin/env node
// Golden vectors for the layer forms (src/vfxForms.ts, ribbonLines in src/vfxDesign.ts).
// core_daemon/vfx_forms.py re-implements the same generators for the engine export;
// tests/backend/test_vfx_forms.py checks Python against these numbers.
//
//   node tests/vfx-forms-golden.mjs                   check the TypeScript still gives the fixture
//   node tests/vfx-forms-golden.mjs --write [--graphs cases.json]
//                                                     rewrite the fixture (graphs: [{name, graph}])
//
// Without --graphs, --write keeps the design graphs already in the fixture.
import { build } from "esbuild";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { tmpdir } from "node:os";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const fixture = join(root, "tests/backend/fixtures/vfx_forms_golden.json");
const args = process.argv.slice(2);
const write = args.includes("--write");
const graphsArg = args.includes("--graphs") ? args[args.indexOf("--graphs") + 1] : null;

const bundle = await build({
  stdin: {
    contents: `export * from "./src/vfxForms"; export { designRibbons } from "./src/vfxDesign";`,
    resolveDir: root,
    loader: "ts",
  },
  bundle: true,
  write: false,
  platform: "node",
  format: "esm",
  loader: { ".json": "json", ".png": "dataurl", ".css": "empty", ".glsl": "text" },
  logLevel: "error",
});
const file = join(tmpdir(), `vfx-forms-golden-${process.pid}.mjs`);
writeFileSync(file, bundle.outputFiles[0].text);
const forms = await import(pathToFileURL(file).href);

const table = JSON.parse(readFileSync(join(root, "core_daemon/data/vfx_layer_forms.json"), "utf8"));
const motionData = JSON.parse(readFileSync(join(root, "core_daemon/data/vfx_motion.json"), "utf8"));
const round = (x) => Math.round(x * 1e9) / 1e9;
const line = (l) => ({ points: l.points.map((p) => p.map(round)), width: l.width.map(round) });

function compute(designs) {
  const hashes = [];
  for (const a of [0, 1, 17, 255, 65535])
    for (const b of [0, 3, 97 * 63 + 41])
      for (const c of [0, 1, 12, 400]) for (const d of [0, 5, 13]) hashes.push([a, b, c, d, forms.hash(a, b, c, d)]);
  const shapes = [
    ...new Set([...table.lineShapes, ...table.surfaceShapes, ...Object.keys(motionData.shapes ?? {}), "flare", "mote"]),
  ].sort();
  const motions = ["", "advect", ...Object.keys(motionData.motions ?? {})].sort();
  const layerForms = [];
  for (const shape of shapes)
    for (const motion of motions) layerForms.push([shape, motion, forms.layerForm({ shape, motion })]);
  const axes = [
    forms.axisOf(0, true),
    forms.axisOf(0.7, true),
    forms.axisOf(1.3, false),
    forms.axisOf(Math.PI / 2, false),
    [0.6, 0.48, 0.64],
  ];
  const bolts = [];
  axes.forEach((axis, n) => {
    for (const key of [0, 3, 11]) {
      const args = [[0.1 * n, 0.4, -0.2], axis, 0.8 + 0.1 * n, 0.05, 17 + n, n, key];
      bolts.push({ args, lines: forms.bolt(...args).map(line) });
    }
  });
  // Bolt structure (layer.bolt): branch count and length, channel above the quad, width.
  [
    { branches: 0 },
    { branches: 6, reach: 0.45 },
    { branches: 4, reach: 0.3, top: 1.5, width: 0.4 },
    { top: 2 },
  ].forEach((structure, n) => {
    const args = [[0.05 * n, 0.6, 0.1], axes[n % 2], 1.2, 0.06, 23 + n, n, 5, structure];
    bolts.push({ args, lines: forms.bolt(...args).map(line) });
  });
  const slashes = axes.map((axis, n) => {
    const args = [[0, 0.3, 0.1 * n], axis, 0.9, 0.12, n];
    return { args, line: line(forms.slashArc(...args)) };
  });
  const path = Array.from({ length: 25 }, (_, k) => [0.05 * k, 0.2 + 0.01 * k * k, -0.03 * k]);
  const trails = [
    [path, 0.5, 0.1, 0.3],
    [path, 5, 0.1, 0.3],
    [[...path.slice(0, 6), [3, 3, 3], ...path.slice(6)], 5, 0.2, 0.3],
    [[[0, 0, 0]], 1, 0.1, 0.3],
  ].map((args) => ({ args, line: line(forms.trail(...args)) }));
  const strips = Object.fromEntries(
    ["core", "edge", "streak"].map((kind) => [kind, Array.from(forms.stripTexture(kind).image.data.filter((_, i) => i % 4 === 3))]),
  );
  const ribbons = designs.map(({ name, graph, frames }) => {
    const all = forms.designRibbons(graph);
    const pick = Object.fromEntries(
      Object.entries(all).map(([id, perFrame]) => [id, Object.fromEntries(frames.map((f) => [f, perFrame[f].map(line)]))]),
    );
    return { name, graph, frames, ribbons: pick };
  });
  return { hashes, layerForms, bolts, slashes, trails, strips, designs: ribbons };
}

let designs = [];
if (graphsArg) {
  for (const c of JSON.parse(readFileSync(graphsArg, "utf8"))) {
    const n = c.graph.design.frames;
    designs.push({ name: c.name, graph: c.graph, frames: [0, Math.floor(n / 4), Math.floor(n / 2), n - 1, n] });
  }
} else if (existsSync(fixture)) designs = JSON.parse(readFileSync(fixture, "utf8")).designs.map(({ ribbons, ...d }) => d);

const result = compute(designs);
if (write) {
  writeFileSync(fixture, JSON.stringify({ about: "Written by tests/vfx-forms-golden.mjs from the TypeScript; checked by tests/backend/test_vfx_forms.py.", ...result }) + "\n");
  console.log(`wrote ${fixture}: ${result.designs.length} designs`);
} else {
  const expected = JSON.parse(readFileSync(fixture, "utf8"));
  let bad = 0;
  const compare = (a, b, at) => {
    if (typeof a === "number" && typeof b === "number") {
      if (Math.abs(a - b) > 1e-7) {
        if (bad++ < 10) console.error(`${at}: ${a} != ${b}`);
      }
    } else if (Array.isArray(a) && Array.isArray(b) && a.length === b.length) a.forEach((v, i) => compare(v, b[i], `${at}[${i}]`));
    else if (a && b && typeof a === "object" && typeof b === "object") {
      const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
      for (const k of keys) compare(a[k], b[k], `${at}.${k}`);
    } else if (a !== b && bad++ < 10) console.error(`${at}: ${JSON.stringify(a)?.slice(0, 80)} != ${JSON.stringify(b)?.slice(0, 80)}`);
  };
  for (const k of Object.keys(result)) compare(result[k], expected[k], k);
  console.log(bad ? `FAIL ${bad} differences` : "ok: TypeScript matches the golden vectors");
  process.exitCode = bad ? 1 : 0;
}
