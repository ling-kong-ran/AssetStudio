#!/usr/bin/env node
// Golden vectors for the ambient particles of fire and smoke designs
// (src/vfxAtmosphereParticles.ts); core_daemon/vfx_atmosphere.py and the engine ports
// (bridges/vfx effect.gd, StudioEffect.cs) are checked against them.
//
//   node tests/vfx-atmosphere-golden.mjs            check the TypeScript still gives the fixture
//   node tests/vfx-atmosphere-golden.mjs --write    rewrite it
import { build } from "esbuild";
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { tmpdir } from "node:os";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const fixture = join(root, "tests/backend/fixtures/vfx_atmosphere_golden.json");
const bundle = await build({
  entryPoints: [join(root, "src/vfxAtmosphereParticles.ts")],
  bundle: true,
  write: false,
  platform: "node",
  format: "esm",
  logLevel: "error",
});
const file = join(tmpdir(), `vfx-atmosphere-golden-${process.pid}.mjs`);
writeFileSync(file, bundle.outputFiles[0].text);
const m = await import(pathToFileURL(file).href);
const round = (x) => Math.round(x * 1e7) / 1e7;
const cases = [];
for (const role of ["embers", "sparks", "flash", "dust"])
  for (const [seed, clock, age, size] of [
    [17, 0.3, 0.42, 1.2],
    [1332, 2.71, -0.1, 0.8],
    [4095 + 630, 0.95, 1.6, 2.0],
  ])
    for (const i of [0, 1, 7, 63, 255])
      cases.push({ role, i, seed, clock, age, size, out: m.atmosphereParticle(role, i, seed, clock, age, size).map(round) });
if (process.argv.includes("--write")) {
  writeFileSync(fixture, JSON.stringify({ about: "Written by tests/vfx-atmosphere-golden.mjs.", cases }) + "\n");
  console.log("wrote", fixture);
} else {
  const expected = JSON.parse(readFileSync(fixture, "utf8")).cases;
  const same = JSON.stringify(expected) === JSON.stringify(cases);
  console.log(same ? "ok: TypeScript matches the atmosphere golden vectors" : "FAIL: atmosphere golden vectors differ");
  process.exitCode = same ? 0 : 1;
}
