#!/usr/bin/env node
// WebGPU gas solver checks; skipped (exit 0) when no WebGPU adapter exists.
//
//   node tests/vfx-sim.mjs [--out DIR] [--size 48] [--frames 64] [--only stability|bake] [--python PATH] [--reuse]
//
// --reuse re-checks runs already in DIR instead of running them again.
//
// 1. Every preset for 64 frames at 48 cells: no NaN, peak speed within the
//    substep limiter, temperature within its bound, soot within its clamp
//    and not exploding between frames.
// 2. GPU bake versus the NumPy reference bake (core_daemon/vfx_flipbook.py)
//    of the same exported volumes, channel by channel, plus the sidecar.
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const RUN = join(ROOT, "tools/vfx_sim/run.mjs");
const args = process.argv.slice(2);
const arg = (k, d) => (args.includes(k) ? args[args.indexOf(k) + 1] : d);
const OUT = resolve(arg("--out", join(ROOT, ".cache", "vfx-sim-tests")));
const SIZE = Number(arg("--size", 48));
const FRAMES = Number(arg("--frames", 64));
const ONLY = arg("--only", "");
const REUSE = args.includes("--reuse");
const PYTHON = arg("--python", process.env.VFX_SIM_PYTHON ?? (existsSync("/home/workspace/as-env/venv/bin/python") ? "/home/workspace/as-env/venv/bin/python" : "python3"));
const presets = JSON.parse(readFileSync(join(ROOT, "src/vfxSim/presets.json"), "utf8"));

function run(extra, out) {
  const r = spawnSync(process.execPath, [RUN, ...extra, "--out", out], { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 4 * 3600e3 });
  return { code: r.status, text: (r.stdout ?? "") + (r.stderr ?? "") };
}

mkdirSync(OUT, { recursive: true });
const probe = run(["--probe"], join(OUT, "probe"));
if (probe.code === 3) {
  console.log("SKIP: no WebGPU adapter available\n" + probe.text.trim());
  process.exit(0);
}
if (probe.code !== 0) {
  console.error(probe.text);
  process.exit(1);
}
console.log(probe.text.trim().split("\n").filter((l) => l.includes("adapter")).join("\n"));

const failures = [];
const summary = { size: SIZE, frames: FRAMES, stability: {}, bake: {} };
const check = (ok, message) => { if (!ok) failures.push(message); return ok; };

if (ONLY !== "bake")
  for (const [name, p] of Object.entries(presets)) {
    const out = join(OUT, "stability", name);
    const t0 = Date.now();
    const r = REUSE && existsSync(join(out, "report.json")) ? { code: 0, text: "" } : run(["--preset", name, "--size", String(SIZE), "--frames", String(FRAMES), "--no-bake", "--stats"], out);
    if (!check(r.code === 0, `${name}: run failed\n${r.text.slice(-2000)}`)) continue;
    const report = JSON.parse(readFileSync(join(out, "report.json"), "utf8"));
    const s = report.stats;
    const fps = p.fps, cellsLimit = p.solver.cfl * p.solver.maxSubsteps * fps;
    // Without fuel nothing heats, so clamped advection must keep the source
    // temperature as the maximum; with fuel the source refills while it
    // burns and only the clamp applies.
    const tempBound = (p.source.fuel > 0 && p.burn.rate > 0 ? p.solver.maxTemperature : p.source.temperature) + 1e-3;
    const maxT = Math.max(...s.map((f) => f.maxTemperature));
    const maxSoot = Math.max(...s.map((f) => f.maxSoot));
    const peak = Math.max(...report.steps.map((x) => x.peak));
    let jump = 0;
    for (let i = 6; i < s.length; i++) if (s[i - 1].sootVolume > 1e-3) jump = Math.max(jump, s[i].sootVolume / s[i - 1].sootVolume);
    check(s.length === FRAMES, `${name}: ${s.length} frames of stats`);
    check(s.every((f) => f.nan === 0), `${name}: NaN or infinity in the fields`);
    check(peak <= cellsLimit * 1.001, `${name}: peak ${peak.toFixed(1)} cells/s above the limiter ${cellsLimit}`);
    check(maxT <= tempBound, `${name}: temperature ${maxT.toFixed(3)} above its bound ${tempBound.toFixed(3)}`);
    check(maxSoot <= p.solver.maxSoot + 1e-3, `${name}: soot ${maxSoot.toFixed(3)} above ${p.solver.maxSoot}`);
    check(jump < 1.5, `${name}: soot volume jumped x${jump.toFixed(2)} in one frame`);
    summary.stability[name] = {
      grid: report.grid, seconds: (Date.now() - t0) / 1000, simulateMs: report.timingMs.simulate, substeps: report.substeps,
      peakCellsPerSecond: +peak.toFixed(2), maxTemperature: +maxT.toFixed(4), temperatureBound: +tempBound.toFixed(4), maxSoot: +maxSoot.toFixed(4),
      sootVolumeFirstLast: [+s[0].sootVolume.toFixed(5), +s[s.length - 1].sootVolume.toFixed(5)], maxSootVolumeStep: +jump.toFixed(3),
    };
    console.log(`${name}: ${JSON.stringify(summary.stability[name])}`);
  }

if (ONLY !== "stability")
  for (const [name, frames] of [["explosion_small", 16], ["campfire", 16], ["smoke_column", 16]]) {
    const out = join(OUT, "bake", name);
    const r = REUSE && existsSync(join(out, "report.json")) ? { code: 0, text: "" } : run(["--preset", name, "--size", "32", "--frames", String(frames), "--bake-volumes", "--shade"], out);
    if (!check(r.code === 0, `${name} bake: run failed\n${r.text.slice(-2000)}`)) continue;
    const json = join(out, "compare.json");
    const py = spawnSync(PYTHON, [join(ROOT, "tests/vfx_sim_compare.py"), out, "--json", json], { encoding: "utf8" });
    console.log(py.stdout + py.stderr);
    if (!check(existsSync(json), `${name}: comparison did not run (${PYTHON})`)) continue;
    const result = JSON.parse(readFileSync(json, "utf8"));
    summary.bake[name] = result;
    check(result.sidecar.length === 0, `${name}: sidecar ${result.sidecar.join("; ")}`);
    for (const [channel, d] of Object.entries(result.channels))
      check(d.meanVisible < 1, `${name}: ${channel} mean difference ${d.meanVisible.toFixed(3)} levels`);
  }

writeFileSync(join(OUT, "summary.json"), JSON.stringify({ ...summary, failures }, null, 1) + "\n");
if (failures.length) {
  console.error("FAILED:\n" + failures.join("\n"));
  process.exit(1);
}
console.log(`PASS (${join(OUT, "summary.json")})`);
