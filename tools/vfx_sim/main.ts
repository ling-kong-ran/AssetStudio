// Harness page: runs one preset from the query string, e.g.
// ?preset=campfire&size=48&frames=64&fields=1&shade=1&sink=1
// With sink=1 every output is PUT to /out/<path> (tools/vfx_sim/run.mjs
// serves that); otherwise outputs stay in window.__vfx.files.
import { runPreset, SimError, openDevice, Kernels, GasSolver, PRESETS } from "../../src/vfxSim";

type State = { state: "running" | "done" | "error"; log: string[]; report?: unknown; error?: string; files: Record<string, Uint8Array | string> };
const state: State = { state: "running", log: [], files: {} };
(window as unknown as { __vfx: State }).__vfx = state;
const view = document.getElementById("log")!;

function log(line: string) {
  state.log.push(line);
  console.log("[vfx-sim] " + line);
  view.textContent = state.log.slice(-60).join("\n");
}

const q = new URLSearchParams(location.search);
const flag = (key: string, fallback = false) => (q.has(key) ? q.get(key) !== "0" : fallback);
const num = (key: string) => (q.has(key) ? Number(q.get(key)) : undefined);
const sink = flag("sink");

async function write(path: string, data: Uint8Array | string) {
  if (!sink) { state.files[path] = data; return; }
  const response = await fetch("/out/" + path, { method: "PUT", body: data as BodyInit });
  if (!response.ok) throw new Error(`Writing ${path} failed: ${response.status}`);
}

// The same V-cycle on the CPU in float64, for the multigrid check.
function cpuCycles(b: Float32Array, dims: number[], v: { smooth: number; coarseSweeps: number }, count: number) {
  type L = { n: number[]; p: Float64Array; b: Float64Array };
  const levels: L[] = [{ n: dims, p: new Float64Array(b.length), b: Float64Array.from(b) }];
  for (let n = dims; Math.min(...n) > 4; ) {
    n = n.map((x) => Math.ceil(x / 2));
    levels.push({ n, p: new Float64Array(n[0] * n[1] * n[2]), b: new Float64Array(n[0] * n[1] * n[2]) });
  }
  const get = (l: L, f: Float64Array, x: number, y: number, z: number) =>
    x < 0 || y < 0 || z < 0 || x >= l.n[0] || y >= l.n[1] || z >= l.n[2] ? 0 : f[(z * l.n[1] + y) * l.n[0] + x];
  const lap = (l: L, f: Float64Array, x: number, y: number, z: number) => {
    const h = 2 ** Math.round(Math.log2(dims[0] / l.n[0]));
    const ghost = -(h - 1) / (h + 1);
    let s = 0, c = 6;
    for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
      const [i, j, k] = [x + dx, y + dy, z + dz];
      if (i >= 0 && j >= 0 && k >= 0 && i < l.n[0] && j < l.n[1] && k < l.n[2]) s += get(l, f, i, j, k);
      else c -= j < 0 ? 1 : ghost;
    }
    return [s, c];
  };
  const each = (l: L, fn: (x: number, y: number, z: number, i: number) => void) => {
    for (let z = 0; z < l.n[2]; z++) for (let y = 0; y < l.n[1]; y++) for (let x = 0; x < l.n[0]; x++) fn(x, y, z, (z * l.n[1] + y) * l.n[0] + x);
  };
  const sweep = (l: L, k: number) => {
    for (let s = 0; s < k; s++) {
      const next = new Float64Array(l.p.length);
      each(l, (x, y, z, i) => { const [sum, c] = lap(l, l.p, x, y, z); next[i] = l.p[i] + (6 / 7) * ((sum - l.b[i]) / c - l.p[i]); });
      l.p = next;
    }
  };
  const cycle = (k: number) => {
    const l = levels[k];
    if (k === levels.length - 1) return sweep(l, v.coarseSweeps);
    sweep(l, v.smooth);
    const c = levels[k + 1];
    const r = new Float64Array(l.p.length);
    each(l, (x, y, z, i) => { const [sum, n] = lap(l, l.p, x, y, z); r[i] = l.b[i] - (sum - n * l.p[i]); });
    c.b.fill(0);
    c.p.fill(0);
    each(l, (x, y, z, i) => { c.b[(Math.floor(z / 2) * c.n[1] + Math.floor(y / 2)) * c.n[0] + Math.floor(x / 2)] += 0.5 * r[i]; });
    cycle(k + 1);
    const next = new Float64Array(l.p.length);
    each(l, (x, y, z, i) => {
      const q = [x, y, z].map((t) => (t + 0.5) * 0.5 - 0.5);
      const base = q.map(Math.floor);
      let e = 0;
      for (let o = 0; o < 8; o++) {
        const off = [o & 1, (o >> 1) & 1, (o >> 2) & 1];
        let w = 1;
        for (let a = 0; a < 3; a++) w *= off[a] ? q[a] - base[a] : 1 - (q[a] - base[a]);
        e += w * get(c, c.p, base[0] + off[0], Math.max(base[1] + off[1], 0), base[2] + off[2]);
      }
      next[i] = l.p[i] + e;
    });
    l.p = next;
    sweep(l, v.smooth);
  };
  const out: Float64Array[] = [];
  for (let i = 0; i < count; i++) { cycle(0); out.push(levels[0].p.slice()); }
  return out;
}

// Multigrid check: residual of laplacian(p) = b for a random b after each V-cycle.
async function mgtest() {
  const { device } = await openDevice();
  const kernels = new Kernels(device);
  await kernels.compile(["jacobi", "restrict", "prolong"]);
  const solver = new GasSolver(device, kernels, PRESETS[q.get("preset") ?? "explosion_small"], num("size") ?? 32);
  const [nx, ny, nz] = solver.dims;
  let seed = 1;
  const b = new Float32Array(nx * ny * nz).map(() => ((seed = (seed * 16807) % 2147483647) / 2147483647) * 2 - 1);
  const residual = (p: Float32Array) => {
    let sum = 0;
    const at = (x: number, y: number, z: number) => (x < 0 || y < 0 || z < 0 || x >= nx || y >= ny || z >= nz ? 0 : p[(z * ny + y) * nx + x]);
    for (let z = 0; z < nz; z++)
      for (let y = 0; y < ny; y++)
        for (let x = 0; x < nx; x++) {
          const c = at(x, y, z);
          let s = at(x + 1, y, z) + at(x - 1, y, z) + at(x, y + 1, z) + at(x, y, z + 1) + at(x, y, z - 1);
          let n = 6;
          if (y > 0) s += at(x, y - 1, z); else n = 5;
          sum += Math.abs(b[(z * ny + y) * nx + x] - (s - n * c));
        }
    return sum / b.length;
  };
  const out: number[] = [residual(new Float32Array(b.length))];
  const ref = cpuCycles(b, [nx, ny, nz], solver.preset.solver, 8);
  for (let i = 0; i < 8; i++) {
    const p = await solver.solveOnly(b, 1);
    out.push(residual(p));
    let diff = 0;
    for (let k = 0; k < p.length; k++) diff = Math.max(diff, Math.abs(p[k] - ref[i][k]));
    log(`cycle ${i + 1}: residual ${out[i + 1].toPrecision(3)}, max |gpu - cpu| ${diff.toPrecision(3)}`);
  }
  log("mg residual per V-cycle " + out.map((r) => r.toPrecision(3)).join(" "));
  state.report = { residual: out };
  state.state = "done";
}

if (q.has("probe")) state.state = "done";
else if (q.has("mgtest")) mgtest().catch((e) => { state.error = String(e); state.state = "error"; });
else runPreset({
  preset: q.get("preset") ?? "campfire",
  size: num("size") ?? 48,
  frames: num("frames"),
  scale: num("scale"),
  downsample: num("downsample"),
  fields: flag("fields"),
  bake: flag("bake", true),
  shade: flag("shade"),
  stats: flag("stats"),
  bakeVolumes: flag("bakeVolumes"),
  confirm: flag("confirm", true),
  checkDivergence: flag("checkDivergence"),
  warmup: num("warmup"),
  loop: q.has("loop") ? flag("loop") : undefined,
  solver: Object.fromEntries(["vcycles", "jacobi", "smooth", "coarseSweeps", "cfl", "maxSubsteps"].filter((k) => q.has(k)).map((k) => [k, Number(q.get(k))])),
  write,
  log,
})
  .then(async (report) => {
    state.report = report;
    await write("report.json", JSON.stringify(report, null, 1) + "\n");
    state.state = "done";
    log(`done in ${(report.timingMs.total / 1000).toFixed(1)} s`);
  })
  .catch((e: unknown) => {
    state.error = e instanceof SimError ? e.message : e instanceof Error ? `${e.message}\n${e.stack}` : String(e);
    state.state = "error";
    log("ERROR " + state.error);
  });
