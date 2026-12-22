import { openDevice, Kernels } from "./gpu";
import { GasSolver, type StepRecord } from "./solver";
import { FlipbookBaker, type RawFrame } from "./bake";
import { pack, type Atlases } from "./pack";
import { shadeStrip } from "./shade";
import { encodePng } from "./png";
import { PRESETS, packParams, type Preset } from "./params";

export type RunOptions = {
  preset: string;
  size: number;
  frames?: number;
  scale?: number;           // bake supersampling; default 2 up to 64 cells, else 1
  fields?: boolean;         // dump the 3D fields of every recorded frame
  downsample?: number;      // integer box-filter factor for the field dump
  bake?: boolean;           // lit flipbook atlases and sidecar
  shade?: boolean;          // strip of 6 shaded frames
  stats?: boolean;          // per-frame field statistics (reads fields back)
  bakeVolumes?: boolean;    // dump the bake input volume of every frame
  confirm?: boolean;        // next-frame motion check (CPU, after readback)
  solver?: Partial<Preset["solver"]>; // overrides, e.g. { vcycles: 0, jacobi: 80 }
  warmup?: number;          // seconds, overrides the preset
  loop?: boolean;           // overrides the preset
  checkDivergence?: boolean; // one more frame, reporting |div - target| after projection
  write: (path: string, data: Uint8Array | string) => Promise<void>;
  log?: (line: string) => void;
};

export type FrameStats = { frame: number; nan: number; maxSoot: number; maxTemperature: number; maxFlame: number; sootVolume: number; maxSpeed: number };

const smooth = (lo: number, hi: number, x: number) => {
  const t = Math.min(Math.max((x - lo) / (hi - lo), 0), 1);
  return t * t * (3 - 2 * t);
};

const FIELDS = [
  { name: "density", channel: 0, about: "soot density, extinction per cell = 36/64 * density in the flipbook bake" },
  { name: "temperature", channel: 1, about: "temperature, 0 ambient, sources inject about 1" },
  { name: "fuel", channel: 2, about: "unburnt fuel" },
  { name: "flame", channel: 3, about: "flame (recent burning), 0..1" },
];

type Fields = { dims: number[]; scal: Float32Array; vel: Float32Array };

function blendFields(early: Fields, late: Fields, w: number): Fields {
  const mix = (a: Float32Array, b: Float32Array) => a.map((x, i) => x * w + b[i] * (1 - w));
  return { dims: late.dims, scal: mix(early.scal, late.scal), vel: mix(early.vel, late.vel) };
}

function statsOf(f: Fields, frame: number, cellVolume: number): FrameStats {
  const s: FrameStats = { frame, nan: 0, maxSoot: 0, maxTemperature: 0, maxFlame: 0, sootVolume: 0, maxSpeed: 0 };
  for (let i = 0; i < f.scal.length; i += 4) {
    const [soot, temp, , flame] = [f.scal[i], f.scal[i + 1], f.scal[i + 2], f.scal[i + 3]];
    const speed = Math.hypot(f.vel[i], f.vel[i + 1], f.vel[i + 2]);
    if (![soot, temp, f.scal[i + 2], flame, speed].every(Number.isFinite)) { s.nan++; continue; }
    s.maxSoot = Math.max(s.maxSoot, soot);
    s.maxTemperature = Math.max(s.maxTemperature, temp);
    s.maxFlame = Math.max(s.maxFlame, flame);
    s.sootVolume += soot * cellVolume;
    s.maxSpeed = Math.max(s.maxSpeed, speed);
  }
  return s;
}

export async function runPreset(opts: RunOptions) {
  const log = opts.log ?? ((line: string) => console.log(line));
  const base = PRESETS[opts.preset];
  if (!base) throw new Error(`Unknown preset ${opts.preset}; known: ${Object.keys(PRESETS).join(", ")}`);
  const preset: Preset = {
    ...base,
    frames: opts.frames ?? base.frames,
    warmup: opts.warmup ?? base.warmup,
    loop: opts.loop ?? base.loop,
    solver: { ...base.solver, ...opts.solver },
  };
  const scale = opts.scale ?? (opts.size <= 64 ? 2 : 1);
  const factor = Math.max(1, Math.floor(opts.downsample ?? 1));
  const bake = opts.bake ?? true;
  const started = performance.now();
  const timing = { compile: 0, simulate: 0, bake: 0, readbackBake: 0, readbackFields: 0, pack: 0, write: 0, total: 0 };
  const clock = () => performance.now();

  let t = clock();
  const { device, adapter } = await openDevice();
  const kernels = new Kernels(device);
  await kernels.compile();
  timing.compile = clock() - t;
  const solver = new GasSolver(device, kernels, preset, opts.size);
  const overlap = preset.loop ? Math.min(preset.overlap, Math.floor(preset.frames / 2)) : 0;
  const baker = bake || opts.bakeVolumes ? new FlipbookBaker(solver, scale, overlap) : null;
  const memory = { solver: solver.bytes, bake: baker?.bytes ?? 0 };
  log(`adapter ${adapter.vendor ?? "?"} / ${adapter.architecture ?? "?"} ${adapter.description ?? ""}`);
  log(`preset ${opts.preset}: grid ${solver.dims.join("x")} (dx ${solver.dx.toFixed(4)}), ${preset.frames} frames, bake cell ${scale}x, GPU memory ${((memory.solver + memory.bake) / 2 ** 20).toFixed(1)} MiB`);
  const params0 = Array.from(packParams(preset, solver.dims, solver.dx, { time: 0, dt: 0, first: true }, { scale, loopWeight: 0, downsample: factor }));

  const timed = async <T>(key: keyof typeof timing, work: () => Promise<T>) => {
    const t0 = clock();
    const out = await work();
    timing[key] += clock() - t0;
    return out;
  };
  const steps: (StepRecord & { frame: number; warmup?: boolean })[] = [];
  const warm = Math.round(preset.warmup * preset.fps);
  for (let f = 0; f < warm; f++) {
    steps.push({ frame: f - warm, warmup: true, ...(await timed("simulate", () => solver.advance())) });
    if (f % 10 === 0) log(`warmup ${f + 1}/${warm}`);
  }

  const total = preset.frames + overlap;
  const raw: RawFrame[] = new Array(preset.frames);
  const stats: FrameStats[] = new Array(preset.frames);
  const early: Fields[] = [];
  const ranges: Record<string, [number, number]> = {};
  const cell = solver.dx * factor;
  const pad = (i: number) => String(i).padStart(4, "0");
  const timedWrite = (path: string, data: Uint8Array | string) => timed("write", () => opts.write(path, data));

  const emitFields = async (f: Fields, frame: number) => {
    stats[frame] = statsOf(f, frame, cell ** 3);
    if (!opts.fields) return;
    const count = f.scal.length / 4;
    for (const { name, channel } of FIELDS) {
      const out = new Float32Array(count);
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < count; i++) {
        const v = (out[i] = f.scal[i * 4 + channel]);
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      const r = (ranges[name] ??= [Infinity, -Infinity]);
      r[0] = Math.min(r[0], lo); r[1] = Math.max(r[1], hi);
      await timedWrite(`fields/${name}_${pad(frame)}.f32`, new Uint8Array(out.buffer));
    }
    const vel = new Float32Array(count * 3);
    const r = (ranges.velocity ??= [Infinity, -Infinity]);
    for (let i = 0; i < count; i++)
      for (let c = 0; c < 3; c++) {
        const v = (vel[i * 3 + c] = f.vel[i * 4 + c]);
        if (v < r[0]) r[0] = v;
        if (v > r[1]) r[1] = v;
      }
    await timedWrite(`fields/velocity_${pad(frame)}.f32`, new Uint8Array(vel.buffer));
  };

  const bakeFrame = async (frame: number) => {
    if (!baker) return;
    await timed("bake", () => baker.render());
    if (opts.bakeVolumes) {
      const vol = await timed("readbackBake", () => baker.readVolume());
      await timedWrite(`bake/vol_${pad(frame)}.f32`, new Uint8Array(vol.buffer));
    }
    if (bake) raw[frame] = await timed("readbackBake", () => baker.read());
  };

  for (let r = 0; r < total; r++) {
    const wantFields = opts.fields || opts.stats;
    const fields = wantFields ? await timed("readbackFields", () => solver.readFields(factor)) : null;
    if (fields) {
      if (r < overlap) early[r] = fields;
      else if (r >= preset.frames) {
        const i = r - preset.frames;
        await emitFields(blendFields(early[i], fields, smooth(0, overlap, i)), i);
        delete early[i];
      } else await emitFields(fields, r);
    }
    solver.snapshot();
    steps.push({ frame: r, ...(await timed("simulate", () => solver.advance())) });
    if (baker) {
      baker.compose();
      if (r < overlap) baker.store(r);
      else if (r >= preset.frames) {
        const i = r - preset.frames;
        baker.blend(i, smooth(0, overlap, i));
        await bakeFrame(i);
      } else await bakeFrame(r);
    }
    const last = steps[steps.length - 1];
    log(`frame ${r + 1}/${total}: ${last.substeps} substeps, peak ${last.peak.toFixed(1)} cells/s, ${((clock() - started) / 1000).toFixed(1)} s`);
  }

  let book: Atlases | null = null;
  if (bake) {
    t = clock();
    const d = solver.dims;
    book = pack(raw, { fps: preset.fps, loop: preset.loop, confirm: opts.confirm ?? true, bounds: { min: [0, 0, 0], max: [d[0], d[1], d[2]], unit: "cell" } });
    timing.pack = clock() - t;
    const name = opts.preset;
    book.meta.textures = { a: `${name}_a.png`, b: `${name}_b.png`, m: `${name}_m.png` };
    book.meta.source = { solver: "src/vfxSim", preset: name, grid: d, scale };
    for (const key of ["a", "b", "m"] as const)
      await timedWrite(`${name}_${key}.png`, await encodePng(book[key], book.width, book.height));
    await timedWrite(`${name}.json`, JSON.stringify(book.meta, null, 1) + "\n");
    if (opts.shade) {
      const strip = shadeStrip(book);
      await timedWrite(`${name}_shade.png`, await encodePng(strip.rgba, strip.width, strip.height));
    }
  }

  if (opts.fields) {
    const out = solver.dims.map((n) => Math.ceil(n / factor));
    const header = {
      format: "assetstudio.gas-fields",
      version: 1,
      preset: opts.preset,
      simulationGrid: solver.dims,
      downsample: factor,
      shape: [out[2], out[1], out[0]],
      axisOrder: "files are C order [z][y][x] (x fastest); x right, y up, z toward the flipbook camera; velocity adds a last axis of 3 components (x, y, z)",
      cellSize: cell,
      domain: preset.domain,
      origin: [0, 0, 0],
      voxelCentre: "voxel (i, j, k) is centred at ((i + 0.5) * cellSize, (j + 0.5) * cellSize, (k + 0.5) * cellSize) world units",
      fps: preset.fps,
      frames: preset.frames,
      loop: preset.loop,
      loopBlend: preset.loop ? `the first ${overlap} frames are cross-faded with the frames one loop later, as in the flipbook` : null,
      time: "frame f is the state at the start of frame interval f, t = f / fps after recording began",
      dtype: "float32 little-endian, no header",
      fields: {
        ...Object.fromEntries(FIELDS.map((f) => [f.name, { file: `${f.name}_%04d.f32`, components: 1, about: f.about, range: ranges[f.name] }])),
        velocity: { file: "velocity_%04d.f32", components: 3, unit: "world units per second", about: "cell-centred velocity (average of the MAC faces)", range: ranges.velocity },
      },
      emissionWeights: { flame: preset.bake.glowFlame, temperature: preset.bake.glowTemperature },
      emission: `flipbook heat = ${preset.bake.glowFlame} * flame + ${preset.bake.glowTemperature} * temperature`,
      perFrame: stats.map((s) => ({ ...s })),
    };
    await timedWrite("fields/fields.json", JSON.stringify(header, null, 1) + "\n");
  }

  const divergence = opts.checkDivergence ? await solver.divergenceAfter() : null;
  timing.total = clock() - started;
  const report = {
    preset: opts.preset,
    size: opts.size,
    grid: solver.dims,
    dx: solver.dx,
    frames: preset.frames,
    scale,
    downsample: factor,
    adapter,
    memoryBytes: memory,
    timingMs: Object.fromEntries(Object.entries(timing).map(([k, v]) => [k, Math.round(v)])),
    perFrameMs: {
      simulate: timing.simulate / Math.max(steps.length, 1),
      bake: timing.bake / preset.frames,
      readbackBake: timing.readbackBake / preset.frames,
      readbackFields: timing.readbackFields / total,
    },
    substeps: steps.reduce((n, s) => n + s.substeps, 0),
    steps,
    stats: stats.filter(Boolean),
    sidecar: book?.meta ?? null,
    params0,
    solver: preset.solver,
    divergence,
  };
  baker?.destroy();
  solver.destroy();
  device.destroy();
  return report;
}
