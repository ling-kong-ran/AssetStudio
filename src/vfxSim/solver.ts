import { Kernels, field, bytesOf, type FieldFormat, readTexture, errors, SimError } from "./gpu";
import { gridOf, packParams, type Preset, type Vec3, type BakeKnobs, type Clock } from "./params";

type Pair = [GPUTexture, GPUTexture];
type Level = { dims: Vec3; p: Pair; b: GPUTexture };

export type StepRecord = { substeps: number; dt: number; peak: number };

// Field layout: scal = soot, temperature, fuel, flame (cell centres);
// vel = MAC face velocity in cells/s; disp = displacement over the current
// frame (cells); p, div, grow = pressure solve.
export class GasSolver {
  readonly dims: Vec3;
  readonly dx: number;
  readonly scal: Pair;
  readonly vel: Pair;
  readonly disp: Pair;
  readonly p: Pair;
  readonly snap: GPUTexture;
  private tmp: Pair;
  private curl: GPUTexture;
  private force: GPUTexture;
  private grow: GPUTexture;
  private div: GPUTexture;
  private peakBuf: GPUBuffer;
  private peakRead: GPUBuffer;
  private exports = new Map<number, [GPUTexture, GPUTexture]>();
  private levels: Level[] = [];
  private check: GPUTexture | null = null;
  readonly bytes: number;
  time = 0;
  frame = 0;
  peak = 0;
  knobs: BakeKnobs = { scale: 2, loopWeight: 0, downsample: 1 };
  clock: Clock = { time: 0, dt: 0, first: true };

  constructor(readonly device: GPUDevice, readonly kernels: Kernels, public preset: Preset, size: number) {
    ({ dims: this.dims, dx: this.dx } = gridOf(preset, size));
    const max = device.limits.maxTextureDimension3D;
    if (Math.max(...this.dims) > max) throw new Error(`Grid ${this.dims.join("x")} exceeds maxTextureDimension3D ${max}`);
    let bytes = 0;
    const make = (format: FieldFormat, label: string) => {
      bytes += bytesOf(this.dims, format);
      return field(device, this.dims, format, label);
    };
    this.scal = [make("rgba32float", "scal0"), make("rgba32float", "scal1")];
    this.vel = [make("rgba32float", "vel0"), make("rgba32float", "vel1")];
    this.disp = [make("rgba32float", "disp0"), make("rgba32float", "disp1")];
    this.p = [make("r32float", "p0"), make("r32float", "p1")];
    this.snap = make("rgba32float", "snap");
    this.curl = make("rgba32float", "curl");
    this.force = make("rgba32float", "force");
    // curl and force are dead once the forces are applied; MacCormack reuses them.
    this.tmp = [this.curl, this.force];
    this.grow = make("r32float", "grow");
    this.div = make("r32float", "div");
    this.levels.push({ dims: this.dims, p: this.p, b: this.div });
    for (let d = this.dims; Math.min(...d) > 4; ) {
      d = d.map((n) => Math.ceil(n / 2)) as Vec3;
      const level = (label: string) => {
        bytes += bytesOf(d, "r32float");
        return field(device, d, "r32float", label + this.levels.length);
      };
      this.levels.push({ dims: d, p: [level("mgp0_"), level("mgp1_")], b: level("mgb") });
    }
    this.bytes = bytes;
    this.peakBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.peakRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  writeParams() {
    const data = packParams(this.preset, this.dims, this.dx, this.clock, this.knobs);
    this.device.queue.writeBuffer(this.kernels.uniform, 0, data);
    return data;
  }

  // Substeps for the next frame: the CFL limit on the last measured speed,
  // the source speed while the source runs, and the speed body forces can
  // add within one frame. apply.wgsl clips anything faster to cfl per substep.
  substepsFor(frameDt: number) {
    const s = this.preset.source, a = this.preset.air, h = this.preset.shape, v = this.preset.solver;
    const t = this.time;
    const active = t + frameDt >= s.start && (s.end < 0 || t < s.end);
    const source = active ? (Math.hypot(...s.velocity) + s.radial) / this.dx : 0;
    const accel = (a.buoyancy * Math.max(s.temperature, 1) + h.disturbance + h.turbulence) / this.dx;
    const speed = Math.max(this.peak, source) * 1.25 + accel * frameDt;
    return Math.min(v.maxSubsteps, Math.max(1, Math.ceil((speed * frameDt) / v.cfl)));
  }

  // One frame interval; leaves disp holding the displacement over it.
  async advance(): Promise<StepRecord> {
    const frameDt = 1 / this.preset.fps;
    const n = this.substepsFor(frameDt);
    const dt = frameDt / n;
    const K = this.kernels, d = this.dims;
    const swap = (pair: Pair) => pair.reverse();
    for (let s = 0; s < n; s++) {
      this.clock = { time: this.time, dt, first: s === 0 };
      this.writeParams();
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      K.run(pass, "react", d, [this.scal[0], this.scal[1], this.grow]);
      swap(this.scal);
      K.run(pass, "curl", d, [this.vel[0], this.curl]);
      K.run(pass, "cellforce", d, [this.scal[0], this.curl, this.force]);
      K.run(pass, "apply", d, [this.vel[0], this.force, this.vel[1]]);
      swap(this.vel);
      K.run(pass, "divergence", d, [this.vel[0], this.grow, this.div]);
      this.pressure(pass);
      K.run(pass, "project", d, [this.vel[0], this.p[0], this.vel[1]]);
      swap(this.vel);
      if (this.check && s === n - 1) K.run(pass, "divergence", d, [this.vel[0], this.grow, this.check]);
      K.run(pass, "accum", d, [this.vel[0], this.disp[0], this.disp[1]]);
      swap(this.disp);
      K.run(pass, "advect_back", d, [this.vel[0], this.scal[0], this.tmp[0]]);
      K.run(pass, "advect_fwd", d, [this.vel[0], this.tmp[0], this.tmp[1]]);
      K.run(pass, "maccormack", d, [this.vel[0], this.scal[0], this.tmp[0], this.tmp[1], this.scal[1]]);
      swap(this.scal);
      K.run(pass, "advect_vel", d, [this.vel[0], this.vel[1]]);
      swap(this.vel);
      pass.end();
      if (s === n - 1) {
        encoder.clearBuffer(this.peakBuf);
        const p2 = encoder.beginComputePass();
        K.run(p2, "peak", d, [this.vel[0], this.peakBuf]);
        p2.end();
        encoder.copyBufferToBuffer(this.peakBuf, 0, this.peakRead, 0, 16);
      }
      this.device.queue.submit([encoder.finish()]);
      this.time += dt;
    }
    this.time = (this.frame + 1) * frameDt;
    this.frame++;
    await this.peakRead.mapAsync(GPUMapMode.READ);
    const bits = new Uint32Array(this.peakRead.getMappedRange().slice(0));
    this.peakRead.unmap();
    const peak = new Float32Array(bits.buffer)[0];
    if (errors.length) throw new SimError(`WebGPU validation error: ${errors[0]}`);
    if (!(bits[0] < 0x7f800000)) throw new Error(`Velocity blew up (NaN or infinity) in frame ${this.frame - 1}`);
    this.peak = peak;
    return { substeps: n, dt, peak };
  }

  // Pressure solve: V-cycles (solver.vcycles > 0) or plain Jacobi sweeps.
  private pressure(pass: GPUComputePassEncoder, cycles = this.preset.solver.vcycles) {
    const v = this.preset.solver, K = this.kernels;
    const sweep = (l: Level, count: number) => {
      for (let j = 0; j < count; j++) {
        K.run(pass, "jacobi", l.dims, [l.p[0], l.b, l.p[1]]);
        l.p.reverse();
      }
    };
    const cycle = (k: number) => {
      const l = this.levels[k];
      if (k === this.levels.length - 1) return sweep(l, v.coarseSweeps);
      sweep(l, v.smooth);
      const c = this.levels[k + 1];
      K.run(pass, "restrict", c.dims, [l.p[0], l.b, c.b, c.p[0]]);
      cycle(k + 1);
      K.run(pass, "prolong", l.dims, [l.p[0], c.p[0], l.p[1]]);
      l.p.reverse();
      sweep(l, v.smooth);
    };
    if (v.vcycles > 0) for (let i = 0; i < cycles; i++) cycle(0);
    else sweep(this.levels[0], v.jacobi);
  }

  // Runs only the pressure solve on the current right-hand side; for tests.
  async solveOnly(rhs: Float32Array<ArrayBuffer>, cycles: number) {
    const d = this.dims;
    this.device.queue.writeTexture({ texture: this.div }, rhs, { bytesPerRow: d[0] * 4, rowsPerImage: d[1] }, d);
    this.writeParams();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (let i = 0; i < cycles; i++) this.pressure(pass, 1);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return readTexture(this.device, this.p[0]);
  }

  // Mean and max |divergence - target| (1/s) right after the projection of
  // the next frame's last substep; for tests.
  async divergenceAfter() {
    this.check ??= field(this.device, this.dims, "r32float", "check");
    const record = await this.advance();
    const d = await readTexture(this.device, this.check);
    let sum = 0, max = 0;
    for (const x of d) { sum += Math.abs(x); max = Math.max(max, Math.abs(x)); }
    return { ...record, mean: sum / d.length, max };
  }

  snapshot() {
    const encoder = this.device.createCommandEncoder();
    encoder.copyTextureToTexture({ texture: this.scal[0] }, { texture: this.snap }, this.dims);
    this.device.queue.submit([encoder.finish()]);
  }

  // Current fields, box-averaged by `factor`: scal (soot, temperature, fuel,
  // flame) and velocity (x, y, z in world units per second, 0), x fastest.
  async readFields(factor = 1) {
    const out = this.dims.map((n) => Math.ceil(n / factor)) as Vec3;
    let pair = this.exports.get(factor);
    if (!pair) {
      pair = [field(this.device, out, "rgba32float", "exportScal"), field(this.device, out, "rgba32float", "exportVel")];
      this.exports.set(factor, pair);
    }
    this.knobs = { ...this.knobs, downsample: factor };
    this.writeParams();
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.kernels.run(pass, "export", out, [this.scal[0], this.vel[0], pair[0], pair[1]]);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    const [scal, vel] = await Promise.all([readTexture(this.device, pair[0]), readTexture(this.device, pair[1])]);
    return { dims: out, scal, vel };
  }

  destroy() {
    for (const t of [...this.scal, ...this.vel, ...this.disp, ...this.p, this.snap, this.curl, this.force, this.grow, this.div])
      t.destroy();
    for (const [a, b] of this.exports.values()) { a.destroy(); b.destroy(); }
    for (const l of this.levels.slice(1)) { l.p[0].destroy(); l.p[1].destroy(); l.b.destroy(); }
    this.check?.destroy();
    this.peakBuf.destroy();
    this.peakRead.destroy();
  }
}
