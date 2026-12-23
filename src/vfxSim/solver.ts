import { Kernels, field, type FieldFormat, readTexture, errors, SimError } from "./gpu";
import { gridOf, packParams, type Physics, type Vec3, type Clock } from "./params";

type Pair = [GPUTexture, GPUTexture];
type Level = { dims: Vec3; p: Pair; b: GPUTexture };

export type StepRecord = { substeps: number; dt: number; peak: number };

// Field layout: scal = the value the fluid carries (cell centres);
// vel = MAC face velocity in cells/s; p, div, grow = pressure solve.
export class GasSolver {
  readonly dims: Vec3;
  readonly dx: number;
  readonly scal: Pair;
  readonly vel: Pair;
  readonly p: Pair;
  private tmp: Pair;
  private curl: GPUTexture;
  private force: GPUTexture;
  private grow: GPUTexture;
  private div: GPUTexture;
  private peakBuf: GPUBuffer;
  private peakRead: GPUBuffer;
  private exports = new Map<number, GPUTexture>();
  private levels: Level[] = [];
  time = 0;
  frame = 0;
  peak = 0;
  clock: Clock = { time: 0, dt: 0 };

  constructor(readonly device: GPUDevice, readonly kernels: Kernels, readonly physics: Physics, size: number) {
    ({ dims: this.dims, dx: this.dx } = gridOf(physics, size));
    const max = device.limits.maxTextureDimension3D;
    if (Math.max(...this.dims) > max) throw new Error(`Grid ${this.dims.join("x")} exceeds maxTextureDimension3D ${max}`);
    const make = (format: FieldFormat, label: string) => field(device, this.dims, format, label);
    this.scal = [make("rgba32float", "scal0"), make("rgba32float", "scal1")];
    this.vel = [make("rgba32float", "vel0"), make("rgba32float", "vel1")];
    this.p = [make("r32float", "p0"), make("r32float", "p1")];
    this.curl = make("rgba32float", "curl");
    this.force = make("rgba32float", "force");
    // curl and force are dead once the forces are applied; MacCormack reuses them.
    this.tmp = [this.curl, this.force];
    this.grow = make("r32float", "grow");
    this.div = make("r32float", "div");
    this.levels.push({ dims: this.dims, p: this.p, b: this.div });
    for (let d = this.dims; Math.min(...d) > 4; ) {
      d = d.map((n) => Math.ceil(n / 2)) as Vec3;
      const level = (label: string) => field(device, d, "r32float", label + this.levels.length);
      this.levels.push({ dims: d, p: [level("mgp0_"), level("mgp1_")], b: level("mgb") });
    }
    this.peakBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    this.peakRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  private writeParams(downsample = 1) {
    this.device.queue.writeBuffer(this.kernels.uniform, 0, packParams(this.physics, this.dims, this.dx, this.clock, downsample));
  }

  // Substeps for the next frame: the CFL limit on the last measured speed,
  // the source speed while the source runs, and the speed body forces can
  // add within one frame. apply.wgsl clips anything faster to cfl per substep.
  substepsFor(frameDt: number) {
    const s = this.physics.source, w = this.physics.swirl, v = this.physics.solver;
    const source = s.end < 0 || this.time < s.end ? (Math.hypot(...s.velocity) + s.radial) / this.dx : 0;
    const accel = (Math.abs(this.physics.air.lift) + w.disturbance + w.turbulence) / this.dx;
    const speed = Math.max(this.peak, source) * 1.25 + accel * frameDt;
    return Math.min(v.maxSubsteps, Math.max(1, Math.ceil((speed * frameDt) / v.cfl)));
  }

  // One frame interval.
  async advance(): Promise<StepRecord> {
    const frameDt = 1 / this.physics.fps;
    const n = this.substepsFor(frameDt);
    const dt = frameDt / n;
    const K = this.kernels, d = this.dims;
    const swap = (pair: Pair) => pair.reverse();
    for (let s = 0; s < n; s++) {
      this.clock = { time: this.time, dt };
      this.writeParams();
      const encoder = this.device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      K.run(pass, "source", d, [this.scal[0], this.scal[1], this.grow]);
      swap(this.scal);
      K.run(pass, "curl", d, [this.vel[0], this.curl]);
      K.run(pass, "cellforce", d, [this.scal[0], this.curl, this.force]);
      K.run(pass, "apply", d, [this.vel[0], this.force, this.vel[1]]);
      swap(this.vel);
      K.run(pass, "divergence", d, [this.vel[0], this.grow, this.div]);
      this.pressure(pass);
      K.run(pass, "project", d, [this.vel[0], this.p[0], this.vel[1]]);
      swap(this.vel);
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

  // Pressure solve by multigrid V-cycles.
  private pressure(pass: GPUComputePassEncoder) {
    const v = this.physics.solver, K = this.kernels;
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
    for (let i = 0; i < v.vcycles; i++) cycle(0);
  }

  // The value averaged over blocks of `factor` cells, x fastest.
  async readValue(factor: number) {
    const out = this.dims.map((n) => Math.ceil(n / factor)) as Vec3;
    let into = this.exports.get(factor);
    if (!into) this.exports.set(factor, (into = field(this.device, out, "r32float", "export")));
    this.writeParams(factor);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.kernels.run(pass, "export", out, [this.scal[0], into]);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return readTexture(this.device, into);
  }

  destroy() {
    for (const t of [...this.scal, ...this.vel, ...this.p, this.curl, this.force, this.grow, this.div])
      t.destroy();
    for (const t of this.exports.values()) t.destroy();
    for (const l of this.levels.slice(1)) { l.p[0].destroy(); l.p[1].destroy(); l.b.destroy(); }
    this.peakBuf.destroy();
    this.peakRead.destroy();
  }
}
