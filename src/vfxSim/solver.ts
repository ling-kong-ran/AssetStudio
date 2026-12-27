import { Kernels, field, type FieldFormat, type KernelName, readTexture, errors, SimError } from "./gpu";
import { gridOf, packParams, type Physics, type Vec3, type Clock } from "./params";

type Pair = [GPUTexture, GPUTexture];
type Level = { dims: Vec3; p: Pair; b: GPUTexture };

export type StepRecord = { substeps: number; dt: number; peak: number };

/** A fluid in a box, step by step. vel = MAC face velocity in cells/s. */
export abstract class Solver {
  abstract readonly names: readonly KernelName[];
  readonly dims: Vec3;
  readonly dx: number;
  readonly vel: Pair;
  readonly p: Pair;
  private peakBuf: GPUBuffer;
  private peakRead: GPUBuffer;
  private exports = new Map<number, [GPUTexture, GPUTexture]>();
  private made: (GPUTexture | GPUBuffer)[] = [];
  time = 0;
  frame = 0;
  peak = 0;
  clock: Clock = { time: 0, dt: 0 };

  constructor(readonly device: GPUDevice, readonly kernels: Kernels, readonly physics: Physics, size: number) {
    ({ dims: this.dims, dx: this.dx } = gridOf(physics, size));
    const max = device.limits.maxTextureDimension3D;
    if (Math.max(...this.dims) > max) throw new Error(`Grid ${this.dims.join("x")} exceeds maxTextureDimension3D ${max}`);
    this.vel = [this.field("rgba32float", "vel0"), this.field("rgba32float", "vel1")];
    this.p = [this.field("r32float", "p0"), this.field("r32float", "p1")];
    this.peakBuf = this.buffer(16);
    this.peakRead = this.buffer(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
  }

  protected field(format: FieldFormat, label: string, dims: number[] = this.dims) {
    const made = field(this.device, dims, format, label);
    this.made.push(made);
    return made;
  }

  protected buffer(size: number, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
    const made = this.device.createBuffer({ size, usage });
    this.made.push(made);
    return made;
  }

  private writeParams(downsample = 1) {
    this.device.queue.writeBuffer(this.kernels.uniform, 0, packParams(this.physics, this.dims, this.dx, this.clock, downsample));
  }

  // Substeps for the next frame: the CFL limit on the last measured speed,
  // the source speed while the source runs, the speed body forces can
  // add within one frame and the one at which matter holds together. apply.wgsl and faces.wgsl clip anything faster to cfl per substep.
  substepsFor(frameDt: number) {
    const s = this.physics.source, w = this.physics.swirl, v = this.physics.solver;
    const source = s.end < 0 || this.time < s.end ? (Math.hypot(...s.velocity) + s.radial) / this.dx : 0;
    const accel = (Math.abs(this.physics.air.lift) + Math.abs(this.physics.second?.lift ?? 0) + w.disturbance + w.turbulence) / this.dx;
    const held = this.physics.heavy ? this.physics.heavy.cohesion / this.dx : 0;
    const speed = Math.max(this.peak, source) * 1.25 + held + accel * frameDt;
    return Math.min(v.maxSubsteps, Math.max(1, Math.ceil((speed * frameDt) / v.cfl)));
  }

  /** One substep of `clock`. Afterwards vel[0] is the velocity whose peak counts. */
  protected abstract step(encoder: GPUCommandEncoder): void;
  /** Both values and the velocity (world units per second), averaged over blocks of clock.w cells. */
  protected abstract show(pass: GPUComputePassEncoder, blocks: Vec3, values: GPUTexture, flow: GPUTexture): void;

  // One frame interval.
  async advance(): Promise<StepRecord> {
    const frameDt = 1 / this.physics.fps;
    const n = this.substepsFor(frameDt);
    const dt = frameDt / n;
    for (let s = 0; s < n; s++) {
      this.clock = { time: this.time, dt };
      this.writeParams();
      const encoder = this.device.createCommandEncoder();
      this.step(encoder);
      if (s === n - 1) {
        encoder.clearBuffer(this.peakBuf);
        const p2 = encoder.beginComputePass();
        this.kernels.run(p2, "peak", this.dims, [this.vel[0], this.peakBuf]);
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

  // Blocks of `factor` cells, x fastest, four numbers each: the first and the second value, or the velocity along x, y and z.
  async read(what: "values" | "flow", factor: number) {
    const out = this.dims.map((n) => Math.ceil(n / factor)) as Vec3;
    let into = this.exports.get(factor);
    if (!into) this.exports.set(factor, (into = [this.field("rgba32float", "values", out), this.field("rgba32float", "flow", out)]));
    this.writeParams(factor);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    this.show(pass, out, ...into);
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return readTexture(this.device, into[what === "values" ? 0 : 1]);
  }

  destroy() {
    for (const one of this.made) one.destroy();
  }
}

/** A fluid as light as the air around it: both are one flow, which carries its values. scal = those (cell centres), as in kernels/source.wgsl. */
export class GasSolver extends Solver {
  readonly names = ["source", "curl", "cellforce", "apply", "divergence", "jacobi", "restrict", "prolong", "project",
    "advect_back", "advect_fwd", "maccormack", "advect_vel", "peak", "export", "flow"] as const;
  readonly scal: Pair = [this.field("rgba32float", "scal0"), this.field("rgba32float", "scal1")];
  private curl = this.field("rgba32float", "curl");
  private force = this.field("rgba32float", "force");
  // curl and force are dead once the forces are applied; MacCormack reuses them.
  private tmp: Pair = [this.curl, this.force];
  private grow = this.field("r32float", "grow");
  private div = this.field("r32float", "div");
  private levels: Level[] = [{ dims: this.dims, p: this.p, b: this.div }];

  constructor(device: GPUDevice, kernels: Kernels, physics: Physics, size: number) {
    super(device, kernels, physics, size);
    for (let d = this.dims; Math.min(...d) > 4; ) {
      d = d.map((n) => Math.ceil(n / 2)) as Vec3;
      const level = (label: string) => this.field("r32float", label + this.levels.length, d);
      this.levels.push({ dims: d, p: [level("mgp0_"), level("mgp1_")], b: level("mgb") });
    }
  }

  protected step(encoder: GPUCommandEncoder) {
    const K = this.kernels, d = this.dims, pass = encoder.beginComputePass();
    K.run(pass, "source", d, [this.scal[0], this.scal[1], this.grow]);
    this.scal.reverse();
    K.run(pass, "curl", d, [this.vel[0], this.curl]);
    K.run(pass, "cellforce", d, [this.scal[0], this.curl, this.force]);
    K.run(pass, "apply", d, [this.vel[0], this.force, this.vel[1]]);
    this.vel.reverse();
    K.run(pass, "divergence", d, [this.vel[0], this.grow, this.div]);
    this.pressure(pass);
    K.run(pass, "project", d, [this.vel[0], this.p[0], this.vel[1]]);
    this.vel.reverse();
    K.run(pass, "advect_back", d, [this.vel[0], this.scal[0], this.tmp[0]]);
    K.run(pass, "advect_fwd", d, [this.vel[0], this.tmp[0], this.tmp[1]]);
    K.run(pass, "maccormack", d, [this.vel[0], this.scal[0], this.tmp[0], this.tmp[1], this.scal[1]]);
    this.scal.reverse();
    K.run(pass, "advect_vel", d, [this.vel[0], this.vel[1]]);
    this.vel.reverse();
    pass.end();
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

  protected show(pass: GPUComputePassEncoder, blocks: Vec3, values: GPUTexture, flow: GPUTexture) {
    this.kernels.run(pass, "export", blocks, [this.scal[0], values]);
    this.kernels.run(pass, "flow", blocks, [this.vel[0], flow]);
  }
}
