import { type Kernels, SimError } from "./gpu";
import type { Physics, Vec3 } from "./params";
import { Solver } from "./solver";

const LINE = 1024; // particles in a line of their texture, as in kernels/common.wgsl
const FULL = 8; // particles in a full cell
const HOLDS = 24; // sweeps of hold.wgsl in a substep, as in kernels/common.wgsl
const PUSHES = 24; // sweeps of relax.wgsl in a substep

/**
 * A fluid heavier than the air, which it does not feel but for its drag. Particles carry the matter, so it flies its own way
 * and none is lost; for each step they hand their momentum to the grid, whose pressure keeps them from being squeezed
 * together and, up to the cohesion, from being torn apart.
 */
export class MatterSolver extends Solver {
  readonly names = ["gather", "faces", "near", "cling", "share", "hold", "bounds", "relax", "project", "move", "peak", "portion", "show"] as const;
  private lines: number;
  private parts: [GPUTexture, GPUTexture];
  private count: [GPUBuffer, GPUBuffer];
  private countRead: GPUBuffer;
  private sums: GPUBuffer;
  private bounds: GPUTexture;

  constructor(device: GPUDevice, kernels: Kernels, physics: Physics, size: number) {
    super(device, kernels, physics, size);
    const cells = this.dims[0] * this.dims[1] * this.dims[2];
    this.lines = Math.ceil((FULL * physics.heavy!.volume * 1.3) / this.dx ** 3 / LINE) + 8;
    if (this.lines > device.limits.maxTextureDimension2D) throw new Error(`${this.lines} lines of particles exceed maxTextureDimension2D ${device.limits.maxTextureDimension2D}`);
    const parts = (label: string) => this.field("rgba32float", label, [LINE * 4, this.lines]);
    this.parts = [parts("parts0"), parts("parts1")];
    this.count = [this.buffer(16), this.buffer(16)];
    this.countRead = this.buffer(16, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    this.sums = this.buffer(cells * 7 * 4);
    this.bounds = this.field("rgba32float", "bounds");
  }

  protected step(encoder: GPUCommandEncoder) {
    const K = this.kernels, d = this.dims, all = [LINE, this.lines];
    encoder.clearBuffer(this.count[1]);
    const pass = encoder.beginComputePass();
    K.run(pass, "gather", all, [this.parts[0], this.count[0], this.sums]);
    K.run(pass, "faces", d, [this.sums, this.count[0], this.vel[1], this.parts[0]]);
    if (this.physics.heavy!.cohesion > 0) {
      // p[1] is free until the pressure is solved.
      K.run(pass, "near", d, [this.vel[1], this.p[1]]);
      K.run(pass, "cling", d, [this.vel[1], this.p[1], this.vel[0]]);
      this.vel.reverse();
      for (let i = 0; i < HOLDS; i++) {
        K.run(pass, "share", d, [this.vel[1], this.p[1]]);
        K.run(pass, "hold", d, [this.vel[1], this.p[1], this.vel[0]]);
        this.vel.reverse();
      }
    }
    K.run(pass, "bounds", d, [this.vel[1], this.bounds]);
    // Starts from the pressure of the step before, which is nearly the same.
    for (let i = 0; i < PUSHES; i++) {
      K.run(pass, "relax", d, [this.p[0], this.bounds, this.p[1]]);
      this.p.reverse();
    }
    K.run(pass, "project", d, [this.vel[1], this.p[0], this.vel[0]]);
    K.run(pass, "move", all, [this.parts[0], this.count[0], this.vel[0], this.parts[1], this.count[1]]);
    this.parts.reverse();
    this.count.reverse();
    pass.end();
    encoder.copyBufferToBuffer(this.count[0], 0, this.countRead, 0, 16);
  }

  async advance() {
    const step = await super.advance();
    await this.countRead.mapAsync(GPUMapMode.READ);
    const there = new Uint32Array(this.countRead.getMappedRange().slice(0))[0];
    this.countRead.unmap();
    if (there > this.lines * LINE) throw new SimError(`${there} particles, room for ${this.lines * LINE}`);
    return { ...step, particles: there };
  }

  protected show(pass: GPUComputePassEncoder, blocks: Vec3, into: GPUTexture) {
    this.kernels.run(pass, "portion", [LINE, this.lines], [this.parts[0], this.count[0], this.sums]);
    this.kernels.run(pass, "show", blocks, [this.sums, into]);
  }
}
