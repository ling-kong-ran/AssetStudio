import { field, bytesOf, readTexture } from "./gpu";
import type { GasSolver } from "./solver";

// One rendered frame, row 0 at the top, RGBA per pixel:
// a = light right, top, back, opacity; b = light left, bottom, front,
// emission; m = motion u, v, depth, opacity.
export type RawFrame = { width: number; height: number; a: Float32Array; b: Float32Array; m: Float32Array };

export class FlipbookBaker {
  readonly width: number;
  readonly height: number;
  readonly bytes: number;
  private vol: GPUTexture;
  private mixed: GPUTexture;
  private transA: GPUTexture;
  private transB: GPUTexture;
  private out: GPUTexture[];
  private early: GPUTexture[] = [];

  constructor(readonly solver: GasSolver, readonly scale: number, overlap: number) {
    const { device, dims } = solver;
    this.width = dims[0] * scale;
    this.height = dims[1] * scale;
    const max = device.limits.maxTextureDimension2D;
    if (Math.max(this.width, this.height) > max) throw new Error(`Bake cell ${this.width}x${this.height} exceeds maxTextureDimension2D ${max}`);
    this.vol = field(device, dims, "rgba32float", "bakeVol");
    this.mixed = field(device, dims, "rgba32float", "bakeMixed");
    this.transA = field(device, dims, "rgba32float", "transA");
    this.transB = field(device, dims, "rgba32float", "transB");
    this.out = ["viewA", "viewB", "viewM"].map((l) => field(device, [this.width, this.height], "rgba32float", l));
    for (let i = 0; i < overlap; i++) this.early.push(field(device, dims, "rgba16float", `early${i}`));
    this.bytes = 4 * bytesOf(dims, "rgba32float") + overlap * bytesOf(dims, "rgba16float") + 3 * bytesOf([this.width, this.height], "rgba32float");
  }

  // Bake input from the solver's snapshot and displacement.
  compose() {
    this.encode((pass, K, s) => K.run(pass, "compose", s.dims, [s.snap, s.disp[0], this.vol]));
  }

  // Holds the current bake input for the loop seam.
  store(slot: number) {
    this.encode((pass, K, s) => K.run(pass, "loopstore", s.dims, [this.vol, this.early[slot]]));
  }

  // early * w + late * (1 - w), early being a stored slot.
  blend(slot: number, w: number) {
    this.solver.knobs = { ...this.solver.knobs, loopWeight: w };
    this.encode((pass, K, s) => K.run(pass, "loopmix", s.dims, [this.vol, this.early[slot], this.mixed]));
    this.solver.knobs = { ...this.solver.knobs, loopWeight: 0 };
    const t = this.vol;
    this.vol = this.mixed;
    this.mixed = t;
  }

  // Renders the current bake input; resolves after the GPU work and returns
  // a function that reads it back, so the caller can time both.
  render() {
    this.encode((pass, K, s) => {
      K.run(pass, "transmit", s.dims, [this.vol, this.transA, this.transB]);
      K.run(pass, "view", [this.width, this.height], [this.vol, this.transA, this.transB, ...this.out]);
    });
    return this.solver.device.queue.onSubmittedWorkDone();
  }

  async read(): Promise<RawFrame> {
    const device = this.solver.device;
    const [a, b, m] = await Promise.all(this.out.map((t) => readTexture(device, t)));
    return { width: this.width, height: this.height, a, b, m };
  }

  // Bake input (soot, heat, displacement x, y), x fastest: for comparing
  // with the NumPy reference bake.
  readVolume() {
    return readTexture(this.solver.device, this.vol);
  }

  private encode(fill: (pass: GPUComputePassEncoder, K: GasSolver["kernels"], s: GasSolver) => void) {
    const s = this.solver;
    s.knobs = { ...s.knobs, scale: this.scale };
    s.writeParams();
    const encoder = s.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    fill(pass, s.kernels, s);
    pass.end();
    s.device.queue.submit([encoder.finish()]);
  }

  destroy() {
    for (const t of [this.vol, this.mixed, this.transA, this.transB, ...this.out, ...this.early]) t.destroy();
  }
}
