import { Kernels, NoCardError, openDevice, type KernelName } from "./gpu";
import { GasSolver } from "./solver";
import type { Preset, Vec3 } from "./params";

/**
 * What the daemon asks for (core_daemon/vfx/gas.py): the physics, the cells along the longest side and the voxels of a
 * picture. `emulated` allows a graphics card that the browser only imitates on the processor, a thousand times slower.
 */
export type GasJob = { preset: Preset; cells: number; grid: Vec3; emulated: boolean };
/** A stored value of 65535 stands for this much heat or soot. */
export const FULL = 8;

const NEEDED: KernelName[] = [
  "react", "curl", "cellforce", "apply", "divergence", "jacobi", "restrict", "prolong", "project", "accum",
  "advect_back", "advect_fwd", "maccormack", "advect_vel", "peak", "export",
];

async function card(cells: number, emulated: boolean) {
  const got = await openDevice(cells);
  if (got.adapter.architecture !== "swiftshader" || emulated) return got;
  got.device.destroy();
  throw new NoCardError("The browser has no graphics card for WebGPU, only its emulation on the processor.");
}

/** Why gas of the largest size cannot be simulated here, empty when it can. */
export async function noCard(emulated: boolean) {
  try {
    (await card(256, emulated)).device.destroy();
    return "";
  } catch (error) {
    if (error instanceof NoCardError) return error.message;
    throw error;
  }
}

/**
 * Runs one gas and hands every picture to `put`: heat and soot of each voxel, x fastest, then y, then z. A loop hands over
 * `overlap` pictures more, which the daemon blends into its beginning.
 */
export async function recordGas(job: GasJob, put: (frame: number, voxels: Uint16Array<ArrayBuffer>) => Promise<void>) {
  const { preset, cells, grid } = job;
  const { device, adapter } = await card(cells, job.emulated);
  try {
    const kernels = new Kernels(device);
    await kernels.compile(NEEDED);
    const solver = new GasSolver(device, kernels, preset, cells);
    try {
      if (grid.some((n, i) => n * 2 !== solver.dims[i])) throw new Error(`Grid ${solver.dims.join("x")} does not fit pictures of ${grid.join("x")}`);
      let substeps = 0;
      for (let i = Math.round(preset.warmup * preset.fps); i > 0; i--) substeps += (await solver.advance()).substeps;
      const count = preset.frames + (preset.loop ? preset.overlap : 0);
      for (let frame = 0; frame < count; frame++) {
        // Before the first step there is only still air to see.
        substeps += (await solver.advance()).substeps;
        const { scal } = await solver.readFields(2);
        const out = new Uint16Array(grid[0] * grid[1] * grid[2] * 2);
        for (let i = 0; i < out.length / 2; i++) {
          const soot = scal[i * 4], heat = preset.bake.glowFlame * scal[i * 4 + 3] + preset.bake.glowTemperature * scal[i * 4 + 1];
          out[i * 2] = Math.min(1, Math.max(0, heat / FULL)) * 65535;
          out[i * 2 + 1] = Math.min(1, Math.max(0, soot / FULL)) * 65535;
        }
        await put(frame, out);
      }
      return { frames: count, substeps, adapter: `${adapter.vendor} ${adapter.architecture}`.trim() };
    } finally {
      solver.destroy();
    }
  } finally {
    device.destroy();
  }
}
