import { Kernels, NoCardError, openDevice } from "./gpu";
import { MatterSolver } from "./matter";
import { GasSolver } from "./solver";
import type { Physics, Vec3 } from "./params";

/**
 * What the daemon asks for (core_daemon/vfx/gas.py): the physics, the cells along the longest side and the voxels of a
 * picture. `emulated` allows a graphics card that the browser only imitates on the processor, a thousand times slower.
 */
export type GasJob = { physics: Physics; cells: number; grid: Vec3; emulated: boolean };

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
 * Runs one gas and hands every picture to `put`: the value of each voxel, 65535 for 1, x fastest, then y, then z. A loop hands over
 * `overlap` pictures more, which the daemon blends into its beginning.
 */
export async function recordGas(job: GasJob, put: (frame: number, voxels: Uint16Array<ArrayBuffer>) => Promise<void>) {
  const { physics, cells, grid } = job;
  const { device, adapter } = await card(cells, job.emulated);
  try {
    const kernels = new Kernels(device);
    const solver = new (physics.heavy ? MatterSolver : GasSolver)(device, kernels, physics, cells);
    try {
      await kernels.compile(solver.names);
      if (grid.some((n, i) => n * 2 !== solver.dims[i])) throw new Error(`Grid ${solver.dims.join("x")} does not fit pictures of ${grid.join("x")}`);
      let substeps = 0;
      for (let i = Math.round(physics.warmup * physics.fps); i > 0; i--) substeps += (await solver.advance()).substeps;
      const count = physics.frames + (physics.loop ? physics.overlap : 0);
      for (let frame = 0; frame < count; frame++) {
        // Before the first step there is only still air to see.
        substeps += (await solver.advance()).substeps;
        const value = await solver.readValue(2);
        const out = new Uint16Array(value.length);
        for (let i = 0; i < out.length; i++) out[i] = Math.min(1, Math.max(0, value[i])) * 65535;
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
