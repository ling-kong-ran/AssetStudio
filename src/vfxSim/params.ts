export type Vec3 = [number, number, number];

/**
 * One run, written by core_daemon/vfx/gas.py: a fluid in a box that carries a value. It is 1 where the fluid leaves the source
 * and falls evenly to 0 over `life` seconds; what the value looks like is up to the layer that draws it.
 */
export type Physics = {
  domain: Vec3;
  fps: number;
  frames: number;
  loop: boolean;
  warmup: number;
  overlap: number;
  seed: number;
  source: {
    shape: "sphere" | "disc"; centre: Vec3; radius: number; halfHeight: number; edgeNoise: number; noiseScale: number;
    /** Empty middle (world units, 0 is filled), and how much stronger the source is in some spots than in others (0..1). */
    inner: number; patches: number;
    velocity: Vec3; radial: number; expansion: number;
    /** Seconds after which it closes, below 0 never. */
    end: number;
  };
  air: { lift: number; life: number; drag: number };
  /** A second value of the same fluid: how much it is after each share of its own `life`, evenly spaced, and what that much of it is lifted by. */
  second?: { life: number; lift: number; course: number[] };
  /** Only when the fluid is heavier than the air: up to which speed it hangs together, and the most of it that can be in the box (world units). */
  heavy?: { cohesion: number; volume: number };
  swirl: { vorticity: number; reference: number; disturbance: number; disturbanceBlock: number; turbulence: number; turbulenceScale: number; turbulenceSpeed: number };
  solver: { cfl: number; maxSubsteps: number; vcycles: number; smooth: number; coarseSweeps: number };
};

export type Clock = { time: number; dt: number };

// Cells along each axis: `size` along the longest side of the domain, the
// others rounded to a multiple of 8 so three multigrid levels halve exactly.
export function gridOf(physics: Physics, size: number): { dims: Vec3; dx: number } {
  const dx = Math.max(...physics.domain) / size;
  const dims = physics.domain.map((s) => Math.max(8, 8 * Math.round(s / dx / 8))) as Vec3;
  return { dims, dx };
}

/** Numbers of the course of the second value, as in kernels/common.wgsl. */
export const COURSE = 64;
/** Bytes of the uniform block of kernels/common.wgsl. */
export const PARAMS = (11 + COURSE / 4) * 16;

export function packParams(physics: Physics, dims: Vec3, dx: number, clock: Clock, downsample: number) {
  const s = physics.source, a = physics.air, w = physics.swirl, second = physics.second;
  if (second && second.course.length !== COURSE) throw new Error(`The second value has ${second.course.length} numbers, not ${COURSE}`);
  return new Float32Array([
    dims[0], dims[1], dims[2], dx,
    clock.time, clock.dt, physics.seed, downsample,
    s.centre[0], s.centre[1], s.centre[2], s.radius,
    s.shape === "disc" ? 1 : 0, s.halfHeight, s.edgeNoise, s.noiseScale,
    s.velocity[0], s.velocity[1], s.velocity[2], s.radial,
    s.end, s.expansion, s.inner, s.patches,
    a.lift, a.life, a.drag, physics.solver.cfl,
    w.vorticity, w.reference, w.disturbance, w.disturbanceBlock,
    w.turbulence, w.turbulenceScale, w.turbulenceSpeed, 0,
    physics.heavy?.cohesion ?? 0, 0, 0, 0,
    second?.life ?? 0, second?.lift ?? 0, 0, 0,
    ...(second?.course ?? new Array<number>(COURSE).fill(0)),
  ]);
}
