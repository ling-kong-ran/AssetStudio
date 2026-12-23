import presets from "./presets.json";

export type Vec3 = [number, number, number];
export type Preset = {
  about?: string;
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
    fuel: number; temperature: number; soot: number; velocity: Vec3; radial: number; velocityBlend: number;
    start: number; end: number; pulse: number; pulseRate: number; expansion: number;
  };
  burn: { ignition: number; rate: number; heat: number; soot: number; expansion: number; flameGain: number; flameLife: number; fuelDissipation: number };
  air: { buoyancy: number; sootWeight: number; cooling: number; sootDissipation: number; wind: Vec3; drag: number };
  shape: { vorticity: number; flameVorticity: number; disturbance: number; disturbanceBlock: number; turbulence: number; turbulenceScale: number; turbulenceSpeed: number; maskReference: number };
  solver: { cfl: number; maxSubsteps: number; vcycles: number; smooth: number; coarseSweeps: number; jacobi: number; maxTemperature: number; maxSoot: number };
  bake: { glowFlame: number; glowTemperature: number; edgeFade: number };
};

export const PRESETS = presets as unknown as Record<string, Preset>;

// Format constants of the lit flipbook.
export const SIGMA = 36 / 64;
export const LIFT = 0.5;

export type Clock = { time: number; dt: number; first: boolean };
export type BakeKnobs = { scale: number; loopWeight: number; downsample: number };

// Cells along each axis: `size` along the longest side of the domain, the
// others rounded to a multiple of 8 so three multigrid levels halve exactly.
export function gridOf(preset: Preset, size: number): { dims: Vec3; dx: number } {
  const dx = Math.max(...preset.domain) / size;
  const dims = preset.domain.map((s) => Math.max(8, 8 * Math.round(s / dx / 8))) as Vec3;
  return { dims, dx };
}

// The uniform block of kernels/common.wgsl, 17 vec4 = 272 bytes.
export function packParams(preset: Preset, dims: Vec3, dx: number, clock: Clock, bake: BakeKnobs) {
  const s = preset.source, b = preset.burn, a = preset.air, h = preset.shape, v = preset.solver, k = preset.bake;
  return new Float32Array([
    dims[0], dims[1], dims[2], dx,
    clock.time, clock.dt, clock.first ? 1 : 0, preset.seed,
    s.centre[0], s.centre[1], s.centre[2], s.radius,
    s.shape === "disc" ? 1 : 0, s.halfHeight, s.edgeNoise, s.noiseScale,
    s.fuel, s.temperature, s.soot, s.velocityBlend,
    s.velocity[0], s.velocity[1], s.velocity[2], s.radial,
    s.start, s.end, s.pulse, s.pulseRate,
    b.ignition, b.rate, b.heat, b.soot,
    b.expansion, b.flameGain, b.flameLife, b.fuelDissipation,
    a.buoyancy, a.sootWeight, a.cooling, a.sootDissipation,
    a.wind[0], a.wind[1], a.wind[2], a.drag,
    h.vorticity, h.flameVorticity, h.disturbance, h.disturbanceBlock,
    h.turbulence, h.turbulenceScale, h.turbulenceSpeed, h.maskReference,
    v.cfl, v.maxTemperature, v.maxSoot, 0,
    SIGMA, LIFT, bake.scale, k.edgeFade,
    k.glowFlame, k.glowTemperature, bake.loopWeight, bake.downsample,
    s.expansion, v.vcycles > 0 ? 6 / 7 : 1, s.inner, s.patches,
  ]);
}
