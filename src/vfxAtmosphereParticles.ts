// Ambient particles of fire and smoke designs (embers, sparks, flash, dust): one formula
// for the workshop (src/vfxAtmosphere.ts) and the engine packages (core_daemon/
// vfx_atmosphere.py, bridges/vfx effect.gd and StudioEffect.cs), pinned by
// tests/vfx-atmosphere-golden.mjs. Positions are in design radii.

export type AtmosphereRole = "embers" | "sparks" | "flash" | "dust";

/** Instances per authored instance (the quads of the layer), at most 256. */
export const ATMOSPHERE_PER = { embers: 4, sparks: 5, flash: 1, dust: 67 } as const;
/** The layer's size parameter is divided by this. */
export const ATMOSPHERE_SIZE = { embers: 0.061, sparks: 0.6, flash: 1.88, dust: 1 } as const;

function hash(n: number) {
  const x = Math.sin((n % 659) * 117.31) * 43758.57;
  return x - Math.floor(x);
}
const smooth = (a: number, b: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

/**
 * One particle: centre (3), direction of travel (3), half-extents across and along the
 * travel (2), opacity and heat (0 cool .. 1 hot). `seed` is the layer seed
 * (design seed % 4096 + 315 * layer index), `clock` the layer's looping phase, `age` the
 * time since the hit in design lengths, `size` the layer size over ATMOSPHERE_SIZE.
 */
export function atmosphereParticle(
  role: AtmosphereRole,
  i: number,
  seed: number,
  clock: number,
  age: number,
  size: number,
): number[] {
  const id = i + seed;
  const a = hash(id * 13.25 + 3),
    b = hash(id * 7.91),
    c = hash(id * 5.15),
    e = hash(id * 2.87 + 1);
  const q = 2 * Math.PI * c;
  let p = [0, 0, 0],
    v = [0, 1, 0],
    extent = [0.02, 0.02],
    fade = 1,
    hot = b;
  if (role === "embers") {
    const s0 = a + clock * (b < 0.6 ? 1 : 2);
    const s = s0 - Math.floor(s0);
    const angle = q + 1.2 * s + Math.sin(9 * s + q) * 0.31;
    const reach = 0.12 + 0.17 * b + 0.28 * s;
    p = [Math.cos(angle) * reach, 0.08 + s * (0.58 + 0.77 * e), Math.sin(angle) * reach];
    p[0] += 0.072 * Math.sin(q + s * 12) + 0.13 * s * s;
    v = [0.49 * Math.cos(q + s * 12) + 0.24, 1, 0.43 * Math.sin(angle)];
    fade = smooth(0.03, 0.16, s) * (1 - smooth(0.48, 0.98, s)) * (0.76 + 0.24 * Math.sin(31 * s + q));
    hot = 1 - s;
    extent = [(0.005 + 0.009 * b) * size, (0.011 + 0.042 * e * e) * size];
  } else if (role === "sparks") {
    const s = Math.max(0, age - a * 0.077);
    const radius = 0.39 + 1.32 * b;
    const speed = 1 - Math.exp(-5.1 * s);
    const elevation = 0.07 + e * 1.48;
    const len = speed * radius * Math.cos(elevation);
    p = [Math.sin(q) * len, 0.17 + speed * radius * Math.sin(elevation) - s * s * 2.32, Math.cos(q) * len];
    const k = radius * 5.1 * Math.exp(-5.1 * s);
    v = [Math.sin(q) * Math.cos(elevation) * k, Math.sin(elevation) * k - 4.64 * s, Math.cos(q) * Math.cos(elevation) * k];
    fade = smooth(0, 0.015, s) * (1 - smooth(0.2 + 0.28 * a, 0.59 + 0.33 * a, s)) * smooth(0, 0.06, p[1]);
    hot = 1 - s;
    extent = [(0.005 + 0.009 * a) * size, (0.017 + 0.16 * b * b) * (0.16 + 0.84 * Math.exp(-s * 6)) * size];
  } else if (role === "flash") {
    p = [0, 0.3, 0];
    fade = age >= 0 ? Math.exp(-Math.max(age, 0) * 22) : 0;
    extent = [1.5 * size, 1 * size];
    hot = 1;
  } else {
    const s = Math.max(0, age);
    const radius = (1 - Math.exp(-s * 6)) * (0.86 + 0.34 * b);
    p = [Math.cos(q) * radius, 0.045 + 0.1 * e + 0.16 * s, Math.sin(q) * radius];
    fade = smooth(0, 0.08, s) * (1 - smooth(0.21, 0.76, s)) * (0.26 + 0.26 * a);
    extent = [(0.31 + 0.41 * b) * size * Math.sqrt(s + 0.02), (0.19 + 0.22 * e) * size * Math.sqrt(s + 0.02)];
    hot = 1 - smooth(0.03, 0.37, s);
  }
  return [...p, ...v, ...extent, fade, hot];
}
