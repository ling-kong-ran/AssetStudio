// Art passes that are particles, not surfaces (docs/VFX_EFFECT_MATERIAL.md): the grains
// orbiting a gate, the sparkles and dust around a core, the trails behind tumbling debris.
// Drawn as ordinary camera-facing sprites or ribbons, from the same formulas as the
// engine export (core_daemon/vfx_art.py), pinned by tests/vfx-art-golden.mjs.
import * as T from "three";

const tau = Math.PI * 2;
export const MOTES = 128;
const fract = (x: number) => x - Math.floor(x);
export function noiseId(i: number, seed: number) {
  return fract(52.982 * fract(0.06711 * (i + 13.81) + 0.00584 * seed));
}

/** A sprite: centre in the art group's space (design radii), width, height, opacity. */
export type Sprite = [number, number, number, number, number, number];

const local = new T.Vector3(),
  pos = new T.Vector3(),
  q = new T.Quaternion(),
  scale = new T.Vector3();

/** Grains orbiting each gate instance (the old ORBIT vertex program). */
export function moteSprites(phase: number, gates: T.Matrix4[]): Sprite[] {
  const out: Sprite[] = [];
  for (const m of gates) {
    m.decompose(pos, q, scale);
    for (let k = 0; k < MOTES; k++) {
      const dx = k / MOTES,
        dy = (k * 0.754877666) % 1,
        dz = (k * 0.56984029) % 1;
      const life = fract(phase + dy);
      const a = tau * (dx + phase + 0.067 * Math.sin(tau * (phase + dz)));
      const r = 0.46 + 0.036 * dz + 0.162 * life * life;
      local
        .set(r * Math.cos(a) * scale.x, r * Math.sin(a) * scale.y, 0.094 * Math.sin(dy * 28 + tau * phase) * scale.z)
        .applyQuaternion(q);
      const size = Math.max(0, 2 * scale.x * (0.0025 + 0.012 * dy ** 4) * Math.sin(Math.PI * life));
      out.push([pos.x + local.x, pos.y + local.y, pos.z + local.z, size, size, 1]);
    }
  }
  return out;
}

/** Sparkles (star) and dust: one sprite per art instance; sparkles flicker with the clock. */
export function pieceSprites(kind: "star" | "dust", instances: T.Matrix4[], phase: number, seed: number): Sprite[] {
  return instances.map((m, i) => {
    m.decompose(pos, q, scale);
    const flicker = kind === "star" ? 0.73 + 0.27 * Math.cos(tau * (noiseId(i, seed) + phase)) : 1;
    return [pos.x, pos.y, pos.z, scale.x, scale.y, flicker];
  });
}

/** The trail behind one tumbling piece (the old TRAIL vertex program), head first:
 *  13 points with their widths, in the art group's space. `radius` is the group scale. */
export function debrisTrail(instance: T.Matrix4, i: number, seed: number, radius: number) {
  instance.decompose(pos, q, scale);
  const id = noiseId(i, seed);
  const reach = (0.49 - 0.17 * id) * Math.min(1, scale.x * radius * 9);
  const points: [number, number, number][] = [],
    width: number[] = [];
  for (let k = 0; k <= 12; k++) {
    const u = k / 12,
      lag = u * reach;
    const c = Math.cos(lag),
      s = Math.sin(lag);
    const shrink = 1 - 0.26 * lag;
    points.push([(c * pos.x - s * pos.z) * shrink, pos.y - lag * 0.13, (s * pos.x + c * pos.z) * shrink]);
    width.push(scale.x * (0.57 - 0.49 * u));
  }
  return { points, width };
}
