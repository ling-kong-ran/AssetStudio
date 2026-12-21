/** Pure local-space evaluation, shared by the renderer and scene contact queries. */
import { movement } from "./vfxMotion";
import { advect } from "./vfxAdvection";
import type { VfxGraph, VfxLayer } from "./vfx";
import library from "../core_daemon/data/vfx_motion.json" with { type: "json" };

const tau = Math.PI * 2;
const fract = (x: number) => x - Math.floor(x);
function smooth(a: number, b: number, t: number) {
  const u = Math.max(0, Math.min(1, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
}
const cells = Array.from({ length: 169 }, (_, i) => {
  const q = Math.floor(i / 13) - 6,
    r = (i % 13) - 6;
  const x = Math.sqrt(3) * (r + 0.5 * q),
    z = 1.5 * q;
  return { x, z, d: Math.hypot(x, z) };
}).sort((a, b) => Math.round(a.d * 1e5) - Math.round(b.d * 1e5));

// Same local coordinate convention as core_daemon.vfx_design.pose.
// Texture top points along -Z. Distances are in multiples of the requested radius.
export function pose(
  layer: VfxLayer,
  seed: number,
  i: number,
  n: number,
  t: number,
  elapsed: number,
  spin: number,
  size: number,
  height: number,
  loop: boolean,
  design?: NonNullable<VfxGraph["design"]>,
) {
  if (design && layer.motion === "advect")
    return advect(layer, design, i, n, t, elapsed, spin, size, height);
  const f = i / n,
    phase = fract((seed + 31 * i) * 0.61803398875);
  let angle = f * tau,
    x = 0,
    z = 0,
    width = 2,
    length = 2;
  if (layer.layout === "grid") {
    const scale = 1 / (cells[n - 1].d + 1.1);
    x = cells[i].x * scale;
    z = cells[i].z * scale;
    width = length = scale * 2.1;
    angle = 0;
  } else if (layer.layout === "radial") {
    x = Math.sin(angle) * 0.62;
    z = -Math.cos(angle) * 0.62;
    width = Math.min(0.65, 4 / n);
    length = 0.66;
  } else if (layer.layout === "scatter") {
    angle = tau * phase;
    const dist = 0.16 + 0.74 * Math.sqrt(fract(f + 0.33));
    x = Math.sin(angle) * dist;
    z = -Math.cos(angle) * dist;
    width = length = 1;
  }
  if (design && layer.motion && Object.hasOwn(library.motions, layer.motion))
    return movement(
      layer,
      f,
      phase,
      i,
      n,
      t,
      elapsed,
      spin,
      size,
      height,
      loop,
      x,
      z,
      width,
      length,
      design,
    );
  const delays: Record<string, number> = {
    left: (x + 1) / 2,
    right: (1 - x) / 2,
    out: Math.hypot(x, z),
    in: 1 - Math.hypot(x, z),
    sequence: f,
  };
  const delay = delays[layer.order ?? "all"] ?? 0;
  let k = loop
    ? 0.89 + 0.11 * Math.cos(tau * (elapsed - delay))
    : smooth(0, 0.23, elapsed - 0.44 * delay) * (1 - smooth(0.76, 1, t));
  if (layer.motion === "open") {
    k = k ** 0.68;
    length = 0.94;
    width = Math.min(0.66, 4.4 / n);
    x = Math.sin(angle) * 0.453 * k * size;
    z = -Math.cos(angle) * 0.453 * k * size;
    height += 0.052 * k;
  } else if (layer.motion === "chase") {
    const dist = 0.67 * (loop ? 1 : 1 - 0.91 * smooth(0.52, 0.94, t));
    x = Math.sin(angle) * dist;
    z = -Math.cos(angle) * dist;
    angle += Math.PI / 2 - 0.14 * Math.sin(5 * tau * elapsed + i);
    width = 0.84;
    length = 1.32;
    height += 0.045 + 0.025 * Math.sin(3 * tau * elapsed + i);
  } else if (layer.motion === "rise") {
    const age = fract(phase + elapsed);
    height += 0.51 * age;
    k *= Math.sin(Math.PI * age) ** 1.4;
  } else if (layer.motion === "burst") {
    const age = loop ? fract(elapsed) : t;
    const dist = 0.84 * (1 - (1 - (loop ? age : Math.min(1, elapsed))) ** 3);
    if (loop) k *= smooth(0, 0.1, age);
    x = Math.sin(angle) * dist;
    z = -Math.cos(angle) * dist;
    width = 0.14;
    length = 0.45;
    k *= 1 - smooth(0.23, 0.78, age);
  } else if (layer.motion === "sweep") {
    x = 0.84 * Math.sin(tau * elapsed + angle);
  }
  if (layer.shape === "ring") width = length = 2 / 0.92;
  const c = Math.cos(spin),
    s = Math.sin(spin);
  return [
    c * x - s * z,
    height,
    s * x + c * z,
    -angle - spin,
    width * k * size,
    length * k * size,
  ];
}
