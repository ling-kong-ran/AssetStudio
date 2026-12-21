import type { VfxDesign, VfxLayer } from "./vfx";
import library from "../core_daemon/data/vfx_motion.json" with { type: "json" };

export const vertical = new Set(library.vertical);
const { PI: pi, cos, sin, atan2, abs, max, min, sqrt } = Math,
  tau = 2 * pi;
const linear = (a: number, b: number, x: number) =>
  b <= a ? Number(x >= b) : min(1, max(0, (x - a) / (b - a)));
function ease(a: number, b: number, x: number) {
  const u = linear(a, b, x);
  return u * u * (3 - 2 * u);
}
const fract = (n: number) => n - Math.floor(n);

// Local coordinates, heading and quad dimensions. Keep the engine sampler in
// core_daemon/vfx_motion.py in sync. Ground and upright layers use the same axes.
export function movement(
  layer: VfxLayer,
  f: number,
  phase: number,
  i: number,
  n: number,
  t: number,
  e: number,
  spin: number,
  size: number,
  y: number,
  loop: boolean,
  x: number,
  z: number,
  width: number,
  length: number,
  d: VfxDesign,
) {
  const m = layer.motion,
    shape = layer.shape;
  const timing = fract(i * 0.754877666 + d.seed * 0.175);
  let a = tau * f,
    j = phase * 2 - 1,
    age = fract((m === "drift" || m === "plume" ? timing : phase) + e),
    angle = spin;
  let gain =
    loop || d.surface === "flow" ? 1 : ease(0, 0.1, t) * (1 - ease(0.79, 1, t));
  const event = (d.event ?? 0) / d.frames;
  const flash =
    ease(max(0, event - 0.055), event, t) *
    (1 - ease(event, min(1, event + 0.29), t));
  if (m === "stream") {
    const trail = n === 1 ? 0 : i / (n - 1),
      v = e - 0.31 * trail;
    const q = loop ? tau * v : pi * linear(0, 1, v);
    x = -0.87 * cos(q);
    y += 0.34 + 0.43 * sin(q);
    z = 0.34 * sin(q * 2);
    angle = atan2(-0.87 * sin(q), 0.43 * cos(q));
    if (layer.layout === "scatter") {
      y += 0.26 * j * trail;
      z += 0.33 * sin(a * 13) * trail;
    }
    if (!loop) gain *= ease(0, 0.07, v);
    gain *= (1 - 0.94 * trail) ** 0.85;
    [width, length] =
      shape === "comet" || shape === "ice" ? [0.66, 1.6] : [1, 1];
    if (shape === "comet" && d.surface === "flow" && !layer.texture) {
      const offset = 0.375 * length * size * gain;
      x += sin(angle) * offset;
      y -= cos(angle) * offset;
    }
  } else if (m === "hit") {
    y += 0.32;
    width = 1.25;
    length = 0.72;
    gain *= flash;
  } else if (m === "wave") {
    // The ring expands at the layer's speed: e runs at speed x real time.
    let rate = t > 0 ? e / t : 1;
    if (abs(rate - 1) < 1e-9) rate = 1;
    const v = min(1, linear(event + 0.11 * f, 1, t) * rate);
    gain *= ease(0, 0.06, v) * (1 - ease(0.59, 1, v));
    width = length = 2.15 * (1 - (1 - v) ** 3);
  } else if (m === "flare") {
    const scattered = layer.layout === "scatter";
    if (scattered) a = tau * fract(i * 0.381966 + 0.14 * sin(17 * i + d.seed));
    let v = linear(event + 0.047 * phase, 1, t);
    if (scattered) v = min(1, v / (0.57 + 0.43 * timing));
    const dist = (1 - (1 - v) ** 3) * (0.48 + 0.45 * phase);
    x = sin(a) * dist;
    y += 0.28 + cos(a) * dist * 0.62 + 0.44 * v * (1 - v);
    // Each spoke leaves the face at its own depth, so the burst has volume.
    z = 0.14 * sin(a * 5) * v + dist * 0.55 * sin(tau * timing);
    angle = -a;
    [width, length] = shape === "star" ? [0.18, 0.18] : [0.105, 0.45];
    if (scattered) {
      y += 0.28 * v - 0.62 * v * v;
      z = dist * 0.55 * sin(tau * timing);
      width *= 0.33 + 0.58 * timing;
      length *= (0.36 + 0.9 * phase) * (1 - 0.55 * v);
    }
    gain *= ease(0, 0.045, v) * (1 - ease(0.33, 0.87, v));
  } else if (m === "fall" || m === "splash") {
    const wet = shape === "drop" || shape === "wave",
      v = fract(timing + e * (wet ? 3 : 1));
    const roof = d.roof;
    const floor =
      roof && abs(x) < roof.width && abs(z) < roof.depth ? roof.height : 0;
    if (m === "fall") {
      x += wet ? 0.17 * (1 - v) : 0.1 * sin(tau * v + phase * 5);
      y += (1 - v) * (1.75 - floor) + floor;
      angle = wet ? 0.095 : tau * (phase + v);
      [width, length] = wet ? [0.02, 0.21] : [0.96, 0.96];
      gain *= 0.54 + 0.62 * fract(i * 0.28693);
      gain *= ease(0, 0.06, v) * (1 - ease(0.89, 1, v));
    } else {
      y += floor;
      width = length = sqrt(v) * 2.5;
      gain *= 1 - ease(0, 0.53, v);
    }
  } else if (m === "burn") {
    if (layer.layout === "grid") {
      x = 1.65 * (f - 0.5 + 0.5 / n);
      z = 0.12 * sin(3 * a);
    } else if (layer.layout === "radial") {
      x = 0.73 * sin(a);
      z = -0.73 * cos(a);
    } else if (n > 1) {
      x = 0.9 * (f - 0.5 + 0.5 / n);
      z = 0.18 * cos(a * 2);
    } else x = z = 0;
    width = n === 1 ? 0.86 : 0.57;
    length =
      (n === 1 ? 1.17 : 0.84 + 0.33 * phase) *
      (1 + 0.056 * sin(tau * (2 * e + phase)));
    y += length * size * 0.434;
    angle = 0.062 * sin(tau * e + j * 4);
  } else if (m === "updraft") {
    age = fract(e + timing);
    const dist = 0.12 + 0.16 * age;
    x = dist * sin(a) + 0.24 * age + 0.073 * sin(tau * age + a);
    z = dist * cos(a);
    y += 0.21 + age * 1.17;
    angle = 0.38 * j + 0.67 * age;
    width = length = 0.46 + 0.83 * age;
    gain *= sin(pi * age) ** 0.55;
  } else if (m === "billow") {
    const smoke = shape === "mist",
      v = linear(event + phase * 0.047, 1, t),
      dist = (0.33 + 0.34 * phase) * (1 - (1 - v) ** 4);
    x = sin(a) * dist;
    z = cos(a) * dist;
    y +=
      0.23 +
      (0.12 + 0.49 * phase) * sin(v * pi * 0.84) +
      (smoke ? 0.47 * v : 0);
    angle = smoke ? j * v : -0.74 * sin(a);
    width = length = (0.48 + 0.65 * phase) * (0.36 + 0.88 * ease(0, 0.43, v));
    gain *=
      ease(0, smoke ? 0.12 : 0.046, v) *
      (1 - ease(smoke ? 0.62 : 0.26, smoke ? 1 : 0.77, v));
  } else if (m === "wisp") {
    age = fract(phase + e * 2);
    x = (0.27 * sin(a) + 0.085 * sin(9 * age + j)) * (1 - 0.64 * age);
    z = 0.22 * cos(a);
    y += 0.1 + 0.87 * age;
    angle = 0.16 * sin(9 * age + j);
    [width, length] = shape === "star" ? [1, 1] : [0.45, 0.93];
    gain *= sin(pi * age) ** 0.7;
  } else if (m === "helix") {
    a += spin + e * tau;
    const dist = 0.16 + 0.5 * age;
    x = dist * sin(a);
    z = dist * cos(a);
    y += 1.4 * age;
    gain *= sin(pi * age);
    angle = -0.65;
    width = length = 1;
  } else if (m === "front") {
    if (layer.layout !== "grid") width = length = 1;
    y += 0.76 - z * size * 0.65;
    x *= size * 0.65;
    z = 0;
  } else if (m === "jet") {
    y += 0.94;
    width = 0.47 + 0.042 * sin(11 * tau * e);
    length = 2;
    gain *= ease(0, event, t);
  } else if (m === "strike") {
    x += j * 0.18; // keep the layout (radial, scatter) around the jitter
    y += 1.01;
    width = 0.57;
    length = 1.93;
    angle = j * 0.32 + 0.06 * sin(tau * 13 * e);
    gain *= min(
      1,
      flash +
        0.56 * ease(0.02, event, t) * abs(sin(17 * pi * t + phase * 6)) ** 7,
    );
  } else if (m === "arc") {
    if (layer.layout === "radial") {
      x = 0;
      z = 0.014 * j;
    }
    y += 0.51;
    const v = linear(0.03 + 0.1 * f, 0.78, t);
    angle = (i % 2 ? -0.84 : 0.84) - (v - 0.5) * 1.12;
    width = 0.66;
    length = 1.89;
    gain *= sin(pi * v) ** 0.5;
  } else if (m === "hail") {
    const v = linear(0, d.event === undefined ? 1 : event, t);
    x += -0.85 * (1 - v);
    y += 1.17 * (1 - v * v) + 0.53;
    angle = 0.46;
    width = 0.48;
    length = 1.42;
    if (d.surface === "flow" && shape === "comet" && !layer.texture) {
      angle = atan2(-0.85, -(0.83 + 1.51 * v));
      const offset = 0.375 * length * size;
      x += sin(angle) * offset;
      y += -0.31 - cos(angle) * offset;
    }
    gain *= 1 - ease(event, min(1, event + 0.065), t);
  } else if (m === "plume" || m === "drift") {
    x += 0.15 * sin(tau * age);
    y += (m === "plume" ? 0.42 : 1.2) * age;
    [width, length] = m === "plume" ? [1.8, 0.8] : [1, 1];
    gain *= sin(pi * age) ** 0.72;
    angle = 0.38 * j;
  } else if (m === "orbit") {
    width = length = 1 - 0.1 * cos(tau * e);
    y += 0.085 * i;
    angle += pi * f;
  } else if (m === "fracture") {
    const v = linear(event, 1, t),
      dist = 0.46 * ease(0, 0.32, v);
    x = sin(a) * dist;
    z = -cos(a) * dist;
    width = 0.28;
    length = 0.97;
    angle = -a;
    gain *= ease(0, 0.32, v) * (1 - ease(0.55, 1, v));
  } else if (m === "eruption") {
    const v = linear(event * 0.5 + phase * 0.12, 1, t),
      dist = 0.43 + 0.21 * phase;
    x = dist * sin(a);
    z = -dist * cos(a);
    y += 0.39 * ease(0, 0.23, v);
    angle = -0.5 * sin(a);
    width = 0.56;
    length = 0.93 + phase * 0.37;
    gain *= ease(0, 0.23, v) * (1 - ease(0.68, 1, v));
  }
  return [
    x,
    max(0.008, y),
    z,
    angle,
    width * size * gain,
    length * size * gain,
  ];
}
