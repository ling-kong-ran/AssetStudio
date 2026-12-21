// Keep the bounded midpoint integrator and birth clock in sync with
// core_daemon/vfx_advection.py. There is no dependence on playback history.
import library from "../core_daemon/data/vfx_motion.json" with { type: "json" };
import { integratedRate, type VfxDesign, type VfxLayer } from "./vfx";

const { sin, cos, sqrt, PI, min, max, floor } = Math;
const tau = 2 * PI;
const fract = (v: number) => v - floor(v);
function ease(a: number, b: number, t: number) {
  const u = min(1, max(0, (t - a) / (b - a)));
  return u * u * (3 - 2 * u);
}

function guide(points: number[][], u: number, closed: boolean) {
  const n = points.length;
  if (n === 1) return points[0];
  const q = closed ? fract(u) * n : max(0, min(1, u)) * (n - 1);
  const i = floor(q),
    t = q - i;
  const at = (k: number) =>
    points[closed ? (k + n) % n : max(0, min(n - 1, k))];
  const result = [];
  for (let axis = 0; axis < 3; axis++) {
    const a = at(i - 1)[axis],
      b = at(i)[axis],
      c = at(i + 1)[axis],
      d = at(i + 2)[axis];
    result.push(
      b +
        0.5 *
          t *
          (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a))),
    );
  }
  return result;
}

function integrate(
  [x, y, z]: number[],
  [vx, vy, vz]: number[],
  field: typeof library.emitter,
  duration: number,
  seed: number,
) {
  const [ax, ay, az] = field.acceleration;
  const { turbulence: jitter, bounce } = field;
  const steps = floor(duration * 30 + 0.999999999);
  const dt = 1 / 30;
  let rebounds = 0,
    resting = false;
  const decay = Math.exp(-field.drag * dt * 0.5);
  const angle = field.swirl * dt * 0.5;
  const c = cos(angle) * decay,
    s = sin(angle) * decay;
  const phase = tau * fract(seed * 0.61803398875);
  for (let step = 0; step < steps; step++) {
    let u = c * vx - s * vz + ax * dt,
      v = decay * vy + ay * dt,
      w = s * vx + c * vz + az * dt;
    if (jitter) {
      const a = 5 * (x + vx * dt * 0.5),
        b = 5 * (y + vy * dt * 0.5),
        h = 5 * (z + vz * dt * 0.5);
      const q = phase + (step + 0.5) * dt * 2.6;
      u += jitter * dt * (sin(b - q) + 0.47 * cos(2.3 * h + q));
      v += jitter * dt * (sin(h + q) + 0.47 * cos(2.3 * a - q));
      w += jitter * dt * (sin(a - q) + 0.47 * cos(2.3 * b + q));
    }
    let nx = c * u - s * w,
      ny = decay * v,
      nz = s * u + c * w;
    const span = min(dt, duration - step * dt);
    if (span < dt) {
      const f = span / dt;
      nx = vx + f * (nx - vx);
      ny = vy + f * (ny - vy);
      nz = vz + f * (nz - vz);
    }
    x += (vx + nx) * span * 0.5;
    z += (vz + nz) * span * 0.5;
    vx = nx;
    vz = nz;
    if (resting) continue;
    const endY = y + (vy + ny) * span * 0.5;
    if (endY > 1e-12 || ny > 0) {
      y = max(0, endY);
      vy = ny;
      continue;
    }
    const gravity = (ny - vy) / span;
    const impact = sqrt(max(0, vy * vy - 2 * gravity * y));
    const hit =
      vy <= 0
        ? (2 * y) / max(1e-12, impact - vy)
        : (vy + impact) / max(1e-12, -gravity);
    const after = max(0, span - hit);
    const lift = impact * bounce;
    vx *= 0.81;
    vz *= 0.81;
    if (
      rebounds >= field.maxBounces ||
      lift < max(0.03, -gravity * dt * 0.55)
    ) {
      y = vy = 0;
      resting = true;
    } else {
      rebounds++;
      y = max(0, after * (lift + 0.5 * gravity * after));
      vy = lift + gravity * after;
    }
  }
  return [x, y, z, vx, vy, vz];
}

export function advect(
  layer: VfxLayer,
  d: VfxDesign,
  i: number,
  n: number,
  t: number,
  phase: number,
  spin: number,
  size: number,
  lift: number,
) {
  const field = {
    ...library.emitter,
    ...(layer.emitter?.mode === "trail" ? library.trailDefaults : {}),
    ...layer.emitter,
  };
  const seed = d.seed + Number(layer.id.slice(4)) * 907;
  const j = fract(seed * 0.41421356237 + i * 0.754877666);
  const r = fract(seed * 0.732050808 + i * 0.569840291);
  const b = fract(seed * 0.382 + i * 0.438579021);
  let u = i / max(1, n - 1);
  let angle = tau * fract(seed * 0.61803398875 + i * 0.38196601125);
  const trail = field.mode === "trail";
  let gain = 1,
    age = 0;
  if (field.mode === "burst") {
    const event = d.event ?? 0;
    const at = (integratedRate(layer.nodes[0], "speed", event) * 30) / d.frames;
    age = (phase - at) / (1 - event / d.frames);
    age = (age - 0.055 * j) / (0.76 + 0.24 * r);
    gain = 1 - ease(0.89, 1, t);
    if (t < event / d.frames || age <= 0 || age >= 1)
      return [0, 0, 0, 0, 0, 0, 0];
  } else if (trail) {
    age = u;
    u = phase - field.lag * age;
    if (!d.loop) gain = ease(0, 0.05, u) * (1 - ease(1, 1.05, u));
  } else {
    age = fract(phase + j);
  }
  if (!trail) gain *= ease(0, 0.045, age);
  gain *= (1 - ease(0.56, 1, age)) ** 0.6;
  const [x, y, z] = guide(field.path, u, trail && d.loop);
  let radius = field.radius * sqrt(b);
  if (layer.layout === "radial") {
    angle = (tau * i) / n;
    radius = field.radius;
  }
  if (trail) radius *= age;
  const [vx, vy, vz] = field.velocity;
  const spread = field.spread * (0.52 + 0.72 * r);
  const up = 2 * b - 1,
    horizontal = spread * sqrt(1 - up * up);
  let [px, py, pz, dx, dy, dz] = integrate(
    [x + radius * cos(angle), max(0, y), z + radius * sin(angle)],
    [
      vx + horizontal * cos(angle),
      vy + up * spread,
      vz + horizontal * sin(angle),
    ],
    field,
    age * field.life,
    seed,
  );
  if (field.contain) {
    const startY = max(0, y);
    const sx = px - x,
      sy = py - startY,
      sz = pz - z;
    const remaining = max(1e-6, 1 / (field.fit * field.fit) - x * x - z * z);
    const dot = x * sx + z * sz;
    const radial =
      (dot + sqrt(dot * dot + remaining * (sx * sx + sz * sz))) / remaining;
    if (radial > 0.75) {
      const k = (1 - 0.25 * Math.exp(-4 * (radial - 0.75))) / radial;
      px = x + k * sx;
      pz = z + k * sz;
      dx *= k;
      dz *= k;
    }
    const headroom = max(1e-6, 1.78 / field.fit - startY);
    if (sy > 0.75 * headroom) {
      const slope = Math.exp(-4 * (sy / headroom - 0.75));
      py = startY + headroom * (1 - 0.25 * slope);
      dy *= slope;
    }
  }
  if (trail) {
    const ahead = guide(field.path, u + 0.001, d.loop);
    const previous = guide(field.path, u - 0.001, d.loop);
    const lag = max(0.01, field.lag);
    dx = (ahead[0] - previous[0]) * 500 - (dx * field.life) / lag;
    dy = (ahead[1] - previous[1]) * 500 - (dy * field.life) / lag;
    dz = (ahead[2] - previous[2]) * 500 - (dz * field.life) / lag;
  }
  const width = size * (0.58 + 0.64 * r);
  const stretch =
    trail && n > 1
      ? min(field.stretch, (1.65 * field.lag) / (n - 1))
      : field.stretch;
  const length = width + min(2, Math.hypot(dx, dy, dz) * stretch * field.fit);
  const azimuth = Math.abs(dx) + Math.abs(dz) > 1e-9 ? Math.atan2(-dz, dx) : 0;
  const heading =
    Math.abs(dx) + Math.abs(dy) + Math.abs(dz) > 1e-9
      ? spin - Math.atan2(Math.hypot(dx, dz), dy)
      : spin;
  return [
    px * field.fit,
    py * field.fit + lift,
    pz * field.fit,
    heading,
    width * gain,
    length * gain,
    azimuth,
  ];
}
