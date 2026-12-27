// Shared by every kernel: prepended to each kernel file before compiling.
// Grid: collocated scalars at cell centres, cell (i, j, k) centred at (i, j, k)
// in cell units, y up. Velocity is staggered (MAC): texel (i, j, k) holds
// u.x on the face at (i + 0.5, j, k), u.y at (i, j + 0.5, k), u.z at
// (i, j, k + 0.5), in cells per second. Open boundaries on x, z and the top
// (value zero outside, pressure zero outside); solid floor below j = 0.
// Binding 0 of group 0 is always this uniform block (std140: vec4 fields only).

struct Params {
  grid: vec4<f32>,      // nx, ny, nz, dx (world units per cell)
  clock: vec4<f32>,     // time (s), dt (s), seed, cells averaged along each axis when fields are read
  srcPos: vec4<f32>,    // source centre x, y, z (world), radius (world)
  srcShape: vec4<f32>,  // kind (0 sphere, 1 vertical disc), half height, edge noise, noise scale (world)
  srcVel: vec4<f32>,    // velocity x, y, z (world/s), radial speed (world/s)
  srcFlow: vec4<f32>,   // when it closes (s, < 0 never), expansion (1/s), empty inner radius (world), patchiness (0..1)
  air: vec4<f32>,       // lift (world/s^2 where the value is 1), life (s), drag (1/s), cfl (cells per substep)
  swirl: vec4<f32>,     // vorticity confinement, value from which swirls act fully, disturbance (world/s^2), its block (world)
  turb: vec4<f32>,      // turbulence (world/s^2), scale (world), drift speed (world/s), unused
  heavy: vec4<f32>,     // speed up to which matter hangs together (world/s), unused
  second: vec4<f32>,    // the second value: life (s, 0 there is none), lift (world/s^2 where it is 1), unused
  course: array<vec4<f32>, 16>, // how much it is after each share of that life, evenly spaced
}

@group(0) @binding(0) var<uniform> P: Params;

fn dims() -> vec3<i32> { return vec3<i32>(P.grid.xyz); }

fn in_grid(i: vec3<i32>) -> bool {
  return all(i >= vec3<i32>(0)) && all(i < dims());
}

fn unit(c: i32) -> vec3<i32> {
  return vec3<i32>(select(0, 1, c == 0), select(0, 1, c == 1), select(0, 1, c == 2));
}

// What the second value of a fluid is that left the source `age` seconds ago.
fn course(age: f32) -> f32 {
  if (P.second.x <= 0.0 || age >= P.second.x) { return 0.0; }
  let at = max(age, 0.0) / P.second.x * 63.0;
  let i = i32(at);
  let j = min(i + 1, 63);
  return mix(P.course[i / 4][i % 4], P.course[j / 4][j % 4], at - f32(i));
}

// The two values of a cell: the scalars keep the first, how much fluid there is, and that times its age.
fn values(s: vec4<f32>) -> vec2<f32> {
  return vec2<f32>(s.x, select(0.0, s.y * course(s.z / max(s.y, 1e-5)), s.y > 1e-5));
}

// Scalars: zero outside the open faces, clamped at the floor.
fn load_open(t: texture_3d<f32>, i: vec3<i32>) -> vec4<f32> {
  let n = dims();
  if (i.x < 0 || i.x >= n.x || i.z < 0 || i.z >= n.z || i.y >= n.y) { return vec4<f32>(0.0); }
  return textureLoad(t, vec3<i32>(i.x, max(i.y, 0), i.z), 0);
}

fn load_clamp(t: texture_3d<f32>, i: vec3<i32>) -> vec4<f32> {
  return textureLoad(t, clamp(i, vec3<i32>(0), dims() - vec3<i32>(1)), 0);
}

fn lerp_open(t: texture_3d<f32>, p: vec3<f32>) -> vec4<f32> {
  let b = floor(p);
  let f = p - b;
  let i = vec3<i32>(b);
  var r = vec4<f32>(0.0);
  for (var c = 0; c < 8; c++) {
    let o = vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let w = mix(1.0 - f, f, vec3<f32>(o));
    r += w.x * w.y * w.z * load_open(t, i + o);
  }
  return r;
}

struct Range { lo: vec4<f32>, hi: vec4<f32> }

fn range_open(t: texture_3d<f32>, p: vec3<f32>) -> Range {
  let i = vec3<i32>(floor(p));
  var r = Range(vec4<f32>(1e30), vec4<f32>(-1e30));
  for (var c = 0; c < 8; c++) {
    let v = load_open(t, i + vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1));
    r.lo = min(r.lo, v);
    r.hi = max(r.hi, v);
  }
  return r;
}

// One velocity component; faces beyond the open sides copy the nearest face,
// the face under the floor is zero.
fn load_face(v: texture_3d<f32>, i: vec3<i32>, c: i32) -> f32 {
  if (c == 1 && i.y < 0) { return 0.0; }
  return load_clamp(v, i)[c];
}

fn lerp_face(v: texture_3d<f32>, p: vec3<f32>, c: i32) -> f32 {
  let q = p - 0.5 * vec3<f32>(unit(c));
  let b = floor(q);
  let f = q - b;
  let i = vec3<i32>(b);
  var r = 0.0;
  for (var k = 0; k < 8; k++) {
    let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let w = mix(1.0 - f, f, vec3<f32>(o));
    r += w.x * w.y * w.z * load_face(v, i + o, c);
  }
  return r;
}

fn vel_at(v: texture_3d<f32>, p: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(lerp_face(v, p, 0), lerp_face(v, p, 1), lerp_face(v, p, 2));
}

fn vel_centre(v: texture_3d<f32>, i: vec3<i32>) -> vec3<f32> {
  let hi = load_clamp(v, i).xyz;
  return 0.5 * (hi + vec3<f32>(
    load_face(v, i - unit(0), 0), load_face(v, i - unit(1), 1), load_face(v, i - unit(2), 2)));
}

// Midpoint trace in cells: negative dt traces back, positive forward.
fn trace(v: texture_3d<f32>, p: vec3<f32>, dt: f32) -> vec3<f32> {
  let mid = p + 0.5 * dt * vel_at(v, p);
  return p + dt * vel_at(v, mid);
}

fn hash(x: u32) -> u32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return (h >> 22u) ^ h;
}

fn hash3(i: vec3<i32>, s: u32) -> f32 {
  let h = hash(u32(i.x) ^ hash(u32(i.y) ^ hash(u32(i.z) ^ hash(s))));
  return f32(h & 0xffffffu) / 16777215.0 * 2.0 - 1.0;
}

// Smooth value noise, roughly -1..1.
fn vnoise(p: vec3<f32>, s: u32) -> f32 {
  let b = floor(p);
  let f = p - b;
  let w = f * f * (3.0 - 2.0 * f);
  let i = vec3<i32>(b);
  var r = 0.0;
  for (var c = 0; c < 8; c++) {
    let o = vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let k = mix(1.0 - w, w, vec3<f32>(o));
    r += k.x * k.y * k.z * hash3(i + o, s);
  }
  return r;
}

fn seed() -> u32 { return u32(P.clock.z); }

fn world(p: vec3<f32>) -> vec3<f32> { return (p + 0.5) * P.grid.w; }

fn source_on() -> bool { return P.srcFlow.x < 0.0 || P.clock.x < P.srcFlow.x; }

fn spot(w: vec3<f32>) -> f32 {
  return vnoise(vec3<f32>(w.x, 0.0, w.z) / max(P.srcShape.w * 1.7, 1e-4) + vec3<f32>(3.1, 1.5 * P.clock.x, 7.7), seed() + 11u);
}

// Source coverage 0..1 at a position in cells, with an animated noisy edge
// up to two cells soft. On coarse grids the source is kept at least two
// cells in radius and two cells thick, otherwise it would barely reach a
// single cell centre and inject almost nothing.
fn hollow(r: f32, soft: f32) -> f32 {
  return select(1.0, clamp((r - P.srcFlow.z) / soft, 0.0, 1.0), P.srcFlow.z > 0.0);
}

fn source_mask(p: vec3<f32>) -> f32 {
  let dx = P.grid.w;
  let w = world(p);
  let d = w - P.srcPos.xyz;
  let n = vnoise(w / max(P.srcShape.w, 1e-4) + vec3<f32>(0.0, -2.0 * P.clock.x, 0.0), seed() + 7u);
  let base = max(P.srcPos.w, 2.0 * dx);
  let r = base * (1.0 + P.srcShape.z * n);
  let soft = min(2.0 * dx, 0.5 * base);
  // Patches: the source is strong here and weak there, which splits what leaves it into strands.
  let patches = mix(1.0, smoothstep(-0.1, 0.35, spot(w)), P.srcFlow.w);
  if (P.srcShape.x < 0.5) {
    return patches * clamp((r - length(d)) / soft, 0.0, 1.0) * hollow(length(d), soft);
  }
  let radial = patches * clamp((r - length(d.xz)) / soft, 0.0, 1.0) * hollow(length(d.xz), soft);
  let thick = max(P.srcShape.y, dx);
  return radial * clamp((thick - abs(d.y)) / dx + 0.5, 0.0, 1.0);
}

// Pressure stencil on a multigrid level of size n (cells of 2^k fine cells):
// returns (sum of the neighbours inside, diagonal). The floor mirrors the
// cell (no flow); beyond the open faces the value is ghost * this cell,
// which keeps p = 0 one fine cell outside on every level. Without that
// the coarse levels see the boundary too far away and the V-cycle stalls.
fn stencil(p: texture_3d<f32>, i: vec3<i32>, n: vec3<i32>) -> vec2<f32> {
  let h = exp2(round(log2(P.grid.x / f32(n.x))));
  let ghost = -(h - 1.0) / (h + 1.0);
  var sum = 0.0;
  var diag = 6.0;
  for (var c = 0; c < 6; c++) {
    let j = i + select(-1, 1, c < 3) * unit(c % 3);
    if (all(j >= vec3<i32>(0)) && all(j < n)) {
      sum += textureLoad(p, j, 0).x;
    } else if (j.y < 0) {
      diag -= 1.0;
    } else {
      diag -= ghost;
    }
  }
  return vec2<f32>(sum, diag);
}

// Speed at which the fluid leaves the source there (cells/s).
fn source_velocity(p: vec3<f32>) -> vec3<f32> {
  let d = world(p) - P.srcPos.xyz;
  var radial = d / max(length(d), 1e-4);
  if (P.srcShape.x >= 0.5) { radial = vec3<f32>(d.x, 0.0, d.z) / max(length(d.xz), 1e-4); }
  return (P.srcVel.xyz + P.srcVel.w * radial) / P.grid.w;
}

fn potential(q: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(vnoise(q, seed() + 101u), vnoise(q + 17.3, seed() + 202u), vnoise(q - 9.1, seed() + 303u));
}

// An acceleration (cells/s^2) with what the disturbance and the curl-noise turbulence add to it in a cell, by their share.
fn swirled(from_: vec3<f32>, i: vec3<i32>, share: f32) -> vec3<f32> {
  var f = from_;
  let dx = P.grid.w;
  let p = world(vec3<f32>(i));
  let block = vec3<i32>(floor(p / max(P.swirl.w, 1e-4)));
  let tick = seed() * 7919u + u32(P.clock.x * 30.0) * 3u;
  let r = vec3<f32>(hash3(block, tick), hash3(block, tick + 1u), hash3(block, tick + 2u));
  f += r * P.swirl.z * share / dx;

  let q = p / max(P.turb.y, 1e-4) - vec3<f32>(0.0, P.turb.z * P.clock.x / max(P.turb.y, 1e-4), 0.0);
  let h = 0.1;
  let ax = (potential(q + vec3<f32>(h, 0.0, 0.0)) - potential(q - vec3<f32>(h, 0.0, 0.0))) / (2.0 * h);
  let ay = (potential(q + vec3<f32>(0.0, h, 0.0)) - potential(q - vec3<f32>(0.0, h, 0.0))) / (2.0 * h);
  let az = (potential(q + vec3<f32>(0.0, 0.0, h)) - potential(q - vec3<f32>(0.0, 0.0, h))) / (2.0 * h);
  f += P.turb.x * share / dx * vec3<f32>(ay.z - az.y, az.x - ax.z, ax.y - ay.x);
  return f;
}

// Matter is carried by particles, eight to a full cell. A particle is four texels of a line of 1024: its place (cells) and
// what it is worth, then for x, y and z its velocity (cells/s) and how that changes along x, y and z (1/s).
const LINE = 1024;
const FULL = 8.0;
const HOLDS = 24.0;  // sweeps of hold.wgsl in a substep, as in matter.ts
const STIFF = 1.0 / 12.0;  // What a sweep takes away of a shear. More would swing.

fn texel(n: i32, k: i32) -> vec2<i32> { return vec2<i32>((n % LINE) * 4 + k, n / LINE); }

// Beside the velocity at the faces of a cell stands how full it is (below 32), and which of the three faces have matter: 32, 64, 128.
// Elsewhere the velocity means nothing.
fn full_at(v: vec4<f32>) -> f32 { return v.w - 32.0 * floor(v.w / 32.0); }

fn has(v: vec4<f32>, c: i32) -> bool { return ((i32(v.w) >> u32(5 + c)) & 1) == 1; }

// Velocity at a face. The floor stops what falls on it and lets go of what is thrown up.
fn matter_face(v: texture_3d<f32>, i: vec3<i32>, c: i32) -> f32 {
  if (c == 1 && i.y < 0) { return max(0.0, load_face(v, vec3<i32>(i.x, 0, i.z), c)); }
  return load_face(v, i, c);
}

fn cell_at(v: texture_3d<f32>, i: vec3<i32>) -> vec4<f32> {
  return select(vec4<f32>(0.0), load_clamp(v, i), in_grid(i));
}

// How fast matter is sheared at the edge between the faces c and a of a cell on their far sides (1/s), and 1 where there is matter
// all around it. Under the floor everything stands still.
fn sheared(v: texture_3d<f32>, i: vec3<i32>, c: i32, a: i32) -> vec2<f32> {
  let up = cell_at(v, i + unit(a));
  let side = cell_at(v, i + unit(c));
  if (i.y < 0) {
    if (a == 1) { return select(vec2<f32>(0.0), vec2<f32>(2.0 * up[c], 1.0), has(up, c)); }
    if (c == 1) { return select(vec2<f32>(0.0), vec2<f32>(2.0 * side[a], 1.0), has(side, a)); }
    return vec2<f32>(0.0);
  }
  let here = cell_at(v, i);
  if (!(has(here, c) && has(here, a) && has(up, c) && has(side, a))) { return vec2<f32>(0.0); }
  return vec2<f32>(up[c] - here[c] + side[a] - here[a], 1.0);
}

// How fast the matter of a cell is stretched along x, y and z (1/s) beside what makes it swell or shrink.
fn stretched(v: texture_3d<f32>, i: vec3<i32>) -> vec3<f32> {
  let here = cell_at(v, i);
  var e = vec3<f32>(0.0);
  for (var c = 0; c < 3; c++) {
    if (has(here, c) && ((c == 1 && i.y == 0) || has(cell_at(v, i - unit(c)), c))) { e[c] = here[c] - matter_face(v, i - unit(c), c); }
  }
  return e - (e.x + e.y + e.z) / 3.0;
}

// Sums of many particles are kept as whole numbers: they come out the same in whatever order the particles arrive.
const WHOLE = 1048576.0;

fn whole(v: f32) -> i32 { return i32(round(v * WHOLE)); }

// Place of the sum `k` of a cell: 0..2 matter at its faces, 3..5 its momentum, 6 matter around its centre.
fn sum_at(i: vec3<i32>, k: i32) -> i32 {
  let n = dims();
  return (i.x + n.x * (i.y + n.y * i.z)) * 7 + k;
}
