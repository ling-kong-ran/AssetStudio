// Velocity of the matter at the faces from its sums, which are empty again afterwards: weight, swirls, drag, the source, and no
// more than cfl cells per substep. Where the source is not full, new particles fill it.
// 1 sums   storage buffer read_write i32          sums of the cells
// 2 count  storage buffer read_write u32 x 4      [0] = how many particles there are
// 3 vel    storage write             rgba32float  face velocity (cells/s), how full the cell is and its faces with matter
// 4 parts  storage write             rgba32float  particles; those that are there stay
@group(0) @binding(1) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>, 4>;
@group(0) @binding(3) var vel: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var parts: texture_storage_2d<rgba32float, write>;

fn take(i: vec3<i32>, k: i32) -> f32 { return f32(atomicExchange(&sums[sum_at(i, k)], 0)) / WHOLE; }

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dt = P.clock.y;
  let limit = P.air.w / max(dt, 1e-6);
  let m = vec3<f32>(take(i, 0), take(i, 1), take(i, 2));
  let q = vec3<f32>(take(i, 3), take(i, 4), take(i, 5));
  var full = take(i, 6);
  var u = vec3<f32>(0.0);
  var f = vec3<f32>(0.0);
  if (any(m > vec3<f32>(0.0))) { f = swirled(vec3<f32>(0.0, P.air.x / P.grid.w, 0.0), i, 1.0); }
  var there = 0.0;
  for (var c = 0; c < 3; c++) {
    let p = vec3<f32>(i) + 0.5 * vec3<f32>(unit(c));
    let s = select(0.0, source_mask(p), source_on());
    // A patch of the source throws hardest in its middle, which stretches what it throws.
    let thrown = mix(1.0, clamp((spot(world(p)) + 0.1) / 0.7, 0.0, 1.0), P.srcFlow.w);
    // Half a step of weight more, as what is thrown gains half of it on average on its way through the step.
    let goal = thrown * source_velocity(p)[c] + select(0.0, 0.5 * dt * P.air.x / P.grid.w, c == 1);
    if (m[c] > 0.0) { u[c] = (q[c] / m[c] / dt + f[c] * dt) * exp(-P.air.z * dt); } else if (source_on()) { u[c] = goal; }
    if (s > 0.0) { u[c] = mix(u[c], goal, max(s, 1.0 - m[c] / s)); }  // New matter has the speed of the source however little it is.
    if (max(m[c], s) > 0.0) { there += 32.0 * exp2(f32(c)); }
    u[c] = clamp(u[c], -limit, limit);
  }
  let s = select(0.0, source_mask(vec3<f32>(i)), source_on());
  if (s > full) {
    // One in each eighth of the cell, or matter that lies unevenly would push itself apart.
    let tick = bitcast<u32>(P.clock.x) ^ seed();
    let missing = i32(floor((s - full) * FULL + 0.5 + 0.5 * hash3(i, tick)));
    for (var k = 0; k < missing; k++) {
      let n = i32(atomicAdd(&count[0], 1u));
      let e = k + i32(tick & 7u);
      let r = vec3<f32>(hash3(i, tick + u32(3 * k + 1)), hash3(i, tick + u32(3 * k + 2)), hash3(i, tick + u32(3 * k + 3)));
      let place = vec3<f32>(i) - 0.25 + 0.5 * vec3<f32>(vec3<i32>(e & 1, (e >> 1) & 1, (e >> 2) & 1)) + 0.15 * r;
      textureStore(parts, texel(n, 0), vec4<f32>(place, 1.0 + dt / P.air.y));
    }
    full = s;
  }
  textureStore(vel, i, vec4<f32>(u, there + min(full, 31.0)));
}
