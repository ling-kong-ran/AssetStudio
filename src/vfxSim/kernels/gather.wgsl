// Hands the matter and the momentum of every particle to the faces and cell centres around it. Dispatch over the lines of particles.
// 1 parts  texture_2d                rgba32float  particles
// 2 count  storage buffer read_write u32 x 4      [0] = how many
// 3 sums   storage buffer read_write i32          sums of the cells
@group(0) @binding(1) var parts: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<i32>>;

fn put(i: vec3<i32>, k: i32, v: f32) { atomicAdd(&sums[sum_at(i, k)], whole(v)); }

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = i32(id.y) * LINE + i32(id.x);
  if (n >= i32(atomicLoad(&count[0]))) { return; }
  let x = textureLoad(parts, texel(n, 0), 0).xyz;
  let u = textureLoad(parts, texel(n, 1), 0);
  let v = textureLoad(parts, texel(n, 2), 0);
  let w = textureLoad(parts, texel(n, 3), 0);
  let dt = P.clock.y;
  let speeds = array<vec4<f32>, 3>(u, v, w);
  for (var c = 0; c < 4; c++) {
    let q = x - select(0.5 * vec3<f32>(unit(c)), vec3<f32>(0.0), c == 3);
    let b = floor(q);
    let f = q - b;
    for (var k = 0; k < 8; k++) {
      let e = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
      let i = vec3<i32>(b) + e;
      let a = mix(1.0 - f, f, vec3<f32>(e));
      let m = a.x * a.y * a.z / FULL;
      if (c == 3) {
        // What would lie under the floor lies on it.
        let on = vec3<i32>(i.x, max(i.y, 0), i.z);
        if (in_grid(on)) { put(on, 6, m); }
        continue;
      }
      if (!in_grid(i)) { continue; }
      let speed = speeds[c].x + dot(speeds[c].yzw, vec3<f32>(e) - f);
      put(i, c, m);
      put(i, 3 + c, m * speed * dt);
    }
  }
}
