// Every particle takes the velocity around it, goes its way and is worth a little less. Those that leave the box or are used up
// are left out. Dispatch over the lines of particles.
// 1 parts  texture_2d                rgba32float  particles
// 2 count  storage buffer read_write u32 x 4      [0] = how many
// 3 vel    texture_3d                rgba32float  face velocity (cells/s)
// 4 dst    storage write             rgba32float  particles after the step
// 5 left   storage buffer read_write u32 x 4      [0] = how many are left, 0 before
@group(0) @binding(1) var parts: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>, 4>;
@group(0) @binding(3) var vel: texture_3d<f32>;
@group(0) @binding(4) var dst: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var<storage, read_write> left: array<atomic<u32>, 4>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = i32(id.y) * LINE + i32(id.x);
  if (n >= i32(atomicLoad(&count[0]))) { return; }
  let dt = P.clock.y;
  let was = textureLoad(parts, texel(n, 0), 0);
  var rows: array<vec4<f32>, 3>;
  for (var c = 0; c < 3; c++) {
    let q = was.xyz - 0.5 * vec3<f32>(unit(c));
    let b = floor(q);
    let f = q - b;
    var r = vec4<f32>(0.0);
    for (var k = 0; k < 8; k++) {
      let e = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
      let a = mix(1.0 - f, f, vec3<f32>(e));
      let s = vec3<f32>(e) * 2.0 - 1.0;
      r += matter_face(vel, vec3<i32>(b) + e, c) * vec4<f32>(a.x * a.y * a.z, s * vec3<f32>(a.y * a.z, a.x * a.z, a.x * a.y));
    }
    rows[c] = r;
  }
  var x = was.xyz + dt * vec3<f32>(rows[0].x, rows[1].x, rows[2].x);
  x.y = max(x.y, -0.499);
  let worth = was.w - dt / P.air.y;
  let n3 = vec3<f32>(dims()) - 0.5;
  // What is used up is still there as long as its second value lasts.
  if (worth <= min(0.0, 1.0 - P.second.x / P.air.y) || any(x < vec3<f32>(-0.5)) || any(x >= n3)) { return; }
  let to = i32(atomicAdd(&left[0], 1u));
  textureStore(dst, texel(to, 0), vec4<f32>(x, worth));
  for (var c = 0; c < 3; c++) { textureStore(dst, texel(to, c + 1), rows[c]); }
}
