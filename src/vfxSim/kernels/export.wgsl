// Field dump: box average over factor^3 cells (glow.w), velocity at cell
// centres in world units per second. Dispatch over the reduced grid,
// ceil(n / factor) per axis; partial blocks at the far edges average what
// they cover.
// 1 scal     texture_3d       rgba32float  soot, temperature, fuel, flame
// 2 vel      texture_3d       rgba32float  face velocity (cells/s)
// 3 outScal  storage write    rgba32float  soot, temperature, fuel, flame
// 4 outVel   storage write    rgba32float  velocity x, y, z (world/s), 0
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var vel: texture_3d<f32>;
@group(0) @binding(3) var outScal: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var outVel: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let f = i32(P.glow.w);
  let n = dims();
  let o = vec3<i32>(id);
  if (any(o * f >= n)) { return; }
  var s = vec4<f32>(0.0);
  var u = vec3<f32>(0.0);
  var count = 0.0;
  for (var c = 0; c < f * f * f; c++) {
    let i = o * f + vec3<i32>(c % f, (c / f) % f, c / (f * f));
    if (in_grid(i)) {
      s += textureLoad(scal, i, 0);
      u += vel_centre(vel, i);
      count += 1.0;
    }
  }
  textureStore(outScal, o, s / count);
  textureStore(outVel, o, vec4<f32>(u / count * P.grid.w, 0.0));
}
