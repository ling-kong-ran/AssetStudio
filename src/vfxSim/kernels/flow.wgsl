// How fast the fluid moves, averaged over factor^3 cells (clock.w). Dispatch over the reduced grid, as in export.wgsl.
// 1 vel   texture_3d       rgba32float  face velocity (cells/s)
// 2 dst   storage write    rgba32float  velocity (world/s)
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let f = i32(P.clock.w);
  let o = vec3<i32>(id);
  if (any(o * f >= dims())) { return; }
  var sum = vec3<f32>(0.0);
  var count = 0.0;
  for (var c = 0; c < f * f * f; c++) {
    let i = o * f + vec3<i32>(c % f, (c / f) % f, c / (f * f));
    if (in_grid(i)) {
      sum += vel_centre(vel, i);
      count += 1.0;
    }
  }
  textureStore(dst, o, vec4<f32>(sum / count * P.grid.w, 0.0));
}
