// Carries the semi-Lagrangian result back in time to estimate its error.
// 1 vel   texture_3d       rgba32float  face velocity (cells/s)
// 2 src   texture_3d       rgba32float  result of advect_back
// 3 dst   storage write    rgba32float  that result traced backward in time
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var src: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let ahead = trace(vel, vec3<f32>(i), P.clock.y);
  textureStore(dst, i, lerp_open(src, ahead));
}
