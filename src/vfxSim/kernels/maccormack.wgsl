// MacCormack correction, clamped to the cells the back trace landed between
// so it cannot create new extrema.
// 1 vel    texture_3d       rgba32float  face velocity (cells/s)
// 2 src    texture_3d       rgba32float  scalars before advection
// 3 once   texture_3d       rgba32float  advect_back result
// 4 twice  texture_3d       rgba32float  advect_fwd result
// 5 dst    storage write    rgba32float  advected scalars
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var src: texture_3d<f32>;
@group(0) @binding(3) var once: texture_3d<f32>;
@group(0) @binding(4) var twice: texture_3d<f32>;
@group(0) @binding(5) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let foot = trace(vel, vec3<f32>(i), -P.clock.y);
  let r = range_open(src, foot);
  let a = textureLoad(once, i, 0);
  let v = a + 0.5 * (textureLoad(src, i, 0) - textureLoad(twice, i, 0));
  textureStore(dst, i, max(clamp(v, r.lo, r.hi), vec4<f32>(0.0)));
}
