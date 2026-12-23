// What leaves the source is worth 1 and loses it evenly over its life.
// 1 scal  texture_3d       rgba32float  value, 0, 0, 0
// 2 dst   storage write    rgba32float  value after this step
// 3 grow  storage write    r32float     target divergence, the expansion in the source (1/s)
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var grow: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let m = select(0.0, source_mask(vec3<f32>(i)), source_on());
  let left = textureLoad(scal, i, 0).x - P.clock.y / P.air.y;
  textureStore(dst, i, vec4<f32>(max(max(left, m), 0.0), 0.0, 0.0, 0.0));
  textureStore(grow, i, vec4<f32>(m * P.srcFlow.y, 0.0, 0.0, 0.0));
}
