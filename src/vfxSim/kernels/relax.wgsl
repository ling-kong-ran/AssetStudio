// One weighted Jacobi sweep of the pressure within its bounds; it is 0 where the matter neither meets nor tears.
// 1 p       texture_3d       r32float     pressure in
// 2 bounds  texture_3d       rgba32float  from bounds.wgsl
// 3 dst     storage write    r32float     pressure out
@group(0) @binding(1) var p: texture_3d<f32>;
@group(0) @binding(2) var bounds: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let b = textureLoad(bounds, i, 0);
  let s = stencil(p, i, dims());
  let old = textureLoad(p, i, 0).x;
  let push = mix(old, (s.x - b.x) / s.y, 6.0 / 7.0);
  let pull = mix(old, (s.x - b.y) / s.y, 6.0 / 7.0);
  textureStore(dst, i, vec4<f32>(max(push, min(0.0, max(pull, -b.z))), 0.0, 0.0, 0.0));
}
