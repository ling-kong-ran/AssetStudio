// Subtracts the pressure gradient from each face.
// 1 vel   texture_3d       rgba32float  face velocity (cells/s)
// 2 p     texture_3d       r32float     pressure
// 3 dst   storage write    rgba32float  divergence-free face velocity
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var p: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

fn at(i: vec3<i32>) -> f32 {
  if (!in_grid(i)) { return 0.0; }
  return textureLoad(p, i, 0).x;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let here = at(i);
  let u = textureLoad(vel, i, 0).xyz - vec3<f32>(at(i + unit(0)), at(i + unit(1)), at(i + unit(2))) + here;
  textureStore(dst, i, vec4<f32>(u, 0.0));
}
