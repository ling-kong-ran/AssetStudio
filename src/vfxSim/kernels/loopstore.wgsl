// Keeps a compose output at half precision until the loop seam needs it.
// 1 src   texture_3d       rgba32float  compose output
// 2 dst   storage write    rgba16float  copy
@group(0) @binding(1) var src: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  textureStore(dst, i, textureLoad(src, i, 0));
}
