// Loop seam: blends a frame recorded one loop length earlier into the
// current one, early * w + late * (1 - w), w = glow.z.
// 1 late   texture_3d       rgba32float  compose output of this frame
// 2 early  texture_3d       rgba16float  stored compose output, one loop earlier
// 3 dst    storage write    rgba32float  blended bake input
@group(0) @binding(1) var late: texture_3d<f32>;
@group(0) @binding(2) var early: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let w = P.glow.z;
  textureStore(dst, i, textureLoad(early, i, 0) * w + textureLoad(late, i, 0) * (1.0 - w));
}
