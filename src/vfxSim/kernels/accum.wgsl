// Displacement over the current frame (cells), summed from the projected
// velocity of each substep; restarts on the first substep of a frame.
// 1 vel   texture_3d       rgba32float  divergence-free face velocity
// 2 src   texture_3d       rgba32float  displacement so far
// 3 dst   storage write    rgba32float  displacement x, y, z (cells), 0
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var src: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let before = select(textureLoad(src, i, 0).xyz, vec3<f32>(0.0), P.clock.z > 0.5);
  textureStore(dst, i, vec4<f32>(before + vel_centre(vel, i) * P.clock.y, 0.0));
}
