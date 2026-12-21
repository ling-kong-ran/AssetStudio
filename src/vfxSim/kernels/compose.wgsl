// Bake input for one frame: the scalars at the start of the frame and the
// displacement over it, faded near the open faces.
// 1 scal  texture_3d       rgba32float  soot, temperature, fuel, flame (frame start)
// 2 disp  texture_3d       rgba32float  displacement over the frame (cells)
// 3 dst   storage write    rgba32float  soot, heat, displacement x, displacement y
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var disp: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let n = dims() - vec3<i32>(1);
  let edge = f32(min(min(min(i.x, n.x - i.x), min(i.z, n.z - i.z)), n.y - i.y));
  var fade = 1.0;
  if (P.bake.w > 0.0) { fade = smoothstep(0.0, P.bake.w, edge); }
  let s = textureLoad(scal, i, 0);
  let heat = P.glow.x * s.w + P.glow.y * s.y;
  let d = textureLoad(disp, i, 0);
  textureStore(dst, i, vec4<f32>(s.x * fade, heat * fade, d.x, d.y));
}
