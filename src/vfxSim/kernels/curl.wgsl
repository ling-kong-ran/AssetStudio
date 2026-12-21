// Vorticity of the cell-centred velocity, central differences.
// 1 vel   texture_3d       rgba32float  face velocity (cells/s)
// 2 dst   storage write    rgba32float  curl x, y, z (1/s), |curl|
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

fn d(i: vec3<i32>, c: i32) -> vec3<f32> {
  let e = unit(c);
  let n = dims();
  let hi = clamp(i + e, vec3<i32>(0), n - vec3<i32>(1));
  let lo = clamp(i - e, vec3<i32>(0), n - vec3<i32>(1));
  return (vel_centre(vel, hi) - vel_centre(vel, lo)) / max(f32(hi[c] - lo[c]), 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dx = d(i, 0);
  let dy = d(i, 1);
  let dz = d(i, 2);
  let w = vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
  textureStore(dst, i, vec4<f32>(w, length(w)));
}
