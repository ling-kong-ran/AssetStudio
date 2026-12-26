// How much matter there is in and around every cell, 1 deep inside.
// 1 vel    texture_3d       rgba32float  from faces.wgsl
// 2 dst    storage write    r32float
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  var sum = 0.0;
  for (var k = 0; k < 27; k++) {
    let e = vec3<i32>(k % 3, (k / 3) % 3, k / 9) - 1;
    let w = 2 - abs(e);
    let j = i + e;
    sum += f32(w.x * w.y * w.z) / 64.0 * min(1.0, full_at(cell_at(vel, vec3<i32>(j.x, max(j.y, 0), j.z))));
  }
  textureStore(dst, i, vec4<f32>(sum, 0.0, 0.0, 0.0));
}
