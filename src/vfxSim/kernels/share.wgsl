// Which share of the resistance to its shear the matter of a cell has the strength for: 1 for a stiff body, less where it flows.
// The strength is half of what it takes to tear it, and counts for all directions together.
// 1 vel    texture_3d       rgba32float  from faces.wgsl
// 2 dst    storage write    r32float
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  if (textureLoad(vel, i, 0).w <= 0.0) { textureStore(dst, i, vec4<f32>(1.0)); return; }
  let e = stretched(vel, i);
  var square = 2.0 * dot(e, e);
  for (var c = 0; c < 3; c++) {
    let a = (c + 1) % 3;
    let sum = sheared(vel, i, c, a) + sheared(vel, i - unit(c), c, a) + sheared(vel, i - unit(a), c, a) + sheared(vel, i - unit(c) - unit(a), c, a);
    if (sum.y > 0.0) { square += sum.x * sum.x / (sum.y * sum.y); }
  }
  let most = 0.5 * P.heavy.x * P.heavy.x / (P.grid.w * P.grid.w) * P.clock.y / HOLDS;
  textureStore(dst, i, vec4<f32>(min(1.0, most / (STIFF * sqrt(square) + 1e-9)), 0.0, 0.0, 0.0));
}
