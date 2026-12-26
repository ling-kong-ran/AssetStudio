// Matter is drawn to where there is more of it, so that rims grow thick and threads fall into drops. What leaves the rest for good
// needs the speed of the cohesion.
// 1 vel    texture_3d       rgba32float  from faces.wgsl
// 2 near   texture_3d       r32float     from near.wgsl
// 3 dst    storage write    rgba32float  the velocity afterwards
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var near: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dt = P.clock.y;
  let limit = P.air.w / max(dt, 1e-6);
  let pull = P.heavy.x / P.grid.w;
  var u = textureLoad(vel, i, 0);
  for (var c = 0; c < 3; c++) {
    let j = i + unit(c);
    if (!has(u, c) || !in_grid(j) || (source_on() && source_mask(vec3<f32>(i) + 0.5 * vec3<f32>(unit(c))) > 0.0)) { continue; }
    u[c] = clamp(u[c] + 0.5 * pull * pull * dt * (textureLoad(near, j, 0).x - textureLoad(near, i, 0).x), -limit, limit);
  }
  textureStore(dst, i, u);
}
