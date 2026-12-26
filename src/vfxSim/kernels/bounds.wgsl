// What the pressure may do in a cell. It pushes as soon as more flows in than there is room for, and pulls, up to the strength
// of the matter, where the matter is torn apart. Matter in the source grows.
// 1 vel    texture_3d     rgba32float  from faces.wgsl
// 2 dst    storage write  rgba32float  right-hand side when it pushes and when it pulls (1/s), the most it pulls (cells^2/s)
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dt = P.clock.y;
  let here = textureLoad(vel, i, 0);
  var d = 0.0;
  // Through a face without matter flows what flows through the one opposite.
  for (var c = 0; c < 3; c++) {
    let below = i - unit(c);
    if (has(here, c) && ((c == 1 && i.y == 0) || (below[c] >= 0 && has(textureLoad(vel, max(below, vec3<i32>(0)), 0), c)))) { d += here[c] - matter_face(vel, below, c); }
  }
  let full = full_at(here);
  var room = (1.0 - full) / dt;
  let s = select(0.0, source_mask(vec3<f32>(i)), source_on());
  if (s > 0.0) {
    d -= s * P.srcFlow.y;
    room = min(room, 0.0);  // The source gives all there is room for.
  }
  if (room < 0.0) { room *= 0.25; }
  let pull = P.heavy.x / P.grid.w;
  textureStore(dst, i, vec4<f32>(d + room, d, pull * pull * dt * min(full, 1.0), 0.0));
}
