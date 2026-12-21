// Semi-Lagrangian self-advection of each face component, midpoint trace.
// 1 vel   texture_3d       rgba32float  divergence-free face velocity
// 2 dst   storage write    rgba32float  advected face velocity
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  var u = vec3<f32>(0.0);
  for (var c = 0; c < 3; c++) {
    let face = vec3<f32>(i) + 0.5 * vec3<f32>(unit(c));
    u[c] = lerp_face(vel, trace(vel, face, -P.clock.y), c);
  }
  textureStore(dst, i, vec4<f32>(u, 0.0));
}
