// Integrates forces on the faces, slows them by drag, sets the source velocity and limits speed to cfl cells per substep.
// 1 vel    texture_3d       rgba32float  face velocity (cells/s)
// 2 force  texture_3d       rgba32float  cell acceleration (cells/s^2)
// 3 dst    storage write    rgba32float  face velocity (cells/s)
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var force: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dt = P.clock.y;
  let here = textureLoad(force, i, 0).xyz;
  let limit = P.air.w / max(dt, 1e-6);
  var u = textureLoad(vel, i, 0).xyz;
  for (var c = 0; c < 3; c++) {
    let f = 0.5 * (here[c] + load_clamp(force, i + unit(c))[c]);
    var v = u[c] + f * dt;
    v *= exp(-P.air.z * dt);
    let p = vec3<f32>(i) + 0.5 * vec3<f32>(unit(c));
    let m = select(0.0, source_mask(p), source_on());
    if (m > 0.0) {
      v = mix(v, source_velocity(p)[c], m);
    }
    u[c] = clamp(v, -limit, limit);
  }
  textureStore(dst, i, vec4<f32>(u, 0.0));
}
