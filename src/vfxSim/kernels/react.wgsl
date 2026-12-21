// Sources and combustion, pointwise.
// 1 scal  texture_3d       rgba32float  soot, temperature, fuel, flame
// 2 dst   storage write    rgba32float  same fields after this step
// 3 grow  storage write    r32float     target divergence from burning and the source (1/s)
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var grow: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dt = P.clock.y;
  var s = textureLoad(scal, i, 0);
  let m = source_mask(vec3<f32>(i)) * source_on();
  if (m > 0.0) {
    s.z = max(s.z, m * P.srcAmount.x);
    s.y = max(s.y, m * P.srcAmount.y);
    s.x += m * P.srcAmount.z * dt;
  }
  var burned = 0.0;
  if (s.y > P.burn.x && s.z > 0.0) {
    burned = s.z * (1.0 - exp(-P.burn.y * dt));
  }
  s.z = (s.z - burned) * exp(-P.burn2.w * dt);
  s.y = min((s.y + P.burn.z * burned) * exp(-P.air.z * dt), P.limits.y);
  s.x = min((s.x + P.burn.w * burned) * exp(-P.air.w * dt), P.limits.z);
  let rate = burned / max(dt, 1e-6);
  s.w = max(s.w - dt / max(P.burn2.z, 1e-4), min(1.0, P.burn2.y * rate));
  s.w = max(s.w, 0.0);
  textureStore(dst, i, s);
  textureStore(grow, i, vec4<f32>(P.burn2.x * rate + m * P.push.x, 0.0, 0.0, 0.0));
}
