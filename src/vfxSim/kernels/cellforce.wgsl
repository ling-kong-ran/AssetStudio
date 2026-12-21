// Body forces at cell centres: buoyancy, vorticity confinement (boosted in
// flame), disturbance and curl-noise turbulence. World-space operators keep
// their look when the grid size changes.
// 1 scal  texture_3d       rgba32float  soot, temperature, fuel, flame
// 2 curl  texture_3d       rgba32float  curl, |curl|
// 3 dst   storage write    rgba32float  acceleration (cells/s^2)
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var curl: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

fn mag(i: vec3<i32>) -> f32 { return load_clamp(curl, i).w; }

fn potential(q: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(vnoise(q, seed() + 101u), vnoise(q + 17.3, seed() + 202u), vnoise(q - 9.1, seed() + 303u));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dx = P.grid.w;
  let s = textureLoad(scal, i, 0);
  var f = vec3<f32>(0.0, (P.air.x * s.y - P.air.y * s.x) / dx, 0.0);

  let g = 0.5 * vec3<f32>(
    mag(i + unit(0)) - mag(i - unit(0)),
    mag(i + unit(1)) - mag(i - unit(1)),
    mag(i + unit(2)) - mag(i - unit(2)));
  let w = textureLoad(curl, i, 0).xyz;
  let eps = P.swirl.x * (1.0 + P.swirl.y * min(s.w, 1.0));
  f += eps * cross(g / (length(g) + 1e-5), w);

  let mask = clamp(max(s.y, s.x) / max(P.turb.w, 1e-4), 0.0, 1.0);
  if (mask > 0.0) {
    let p = world(vec3<f32>(i));
    let block = vec3<i32>(floor(p / max(P.swirl.w, 1e-4)));
    let tick = seed() * 7919u + u32(P.clock.x * 30.0) * 3u;
    let r = vec3<f32>(hash3(block, tick), hash3(block, tick + 1u), hash3(block, tick + 2u));
    f += r * P.swirl.z * mask / dx;

    let q = p / max(P.turb.y, 1e-4) - vec3<f32>(0.0, P.turb.z * P.clock.x / max(P.turb.y, 1e-4), 0.0);
    let h = 0.1;
    let ax = (potential(q + vec3<f32>(h, 0.0, 0.0)) - potential(q - vec3<f32>(h, 0.0, 0.0))) / (2.0 * h);
    let ay = (potential(q + vec3<f32>(0.0, h, 0.0)) - potential(q - vec3<f32>(0.0, h, 0.0))) / (2.0 * h);
    let az = (potential(q + vec3<f32>(0.0, 0.0, h)) - potential(q - vec3<f32>(0.0, 0.0, h))) / (2.0 * h);
    f += P.turb.x * mask / dx * vec3<f32>(ay.z - az.y, az.x - ax.z, ax.y - ay.x);
  }
  textureStore(dst, i, vec4<f32>(f, 0.0));
}
