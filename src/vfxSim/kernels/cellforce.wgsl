// Body forces at cell centres: lift, vorticity confinement (twice as strong
// where the fluid is worth 1), disturbance and curl-noise turbulence. World-space operators keep
// their look when the grid size changes.
// 1 scal  texture_3d       rgba32float  from source.wgsl
// 2 curl  texture_3d       rgba32float  curl, |curl|
// 3 dst   storage write    rgba32float  acceleration (cells/s^2)
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var curl: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

fn mag(i: vec3<i32>) -> f32 { return load_clamp(curl, i).w; }

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let dx = P.grid.w;
  let two = values(textureLoad(scal, i, 0));
  let value = max(two.x, two.y);
  var f = vec3<f32>(0.0, (P.air.x * two.x + P.second.y * two.y) / dx, 0.0);

  let g = 0.5 * vec3<f32>(
    mag(i + unit(0)) - mag(i - unit(0)),
    mag(i + unit(1)) - mag(i - unit(1)),
    mag(i + unit(2)) - mag(i - unit(2)));
  let w = textureLoad(curl, i, 0).xyz;
  let eps = P.swirl.x * (1.0 + value);
  f += eps * cross(g / (length(g) + 1e-5), w);

  let mask = clamp(value / P.swirl.y, 0.0, 1.0);
  if (mask > 0.0) { f = swirled(f, i, mask); }
  textureStore(dst, i, vec4<f32>(f, 0.0));
}
