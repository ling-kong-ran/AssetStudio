// Integrates one frame along the view rays, as vfx_flipbook.render does:
// orthographic camera on the +z side, every field upsampled `scale` times
// per axis with clamped linear interpolation, front-to-back compositing of
// slabs of 1/scale cell. Output row 0 is the top of the image.
// Dispatch over (nx * scale, ny * scale).
// 1 vol    texture_3d          rgba32float  soot, heat, displacement x, y (cells)
// 2 transA texture_3d          rgba32float  transmittance +x, +y, -z
// 3 transB texture_3d          rgba32float  transmittance -x, -y, +z
// 4 outA   storage 2d write    rgba32float  light right, top, back; opacity
// 5 outB   storage 2d write    rgba32float  light left, bottom, front; emission (unscaled)
// 6 outM   storage 2d write    rgba32float  motion u, v (cell UV per frame); depth; opacity
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var transA: texture_3d<f32>;
@group(0) @binding(3) var transB: texture_3d<f32>;
@group(0) @binding(4) var outA: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var outB: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var outM: texture_storage_2d<rgba32float, write>;

fn lerp_clamp(t: texture_3d<f32>, p: vec3<f32>) -> vec4<f32> {
  let b = floor(p);
  let f = p - b;
  let i = vec3<i32>(b);
  var r = vec4<f32>(0.0);
  for (var c = 0; c < 8; c++) {
    let o = vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let w = mix(1.0 - f, f, vec3<f32>(o));
    r += w.x * w.y * w.z * load_clamp(t, i + o);
  }
  return r;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = dims();
  let s = i32(P.bake.z);
  let size = vec2<i32>(n.x * s, n.y * s);
  let px = vec2<i32>(id.xy);
  if (any(px >= size)) { return; }
  let h = 1.0 / f32(s);
  let sigma = P.bake.x;
  let slices = n.z * s;
  let x = (f32(px.x) + 0.5) * h - 0.5;
  let y = (f32(size.y - 1 - px.y) + 0.5) * h - 0.5;
  var seen = 1.0;
  var alpha = 0.0;
  var la = vec3<f32>(0.0);
  var lb = vec3<f32>(0.0);
  var emit = 0.0;
  var motion = vec2<f32>(0.0);
  var depth = 0.0;
  for (var k = slices - 1; k >= 0; k--) {
    let p = vec3<f32>(x, y, (f32(k) + 0.5) * h - 0.5);
    let v = lerp_clamp(vol, p);
    let rho = max(sigma * v.x, 0.0);
    let od = rho * h;
    let absorb = select(1.0 - exp(-od), od * (1.0 - 0.5 * od), od < 1e-3);
    let w = seen * absorb;
    if (w > 0.0) {
      la += w * lerp_clamp(transA, p).xyz;
      lb += w * lerp_clamp(transB, p).xyz;
      motion += w * v.zw;
      depth += w * (f32(slices - k) - 0.5) / f32(slices);
    }
    alpha += w;
    let span = select(h, absorb / max(rho, 1e-6), rho > 1e-6);
    emit += sigma * v.y * seen * span;
    seen *= exp(-od);
  }
  let safe = max(alpha, 1e-8);
  var d = depth / safe;
  if (alpha < 1e-8) { d = 1.0; }
  textureStore(outA, px, vec4<f32>(la / safe, alpha));
  textureStore(outB, px, vec4<f32>(lb / safe, emit));
  textureStore(outM, px, vec4<f32>(motion.x / safe / f32(n.x), motion.y / safe / f32(n.y), d, alpha));
}
