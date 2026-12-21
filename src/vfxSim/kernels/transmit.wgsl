// Light transmittance from each cell centre toward the six axis lights,
// matching vfx_flipbook.transmittance: optical depth is the extinction of
// every cell between here and the grid edge plus half of this cell, and a
// second octave at half extinction lifts the self-shadowed core.
// 1 vol   texture_3d       rgba32float  soot, heat, displacement x, y
// 2 outA  storage write    rgba32float  toward +x (right), +y (top), -z (back), 0
// 3 outB  storage write    rgba32float  toward -x (left), -y (bottom), +z (front), 0
@group(0) @binding(1) var vol: texture_3d<f32>;
@group(0) @binding(2) var outA: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var outB: texture_storage_3d<rgba32float, write>;

fn lit(tau: f32) -> f32 {
  let lift = P.bake.y;
  return (exp(-tau) + lift * exp(-0.5 * tau)) / (1.0 + lift);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let n = dims();
  let sigma = P.bake.x;
  var lo = vec3<f32>(0.0);
  var hi = vec3<f32>(0.0);
  for (var c = 0; c < 3; c++) {
    let e = unit(c);
    for (var k = 0; k < n[c]; k++) {
      let j = i + e * (k - i[c]);
      let rho = sigma * max(textureLoad(vol, j, 0).x, 0.0);
      if (k < i[c]) { lo[c] += rho; }
      if (k > i[c]) { hi[c] += rho; }
    }
  }
  let own = 0.5 * sigma * max(textureLoad(vol, i, 0).x, 0.0);
  lo += vec3<f32>(own);
  hi += vec3<f32>(own);
  textureStore(outA, i, vec4<f32>(lit(hi.x), lit(hi.y), lit(lo.z), 0.0));
  textureStore(outB, i, vec4<f32>(lit(lo.x), lit(lo.y), lit(hi.z), 0.0));
}
