// Multigrid: residual b - laplacian(p) of the fine level, summed over each
// 2x2x2 block and halved (4 x the average: the coarse laplacian has twice
// the spacing), and a zero initial guess on the coarse level.
// Dispatch over the coarse level, ceil(fine / 2) per axis.
// 1 p      texture_3d       r32float  fine pressure
// 2 b      texture_3d       r32float  fine right-hand side
// 3 dstB   storage write    r32float  coarse right-hand side
// 4 dstP   storage write    r32float  coarse pressure, zero
@group(0) @binding(1) var p: texture_3d<f32>;
@group(0) @binding(2) var b: texture_3d<f32>;
@group(0) @binding(3) var dstB: texture_storage_3d<r32float, write>;
@group(0) @binding(4) var dstP: texture_storage_3d<r32float, write>;

fn residual(i: vec3<i32>, n: vec3<i32>) -> f32 {
  let s = stencil(p, i, n);
  return textureLoad(b, i, 0).x - (s.x - s.y * textureLoad(p, i, 0).x);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = vec3<i32>(textureDimensions(p));
  let o = vec3<i32>(id);
  if (any(o * 2 >= n)) { return; }
  var s = 0.0;
  for (var c = 0; c < 8; c++) {
    let i = o * 2 + vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    if (all(i < n)) { s += residual(i, n); }
  }
  textureStore(dstB, o, vec4<f32>(0.5 * s, 0.0, 0.0, 0.0));
  textureStore(dstP, o, vec4<f32>(0.0));
}
