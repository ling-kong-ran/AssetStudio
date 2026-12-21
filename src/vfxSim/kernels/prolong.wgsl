// Multigrid: adds the coarse correction to the fine pressure, trilinear
// between coarse cell centres; zero beyond the open faces, mirrored at
// the floor. Dispatch over the fine level.
// 1 p       texture_3d       r32float  fine pressure
// 2 coarse  texture_3d       r32float  coarse correction
// 3 dst     storage write    r32float  corrected fine pressure
@group(0) @binding(1) var p: texture_3d<f32>;
@group(0) @binding(2) var coarse: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<r32float, write>;

fn at(i: vec3<i32>, n: vec3<i32>) -> f32 {
  let j = vec3<i32>(i.x, max(i.y, 0), i.z);
  if (any(j < vec3<i32>(0)) || any(j >= n)) { return 0.0; }
  return textureLoad(coarse, j, 0).x;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = vec3<i32>(textureDimensions(p));
  let nc = vec3<i32>(textureDimensions(coarse));
  let i = vec3<i32>(id);
  if (any(i >= n)) { return; }
  let x = (vec3<f32>(i) + 0.5) * 0.5 - 0.5;
  let base = floor(x);
  let f = x - base;
  let b = vec3<i32>(base);
  var e = 0.0;
  for (var c = 0; c < 8; c++) {
    let o = vec3<i32>(c & 1, (c >> 1) & 1, (c >> 2) & 1);
    let w = mix(1.0 - f, f, vec3<f32>(o));
    e += w.x * w.y * w.z * at(b + o, nc);
  }
  textureStore(dst, i, vec4<f32>(textureLoad(p, i, 0).x + e, 0.0, 0.0, 0.0));
}
