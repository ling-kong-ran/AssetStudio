// One weighted Jacobi sweep of laplacian(p) = b on any multigrid level (the
// level size comes from the texture); boundaries in common.wgsl stencil().
// Weight push.y: 1 is plain Jacobi, 6/7 damps the checkerboard for multigrid.
// 1 p     texture_3d       r32float  pressure in
// 2 b     texture_3d       r32float  right-hand side
// 3 dst   storage write    r32float  pressure out
@group(0) @binding(1) var p: texture_3d<f32>;
@group(0) @binding(2) var b: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = vec3<i32>(textureDimensions(p));
  let i = vec3<i32>(id);
  if (any(i >= n)) { return; }
  let s = stencil(p, i, n);
  let old = textureLoad(p, i, 0).x;
  let r = mix(old, (s.x - textureLoad(b, i, 0).x) / s.y, P.push.y);
  textureStore(dst, i, vec4<f32>(r, 0.0, 0.0, 0.0));
}
