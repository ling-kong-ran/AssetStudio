// Both values averaged over factor^3 cells (clock.w). Dispatch over the reduced
// grid, ceil(n / factor) per axis; partial blocks at the far edges average
// what they cover.
// 1 scal  texture_3d       rgba32float  from source.wgsl
// 2 dst   storage write    rgba32float  first and second value
@group(0) @binding(1) var scal: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let f = i32(P.clock.w);
  let n = dims();
  let o = vec3<i32>(id);
  if (any(o * f >= n)) { return; }
  var sum = vec2<f32>(0.0);
  var count = 0.0;
  for (var c = 0; c < f * f * f; c++) {
    let i = o * f + vec3<i32>(c % f, (c / f) % f, c / (f * f));
    if (in_grid(i)) {
      sum += values(textureLoad(scal, i, 0));
      count += 1.0;
    }
  }
  textureStore(dst, o, vec4<f32>(sum / count, 0.0, 0.0));
}
