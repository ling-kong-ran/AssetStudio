// Right-hand side of the pressure solve: divergence minus the expansion that
// burning asks for. Faces beyond the open low sides copy the inner face; the
// floor face is zero.
// 1 vel   texture_3d       rgba32float  face velocity (cells/s)
// 2 grow  texture_3d       r32float     target divergence (1/s)
// 3 dst   storage write    r32float     divergence - target (1/s)
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var grow: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let u = textureLoad(vel, i, 0).xyz;
  var d = 0.0;
  for (var c = 0; c < 3; c++) {
    d += u[c] - load_face(vel, i - unit(c), c);
  }
  textureStore(dst, i, vec4<f32>(d - textureLoad(grow, i, 0).x, 0.0, 0.0, 0.0));
}
