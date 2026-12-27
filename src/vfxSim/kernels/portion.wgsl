// Shares every particle out between the blocks of clock.w^3 cells around it. Dispatch over the lines of particles.
// 1 parts  texture_2d                rgba32float  particles
// 2 count  storage buffer read_write u32 x 4      [0] = how many
// 3 sums   storage buffer read_write i32          six for every block: matter in full blocks, its two values and its velocity (world/s)
@group(0) @binding(1) var parts: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<i32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = i32(id.y) * LINE + i32(id.x);
  if (n >= i32(atomicLoad(&count[0]))) { return; }
  let at = textureLoad(parts, texel(n, 0), 0);
  let kept = array<f32, 6>(1.0, max(at.w, 0.0), course((1.0 - at.w) * P.air.y),
    P.grid.w * textureLoad(parts, texel(n, 1), 0).x, P.grid.w * textureLoad(parts, texel(n, 2), 0).x, P.grid.w * textureLoad(parts, texel(n, 3), 0).x);
  let size = i32(P.clock.w);
  let o = (dims() + size - 1) / size;
  let q = (at.xyz + 0.5) / P.clock.w - 0.5;
  let b = floor(q);
  let f = q - b;
  for (var k = 0; k < 8; k++) {
    let e = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
    let i = vec3<i32>(b) + e;
    let on = vec3<i32>(i.x, max(i.y, 0), i.z);
    if (any(on < vec3<i32>(0)) || any(on >= o)) { continue; }
    let a = mix(1.0 - f, f, vec3<f32>(e));
    let m = a.x * a.y * a.z / (FULL * P.clock.w * P.clock.w * P.clock.w);
    let to = (on.x + o.x * (on.y + o.y * on.z)) * 6;
    for (var c = 0; c < 6; c++) { atomicAdd(&sums[to + c], whole(m * kept[c])); }
  }
}
