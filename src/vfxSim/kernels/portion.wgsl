// Adds every particle to the block of clock.w^3 cells it is in. Dispatch over the lines of particles.
// 1 parts  texture_2d                rgba32float  particles
// 2 count  storage buffer read_write u32 x 4      [0] = how many
// 3 sums   storage buffer read_write i32          two for every block: matter in full blocks, and what it is worth
@group(0) @binding(1) var parts: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> count: array<atomic<u32>, 4>;
@group(0) @binding(3) var<storage, read_write> sums: array<atomic<i32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let n = i32(id.y) * LINE + i32(id.x);
  if (n >= i32(atomicLoad(&count[0]))) { return; }
  let at = textureLoad(parts, texel(n, 0), 0);
  let size = i32(P.clock.w);
  let o = (dims() + size - 1) / size;
  let i = clamp(vec3<i32>(floor(at.xyz + 0.5)) / size, vec3<i32>(0), o - 1);
  let k = (i.x + o.x * (i.y + o.y * i.z)) * 2;
  let m = 1.0 / (FULL * P.clock.w * P.clock.w * P.clock.w);
  atomicAdd(&sums[k], whole(m));
  atomicAdd(&sums[k + 1], whole(m * at.w));
}
