// What the matter of a block is worth in the picture. A thread of matter fills a small part of a block and is as solid as a lump,
// so the first quarter counts for more than half. The sums are empty again afterwards. Dispatch over the blocks.
// 1 sums  storage buffer read_write i32       from portion.wgsl
// 2 dst   storage write             r32float  value
@group(0) @binding(1) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(2) var dst: texture_storage_3d<r32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = i32(P.clock.w);
  let o = (dims() + size - 1) / size;
  let i = vec3<i32>(id);
  if (any(i >= o)) { return; }
  let k = (i.x + o.x * (i.y + o.y * i.z)) * 2;
  let m = f32(atomicExchange(&sums[k], 0)) / WHOLE;
  let worth = f32(atomicExchange(&sums[k + 1], 0)) / WHOLE;
  textureStore(dst, i, vec4<f32>(min(1.0, 1.25 * m / (m + 0.25)) * worth / max(m, 1e-9), 0.0, 0.0, 0.0));
}
