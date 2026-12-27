// What the matter of a block is worth in the picture, and how fast it moves. A thread of matter fills a small part of a block and is
// as solid as a lump, so the first quarter counts for more than half. The sums are empty again afterwards. Dispatch over the blocks.
// 1 sums  storage buffer read_write i32          from portion.wgsl
// 2 dst   storage write             rgba32float  first and second value
// 3 way   storage write             rgba32float  velocity (world/s), 0 where there is no matter
@group(0) @binding(1) var<storage, read_write> sums: array<atomic<i32>>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var way: texture_storage_3d<rgba32float, write>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = i32(P.clock.w);
  let o = (dims() + size - 1) / size;
  let i = vec3<i32>(id);
  if (any(i >= o)) { return; }
  let from_ = (i.x + o.x * (i.y + o.y * i.z)) * 6;
  var kept: array<f32, 6>;
  for (var c = 0; c < 6; c++) { kept[c] = f32(atomicExchange(&sums[from_ + c], 0)) / WHOLE; }
  let m = kept[0];
  textureStore(dst, i, vec4<f32>(min(1.0, 1.25 * m / (m + 0.25)) * vec2<f32>(kept[1], kept[2]) / max(m, 1e-9), 0.0, 0.0));
  // A sum of whole numbers says nothing about the speed of next to nothing.
  textureStore(way, i, vec4<f32>(select(vec3<f32>(0.0), vec3<f32>(kept[3], kept[4], kept[5]) / m, m > 1e-4), 0.0));
}
