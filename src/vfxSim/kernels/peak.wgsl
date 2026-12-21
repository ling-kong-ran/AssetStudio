// Largest velocity component magnitude (cells/s), for choosing substeps.
// Non-negative floats order like their bits, so atomicMax on u32 works.
// 1 vel   texture_3d                rgba32float  face velocity
// 2 peak  storage buffer read_write u32 x 4      [0] = bits of the max, rest unused
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var<storage, read_write> peak: array<atomic<u32>, 4>;

var<workgroup> local: atomic<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&local, 0u); }
  workgroupBarrier();
  let i = vec3<i32>(id);
  if (in_grid(i)) {
    // Compare bits with the sign cleared; NaN and infinity both land at or
    // above 0x7f800000, which the host reads as a blow-up.
    let b = bitcast<vec3<u32>>(textureLoad(vel, i, 0).xyz) & vec3<u32>(0x7fffffffu);
    atomicMax(&local, max(b.x, max(b.y, b.z)));
  }
  workgroupBarrier();
  if (li == 0u) { atomicMax(&peak[0], atomicLoad(&local)); }
}
