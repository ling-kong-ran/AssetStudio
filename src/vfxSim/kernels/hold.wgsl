// Matter that is sheared resists, and so does the floor to matter that slides on it: like a stiff body up to its strength, and with
// no more than that when it flows. One of HOLDS equal parts of a substep.
// 1 vel    texture_3d       rgba32float  from faces.wgsl
// 2 share  texture_3d       r32float     from share.wgsl
// 3 dst    storage write    rgba32float  the velocity afterwards
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var share: texture_3d<f32>;
@group(0) @binding(3) var dst: texture_storage_3d<rgba32float, write>;

// The part of a cell that holds: how full it is, and its share. Beside the floor only what is above it counts.
fn part(i: vec3<i32>) -> vec2<f32> {
  if (i.y < 0 || !in_grid(i)) { return vec2<f32>(select(0.0, 1.0, i.y < 0), 1.0); }
  return vec2<f32>(full_at(textureLoad(vel, i, 0)), textureLoad(share, i, 0).x);
}

fn edge(i: vec3<i32>, c: i32, a: i32) -> f32 {
  let rate = sheared(vel, i, c, a);
  if (rate.y == 0.0) { return 0.0; }
  let least = min(min(part(i), part(i + unit(a))), min(part(i + unit(c)), part(i + unit(a) + unit(c))));
  return STIFF * rate.x * min(1.0, least.x) * least.y;
}

fn centre(i: vec3<i32>, c: i32) -> f32 {
  if (!in_grid(i)) { return 0.0; }
  let here = part(i);
  return 2.0 * STIFF * stretched(vel, i)[c] * min(1.0, here.x) * here.y;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let here = textureLoad(vel, i, 0);
  var u = here;
  for (var c = 0; c < 3; c++) {
    if (!has(here, c)) { continue; }
    let matter = clamp(0.5 * (full_at(here) + full_at(cell_at(vel, i + unit(c)))), 1e-3, 1.0);
    let a = (c + 1) % 3;
    let b = (c + 2) % 3;
    let force = centre(i + unit(c), c) - centre(i, c) + edge(i, c, a) - edge(i - unit(a), c, a) + edge(i, c, b) - edge(i - unit(b), c, b);
    u[c] += force / matter;
  }
  textureStore(dst, i, u);
}
