// Matter that is sheared resists, and so does the floor to matter that slides on it: like a stiff body up to its strength, which is
// half of what it takes to tear it, and with no more than that when it flows. One of HOLDS equal parts of a substep.
// 1 vel    texture_3d       rgba32float  from faces.wgsl
// 2 dst    storage write    rgba32float  the same afterwards
@group(0) @binding(1) var vel: texture_3d<f32>;
@group(0) @binding(2) var dst: texture_storage_3d<rgba32float, write>;

const STIFF = 1.0 / 12.0;  // More would swing.

fn at(i: vec3<i32>) -> vec4<f32> {
  return select(vec4<f32>(0.0), load_clamp(vel, i), in_grid(i));
}

fn resist(rate: f32, share: f32) -> f32 {
  let most = 0.5 * P.heavy.x * P.heavy.x / (P.grid.w * P.grid.w) * P.clock.y / HOLDS;
  return clamp(STIFF * rate, -most, most) * share;
}

// Stress at the edge between the faces c and a of a cell on their far sides, where there is matter all around it.
fn edge(i: vec3<i32>, c: i32, a: i32) -> f32 {
  let here = at(i);
  let up = at(i + unit(a));
  let side = at(i + unit(c));
  if (!(has(here, c) && has(here, a) && has(up, c) && has(side, a))) { return 0.0; }
  let share = min(min(full_at(here), full_at(up)), min(full_at(side), full_at(at(i + unit(a) + unit(c)))));
  return resist(up[c] - here[c] + side[a] - here[a], min(1.0, share));
}

fn centre(i: vec3<i32>, c: i32) -> f32 {
  let here = at(i);
  let floor_ = c == 1 && i.y == 0;
  if (!has(here, c) || !(floor_ || has(at(i - unit(c)), c))) { return 0.0; }
  return resist(2.0 * (here[c] - load_face(vel, i - unit(c), c)), min(1.0, full_at(here)));
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let i = vec3<i32>(id);
  if (!in_grid(i)) { return; }
  let here = at(i);
  var u = here;
  for (var c = 0; c < 3; c++) {
    if (!has(here, c)) { continue; }
    let matter = clamp(0.5 * (full_at(here) + full_at(at(i + unit(c)))), 1e-3, 1.0);
    var force = centre(i + unit(c), c) - centre(i, c);
    for (var k = 1; k < 3; k++) {
      let a = (c + k) % 3;
      var below = 0.0;
      if (a == 1 && i.y == 0) {
        below = resist(2.0 * here[c], matter);
      } else {
        below = edge(i - unit(a), c, a);
      }
      force += edge(i, c, a) - below;
    }
    u[c] += force / matter;
  }
  textureStore(dst, i, u);
}
