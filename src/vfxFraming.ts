import type { VfxGraph } from "./vfx";

/** Keep one lens across preview, contact sheet, stage and thumbnail. Values
 * are in units of design radius. Never recenter on a moving frame. */
export function materialFraming(graph: VfxGraph, planning = false) {
  if (!graph.materialAtlas && !planning) return null;
  const media = graph.layers.flatMap(l => l.visible && l.medium ? [l.medium] : []);
  const upright = media.find(m => m.mode === "seal" && (m.rig === "gateway" || m.rig === "ward"));
  const strokes = media.filter(m => m.mode === "cut" && m.rig && !graph.design?.loop);
  if (strokes.length && !upright) {
    const high = Math.max(...strokes.map(m => Math.min(1.84,m.height)*(m.rig==="thrust"?.62:m.rig==="reap"?.74:1)));
    const height = .09 + .46*high;
    const reach = Math.max(...strokes.map(m => Math.min(1.34,m.reach)+Math.hypot(m.x,m.z)));
    const range = Math.min(5.25, Math.max(4.04, 3.09+.984*high,3.8*reach));
    return { az: .46, el: .69, fov: 38, height, range };
  }
  const largest = media.reduce((y, m) => {
    if (m.mode === "apparition" || m.mode === "surge" || m.mode === "jet"
        || m.mode === "bolt" || m.mode === "wall" || m.mode === "crystal") return Math.max(y,m.height);
    return y;
  }, 0);
  const tall = largest > 1.1 || media.some(m => m.mode === "apparition");
  const extent = upright ? Math.min(1.28,Math.max(.7,upright.reach)) : 0;
  const height = upright ? 1.038 * extent : tall ? Math.max(.76, .49 * largest) : largest > .54 ? .38 : .15;
  const range = upright ? Math.max(4.33,4.49 * extent) : tall ? 4.24 : media.some(m => m.mode === "seal") ? 4.08 : 3.85;
  return { az: .46, el: .78, fov: 38, height, range };
}
