import { apiBytes, post } from "./coreApi";
import type { VfxGraph } from "./vfx";

// Compiled designs. The compiler runs in the daemon; what it sent for a design in a colour is kept while the design is
// in use somewhere and for the last few others, so that undo and switching between effects do not compile again.
const KEPT = 12;
const byGraph = new WeakMap<VfxGraph, Map<string, Promise<ArrayBuffer>>>();
const recent: { graph: VfxGraph; color: string }[] = [];

/** The tables a player replays. Fails with the daemon's message when the design breaks the format. */
export function compiledEffect(graph: VfxGraph, color: string): Promise<ArrayBuffer> {
  let colors = byGraph.get(graph);
  if (!colors) byGraph.set(graph, (colors = new Map()));
  let bytes = colors.get(color);
  if (!bytes) {
    bytes = apiBytes("/production/vfx/compile", post({ graph, color }));
    colors.set(color, bytes);
    // A failure may pass (the daemon was starting), so the next request asks again.
    bytes.catch(() => colors.delete(color));
  }
  const at = recent.findIndex((r) => r.graph === graph && r.color === color);
  if (at >= 0) recent.splice(at, 1);
  recent.push({ graph, color });
  if (recent.length > KEPT) {
    const old = recent.shift()!;
    byGraph.get(old.graph)?.delete(old.color);
  }
  return bytes;
}
