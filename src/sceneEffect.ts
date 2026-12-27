import * as THREE from "three";
import type { SceneItem } from "./types";
import type { VfxGraph } from "./vfx";
import { compiledEffect } from "./vfxCompiled";
import { daemonGas } from "./vfx/gas";
import { createEffectPlayer, type EffectView } from "./vfx/player";

/**
 * An effect placed in a scene: its compiled design, moved, scaled and turned like the item. An item without a design
 * (a vault preset whose preview or delivery has not arrived) draws nothing.
 */
export function createSceneEffect(onChange: () => void) {
  const group = new THREE.Group();
  const player = createEffectPlayer(daemonGas, onChange);
  group.add(player.group);
  let shown: { graph: VfxGraph; color?: string } | null = null;
  let waiting = false;
  let simulating = false;
  let disposed = false;
  let problem: string | null = null;
  const box = new THREE.Box3(), local = new THREE.Ray(), hit = new THREE.Vector3(), inverse = new THREE.Matrix4();

  // One request at a time: while a slider moves, the designs in between are skipped and the last one is shown.
  async function fetchLatest(wanted: () => { graph: VfxGraph; color?: string } | null) {
    if (waiting) return;
    waiting = true;
    try {
      for (let next = wanted(); next && !disposed && (next.graph !== shown?.graph || next.color !== shown.color); next = wanted()) {
        shown = next;
        // Where a fluid moves other layers, its simulation comes before the tables. The first time that takes long enough to say so.
        const late = next.graph.layers.some((layer) => layer.carriedBy)
          ? setTimeout(() => {
              simulating = true;
              onChange();
            }, 1000)
          : undefined;
        try {
          const bytes = await compiledEffect(next.graph, next.color ?? next.graph.design.color).finally(() => {
            clearTimeout(late);
            simulating = false;
          });
          if (disposed) return;
          await player.load(bytes);
          problem = null;
        } catch (error) {
          problem = error instanceof Error ? error.message : String(error);
        }
        onChange();
      }
    } finally {
      waiting = false;
    }
  }
  let item: SceneItem | null = null;
  const wanted = () => (item?.vfx ? { graph: item.vfx, color: item.color } : null);

  return {
    group,
    /** Why the design is not shown as it is now, or null. */
    get problem() {
      return problem ?? player.errors[0] ?? null;
    },
    get busy() {
      return waiting || player.loading;
    },
    /** Gas is still being simulated or downloaded; the rest of the effect is there unless the gas moves it. */
    get awaitsGas() {
      return simulating || player.awaitsGas;
    },
    get header() {
      return player.header;
    },
    /** Distance along the ray to the room the effect takes up. */
    pick(ray: THREE.Raycaster) {
      const header = player.header;
      if (!group.visible || !header) return Infinity;
      const [wide, high] = header.extent;
      box.min.set(-wide, 0, -wide);
      box.max.set(wide, high, wide);
      player.group.updateWorldMatrix(true, false);
      local.copy(ray.ray).applyMatrix4(inverse.copy(player.group.matrixWorld).invert());
      const at = local.intersectBox(box, hit);
      return at ? at.applyMatrix4(player.group.matrixWorld).distanceTo(ray.ray.origin) : Infinity;
    },
    /** Shows a frame of the effect at a place, null while that cannot be told: then nothing is shown. `given` are the ways of the points
     * that actors move and the actors that its layers lie on, null in the same case. */
    update(next: SceneItem, frame: number, at: readonly [number, number, number] | null, soloLayerId: string | null = null, given: Pick<EffectView, "outside" | "bodies"> | null = {}) {
      item = next;
      if (next.vfx) void fetchLatest(wanted);
      group.visible = !!next.vfx && !!at && !!given && next.visible && frame >= 0 && next.intensity > 0;
      if (at) group.position.set(...at);
      group.scale.setScalar(next.scale);
      group.rotation.y = (next.rotation * Math.PI) / 180;
      if (group.visible) player.update(frame, { intensity: next.intensity, only: soloLayerId, ...given });
    },
    /** How far this effect throws a camera at `eye`; adds to `out` (metres, last in degrees). */
    shake(frame: number, eye: THREE.Vector3, out: THREE.Vector4) {
      if (group.visible) out.add(player.shake(frame, eye, new THREE.Vector4(0, 0, 0, 0)));
    },
    retry() {
      shown = null;
      void fetchLatest(wanted);
    },
    dispose() {
      disposed = true;
      player.dispose();
    },
  };
}

export type SceneEffect = ReturnType<typeof createSceneEffect>;
