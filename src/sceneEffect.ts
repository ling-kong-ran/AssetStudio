import * as THREE from "three";
import type { SceneItem } from "./types";
import { createDesignView } from "./vfxDesign";

/**
 * An effect placed in a scene: its layered design drawn by createDesignView, moved,
 * scaled and turned like the item. An item without a design (a vault preset whose
 * preview or delivery has not arrived) draws nothing.
 */
export function createSceneEffect(webgl = true, onTextureReady?: () => void) {
  const group = new THREE.Group();
  const view = createDesignView(onTextureReady, webgl);
  group.add(view.group);
  return {
    group,
    /** Distance along the ray to the nearest visible mesh of the design. */
    pick(ray: THREE.Raycaster) {
      if (!group.visible) return Infinity;
      const meshes: THREE.Object3D[] = [];
      view.group.traverseVisible((o) => {
        if (o instanceof THREE.Mesh) meshes.push(o);
      });
      return ray.intersectObjects(meshes, false)[0]?.distance ?? Infinity;
    },
    update(item: SceneItem, frame: number, focusedLayerId: string | null = null) {
      const graph = item.vfx?.design ? item.vfx : undefined;
      group.visible = !!graph && item.visible && frame >= 0 && item.intensity > 0;
      if (!graph || !group.visible) return;
      group.position.set(item.x, item.y ?? 0, item.z);
      group.scale.setScalar(item.scale);
      group.rotation.y = (item.rotation * Math.PI) / 180;
      view.render(graph, frame, item.color, item.intensity, focusedLayerId);
    },
    dispose() {
      view.dispose();
    },
  };
}

export type SceneEffect = ReturnType<typeof createSceneEffect>;
