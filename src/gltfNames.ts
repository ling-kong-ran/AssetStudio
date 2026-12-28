import type * as THREE from "three";
import type { GLTF } from "three/addons/loaders/GLTFLoader.js";

const fileIndices = new WeakMap<THREE.Object3D, number>();

/** GLTFLoader keeps the protocol node index even when it renames objects with duplicate names. */
export function rememberFileNodes(asset: GLTF): void {
  asset.scene.traverse((obj) => {
    const index = asset.parser.associations.get(obj)?.nodes;
    if (index !== undefined) fileIndices.set(obj, index);
  });
}

export function mappedNodes(root: THREE.Object3D, slots: Record<string, number> | null) {
  const nodes = new Map<number, THREE.Object3D>();
  root.traverse((obj) => {
    const index = fileIndices.get(obj);
    if (index !== undefined) nodes.set(index, obj);
  });
  const matched = new Map<string, THREE.Object3D>();
  for (const [slot, index] of Object.entries(slots ?? {})) {
    const node = nodes.get(index);
    if (node) matched.set(slot, node);
  }
  return matched;
}

/**
 * The name a node has in the glTF file. three.js strips characters such as ":" from `Object3D.name` and keeps the name
 * from the file in `userData.name`. Rig maps, sockets, the daemon and the engines all use the name from the file.
 */
export function fileNodeName(node: THREE.Object3D): string {
  const original: unknown = node.userData?.name;
  return typeof original === "string" && original ? original : node.name;
}
