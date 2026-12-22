import type * as THREE from "three";

/**
 * The name a node has in the glTF file. three.js strips characters such as ":" from `Object3D.name` and keeps the name
 * from the file in `userData.name`. Rig maps, sockets, the daemon and the engines all use the name from the file.
 */
export function fileNodeName(node: THREE.Object3D): string {
  const original: unknown = node.userData?.name;
  return typeof original === "string" && original ? original : node.name;
}
