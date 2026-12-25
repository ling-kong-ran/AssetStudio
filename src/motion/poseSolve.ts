import * as THREE from "three";

/** An arm or a leg: the joint it hangs from, the one it bends at and the one at its end. */
export interface Limb {
  upper: THREE.Object3D;
  mid: THREE.Object3D;
  end: THREE.Object3D;
}

/** How far the body leans to help a hand, at most. */
const MAX_LEAN = THREE.MathUtils.degToRad(25);

const worldPosition = (node: THREE.Object3D) => node.getWorldPosition(new THREE.Vector3());

/** Turns a joint in world space around its own place. */
export function turnInWorld(joint: THREE.Object3D, turn: THREE.Quaternion) {
  const parent = joint.parent ? joint.parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
  const world = joint.getWorldQuaternion(new THREE.Quaternion());
  joint.quaternion.copy(parent.invert().multiply(turn.clone().multiply(world))).normalize();
  joint.updateWorldMatrix(false, true);
}

/** Puts a joint at a place in the world without turning it. */
export function placeInWorld(joint: THREE.Object3D, place: THREE.Vector3) {
  joint.position.copy(joint.parent ? joint.parent.worldToLocal(place.clone()) : place);
  joint.updateWorldMatrix(false, true);
}

export function limbLength({ upper, mid, end }: Limb): number {
  const bend = worldPosition(mid);
  return worldPosition(upper).distanceTo(bend) + bend.distanceTo(worldPosition(end));
}

/**
 * Bends a limb so that its end comes to `target`, or as near as its length allows. It keeps the plane it is bent in;
 * `straight` is the side it bends to when it is straight.
 */
export function bendLimb({ upper, mid, end }: Limb, target: THREE.Vector3, straight: THREE.Vector3) {
  const root = worldPosition(upper), middle = worldPosition(mid), tip = worldPosition(end);
  const first = middle.clone().sub(root), second = tip.clone().sub(middle);
  const a = first.length(), b = second.length();
  const toTarget = target.clone().sub(root);
  if (a * b === 0 || toTarget.lengthSq() === 0) return;
  const distance = THREE.MathUtils.clamp(toTarget.length(), Math.abs(a - b) * 1.001, (a + b) * 0.9995);
  const along = toTarget.normalize();

  const line = tip.clone().sub(root).normalize();
  let side = first.clone().addScaledVector(line, -first.dot(line));
  if (side.length() < (a + b) * 0.01) side = straight.clone();
  // The limb swings to the target as a whole: its bend swings along.
  side.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(line, along));
  side.addScaledVector(along, -side.dot(along));
  if (side.lengthSq() < 1e-12) side.crossVectors(along, Math.abs(along.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0));
  side.normalize();

  const angle = Math.acos(THREE.MathUtils.clamp((a * a + distance * distance - b * b) / (2 * a * distance), -1, 1));
  const bend = along.clone().multiplyScalar(Math.cos(angle)).addScaledVector(side, Math.sin(angle));
  turnInWorld(upper, new THREE.Quaternion().setFromUnitVectors(first.normalize(), bend));
  const from = worldPosition(mid);
  turnInWorld(mid, new THREE.Quaternion().setFromUnitVectors(
    worldPosition(end).sub(from).normalize(), root.clone().addScaledVector(along, distance).sub(from).normalize(),
  ));
}

/** Leans `body` just so far that a limb on it reaches `target`. Says whether that was needed. */
export function leanToReach(body: THREE.Object3D, limb: Limb, target: THREE.Vector3): boolean {
  const pivot = worldPosition(body);
  const shoulder = worldPosition(limb.upper).sub(pivot), wanted = target.clone().sub(pivot);
  const reach = limbLength(limb) * 0.9995, r = shoulder.length(), d = wanted.length();
  const axis = new THREE.Vector3().crossVectors(shoulder, wanted);
  if (shoulder.distanceTo(wanted) <= reach || axis.lengthSq() < 1e-12) return false;
  const near = Math.acos(THREE.MathUtils.clamp((r * r + d * d - reach * reach) / (2 * r * d), -1, 1));
  turnInWorld(body, new THREE.Quaternion().setFromAxisAngle(axis.normalize(), Math.min(shoulder.angleTo(wanted) - near, MAX_LEAN)));
  return true;
}
