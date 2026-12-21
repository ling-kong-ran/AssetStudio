import * as THREE from "three";
import { formatNumber, t } from "./i18n";

// Checked joint records as served by GET /assets/{id}/joints. Everything is glTF world at the rest pose:
// +Y up, metres, degrees, right-hand rule about axis.
export type JointType = "hinge" | "spin" | "slide" | "fixed";
export interface JointHit { with: string; from: number; to: number; peakPct: number | null; crossings?: number; at: number }
export interface CheckedJoint {
  name: string;
  type: JointType;
  axis?: [number, number, number];
  origin?: [number, number, number];
  declaredRange?: [number, number];
  range?: [number, number];
  parent?: string | null;
  verified?: boolean;
  hits?: JointHit[];
}
export type JointValues = Record<string, number>;
export type TrackSegment = { from: number; to: number; state: "clear" | "hit" | "unknown" };

export const jointKindLabel: Record<JointType, string> = {
  get hinge() { return t("铰链"); },
  get spin() { return t("旋转"); },
  get slide() { return t("滑动"); },
  get fixed() { return t("固定"); },
};

const ordered = (r: [number, number]): [number, number] => [Math.min(r[0], r[1]), Math.max(r[0], r[1])];

/** Slider travel: the declared range, one full turn for spin. */
export function jointLimits(joint: CheckedJoint): [number, number] {
  if (joint.type === "spin") return [0, 360];
  const r = joint.declaredRange ?? joint.range;
  return r ? ordered(r) : [0, 0];
}

/** Travel the daemon found free of collisions (equal to the declared range when unverified). */
export function clearLimits(joint: CheckedJoint): [number, number] {
  const limits = jointLimits(joint);
  if (!joint.range) return limits;
  const [lo, hi] = ordered(joint.range);
  return [Math.max(limits[0], lo), Math.min(limits[1], hi)];
}

/** Clamp hinge and slide to the declared range; spin wraps into one turn (360 stays 360 for the slider end). */
export function clampJointValue(joint: CheckedJoint, value: number): number {
  if (joint.type === "fixed" || !Number.isFinite(value)) return 0;
  if (joint.type === "spin") return value >= 0 && value <= 360 ? value : ((value % 360) + 360) % 360;
  const [lo, hi] = jointLimits(joint);
  return Math.min(hi, Math.max(lo, value));
}

/** The joint's own motion at value v, in the rest frame: T(o) R(a, v) T(-o), or T(a v) for slide. */
export function jointMotion(joint: CheckedJoint, value: number, out = new THREE.Matrix4()): THREE.Matrix4 {
  out.identity();
  if (joint.type === "fixed" || !joint.axis || value === 0) return out;
  const axis = new THREE.Vector3(...joint.axis);
  if (axis.lengthSq() < 1e-18) return out;
  axis.normalize();
  if (joint.type === "slide") return out.makeTranslation(axis.multiplyScalar(value));
  const origin = new THREE.Vector3(...(joint.origin ?? [0, 0, 0]));
  out.makeRotationAxis(axis, THREE.MathUtils.degToRad(value));
  const shift = origin.clone().sub(origin.clone().applyMatrix4(out));
  return out.setPosition(shift);
}

/**
 * World-space displacement of every declared part. A child's axis and origin are given at rest, so its
 * displacement is the parent's displacement followed by its own motion: D(child) = D(parent) * M(child).
 * Parents that are not declared stay at rest. Values are clamped like the sliders.
 */
export function solveJointPose(joints: CheckedJoint[], values: JointValues): Map<string, THREE.Matrix4> {
  const byName = new Map(joints.map(j => [j.name, j]));
  const solved = new Map<string, THREE.Matrix4>();
  const visiting = new Set<string>();
  const displacement = (name: string): THREE.Matrix4 => {
    const known = solved.get(name);
    if (known) return known;
    const joint = byName.get(name);
    // Undeclared parent, or a cycle the daemon should have rejected: treat as rest.
    if (!joint || visiting.has(name)) return new THREE.Matrix4();
    visiting.add(name);
    const parent = joint.parent ? displacement(joint.parent) : new THREE.Matrix4();
    const own = jointMotion(joint, clampJointValue(joint, values[name] ?? 0));
    const result = parent.clone().multiply(own);
    visiting.delete(name);
    solved.set(name, result);
    return result;
  };
  for (const joint of joints) displacement(joint.name);
  return solved;
}

/** Collision intervals the value currently sits in. */
export function hitsAt(joint: CheckedJoint, value: number): JointHit[] {
  if (joint.verified === false) return [];
  return (joint.hits ?? []).filter(h => value >= Math.min(h.from, h.to) - 1e-9 && value <= Math.max(h.from, h.to) + 1e-9);
}

/** Split the slider travel into clear and colliding stretches (one unknown stretch when unverified). */
export function trackSegments(joint: CheckedJoint): TrackSegment[] {
  const [lo, hi] = jointLimits(joint);
  if (hi <= lo) return [];
  if (joint.verified === false) return [{from: lo, to: hi, state: "unknown"}];
  const hits = (joint.hits ?? [])
    .map(h => ordered([h.from, h.to]))
    .map(([a, b]): [number, number] => [Math.max(lo, a), Math.min(hi, b)])
    .filter(([a, b]) => b > a)
    .sort((a, b) => a[0] - b[0]);
  const out: TrackSegment[] = [];
  let at = lo;
  for (const [a, b] of hits) {
    if (a > at) out.push({from: at, to: a, state: "clear"});
    const last = out[out.length - 1];
    if (last?.state === "hit" && a <= last.to) last.to = Math.max(last.to, b);
    else out.push({from: Math.max(at, a), to: b, state: "hit"});
    at = Math.max(at, b);
  }
  if (at < hi) out.push({from: at, to: hi, state: "clear"});
  return out;
}

const fullTurn = (joint: CheckedJoint) => {
  const [lo, hi] = clearLimits(joint);
  return joint.type === "spin" && lo <= 0 && hi >= 360;
};

/**
 * Demo sweep. A phase angle drives every joint: a free spin turns once per cycle, everything else eases back
 * and forth across its clear range with a cosine so it slows at the ends. All joints share one period, so a
 * recording loops cleanly.
 */
export function sweepValue(joint: CheckedJoint, phase: number): number {
  if (joint.type === "fixed") return 0;
  if (fullTurn(joint)) return ((phase / (2 * Math.PI)) * 360 % 360 + 360) % 360;
  const [lo, hi] = clearLimits(joint);
  return lo + (hi - lo) * (1 - Math.cos(phase)) / 2;
}

/** Phase at which sweepValue returns the current value, heading towards the upper end. */
export function sweepPhase(joint: CheckedJoint, value: number): number {
  if (fullTurn(joint)) return (clampJointValue(joint, value) / 360) * 2 * Math.PI;
  const [lo, hi] = clearLimits(joint);
  if (hi <= lo) return 0;
  return Math.acos(Math.min(1, Math.max(-1, 1 - (2 * (value - lo)) / (hi - lo))));
}

export function jointStep(joint: CheckedJoint): number {
  return joint.type === "slide" ? 0.001 : joint.type === "spin" ? 1 : 0.5;
}

/** Degrees for rotations, centimetres for slides. */
export function formatJointValue(joint: CheckedJoint, value: number): string {
  const shown = joint.type === "slide" ? value * 100 : value;
  return formatNumber(Math.abs(shown) < 0.05 ? 0 : shown, joint.type === "slide"
    ? { style: "unit", unit: "centimeter", minimumFractionDigits: 1, maximumFractionDigits: 1 }
    : { style: "unit", unit: "degree", unitDisplay: "narrow", minimumFractionDigits: 1, maximumFractionDigits: 1 });
}

/** Node names as three.js stores them (GLTFLoader sanitises node names). */
export const sanitizedPartName = (name: string) => THREE.PropertyBinding.sanitizeNodeName(name);

type RestState = {
  node: THREE.Object3D;
  position: THREE.Vector3; quaternion: THREE.Quaternion; scale: THREE.Vector3;
  world: THREE.Matrix4; parentInverse: THREE.Matrix4;
};

/**
 * Poses part nodes of a loaded glTF scene in the scene's own frame (glTF world), whatever the viewer does
 * to the scene root. Rest transforms are saved on first touch and restored bit for bit by reset().
 */
export function createJointPoser(root: THREE.Object3D) {
  const rest = new Map<string, RestState>();
  const findNode = (name: string) => {
    const wanted = new Set([name, sanitizedPartName(name)]);
    return root.children.find(c => wanted.has(c.name)) ?? root.getObjectByName(sanitizedPartName(name));
  };
  // Rest matrix relative to the scene root, from the saved local transforms up the chain.
  const relativeToRoot = (node: THREE.Object3D | null) => {
    const m = new THREE.Matrix4();
    for (let cur = node; cur && cur !== root; cur = cur.parent) {
      m.premultiply(new THREE.Matrix4().compose(cur.position, cur.quaternion, cur.scale));
    }
    return m;
  };
  const restore = (state: RestState) => {
    state.node.position.copy(state.position);
    state.node.quaternion.copy(state.quaternion);
    state.node.scale.copy(state.scale);
  };
  return {
    apply(joints: CheckedJoint[], values: JointValues) {
      const pose = solveJointPose(joints, values);
      // Capture every transform at rest, including nodes added after a parent moved.
      for (const [name, state] of rest) {
        restore(state);
        if (!pose.has(name)) rest.delete(name);
      }
      const sceneMotion = new Map<THREE.Object3D, THREE.Matrix4>();
      for (const [name, displacement] of pose) {
        let state = rest.get(name);
        if (!state) {
          const node = findNode(name);
          if (!node) continue;
          state = {
            node, position: node.position.clone(), quaternion: node.quaternion.clone(), scale: node.scale.clone(),
            world: relativeToRoot(node), parentInverse: relativeToRoot(node.parent).invert(),
          };
          rest.set(name, state);
        }
        sceneMotion.set(state.node, displacement);
      }
      for (const [name, state] of rest) {
        const displacement = pose.get(name)!;
        // A nested GLB already applies the nearest moving ancestor. A flat
        // preview has no such ancestor and receives the full displacement.
        let parent = state.node.parent;
        while (parent && parent !== root && !sceneMotion.has(parent)) parent = parent.parent;
        const inherited = parent && sceneMotion.get(parent);
        if (inherited ? displacement.equals(inherited) : isIdentity(displacement)) continue;
        const local = state.parentInverse.clone();
        if (inherited) local.multiply(inherited.clone().invert());
        local.multiply(displacement).multiply(state.world)
          .decompose(state.node.position, state.node.quaternion, state.node.scale);
      }
      root.updateMatrixWorld(true);
    },
    reset() {
      for (const state of rest.values()) restore(state);
      rest.clear();
      root.updateMatrixWorld(true);
    },
  };
}
export type JointPoser = ReturnType<typeof createJointPoser>;

const IDENTITY = new THREE.Matrix4();
const isIdentity = (m: THREE.Matrix4) => m.equals(IDENTITY);

/**
 * Translucent overlay on the given meshes that leaves their materials alone, so it stacks with selection
 * highlights and inspection modes. Overlays are flagged like the selection edges so picking skips them.
 */
export function tintMeshes(meshes: THREE.Mesh[], material: THREE.Material): () => void {
  const overlays = meshes.map(mesh => {
    const overlay = new THREE.Mesh(mesh.geometry, material);
    overlay.userData.__asHighlightOverlay = true;
    overlay.morphTargetInfluences = mesh.morphTargetInfluences;
    overlay.renderOrder = mesh.renderOrder + 2;
    overlay.raycast = () => {};
    mesh.add(overlay);
    return overlay;
  });
  return () => {for (const overlay of overlays) overlay.removeFromParent();};
}
