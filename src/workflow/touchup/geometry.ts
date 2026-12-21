import * as THREE from "three";
import type { EditParams } from "../types";

/** A part is one node of the model that owns geometry: a mesh, or the group of a mesh with several materials. */
export interface Part {
  name: string;
  node: THREE.Object3D;
  meshes: THREE.Mesh[];
  baseLocal: { p: THREE.Vector3; q: THREE.Quaternion; s: THREE.Vector3 };
  baseWorld: { p: THREE.Vector3; q: THREE.Quaternion };
}

export interface PartState {
  translate: [number, number, number];
  rotate: [number, number, number, number];
  scale: [number, number, number];
  mirrorCopy: boolean;
}

export const restState = (): PartState => ({ translate: [0, 0, 0], rotate: [0, 0, 0, 1], scale: [1, 1, 1], mirrorCopy: false });

export const stateOf = (params: EditParams | undefined): PartState => ({
  translate: params?.translate ?? [0, 0, 0],
  rotate: params?.rotate ?? [0, 0, 0, 1],
  scale: params?.scale ?? [1, 1, 1],
  mirrorCopy: Boolean(params?.mirrorCopy),
});

export const isRest = (s: PartState) =>
  s.translate.every((v) => Math.abs(v) < 1e-6) && s.scale.every((v) => Math.abs(v - 1) < 1e-6) &&
  Math.abs(Math.abs(s.rotate[3]) - 1) < 1e-7 && !s.mirrorCopy;

export function paramsOf(s: PartState): EditParams {
  const out: EditParams = {};
  if (s.translate.some((v) => Math.abs(v) > 1e-6)) out.translate = s.translate.map((v) => round(v)) as PartState["translate"];
  if (Math.abs(Math.abs(s.rotate[3]) - 1) > 1e-7) out.rotate = s.rotate.map((v) => round(v)) as PartState["rotate"];
  if (s.scale.some((v) => Math.abs(v - 1) > 1e-6)) out.scale = s.scale.map((v) => round(v)) as PartState["scale"];
  if (s.mirrorCopy) out.mirrorCopy = true;
  return out;
}

const round = (v: number) => Math.round(v * 1e6) / 1e6;

/** Writes the part's local transform: translation in the model frame, rotation about its own origin, scale as a multiplier. */
export function applyState(part: Part, s: PartState) {
  const parent = part.node.parent;
  parent?.updateWorldMatrix(true, false);
  const worldPos = part.baseWorld.p.clone().add(new THREE.Vector3(...s.translate));
  const dq = new THREE.Quaternion(...s.rotate).normalize();
  const worldQ = dq.multiply(part.baseWorld.q);
  if (parent) {
    part.node.position.copy(parent.worldToLocal(worldPos));
    const pq = parent.getWorldQuaternion(new THREE.Quaternion());
    part.node.quaternion.copy(pq.invert().multiply(worldQ));
  } else {
    part.node.position.copy(worldPos);
    part.node.quaternion.copy(worldQ);
  }
  part.node.scale.copy(part.baseLocal.s).multiply(new THREE.Vector3(...s.scale));
  part.node.updateMatrixWorld(true);
}

export function readState(part: Part): PartState {
  part.node.updateWorldMatrix(true, false);
  const p = new THREE.Vector3();
  const q = new THREE.Quaternion();
  part.node.matrixWorld.decompose(p, q, new THREE.Vector3());
  const dq = q.clone().multiply(part.baseWorld.q.clone().invert());
  const sc = part.node.scale.clone().divide(part.baseLocal.s);
  return { translate: p.sub(part.baseWorld.p).toArray() as PartState["translate"], rotate: dq.toArray() as PartState["rotate"], scale: sc.toArray() as PartState["scale"], mirrorCopy: false };
}

/* ---------- contacts: floating and intersecting parts, and moving a part onto the nearest surface ---------- */

interface WorldMesh { box: THREE.Box3; tris: Float32Array; key: string }
const cache = new WeakMap<THREE.Mesh, WorldMesh>();

function worldMesh(mesh: THREE.Mesh): WorldMesh {
  mesh.updateWorldMatrix(true, false);
  const key = mesh.matrixWorld.elements.join(",");
  const hit = cache.get(mesh);
  if (hit && hit.key === key) return hit;
  const pos = mesh.geometry.getAttribute("position");
  const index = mesh.geometry.getIndex();
  const count = index ? index.count : pos.count;
  const tris = new Float32Array(Math.floor(count / 3) * 9);
  const v = new THREE.Vector3();
  const box = new THREE.Box3();
  for (let i = 0; i + 2 < count; i += 3) {
    for (let k = 0; k < 3; k++) {
      v.fromBufferAttribute(pos, index ? index.getX(i + k) : i + k).applyMatrix4(mesh.matrixWorld);
      tris[(i / 3) * 9 + k * 3] = v.x; tris[(i / 3) * 9 + k * 3 + 1] = v.y; tris[(i / 3) * 9 + k * 3 + 2] = v.z;
      box.expandByPoint(v);
    }
  }
  const made = { box, tris, key };
  cache.set(mesh, made);
  return made;
}

const ray = new THREE.Ray();
const ta = new THREE.Vector3();
const tb = new THREE.Vector3();
const tc = new THREE.Vector3();
const hitPoint = new THREE.Vector3();

/** Distance to the nearest surface of any of the meshes along a ray, both faces counted, or Infinity. */
function rayDistance(origin: THREE.Vector3, dir: THREE.Vector3, meshes: THREE.Mesh[], maxHits = false): number | number[] {
  ray.set(origin, dir);
  let best = Infinity;
  const hits: number[] = [];
  for (const m of meshes) {
    const w = worldMesh(m);
    if (!ray.intersectsBox(w.box)) continue;
    for (let i = 0; i < w.tris.length; i += 9) {
      ta.set(w.tris[i], w.tris[i + 1], w.tris[i + 2]);
      tb.set(w.tris[i + 3], w.tris[i + 4], w.tris[i + 5]);
      tc.set(w.tris[i + 6], w.tris[i + 7], w.tris[i + 8]);
      if (!ray.intersectTriangle(ta, tb, tc, false, hitPoint)) continue;
      const d = hitPoint.distanceTo(origin);
      if (maxHits) hits.push(d);
      else if (d < best) best = d;
    }
  }
  return maxHits ? hits : best;
}

function samples(part: Part, n: number): THREE.Vector3[] {
  const all: THREE.Vector3[] = [];
  for (const m of part.meshes) {
    const w = worldMesh(m);
    for (let i = 0; i < w.tris.length; i += 3) all.push(new THREE.Vector3(w.tris[i], w.tris[i + 1], w.tris[i + 2]));
  }
  if (all.length <= n) return all;
  const step = all.length / n;
  return Array.from({ length: n }, (_, i) => all[Math.floor(i * step)]);
}

function boxOf(part: Part): THREE.Box3 {
  const b = new THREE.Box3();
  for (const m of part.meshes) b.union(worldMesh(m).box);
  return b;
}

export const sizeOf = (parts: Part[]): number => {
  const b = new THREE.Box3();
  for (const p of parts) b.union(boxOf(p));
  return b.isEmpty() ? 1 : b.getSize(new THREE.Vector3()).length();
};

const TILT = new THREE.Vector3(0.577, 0.351, 0.738).normalize();

/** True when the point lies inside the closed surface of the meshes (odd number of crossings along a tilted ray). */
function inside(point: THREE.Vector3, meshes: THREE.Mesh[]): boolean {
  const hits = rayDistance(point, TILT, meshes, true) as number[];
  const distinct = hits.filter((d, i) => hits.findIndex((e) => Math.abs(e - d) < 1e-6) === i);
  return distinct.length % 2 === 1;
}

export interface Contacts { floating: string[]; intersecting: string[] }

/**
 * Parts that touch nothing (gap larger than a small fraction of the model) and parts that sink into another one.
 * Sampled, so it is cheap enough to run while a part is being dragged.
 */
export function analyze(parts: Part[], samplesPerPart = 40): Contacts {
  const diag = sizeOf(parts);
  const eps = diag * 0.004;
  const floating: string[] = [];
  const intersecting: string[] = [];
  if (parts.length < 2) return { floating, intersecting };
  const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]].map((d) => new THREE.Vector3(...d));
  const pts = new Map(parts.map((p) => [p, samples(p, samplesPerPart)]));
  const boxes = new Map(parts.map((p) => [p, boxOf(p)]));
  /** Smallest gap from the samples of `a` to the surface of `b` along the six axes. */
  const gap = (a: Part, b: Part) => {
    let best = Infinity;
    for (const p of pts.get(a)!) for (const d of dirs) best = Math.min(best, rayDistance(p, d, b.meshes) as number);
    return best;
  };
  const sinks = (a: Part, b: Part) => {
    const centre = boxes.get(a)!.getCenter(new THREE.Vector3());
    return pts.get(a)!.some((p) => inside(p.clone().lerp(centre, 0.02 + eps / Math.max(p.distanceTo(centre), 1e-6)), b.meshes));
  };
  const touching = new Set<Part>();
  const sunk = new Set<Part>();
  for (let i = 0; i < parts.length; i++) {
    for (let j = i + 1; j < parts.length; j++) {
      const a = parts[i], b = parts[j];
      if (!boxes.get(a)!.clone().expandByScalar(Math.max(eps, diag * 0.5)).intersectsBox(boxes.get(b)!)) continue;
      const near = boxes.get(a)!.clone().expandByScalar(eps).intersectsBox(boxes.get(b)!);
      if (near && sinks(a, b)) sunk.add(a);
      if (near && sinks(b, a)) sunk.add(b);
      if ((near && (sunk.has(a) || sunk.has(b))) || gap(a, b) <= eps || gap(b, a) <= eps) { touching.add(a); touching.add(b); }
    }
  }
  for (const p of parts) {
    if (sunk.has(p)) intersecting.push(p.name);
    else if (!touching.has(p)) floating.push(p.name);
  }
  return { floating, intersecting };
}

/**
 * The shortest straight move that makes the part touch another one: tried along the world axes and the part's own axes.
 * Returns the model-space shift, or null when the part already touches or nothing lies in any direction.
 */
export function snapToNearest(parts: Part[], name: string): THREE.Vector3 | null {
  const part = parts.find((p) => p.name === name);
  if (!part) return null;
  const others = parts.filter((p) => p !== part).flatMap((p) => p.meshes);
  if (!others.length) return null;
  const q = part.node.getWorldQuaternion(new THREE.Quaternion());
  const dirs: THREE.Vector3[] = [];
  for (const d of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
    for (const v of [new THREE.Vector3(...d), new THREE.Vector3(...d).applyQuaternion(q)]) {
      if (!dirs.some((e) => e.dot(v) > 0.999)) dirs.push(v);
    }
  }
  const pts = samples(part, 120);
  const eps = sizeOf(parts) * 0.0005;
  let best: { dist: number; dir: THREE.Vector3 } | null = null;
  for (const d of dirs) {
    let gap = Infinity;
    for (const p of pts) {
      const dist = rayDistance(p, d, others) as number;
      if (dist < gap) gap = dist;
    }
    if (best === null || gap < best.dist) best = { dist: gap, dir: d };
  }
  if (!best || !Number.isFinite(best.dist) || best.dist <= eps) return null;
  return best.dir.clone().multiplyScalar(best.dist);
}

/** Closest-to-upright turn: the nearest multiple of 15 degrees on each axis, so a slightly crooked part sits straight. */
export function uprightRotation(current: THREE.Quaternion, base: THREE.Quaternion): THREE.Quaternion {
  const world = current.clone();
  const e = new THREE.Euler().setFromQuaternion(world, "YXZ");
  const step = THREE.MathUtils.degToRad(15);
  e.x = Math.round(e.x / step) * step;
  e.y = Math.round(e.y / step) * step;
  e.z = Math.round(e.z / step) * step;
  return new THREE.Quaternion().setFromEuler(e).multiply(base.clone().invert());
}
