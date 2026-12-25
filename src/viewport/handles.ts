import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { stageColor, stageToken } from "../stageTokens";

export type GizmoAxis = "x" | "y" | "z" | "xz";

/** Arrows along the axes and a pad for the ground, to move what is selected. */
export function createMoveGizmo() {
  const root = new THREE.Group();
  root.visible = false;
  root.renderOrder = 12;

  const hitTargets: Array<{
    mesh: THREE.Object3D;
    axis: GizmoAxis;
    priority: number;
  }> = [];
  // Axis colours and the neutral plane handle come from the Darkroom tokens (--axis-*, --stage-joint).
  const hex = (name: string) => new THREE.Color(stageToken(name)).getHex();
  const axisX = hex("--axis-x"), axisY = hex("--axis-y"), axisZ = hex("--axis-z");
  const neutral = stageColor("--stage-joint").color.getHex();
  const visuals: Record<GizmoAxis, { mats: THREE.MeshBasicMaterial[]; base: number }> = {
    x: { mats: [], base: axisX },
    y: { mats: [], base: axisY },
    z: { mats: [], base: axisZ },
    xz: { mats: [], base: neutral },
  };

  const makeMat = (hex: number, opacity = 0.92) =>
    new THREE.MeshBasicMaterial({
      color: hex,
      transparent: true,
      opacity,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

  const makeHitMat = () =>
    new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      colorWrite: false,
      side: THREE.DoubleSide,
    });

  const buildAxis = (
    axis: "x" | "y" | "z",
    dir: THREE.Vector3,
    hex: number,
  ) => {
    const startOffset = 0.42;
    const length = 1.3;
    const mat = makeMat(hex, 0.92);
    visuals[axis].mats.push(mat);

    const holder = new THREE.Group();
    const quat = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      dir,
    );
    holder.quaternion.copy(quat);

    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.028, 0.028, length, 10),
      mat,
    );
    shaft.position.y = startOffset + length * 0.5;
    shaft.renderOrder = 12;

    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.28, 12), mat);
    cone.position.y = startOffset + length + 0.12;
    cone.renderOrder = 12;

    // Raycast-visible but pixel-invisible generous collider starting past the center XZ dead-zone
    const collider = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, length + 0.34, 8),
      makeHitMat(),
    );
    collider.position.y = startOffset + (length + 0.24) * 0.5;

    holder.add(shaft, cone, collider);
    root.add(holder);
    hitTargets.push(
      { mesh: collider, axis, priority: 2 },
      { mesh: shaft, axis, priority: 2 },
      { mesh: cone, axis, priority: 2 },
    );
  };

  buildAxis("x", new THREE.Vector3(1, 0, 0), axisX);
  buildAxis("y", new THREE.Vector3(0, 1, 0), axisY);
  buildAxis("z", new THREE.Vector3(0, 0, 1), axisZ);

  // Center XZ ground-plane drag pad + generous floor pick disc inside selection ring
  const padMat = makeMat(neutral, 0.18);
  visuals.xz.mats.push(padMat);
  const padBorderMat = makeMat(neutral, 0.7);
  visuals.xz.mats.push(padBorderMat);
  const pad = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.62), padMat);
  pad.rotation.x = -Math.PI / 2;
  pad.position.set(0.45, 0.05, 0.45);
  pad.renderOrder = 12;

  const padRing = new THREE.Mesh(
    new THREE.RingGeometry(0.28, 0.35, 32),
    padBorderMat,
  );
  padRing.rotation.x = -Math.PI / 2;
  padRing.position.set(0, 0.055, 0);
  padRing.renderOrder = 12;

  const centerHit = new THREE.Mesh(
    new THREE.CircleGeometry(0.42, 18),
    makeHitMat(),
  );
  centerHit.rotation.x = -Math.PI / 2;
  centerHit.position.set(0, 0.055, 0);

  const padHit = new THREE.Mesh(
    new THREE.CircleGeometry(1.78, 24),
    makeHitMat(),
  );
  padHit.rotation.x = -Math.PI / 2;
  padHit.position.set(0, 0.05, 0);
  root.add(pad, padRing, centerHit, padHit);
  hitTargets.push(
    { mesh: pad, axis: "xz", priority: 3 },
    { mesh: centerHit, axis: "xz", priority: 3 },
    { mesh: padHit, axis: "xz", priority: 1 },
  );

  let highlighted: GizmoAxis | null = null;
  /** True when that changes how it looks. */
  function setHighlight(axis: GizmoAxis | null) {
    if (highlighted === axis) return false;
    highlighted = axis;
    (Object.keys(visuals) as GizmoAxis[]).forEach((k) => {
      const entry = visuals[k];
      const active = k === axis;
      for (const m of entry.mats) {
        m.color.setHex(active ? neutral : entry.base);
        if (k === "xz" && m === padMat) m.opacity = active ? 0.4 : 0.18;
        else m.opacity = active ? 1.0 : 0.9;
      }
    });
    return true;
  }

  function dispose() {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => m.dispose());
      }
    });
  }

  return {
    root,
    setHighlight,
    /** The handle a ray meets; the pad in the middle wins over the arrows. */
    pick(raycaster: THREE.Raycaster): GizmoAxis | null {
      if (!root.visible) return null;
      root.updateMatrixWorld(true);
      let best: { axis: GizmoAxis; priority: number } | null = null;
      for (const { object } of raycaster.intersectObjects(hitTargets.map(({ mesh }) => mesh), false)) {
        const entry = hitTargets.find(({ mesh }) => mesh === object)!;
        if (!best || entry.priority > best.priority) best = entry;
      }
      return best?.axis ?? null;
    },
    dispose,
  };
}

/** Selected object on the stage (SPEC §4): a dashed amber ring on the ground over a soft amber fill.
    Unit radius, scaled to the selection's footprint. */
export function createSelectionRing() {
  const root = new THREE.Group();
  root.visible = false;
  const accent = new THREE.Color(stageToken("--accent"));
  const mat = (opacity: number) =>
    new THREE.MeshBasicMaterial({
      color: accent,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
    });
  const fill = new THREE.Mesh(new THREE.CircleGeometry(1, 64), mat(0.13));
  const dashes = 40;
  const parts = Array.from({ length: dashes }, (_, i) =>
    new THREE.RingGeometry(0.972, 1, 3, 1, (i / dashes) * Math.PI * 2, ((Math.PI * 2) / dashes) * 0.56),
  );
  const ring = new THREE.Mesh(mergeGeometries(parts), mat(0.95));
  for (const g of parts) g.dispose();
  fill.rotation.x = ring.rotation.x = -Math.PI / 2;
  fill.renderOrder = ring.renderOrder = 9;
  root.add(fill, ring);
  return {
    root,
    place(x: number, y: number, z: number, radius: number) {
      root.position.set(x, y + 0.02, z);
      root.scale.setScalar(radius);
      root.visible = true;
    },
    dispose() {
      for (const mesh of [fill, ring]) {
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    },
  };
}
