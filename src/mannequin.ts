import * as THREE from "three";

export type MannequinMode = "none" | "female" | "male";

type JointSlot =
  | "hips"
  | "spine"
  | "chest"
  | "neck"
  | "head"
  | "left_shoulder"
  | "right_shoulder"
  | "left_upper_arm"
  | "right_upper_arm"
  | "left_lower_arm"
  | "right_lower_arm"
  | "left_hand"
  | "right_hand"
  | "left_upper_leg"
  | "right_upper_leg"
  | "left_lower_leg"
  | "right_lower_leg"
  | "left_foot"
  | "right_foot";

function classifyJoint(rawName: string): JointSlot | null {
  const n = rawName.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (!n) return null;
  const isLeft =
    n.startsWith("left") ||
    (n.startsWith("l") && /(arm|leg|hand|foot|shoulder|thigh|shin|calf|forearm|upleg)/.test(n)) ||
    n.endsWith("l");
  const isRight =
    !isLeft &&
    (n.startsWith("right") ||
      (n.startsWith("r") && /(arm|leg|hand|foot|shoulder|thigh|shin|calf|forearm|upleg)/.test(n)) ||
      n.endsWith("r"));

  if (/^(hips|pelvis|hip|mixamorig.*hips)$/.test(n) || n.endsWith("hips") || n === "pelvis") return "hips";
  if (n.endsWith("spine2") || n.endsWith("upperchest") || n.endsWith("chest")) return "chest";
  if (n.endsWith("spine1") || n.endsWith("spine")) return "spine";
  if (n.endsWith("neck") || n.endsWith("neck1")) return "neck";
  if (n.endsWith("head")) return "head";

  if (isLeft) {
    if (n.includes("shoulder") || n.includes("clavicle")) return "left_shoulder";
    if (n.includes("forearm") || n.includes("lowerarm") || n.includes("elbow")) return "left_lower_arm";
    if (n.includes("upperarm") || n.includes("uparm") || n.endsWith("arm") || n.endsWith("arml")) return "left_upper_arm";
    if (n.includes("hand") || n.includes("wrist")) return "left_hand";
    if (n.includes("upleg") || n.includes("upperleg") || n.includes("thigh")) return "left_upper_leg";
    if (n.includes("lowerleg") || n.includes("shin") || n.includes("calf") || n.endsWith("leg") || n.endsWith("legl")) return "left_lower_leg";
    if (n.includes("foot") || n.includes("ankle")) return "left_foot";
  }
  if (isRight) {
    if (n.includes("shoulder") || n.includes("clavicle")) return "right_shoulder";
    if (n.includes("forearm") || n.includes("lowerarm") || n.includes("elbow")) return "right_lower_arm";
    if (n.includes("upperarm") || n.includes("uparm") || n.endsWith("arm") || n.endsWith("armr")) return "right_upper_arm";
    if (n.includes("hand") || n.includes("wrist")) return "right_hand";
    if (n.includes("upleg") || n.includes("upperleg") || n.includes("thigh")) return "right_upper_leg";
    if (n.includes("lowerleg") || n.includes("shin") || n.includes("calf") || n.endsWith("leg") || n.endsWith("legr")) return "right_lower_leg";
    if (n.includes("foot") || n.includes("ankle")) return "right_foot";
  }
  return null;
}

const UP = new THREE.Vector3(0, 1, 0);

/**
 * Attach a sculptural studio-clay Male or Female humanoid mannequin directly onto
 * the skeleton hierarchy of a loaded glTF motion asset, silencing any raw/debug meshes
 * WITHOUT toggling node.visible (because pure motion_clip joints can themselves be Mesh nodes!).
 */
export function attachMannequin(root: THREE.Object3D, mode: "female" | "male"): () => void {
  const maskedMeshes: Array<{
    obj: THREE.Mesh;
    material: THREE.Material | THREE.Material[];
    castShadow: boolean;
    receiveShadow: boolean;
  }> = [];
  const added: THREE.Object3D[] = [];
  const geometries: THREE.BufferGeometry[] = [];
  const materials: THREE.Material[] = [];

  root.updateWorldMatrix(true, true);

  // Collect humanoid joints (works for THREE.Bone, THREE.Group, AND Mesh-joint hierarchies!).
  const bySlot = new Map<JointSlot, THREE.Object3D>();
  root.traverse((obj) => {
    if (!obj.name || obj.userData?.__asMannequin) return;
    const slot = classifyJoint(obj.name);
    if (!slot) return;
    const existing = bySlot.get(slot);
    if (!existing || (obj instanceof THREE.Bone && !(existing instanceof THREE.Bone))) {
      bySlot.set(slot, obj);
    }
  });

  if (bySlot.size < 4) {
    return () => {};
  }

  // Silence original meshes by swapping material to an invisible material while preserving node.visible = true
  // so child joints and attached mannequin geometry remain 100% visible and animated!
  const invisibleMat = new THREE.MeshBasicMaterial({ visible: false });
  materials.push(invisibleMat);
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh && !obj.userData?.__asMannequin) {
      maskedMeshes.push({
        obj,
        material: obj.material,
        castShadow: obj.castShadow,
        receiveShadow: obj.receiveShadow,
      });
      obj.material = invisibleMat;
      obj.castShadow = false;
      obj.receiveShadow = false;
    }
  });

  // Estimate skeleton height to scale anatomical proportions automatically.
  const wPos = new THREE.Vector3();
  let minY = Infinity;
  let maxY = -Infinity;
  for (const node of bySlot.values()) {
    node.getWorldPosition(wPos);
    if (wPos.y < minY) minY = wPos.y;
    if (wPos.y > maxY) maxY = wPos.y;
  }
  const rawSpan = Math.max(0.2, maxY - minY);
  const estHeight = rawSpan / 0.82;
  const u = estHeight / 1.72;

  const isFemale = mode === "female";
  const bodyMat = new THREE.MeshStandardMaterial({
    color: isFemale ? 0xf2ede8 : 0xe0e7ee,
    roughness: 0.42,
    metalness: 0.05,
  });
  const jointMat = new THREE.MeshStandardMaterial({
    color: isFemale ? 0x3b4955 : 0x2b3844,
    roughness: 0.46,
    metalness: 0.18,
  });
  materials.push(bodyMat, jointMat);

  function addMesh(parent: THREE.Object3D, geo: THREE.BufferGeometry, mat: THREE.Material): THREE.Mesh {
    geometries.push(geo);
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    mesh.userData.__asMannequin = true;
    parent.add(mesh);
    added.push(mesh);
    return mesh;
  }

  function localOffsetTo(parent: THREE.Object3D, target: THREE.Object3D): THREE.Vector3 {
    const pWorld = new THREE.Vector3();
    const tWorld = new THREE.Vector3();
    parent.getWorldPosition(pWorld);
    target.getWorldPosition(tWorld);
    const invParent = new THREE.Matrix4().copy(parent.matrixWorld).invert();
    return tWorld.applyMatrix4(invParent);
  }

  function addJointBall(slot: JointSlot, radius: number) {
    const node = bySlot.get(slot);
    if (!node) return;
    const geo = new THREE.SphereGeometry(radius * u, 16, 12);
    addMesh(node, geo, jointMat);
  }

  function addLimbSegment(
    fromSlot: JointSlot,
    toSlot: JointSlot,
    rTop: number,
    rBot: number,
    scaleZ = 1.0,
  ) {
    const parent = bySlot.get(fromSlot);
    const child = bySlot.get(toSlot);
    if (!parent || !child) return;
    const vec = localOffsetTo(parent, child);
    const len = vec.length();
    if (len < 1e-4) return;
    const geo = new THREE.CylinderGeometry(rBot * u, rTop * u, len * 0.94, 18, 1, false);
    geo.scale(1, 1, scaleZ);
    const mesh = addMesh(parent, geo, bodyMat);
    mesh.position.copy(vec).multiplyScalar(0.5);
    mesh.quaternion.setFromUnitVectors(UP, vec.clone().normalize());
  }

  const wShoulder = isFemale ? 0.86 : 1.18;
  const wWaist = isFemale ? 0.78 : 1.05;
  const wHip = isFemale ? 1.12 : 0.98;
  const wLimb = isFemale ? 0.85 : 1.08;

  // 1. Pelvis / Hips
  const hips = bySlot.get("hips");
  const spine = bySlot.get("spine");
  if (hips) {
    const pelvisGeo = new THREE.SphereGeometry(0.115 * u, 20, 16);
    pelvisGeo.scale(1.18 * wHip, 0.78, 0.84);
    const pelvis = addMesh(hips, pelvisGeo, bodyMat);
    pelvis.position.set(0, -0.01 * u, 0);
  }

  // 2. Lower torso / waist
  if (hips && spine) {
    addLimbSegment("hips", "spine", 0.102 * wHip, 0.088 * wWaist, 0.76);
  }
  if (spine && bySlot.get("chest")) {
    addLimbSegment("spine", "chest", 0.090 * wWaist, 0.112 * wShoulder, 0.74);
  }

  // 3. Upper torso / ribcage
  const chest = bySlot.get("chest") ?? spine;
  const neck = bySlot.get("neck");
  if (chest) {
    const chestVec = neck ? localOffsetTo(chest, neck) : new THREE.Vector3(0, 0.22 * u, 0);
    const chestLen = Math.max(0.14 * u, chestVec.length());
    const torsoGeo = new THREE.SphereGeometry(0.125 * u, 22, 16);
    torsoGeo.scale(1.18 * wShoulder, (chestLen / (0.20 * u)) * 0.88, isFemale ? 0.78 : 0.86);
    const torso = addMesh(chest, torsoGeo, bodyMat);
    torso.position.copy(chestVec).multiplyScalar(0.50);
    torso.quaternion.setFromUnitVectors(UP, chestVec.clone().normalize());

    if (isFemale) {
      for (const sx of [-1, 1]) {
        const bustGeo = new THREE.SphereGeometry(0.056 * u, 16, 12);
        bustGeo.scale(1.0, 0.94, 0.88);
        const bust = addMesh(chest, bustGeo, bodyMat);
        bust.position.set(sx * 0.056 * u, chestLen * 0.42, 0.068 * u);
      }
    }
  }

  // 4. Neck & sculpted head with front visor strip for clear facing direction
  if (neck && bySlot.get("head")) {
    addLimbSegment("neck", "head", 0.044 * wLimb, 0.040 * wLimb, 0.95);
  }
  const head = bySlot.get("head");
  if (head) {
    const headGeo = new THREE.SphereGeometry(0.095 * u, 20, 16);
    headGeo.scale(isFemale ? 0.88 : 0.96, 1.18, 0.98);
    const hMesh = addMesh(head, headGeo, bodyMat);
    hMesh.position.set(0, 0.095 * u, 0.01 * u);
    const visorGeo = new THREE.BoxGeometry(0.11 * u, 0.022 * u, 0.02 * u);
    const visor = addMesh(head, visorGeo, jointMat);
    visor.position.set(0, 0.105 * u, 0.088 * u);
  }

  // 5. Shoulders, arms, forearms, hands
  for (const side of ["left", "right"] as const) {
    const sh: JointSlot = `${side}_shoulder`;
    const ua: JointSlot = `${side}_upper_arm`;
    const la: JointSlot = `${side}_lower_arm`;
    const ha: JointSlot = `${side}_hand`;
    if (bySlot.get(sh)) {
      addLimbSegment(sh, ua, 0.046 * wShoulder, 0.042 * wLimb, 0.88);
    } else if (chest) {
      addLimbSegment(bySlot.get("chest") ? "chest" : "spine", ua, 0.048 * wShoulder, 0.042 * wLimb, 0.85);
    }
    addJointBall(ua, 0.044 * wLimb);
    addLimbSegment(ua, la, 0.046 * wLimb, 0.036 * wLimb, 0.95);
    addJointBall(la, 0.036 * wLimb);
    addLimbSegment(la, ha, 0.036 * wLimb, 0.026 * wLimb, 0.92);
    addJointBall(ha, 0.026 * wLimb);
    const handNode = bySlot.get(ha);
    if (handNode) {
      // Orient hand naturally along the forearm-to-hand direction!
      const laNode = bySlot.get(la);
      const handDir = laNode
        ? localOffsetTo(handNode, laNode).negate().normalize()
        : new THREE.Vector3(0, -1, 0);
      if (handDir.lengthSq() < 0.01) handDir.set(0, -1, 0);
      const palmGeo = new THREE.BoxGeometry(0.054 * wLimb * u, 0.095 * wLimb * u, 0.022 * u);
      const palm = addMesh(handNode, palmGeo, bodyMat);
      palm.position.copy(handDir).multiplyScalar(0.052 * u);
      palm.quaternion.setFromUnitVectors(UP, handDir);
    }
  }

  // 6. Thighs, calves, feet
  for (const side of ["left", "right"] as const) {
    const ul: JointSlot = `${side}_upper_leg`;
    const ll: JointSlot = `${side}_lower_leg`;
    const ft: JointSlot = `${side}_foot`;
    addJointBall(ul, 0.056 * wHip);
    addLimbSegment(ul, ll, 0.072 * wHip, 0.048 * wLimb, 1.0);
    addJointBall(ll, 0.048 * wLimb);
    addLimbSegment(ll, ft, 0.050 * wLimb, 0.034 * wLimb, 1.0);
    addJointBall(ft, 0.034 * wLimb);
    const footNode = bySlot.get(ft);
    if (footNode) {
      const shoeGeo = new THREE.BoxGeometry(0.074 * wLimb * u, 0.042 * u, 0.195 * u);
      const shoe = addMesh(footNode, shoeGeo, bodyMat);
      shoe.position.set(0, -0.028 * u, 0.055 * u);
    }
  }

  return () => {
    for (const obj of added) obj.removeFromParent();
    for (const g of geometries) g.dispose();
    for (const m of materials) m.dispose();
    for (const m of maskedMeshes) {
      m.obj.material = m.material;
      m.obj.castShadow = m.castShadow;
      m.obj.receiveShadow = m.receiveShadow;
    }
  };
}
