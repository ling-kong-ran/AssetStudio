import * as THREE from "three";
import { TransformHandle } from "./transformHandle";
import type { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { t } from "./i18n";

export type GizmoTransformMode = "translate" | "rotate";

export interface PoseBoneOverride {
  bone: string;
  canonical: string;
  rotation: [number, number, number, number];
  translation?: [number, number, number];
}

export interface MotionAnalysisTrajectories {
  com?: Array<[number, number, number]>;
  hips?: Array<[number, number, number]>;
  left_hand?: Array<[number, number, number]>;
  right_hand?: Array<[number, number, number]>;
  left_foot?: Array<[number, number, number]>;
  right_foot?: Array<[number, number, number]>;
}

export interface PoseGizmoOptions {
  enabled: boolean;
  transformMode: GizmoTransformMode;
  lockLeftFoot: boolean;
  lockRightFoot: boolean;
  showCom: boolean;
  showTrajectories: boolean;
  showGhosting: boolean;
  hideHandlesWhilePlaying?: boolean;
  trajectories?: MotionAnalysisTrajectories | null;
  boneMap?: Record<string, string> | null;
}

type CanonicalSlot =
  | "hips"
  | "spine"
  | "chest"
  | "neck"
  | "head"
  | "left_upper_arm"
  | "left_lower_arm"
  | "left_hand"
  | "right_upper_arm"
  | "right_lower_arm"
  | "right_hand"
  | "left_upper_leg"
  | "left_lower_leg"
  | "left_foot"
  | "right_upper_leg"
  | "right_lower_leg"
  | "right_foot";

const HANDLE_SPECS: Array<{ slot: CanonicalSlot; label: string; color: number; radius: number }> = [
  { slot: "hips", get label() { return t("骨盆"); }, color: 0xe8930c, radius: 0.044 },
  { slot: "chest", get label() { return t("胸腔"); }, color: 0x0a7cff, radius: 0.036 },
  { slot: "head", get label() { return t("头部"); }, color: 0x0e9fb8, radius: 0.034 },
  { slot: "left_hand", get label() { return t("左手"); }, color: 0x1fa055, radius: 0.036 },
  { slot: "right_hand", get label() { return t("右手"); }, color: 0xe0365a, radius: 0.036 },
  { slot: "left_foot", get label() { return t("左脚"); }, color: 0x14937a, radius: 0.038 },
  { slot: "right_foot", get label() { return t("右脚"); }, color: 0xc8285a, radius: 0.038 },
];

function classifyBone(rawName: string): CanonicalSlot | null {
  const tail = rawName.split(/[:|/]/).pop() ?? rawName;
  const cleaned = tail
    .toLowerCase()
    .replace(/^(mixamorig\d*|valvebiped|j_bip|bip\d+|cc_base|character\d*)[_\-.\s]*/i, "")
    .replace(/^(def|rig|sk|chr|avatar|vrm|humanoid)[_\-.\s]+/i, "");
  const n = cleaned.replace(/[^a-z0-9]/g, "");
  if (!n) return null;
  // Ignore fingers, toes, metacarpals, twist/helper bones so they never hijack wrists/ankles
  if (/(thumb|index|middle|ring|pinky|little|finger|toe|twist|roll|helper|ik|pole|target|end|nub)/.test(n)) {
    return null;
  }
  if (n.includes("palm") && !n.includes("hand")) return null;

  const isLeft =
    n.startsWith("left") ||
    n.includes("left") ||
    /(^l)(arm|leg|hand|foot|thigh|shin|calf|forearm|upleg|upperarm|lowerarm|upperleg|lowerleg)/.test(n) ||
    /[_\-.]l$/.test(cleaned) ||
    (n.endsWith("l") && /(arm|leg|hand|foot|thigh|shin|calf|forearm|upleg)/.test(n.slice(0, -1)));
  const isRight =
    !isLeft &&
    (n.startsWith("right") ||
      n.includes("right") ||
      /(^r)(arm|leg|hand|foot|thigh|shin|calf|forearm|upleg|upperarm|lowerarm|upperleg|lowerleg)/.test(n) ||
      /[_\-.]r$/.test(cleaned) ||
      (n.endsWith("r") && /(arm|leg|hand|foot|thigh|shin|calf|forearm|upleg)/.test(n.slice(0, -1))));

  if (/^(hips|pelvis|hip)$/.test(n) || n.endsWith("hips") || n.endsWith("pelvis")) return "hips";
  if (n.endsWith("spine2") || n.endsWith("upperchest") || n.endsWith("chest")) return "chest";
  if (n.endsWith("spine1") || n.endsWith("spine")) return "spine";
  if (n.endsWith("neck") || n.endsWith("neck1")) return "neck";
  if (n.endsWith("head")) return "head";

  if (isLeft) {
    if (n.includes("forearm") || n.includes("lowerarm") || n.includes("elbow")) return "left_lower_arm";
    if (n.includes("upperarm") || n.includes("uparm") || n.endsWith("arm") || n.endsWith("arml")) return "left_upper_arm";
    if (n.includes("hand") || n.includes("wrist")) return "left_hand";
    if (n.includes("upleg") || n.includes("upperleg") || n.includes("thigh")) return "left_upper_leg";
    if (n.includes("lowerleg") || n.includes("shin") || n.includes("calf") || n.endsWith("leg") || n.endsWith("legl")) return "left_lower_leg";
    if (n.includes("foot") || n.includes("ankle")) return "left_foot";
  }
  if (isRight) {
    if (n.includes("forearm") || n.includes("lowerarm") || n.includes("elbow")) return "right_lower_arm";
    if (n.includes("upperarm") || n.includes("uparm") || n.endsWith("arm") || n.endsWith("armr")) return "right_upper_arm";
    if (n.includes("hand") || n.includes("wrist")) return "right_hand";
    if (n.includes("upleg") || n.includes("upperleg") || n.includes("thigh")) return "right_upper_leg";
    if (n.includes("lowerleg") || n.includes("shin") || n.includes("calf") || n.endsWith("leg") || n.endsWith("legr")) return "right_lower_leg";
    if (n.includes("foot") || n.includes("ankle")) return "right_foot";
  }
  return null;
}

/** Rotate a bone in world space by `worldDeltaQuat` around its own origin. */
function applyWorldDeltaRotation(bone: THREE.Object3D, worldDeltaQuat: THREE.Quaternion) {
  const parentWorldQ = new THREE.Quaternion();
  if (bone.parent) bone.parent.getWorldQuaternion(parentWorldQ);
  const currentWorldQ = new THREE.Quaternion();
  bone.getWorldQuaternion(currentWorldQ);
  const desiredWorldQ = worldDeltaQuat.clone().multiply(currentWorldQ).normalize();
  const nextLocalQ = parentWorldQ.invert().multiply(desiredWorldQ).normalize();
  bone.quaternion.copy(nextLocalQ);
  bone.updateWorldMatrix(true, true);
}

/**
 * Analytical 2-Bone IK solver directly operating on Three.js Object3D / Bone chains.
 * Keeps upper->mid and mid->end lengths exact while aligning the bend plane with `poleDirWorld`.
 */
function solveTwoBoneIK(
  upper: THREE.Object3D,
  mid: THREE.Object3D,
  end: THREE.Object3D,
  targetWorld: THREE.Vector3,
  poleDirWorld: THREE.Vector3,
) {
  upper.updateWorldMatrix(true, true);
  const pA = new THREE.Vector3();
  const pB = new THREE.Vector3();
  const pC = new THREE.Vector3();
  upper.getWorldPosition(pA);
  mid.getWorldPosition(pB);
  end.getWorldPosition(pC);

  const ab = pB.clone().sub(pA);
  const bc = pC.clone().sub(pB);
  const l1 = ab.length();
  const l2 = bc.length();
  if (l1 < 1e-4 || l2 < 1e-4) return;

  const at = targetWorld.clone().sub(pA);
  const maxReach = (l1 + l2) * 0.995;
  const minReach = Math.abs(l1 - l2) + 0.015;
  const dist = THREE.MathUtils.clamp(at.length(), minReach, maxReach);
  const dir = at.lengthSq() > 1e-8 ? at.clone().normalize() : ab.clone().normalize();

  // Law of cosines for upper bend angle
  const cosAngleA = THREE.MathUtils.clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1);
  const angleA = Math.acos(cosAngleA);

  // Build orthogonal bend direction in the plane defined by `dir` and `poleDirWorld`
  const poleProj = poleDirWorld.clone().addScaledVector(dir, -poleDirWorld.dot(dir));
  if (poleProj.lengthSq() < 1e-6) {
    poleProj.set(0, 0, 1).addScaledVector(dir, -dir.z);
    if (poleProj.lengthSq() < 1e-6) poleProj.set(1, 0, 0);
  }
  poleProj.normalize();

  const desiredMid = pA
    .clone()
    .addScaledVector(dir, Math.cos(angleA) * l1)
    .addScaledVector(poleProj, Math.sin(angleA) * l1);

  // 1. Rotate upper bone so ab aligns with (desiredMid - pA)
  const desiredAB = desiredMid.clone().sub(pA).normalize();
  const qUpperDelta = new THREE.Quaternion().setFromUnitVectors(ab.clone().normalize(), desiredAB);
  applyWorldDeltaRotation(upper, qUpperDelta);

  // 2. Recompute mid & end after upper rotation, then rotate mid bone so bc aligns with (target - mid)
  mid.getWorldPosition(pB);
  end.getWorldPosition(pC);
  const curBC = pC.clone().sub(pB);
  const clampedTarget = pA.clone().addScaledVector(dir, dist);
  const desiredBC = clampedTarget.clone().sub(pB);
  if (curBC.lengthSq() > 1e-8 && desiredBC.lengthSq() > 1e-8) {
    const qMidDelta = new THREE.Quaternion().setFromUnitVectors(curBC.normalize(), desiredBC.normalize());
    applyWorldDeltaRotation(mid, qMidDelta);
  }
}

export class PoseRigController {
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly orbit: OrbitControls;
  private readonly onInvalidate: () => void;
  private readonly onSelectBone?: (info: { bone: string; canonical: string; label: string } | null) => void;
  private readonly onPoseCommit?: (overrides: PoseBoneOverride[]) => void;

  private root: THREE.Object3D | null = null;
  private bones = new Map<CanonicalSlot, THREE.Object3D>();
  private handlesGroup = new THREE.Group();
  private handleMeshes = new Map<CanonicalSlot, THREE.Mesh>();
  private handleToSlot = new Map<THREE.Object3D, CanonicalSlot>();
  private selectedSlot: CanonicalSlot | null = null;
  private hoveredSlot: CanonicalSlot | null = null;
  private isPlayingNow = false;

  private handle: TransformHandle;
  private proxy: THREE.Object3D;

  private comGroup = new THREE.Group();
  private comSphere: THREE.Mesh;
  private comPlumbLine: THREE.Line;
  private comGroundDisc: THREE.Mesh;
  private supportPolyLine: THREE.LineLoop;

  private trajGroup = new THREE.Group();
  private ghostGroup = new THREE.Group();

  private options: PoseGizmoOptions = {
    enabled: false,
    transformMode: "translate",
    lockLeftFoot: true,
    lockRightFoot: true,
    // Overlays are opt-in: viewers that never configure the pose rig (e.g. Model Studio) stay clean.
    showCom: false,
    showTrajectories: false,
    showGhosting: false,
  };

  private dragging = false;
  private dragStartProxyPos = new THREE.Vector3();
  private dragStartProxyQuat = new THREE.Quaternion();
  private dragStartBoneLocalQuat = new THREE.Quaternion();
  private dragStartHipsLocalPos = new THREE.Vector3();
  private pinnedLeftFootWorld = new THREE.Vector3();
  private pinnedRightFootWorld = new THREE.Vector3();
  private floorY = 0;
  private charScale = 1.0;
  private sampledTrajClip: THREE.AnimationClip | null = null;
  private activeOverrides = new Map<CanonicalSlot, PoseBoneOverride>();

  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private pointerDownPos = { x: 0, y: 0 };

  constructor(params: {
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    domElement: HTMLElement;
    orbit: OrbitControls;
    onInvalidate: () => void;
    onSelectBone?: (info: { bone: string; canonical: string; label: string } | null) => void;
    onPoseCommit?: (overrides: PoseBoneOverride[]) => void;
  }) {
    this.scene = params.scene;
    this.camera = params.camera;
    this.domElement = params.domElement;
    this.orbit = params.orbit;
    this.onInvalidate = params.onInvalidate;
    this.onSelectBone = params.onSelectBone;
    this.onPoseCommit = params.onPoseCommit;

    this.handlesGroup.name = "__as_pose_handles";
    this.handlesGroup.visible = false;
    this.scene.add(this.handlesGroup);

    this.handle = new TransformHandle({
      scene: this.scene,
      camera: this.camera,
      domElement: this.domElement,
      size: 0.75,
      onDraggingChanged: (isDrag) => {
        this.orbit.enabled = !isDrag;
        if (isDrag) {
          this.beginDrag();
        } else if (this.dragging) {
          this.endDrag();
        }
        this.onInvalidate();
      },
      onObjectChange: () => {
        if (this.dragging) {
          this.solveDuringDrag();
          this.syncHandlesFromBones();
          this.updateComVisuals();
          this.onInvalidate();
        }
      },
    });
    this.proxy = this.handle.proxy;

    // Center-of-Mass visual rig
    this.comGroup.name = "__as_com_visuals";
    this.comGroup.visible = false;
    this.comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.042, 16, 12),
      new THREE.MeshBasicMaterial({ color: 0xf0a20b, depthTest: false, transparent: true, opacity: 0.95 }),
    );
    this.comSphere.renderOrder = 997;
    this.comGroup.add(this.comSphere);

    const plumbGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3(0, -1, 0)]);
    this.comPlumbLine = new THREE.Line(
      plumbGeo,
      new THREE.LineBasicMaterial({ color: 0xd98a06, transparent: true, opacity: 0.85, depthTest: false }),
    );
    this.comPlumbLine.renderOrder = 996;
    this.comGroup.add(this.comPlumbLine);

    const discGeo = new THREE.RingGeometry(0.025, 0.068, 24);
    discGeo.rotateX(-Math.PI / 2);
    this.comGroundDisc = new THREE.Mesh(
      discGeo,
      new THREE.MeshBasicMaterial({ color: 0x1fa055, side: THREE.DoubleSide, transparent: true, opacity: 0.85, depthTest: false }),
    );
    this.comGroundDisc.renderOrder = 996;
    this.comGroup.add(this.comGroundDisc);

    const polyGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(),
    ]);
    this.supportPolyLine = new THREE.LineLoop(
      polyGeo,
      new THREE.LineBasicMaterial({ color: 0x0a7cff, transparent: true, opacity: 0.7, depthTest: false }),
    );
    this.supportPolyLine.renderOrder = 995;
    this.comGroup.add(this.supportPolyLine);
    this.scene.add(this.comGroup);

    this.trajGroup.name = "__as_trajectories";
    this.trajGroup.visible = false;
    this.scene.add(this.trajGroup);

    this.ghostGroup.name = "__as_ghosting";
    this.ghostGroup.visible = false;
    this.scene.add(this.ghostGroup);

    this.domElement.addEventListener("pointerdown", this.onPointerDown);
    this.domElement.addEventListener("pointermove", this.onPointerMove);
    this.domElement.addEventListener("pointerup", this.onPointerUp);
  }

  public bindRig(root: THREE.Object3D | null, floorY = 0) {
    this.clearHandles();
    this.root = root;
    this.floorY = floorY;
    this.sampledTrajClip = null;
    this.bones.clear();
    this.activeOverrides.clear();
    this.selectedSlot = null;
    this.handle.detach();

    if (!root) {
      this.charScale = 1.0;
      this.comGroup.visible = false;
      this.ghostGroup.visible = false;
      this.rebuildTrajectories(null);
      return;
    }

    root.updateWorldMatrix(true, true);
    const bounds = new THREE.Box3().setFromObject(root, true);
    const charH = bounds.isEmpty() ? 1.7 : Math.max(0.4, bounds.getSize(new THREE.Vector3()).y);
    this.charScale = Math.min(1.8, Math.max(0.45, charH / 1.7));
    this.comSphere.scale.setScalar(this.charScale);
    this.comGroundDisc.scale.setScalar(this.charScale);
    root.traverse((obj) => {
      if (!obj.name || obj.userData?.__asMannequin) return;
      const slot = classifyBone(obj.name);
      if (!slot) return;
      const existing = this.bones.get(slot);
      if (!existing || (obj instanceof THREE.Bone && !(existing instanceof THREE.Bone))) {
        this.bones.set(slot, obj);
      }
    });

    for (const spec of HANDLE_SPECS) {
      if (!this.bones.has(spec.slot)) continue;
      // Sleek translucent core + outer thin halo ring (Cascadeur-style; never obscures faces/details)
      const r = spec.radius * 0.62 * this.charScale;
      const geo = new THREE.SphereGeometry(r, 16, 12);
      const mat = new THREE.MeshBasicMaterial({
        color: spec.color,
        transparent: true,
        opacity: 0.88,
        depthTest: false,
      });
      const sphere = new THREE.Mesh(geo, mat);
      sphere.renderOrder = 998;
      sphere.userData.__asHandleColor = spec.color;
      const ringGeo = new THREE.TorusGeometry(r * 1.42, Math.max(0.0025, r * 0.14), 8, 24);
      const ringMat = new THREE.MeshBasicMaterial({
        color: spec.color,
        transparent: true,
        opacity: 0.6,
        depthTest: false,
      });
      const ring = new THREE.Mesh(ringGeo, ringMat);
      ring.renderOrder = 997;
      sphere.add(ring);
      this.handlesGroup.add(sphere);
      this.handleMeshes.set(spec.slot, sphere);
      this.handleToSlot.set(sphere, spec.slot);
    }

    this.syncVisibility();
    this.syncHandlesFromBones();
    this.updateComVisuals();
  }

  public setOptions(next: Partial<PoseGizmoOptions>) {
    const prevTraj = this.options.trajectories;
    this.options = { ...this.options, ...next };
    this.handle.setMode(this.options.transformMode);
    if (!this.sampledTrajClip && next.trajectories !== undefined && next.trajectories !== prevTraj) {
      this.rebuildTrajectories(next.trajectories ?? null);
    }
    this.syncVisibility();
    if (!this.options.enabled) {
      this.selectedSlot = null;
      this.handle.detach();
    }
    this.syncHandlesFromBones();
    this.updateComVisuals();
    this.onInvalidate();
  }

  public clearLocalOverrides() {
    this.activeOverrides.clear();
  }

  /** Re-apply user-edited pose overrides on top of AnimationMixer frame evaluation when paused/scrubbed. */
  public applyActiveOverridesToRig() {
    if (!this.root || this.activeOverrides.size === 0) return;
    for (const [slot, ov] of this.activeOverrides.entries()) {
      const bone = this.bones.get(slot);
      if (!bone) continue;
      bone.quaternion.set(ov.rotation[0], ov.rotation[1], ov.rotation[2], ov.rotation[3]).normalize();
      if (ov.translation) {
        bone.position.set(ov.translation[0], ov.translation[1], ov.translation[2]);
      }
    }
    this.root.updateWorldMatrix(true, true);
  }

  public syncAfterFrame(
    mixer?: THREE.AnimationMixer,
    clip?: THREE.AnimationClip,
    curTime = 0,
    action?: THREE.AnimationAction,
    isPlaying = false,
  ) {
    if (!this.root) return;
    if (this.isPlayingNow !== isPlaying) {
      this.isPlayingNow = isPlaying;
      this.syncVisibility();
    }
    if (mixer && clip && clip.duration > 0 && this.sampledTrajClip !== clip && this.bones.size >= 4) {
      this.sampledTrajClip = clip;
      this.sampleTrajectoriesFromClip(mixer, clip, curTime, action);
    }
    if (!this.dragging) {
      this.syncHandlesFromBones();
      this.updateComVisuals();
      if (this.options.showGhosting && !this.pureHidden && mixer && clip && clip.duration > 0.25) {
        this.rebuildGhosts(mixer, clip, curTime, action);
      } else {
        this.ghostGroup.visible = false;
      }
    }
  }

  public selectSlot(slot: CanonicalSlot | null) {
    this.selectedSlot = slot;
    for (const [s, mesh] of this.handleMeshes.entries()) {
      const mat = mesh.material as THREE.MeshBasicMaterial;
      const baseColor = Number(mesh.userData.__asHandleColor ?? 0xffffff);
      mat.color.setHex(s === slot ? 0xffffff : baseColor);
      mesh.scale.setScalar(s === slot ? 1.38 : 1.0);
    }
    if (!slot || !this.options.enabled) {
      this.handle.detach();
      this.onSelectBone?.(null);
      this.onInvalidate();
      return;
    }
    const bone = this.bones.get(slot);
    if (!bone) return;
    bone.updateWorldMatrix(true, true);
    bone.getWorldPosition(this.proxy.position);
    bone.getWorldQuaternion(this.proxy.quaternion);
    this.handle.setMode(this.options.transformMode);
    this.handle.attach();
    const spec = HANDLE_SPECS.find((h) => h.slot === slot);
    this.onSelectBone?.({
      bone: bone.name,
      canonical: slot,
      label: spec?.label ?? bone.name,
    });
    this.onInvalidate();
  }

  /** 纯享播放: while playing, hide every analysis overlay (handles, CoM, trajectories, ghosts); restore on pause. */
  private get pureHidden(): boolean {
    return Boolean(this.options.hideHandlesWhilePlaying) && this.isPlayingNow && !this.dragging;
  }

  private syncVisibility() {
    const hasRig = this.bones.size >= 4;
    const pure = this.pureHidden;
    this.handlesGroup.visible = hasRig && this.options.enabled && !pure;
    this.comGroup.visible = hasRig && this.options.showCom && !pure;
    this.trajGroup.visible = this.options.showTrajectories && !pure && this.trajGroup.children.length > 0;
    this.ghostGroup.visible = hasRig && this.options.showGhosting && !pure && this.ghostGroup.children.length > 0;
    if (!this.handlesGroup.visible) {
      this.handle.visible = false;
    }
  }

  private syncHandlesFromBones() {
    if (!this.root) return;
    this.root.updateWorldMatrix(true, true);
    const pos = new THREE.Vector3();
    for (const [slot, mesh] of this.handleMeshes.entries()) {
      const bone = this.bones.get(slot);
      if (!bone) continue;
      bone.getWorldPosition(pos);
      // Elevate Head controller neatly above the crown so it NEVER blocks the face!
      if (slot === "head") {
        pos.y += 0.19 * this.charScale;
      }
      mesh.position.copy(pos);
      // Billboard outer halo ring toward camera
      if (mesh.children[0]) {
        mesh.children[0].quaternion.copy(this.camera.quaternion);
      }
    }
    if (!this.dragging && this.selectedSlot && this.handle.visible) {
      const bone = this.bones.get(this.selectedSlot);
      if (bone) {
        bone.getWorldPosition(this.proxy.position);
        bone.getWorldQuaternion(this.proxy.quaternion);
      }
    }
  }

  private beginDrag() {
    if (!this.selectedSlot || !this.root) return;
    const bone = this.bones.get(this.selectedSlot);
    if (!bone) return;
    this.dragging = true;
    this.root.updateWorldMatrix(true, true);
    this.dragStartProxyPos.copy(this.proxy.position);
    this.dragStartProxyQuat.copy(this.proxy.quaternion);
    this.dragStartBoneLocalQuat.copy(bone.quaternion);
    const hips = this.bones.get("hips");
    if (hips) this.dragStartHipsLocalPos.copy(hips.position);
    const lf = this.bones.get("left_foot");
    const rf = this.bones.get("right_foot");
    if (lf) lf.getWorldPosition(this.pinnedLeftFootWorld);
    if (rf) rf.getWorldPosition(this.pinnedRightFootWorld);
  }

  private solveDuringDrag() {
    if (!this.selectedSlot || !this.root) return;
    const slot = this.selectedSlot;
    const bone = this.bones.get(slot);
    if (!bone) return;

    const changedSlots = new Set<CanonicalSlot>();

    if (this.options.transformMode === "rotate") {
      // Direct world-delta rotation on selected joint
      const deltaWorldQ = this.proxy.quaternion.clone().multiply(this.dragStartProxyQuat.clone().invert());
      bone.quaternion.copy(this.dragStartBoneLocalQuat);
      bone.updateWorldMatrix(true, true);
      applyWorldDeltaRotation(bone, deltaWorldQ);
      changedSlots.add(slot);
    } else {
      // Translate mode -> Full-Body IK + Foot Pinning!
      const targetWorld = this.proxy.position.clone();
      const hips = this.bones.get("hips");
      const chest = this.bones.get("chest") ?? this.bones.get("spine");

      // Estimate character forward direction from hips/chest
      const forward = new THREE.Vector3(0, 0, 1);
      if (hips) {
        const hq = new THREE.Quaternion();
        hips.getWorldQuaternion(hq);
        forward.applyQuaternion(hq).setY(0);
        if (forward.lengthSq() > 1e-4) forward.normalize();
        else forward.set(0, 0, 1);
      }

      if (slot === "hips" && hips) {
        const deltaWorld = targetWorld.clone().sub(this.dragStartProxyPos);
        const parentInv = hips.parent ? new THREE.Matrix4().copy(hips.parent.matrixWorld).invert() : new THREE.Matrix4();
        const deltaLocal = deltaWorld.clone().transformDirection(parentInv).multiplyScalar(
          deltaWorld.length() / Math.max(1e-6, deltaWorld.clone().transformDirection(parentInv).length()),
        );
        // Accurate parent-space position transfer
        const desiredWorld = this.dragStartProxyPos.clone().add(deltaWorld);
        const desiredLocal = desiredWorld.applyMatrix4(parentInv);
        if (Number.isFinite(desiredLocal.x)) {
          hips.position.copy(desiredLocal);
        } else {
          hips.position.copy(this.dragStartHipsLocalPos).add(deltaLocal);
        }
        hips.updateWorldMatrix(true, true);
        changedSlots.add("hips");

        // Solve locked feet via 2-Bone Leg IK so feet remain glued to ground!
        const kneePole = forward.clone();
        if (this.options.lockLeftFoot) {
          const ul = this.bones.get("left_upper_leg");
          const ll = this.bones.get("left_lower_leg");
          const lf = this.bones.get("left_foot");
          if (ul && ll && lf) {
            solveTwoBoneIK(ul, ll, lf, this.pinnedLeftFootWorld, kneePole);
            changedSlots.add("left_upper_leg");
            changedSlots.add("left_lower_leg");
          }
        }
        if (this.options.lockRightFoot) {
          const ul = this.bones.get("right_upper_leg");
          const ll = this.bones.get("right_lower_leg");
          const rf = this.bones.get("right_foot");
          if (ul && ll && rf) {
            solveTwoBoneIK(ul, ll, rf, this.pinnedRightFootWorld, kneePole);
            changedSlots.add("right_upper_leg");
            changedSlots.add("right_lower_leg");
          }
        }
      } else if (slot === "left_hand" || slot === "right_hand") {
        const side = slot === "left_hand" ? "left" : "right";
        const ua = this.bones.get(`${side}_upper_arm` as CanonicalSlot);
        const la = this.bones.get(`${side}_lower_arm` as CanonicalSlot);
        const ha = this.bones.get(slot);
        if (ua && la && ha) {
          // Subtle AutoPosing torso follow-through if hand stretches far!
          if (chest) {
            const shoulderPos = new THREE.Vector3();
            ua.getWorldPosition(shoulderPos);
            const reachVec = targetWorld.clone().sub(shoulderPos);
            const armLen = ua.position.distanceTo(la.position) + la.position.distanceTo(ha.position);
            if (armLen > 0.05 && reachVec.length() > armLen * 0.82) {
              const chestPos = new THREE.Vector3();
              chest.getWorldPosition(chestPos);
              const pullDir = targetWorld.clone().sub(chestPos).normalize();
              const yawSign = side === "left" ? -1 : 1;
              const twist = THREE.MathUtils.clamp((reachVec.length() / armLen - 0.82) * 0.45, 0, 0.22);
              const qTwist = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), yawSign * twist * Math.max(0.2, pullDir.z));
              applyWorldDeltaRotation(chest, qTwist);
              changedSlots.add(this.bones.has("chest") ? "chest" : "spine");
            }
          }
          const elbowPole = forward.clone().negate().add(new THREE.Vector3(0, -0.55, 0)).normalize();
          solveTwoBoneIK(ua, la, ha, targetWorld, elbowPole);
          changedSlots.add(`${side}_upper_arm` as CanonicalSlot);
          changedSlots.add(`${side}_lower_arm` as CanonicalSlot);
        }
      } else if (slot === "left_foot" || slot === "right_foot") {
        const side = slot === "left_foot" ? "left" : "right";
        const ul = this.bones.get(`${side}_upper_leg` as CanonicalSlot);
        const ll = this.bones.get(`${side}_lower_leg` as CanonicalSlot);
        const ft = this.bones.get(slot);
        if (ul && ll && ft) {
          solveTwoBoneIK(ul, ll, ft, targetWorld, forward);
          changedSlots.add(`${side}_upper_leg` as CanonicalSlot);
          changedSlots.add(`${side}_lower_leg` as CanonicalSlot);
        }
      } else if ((slot === "chest" || slot === "head") && bone.parent) {
        // Gentle aim-tilt toward dragged target
        const origin = new THREE.Vector3();
        bone.getWorldPosition(origin);
        const upFrom = this.dragStartProxyPos.clone().sub(origin);
        const upTo = targetWorld.clone().sub(origin);
        if (upFrom.length() > 0.02 && upTo.length() > 0.02) {
          const qAim = new THREE.Quaternion().setFromUnitVectors(upFrom.normalize(), upTo.normalize());
          bone.quaternion.copy(this.dragStartBoneLocalQuat);
          bone.updateWorldMatrix(true, true);
          applyWorldDeltaRotation(bone, qAim);
          changedSlots.add(slot);
        }
      }
    }

    for (const s of changedSlots) {
      const b = this.bones.get(s);
      if (!b) continue;
      const entry: PoseBoneOverride = {
        bone: b.name,
        canonical: s,
        rotation: [b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w],
      };
      if (s === "hips") {
        entry.translation = [b.position.x, b.position.y, b.position.z];
      }
      this.activeOverrides.set(s, entry);
    }
  }

  private endDrag() {
    this.dragging = false;
    if (this.activeOverrides.size > 0) {
      this.onPoseCommit?.(Array.from(this.activeOverrides.values()));
    }
  }

  private computeComWorld(out: THREE.Vector3): boolean {
    const weights: Array<[CanonicalSlot, number]> = [
      ["hips", 0.24],
      ["spine", 0.14],
      ["chest", 0.16],
      ["head", 0.08],
      ["left_upper_arm", 0.03],
      ["left_lower_arm", 0.02],
      ["right_upper_arm", 0.03],
      ["right_lower_arm", 0.02],
      ["left_upper_leg", 0.09],
      ["left_lower_leg", 0.05],
      ["right_upper_leg", 0.09],
      ["right_lower_leg", 0.05],
    ];
    out.set(0, 0, 0);
    const tmp = new THREE.Vector3();
    let totalW = 0;
    for (const [slot, w] of weights) {
      const b = this.bones.get(slot);
      if (!b) continue;
      b.getWorldPosition(tmp);
      out.addScaledVector(tmp, w);
      totalW += w;
    }
    if (totalW <= 0) return false;
    out.divideScalar(totalW);
    return true;
  }

  private updateComVisuals() {
    if (!this.options.showCom || this.bones.size < 4 || this.pureHidden) {
      this.comGroup.visible = false;
      return;
    }
    this.comGroup.visible = true;
    const com = new THREE.Vector3();
    if (!this.computeComWorld(com)) return;

    this.comSphere.position.copy(com);
    const groundPt = new THREE.Vector3(com.x, this.floorY + 0.004, com.z);
    this.comGroundDisc.position.copy(groundPt);

    const plumbPos = this.comPlumbLine.geometry.attributes.position as THREE.BufferAttribute;
    plumbPos.setXYZ(0, com.x, com.y, com.z);
    plumbPos.setXYZ(1, groundPt.x, groundPt.y, groundPt.z);
    plumbPos.needsUpdate = true;

    // Support polygon between left & right foot ground projections
    const lf = this.bones.get("left_foot");
    const rf = this.bones.get("right_foot");
    if (lf && rf) {
      const lp = new THREE.Vector3();
      const rp = new THREE.Vector3();
      lf.getWorldPosition(lp);
      rf.getWorldPosition(rp);
      const y = this.floorY + 0.003;
      const footLen = 0.11;
      const polyPos = this.supportPolyLine.geometry.attributes.position as THREE.BufferAttribute;
      polyPos.setXYZ(0, lp.x - 0.04, y, lp.z - footLen * 0.5);
      polyPos.setXYZ(1, lp.x - 0.04, y, lp.z + footLen);
      polyPos.setXYZ(2, rp.x + 0.04, y, rp.z + footLen);
      polyPos.setXYZ(3, rp.x + 0.04, y, rp.z - footLen * 0.5);
      polyPos.needsUpdate = true;
      this.supportPolyLine.visible = true;

      // Color ground disc green if CoM is inside support X/Z span, amber if leaning outside!
      const minX = Math.min(lp.x, rp.x) - 0.08;
      const maxX = Math.max(lp.x, rp.x) + 0.08;
      const minZ = Math.min(lp.z, rp.z) - 0.12;
      const maxZ = Math.max(lp.z, rp.z) + 0.15;
      const balanced = com.x >= minX && com.x <= maxX && com.z >= minZ && com.z <= maxZ;
      (this.comGroundDisc.material as THREE.MeshBasicMaterial).color.setHex(balanced ? 0x1fa055 : 0xe8620c);
    } else {
      this.supportPolyLine.visible = false;
    }
  }

  private rebuildTrajectories(data: MotionAnalysisTrajectories | null) {
    while (this.trajGroup.children.length > 0) {
      const c = this.trajGroup.children[0];
      this.trajGroup.remove(c);
      if (c instanceof THREE.Line || c instanceof THREE.Points) {
        c.geometry.dispose();
        (c.material as THREE.Material).dispose();
      }
    }
    if (!data) {
      this.trajGroup.visible = false;
      return;
    }
    const tracks: Array<[keyof MotionAnalysisTrajectories, number]> = [
      ["com", 0xe08e00],
      ["left_hand", 0x1fa055],
      ["right_hand", 0xe0365a],
      ["left_foot", 0x0f9b8e],
      ["right_foot", 0xc0397a],
    ];
    for (const [key, color] of tracks) {
      const ptsRaw = data[key];
      if (!ptsRaw || ptsRaw.length < 2) continue;
      const pts = ptsRaw.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
      const line = new THREE.Line(
        lineGeo,
        new THREE.LineBasicMaterial({
          color,
          transparent: true,
          opacity: key === "com" ? 0.95 : 0.85,
          depthTest: false,
        }),
      );
      line.renderOrder = 995;
      this.trajGroup.add(line);

      // Spacing ticks every 3 frames so speed / acceleration is visible like Cascadeur!
      const dots = pts.filter((_, i) => i % 3 === 0);
      const ptsGeo = new THREE.BufferGeometry().setFromPoints(dots);
      const points = new THREE.Points(
        ptsGeo,
        new THREE.PointsMaterial({
          color,
          size: (key === "com" ? 0.03 : 0.022) * this.charScale,
          transparent: true,
          opacity: 0.95,
          depthTest: false,
        }),
      );
      points.renderOrder = 995;
      this.trajGroup.add(points);
    }
    this.trajGroup.visible = this.options.showTrajectories && !this.pureHidden && this.trajGroup.children.length > 0;
  }

  /** Sample 3D trajectories directly from the active character's live bones so arcs always align 1:1 with the displayed rig regardless of model height or scale. */
  private sampleTrajectoriesFromClip(
    mixer: THREE.AnimationMixer,
    clip: THREE.AnimationClip,
    curTime: number,
    action?: THREE.AnimationAction,
  ) {
    if (!this.root || clip.duration <= 0) return;
    const steps = Math.min(90, Math.max(24, Math.round(clip.duration * 30)));
    const sampled: MotionAnalysisTrajectories = {
      com: [],
      left_hand: [],
      right_hand: [],
      left_foot: [],
      right_foot: [],
    };
    const tmp = new THREE.Vector3();
    const com = new THREE.Vector3();
    const tracked: Array<[CanonicalSlot, keyof MotionAnalysisTrajectories]> = [
      ["left_hand", "left_hand"],
      ["right_hand", "right_hand"],
      ["left_foot", "left_foot"],
      ["right_foot", "right_foot"],
    ];

    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * clip.duration;
      if (action) {
        action.time = t;
        mixer.update(0);
      } else {
        mixer.setTime(t);
      }
      this.root.updateWorldMatrix(true, true);
      if (this.computeComWorld(com)) {
        sampled.com!.push([com.x, com.y, com.z]);
      }
      for (const [slot, key] of tracked) {
        const bone = this.bones.get(slot);
        if (!bone) continue;
        bone.getWorldPosition(tmp);
        sampled[key]!.push([tmp.x, tmp.y, tmp.z]);
      }
    }

    // Restore exact playback frame cleanly
    if (action) {
      action.time = curTime;
      mixer.update(0);
    } else {
      mixer.setTime(curTime);
    }
    this.applyActiveOverridesToRig();
    this.root.updateWorldMatrix(true, true);
    this.rebuildTrajectories(sampled);
  }

  private rebuildGhosts(
    mixer: THREE.AnimationMixer,
    clip: THREE.AnimationClip,
    curTime: number,
    action?: THREE.AnimationAction,
  ) {
    while (this.ghostGroup.children.length > 0) {
      const c = this.ghostGroup.children[0];
      this.ghostGroup.remove(c);
      if (c instanceof THREE.LineSegments) {
        c.geometry.dispose();
        (c.material as THREE.Material).dispose();
      }
    }
    if (!this.root || this.bones.size < 4) return;
    const pairs: Array<[CanonicalSlot, CanonicalSlot]> = [
      ["hips", "spine"],
      ["spine", "chest"],
      ["chest", "neck"],
      ["neck", "head"],
      ["chest", "left_upper_arm"],
      ["left_upper_arm", "left_lower_arm"],
      ["left_lower_arm", "left_hand"],
      ["chest", "right_upper_arm"],
      ["right_upper_arm", "right_lower_arm"],
      ["right_lower_arm", "right_hand"],
      ["hips", "left_upper_leg"],
      ["left_upper_leg", "left_lower_leg"],
      ["left_lower_leg", "left_foot"],
      ["hips", "right_upper_leg"],
      ["right_upper_leg", "right_lower_leg"],
      ["right_lower_leg", "right_foot"],
    ];

    const sampleAt = (t: number, color: number) => {
      const wrapped = ((t % clip.duration) + clip.duration) % clip.duration;
      if (action) {
        action.time = wrapped;
        mixer.update(0);
      } else {
        mixer.setTime(wrapped);
      }
      this.root!.updateWorldMatrix(true, true);
      const verts: number[] = [];
      const a = new THREE.Vector3();
      const b = new THREE.Vector3();
      for (const [s1, s2] of pairs) {
        const b1 = this.bones.get(s1);
        const b2 = this.bones.get(s2);
        if (!b1 || !b2) continue;
        b1.getWorldPosition(a);
        b2.getWorldPosition(b);
        verts.push(a.x, a.y, a.z, b.x, b.y, b.z);
      }
      if (verts.length >= 6) {
        const geo = new THREE.BufferGeometry();
        geo.setAttribute("position", new THREE.Float32BufferAttribute(verts, 3));
        const lines = new THREE.LineSegments(
          geo,
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.6, depthTest: false }),
        );
        lines.renderOrder = 994;
        this.ghostGroup.add(lines);
      }
    };

    const step = 0.2; // 6 frames at 30 FPS
    sampleAt(curTime - step, 0x0a7cff); // Past ghost: cool blue
    sampleAt(curTime + step, 0xe08e00); // Future ghost: warm amber

    // Restore current time cleanly!
    if (action) {
      action.time = curTime;
      mixer.update(0);
    } else {
      mixer.setTime(curTime);
    }
    this.applyActiveOverridesToRig();
    this.root.updateWorldMatrix(true, true);
    this.ghostGroup.visible = true;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.pointerDownPos = { x: e.clientX, y: e.clientY };
  };

  private onPointerMove = (e: PointerEvent) => {
    if (!this.handlesGroup.visible || this.dragging) return;
    const rect = this.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(Array.from(this.handleMeshes.values()), false);
    const nextHover = hits.length > 0 ? (this.handleToSlot.get(hits[0].object) ?? null) : null;
    if (nextHover !== this.hoveredSlot) {
      this.hoveredSlot = nextHover;
      this.domElement.style.cursor = nextHover ? "pointer" : "";
      for (const [s, mesh] of this.handleMeshes.entries()) {
        if (s === this.selectedSlot) continue;
        mesh.scale.setScalar(s === nextHover ? 1.24 : 1.0);
      }
      this.onInvalidate();
    }
  };

  private onPointerUp = (e: PointerEvent) => {
    if (!this.options.enabled || this.dragging || e.button !== 0) return;
    const dx = e.clientX - this.pointerDownPos.x;
    const dy = e.clientY - this.pointerDownPos.y;
    if (dx * dx + dy * dy > 25) return; // Ignore orbit drag!

    const rect = this.domElement.getBoundingClientRect();
    this.pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    this.pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const meshes = Array.from(this.handleMeshes.values());
    const hits = this.raycaster.intersectObjects(meshes, false);
    if (hits.length > 0) {
      const slot = this.handleToSlot.get(hits[0].object) ?? null;
      this.selectSlot(slot);
    }
  };

  private clearHandles() {
    for (const mesh of this.handleMeshes.values()) {
      for (const child of mesh.children) {
        if (child instanceof THREE.Mesh) {
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
      }
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
      this.handlesGroup.remove(mesh);
    }
    this.handleMeshes.clear();
    this.handleToSlot.clear();
  }

  public dispose() {
    this.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.domElement.removeEventListener("pointermove", this.onPointerMove);
    this.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.domElement.style.cursor = "";
    this.clearHandles();
    this.rebuildTrajectories(null);
    this.handle.dispose();
    this.scene.remove(this.handlesGroup);
    this.scene.remove(this.comGroup);
    this.scene.remove(this.trajGroup);
    this.scene.remove(this.ghostGroup);
  }
}
