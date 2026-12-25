import * as THREE from "three";
import { TransformHandle } from "./transformHandle";
import type { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { fileNodeName } from "./gltfNames";
import { JointMarkers, type JointMark } from "./jointMarkers";
import { handOf, jointLabel, laneOf, limbOf } from "./jointSlots";
import { keyedPose, keyedTracks, momentOf, type ClipSpan, type KeyedTrack, type KeyPath, type PoseKey, type Quat, type Vec3 } from "./motion/poseKeys";
import { bendLimb, leanToReach, placeInWorld, turnInWorld, type Limb } from "./motion/poseSolve";

export type GizmoTransformMode = "translate" | "rotate";

/** What a drag did to one joint, in the space of its parent bone. */
export type JointPose = Pick<PoseKey, "bone" | "rotation" | "translation">;

/** Paths of the hands, the feet and the centre of mass through the scene. */
interface Trajectories {
  com: Vec3[];
  left_hand: Vec3[];
  right_hand: Vec3[];
  left_foot: Vec3[];
  right_foot: Vec3[];
}

export interface PoseGizmoOptions extends ClipSpan {
  /** The joints can be picked and posed. */
  enabled: boolean;
  /** When the joints are drawn. */
  bones: "always" | "paused" | "never";
  transformMode: GizmoTransformMode;
  lockLeftFoot: boolean;
  lockRightFoot: boolean;
  showCom: boolean;
  showTrajectories: boolean;
  showGhosting: boolean;
  hideHandlesWhilePlaying: boolean;
  /** Slot of each joint to the name of its bone. */
  boneMap: Record<string, string> | null;
  /** The slots that can have a key. */
  joints: readonly string[];
  selected: string | null;
  /** On the body that is shown. */
  keys: readonly PoseKey[];
}

const NOTHING: PoseGizmoOptions = {
  // Overlays are opt-in: viewers that never configure the pose rig (e.g. Model Studio) stay clean.
  enabled: false, bones: "never", transformMode: "translate", lockLeftFoot: true, lockRightFoot: true, showCom: false, showTrajectories: false,
  showGhosting: false, hideHandlesWhilePlaying: false, boneMap: null, joints: [], selected: null, keys: [], fps: 30, lastFrame: 0, loop: false,
};

const COLORS = { joint: 0xf4f4f4, keyed: 0xffa040, selected: 0x38d9ff, fixed: 0x8c8c8c };
/** The fingers show from this size of a hand on screen, in CSS pixels. */
const HAND_NEAR = 70;
/** A press that moves less than this is a click. */
const CLICK_PX = 4;

/** What of the trunk helps an arm that is too short, the first of these a rig has. */
const LEANS = ["chest", "upper_chest", "spine"];

function rigMapKey(boneMap: Record<string, string> | null): string {
  if (!boneMap) return "";
  return Object.keys(boneMap)
    .sort()
    .map((k) => `${k}=${boneMap[k]}`)
    .join("|");
}

export class PoseRigController {
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly domElement: HTMLElement;
  private readonly orbit: OrbitControls;
  private readonly onInvalidate: () => void;
  private readonly onSelectBone: (slot: string | null) => void;
  private readonly onPoseCommit: (poses: JointPose[]) => void;

  private root: THREE.Object3D | null = null;
  private clip: THREE.AnimationClip | null = null;
  private bones = new Map<string, THREE.Object3D>();
  /** The mapped joint each one hangs from. */
  private parents = new Map<string, string | null>();
  private rest = new Map<string, Record<KeyPath, number[]>>();
  private readonly markers: JointMarkers;
  private readonly handle: TransformHandle;
  private hovered: string | null = null;
  private isPlayingNow = false;

  private comGroup = new THREE.Group();
  private comSphere: THREE.Mesh;
  private comPlumbLine: THREE.Line;
  private comGroundDisc: THREE.Mesh;
  private supportPolyLine: THREE.LineLoop;

  private trajGroup = new THREE.Group();
  private ghostGroup = new THREE.Group();

  private options = NOTHING;
  private tracks: KeyedTrack[] | null = null;
  private samplers = new Map<string, THREE.Interpolant | null>();
  /** Joints whose bone does not have the pose of the motion alone: the mixer only writes what changes in the motion. */
  private written = new Set<string>();

  private drag: {
    at: THREE.Vector3;
    turn: THREE.Quaternion;
    start: Map<string, { turn: THREE.Quaternion; at: THREE.Vector3 }>;
    feet: Map<string, { at: THREE.Vector3; turn: THREE.Quaternion }>;
    poses: Map<string, JointPose>;
  } | null = null;
  private press = { x: 0, y: 0, moved: 0, onHandle: false };
  private floorY = 0;
  private charScale = 1.0;
  private pathsStale = true;

  constructor(params: {
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    domElement: HTMLElement;
    orbit: OrbitControls;
    onInvalidate: () => void;
    onSelectBone: (slot: string | null) => void;
    onPoseCommit: (poses: JointPose[]) => void;
  }) {
    this.scene = params.scene;
    this.camera = params.camera;
    this.domElement = params.domElement;
    this.orbit = params.orbit;
    this.onInvalidate = params.onInvalidate;
    this.onSelectBone = params.onSelectBone;
    this.onPoseCommit = params.onPoseCommit;

    this.markers = new JointMarkers(this.scene, this.camera, this.domElement);
    this.handle = new TransformHandle({
      scene: this.scene,
      camera: this.camera,
      domElement: this.domElement,
      size: 0.75,
      onDraggingChanged: (dragging) => {
        this.orbit.enabled = !dragging;
        if (dragging) this.beginDrag();
        else this.endDrag();
        this.onInvalidate();
      },
      onObjectChange: () => {
        if (!this.drag) return;
        this.solveDrag(this.drag);
        this.onInvalidate();
      },
      onChange: () => this.onInvalidate(),
    });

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

  public bindRig(root: THREE.Object3D | null, floorY = 0, clip: THREE.AnimationClip | null = null) {
    this.root = root;
    this.clip = clip;
    this.floorY = floorY;
    this.bones.clear();
    this.parents.clear();
    this.rest.clear();
    this.samplers.clear();
    this.written.clear();
    this.tracks = null;
    this.drag = null;
    this.hovered = null;
    this.pathsStale = true;
    this.rebuildTrajectories(null);
    this.handle.detach();
    this.markers.set(new Map());

    if (!root) {
      this.charScale = 1.0;
      this.syncVisibility();
      return;
    }

    root.updateWorldMatrix(true, true);
    const height = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3()).y;
    this.charScale = height > 0 ? height / 1.7 : 1;
    this.comSphere.scale.setScalar(this.charScale);
    this.comGroundDisc.scale.setScalar(this.charScale);

    const byName = new Map<string, THREE.Object3D>();
    root.traverse((obj) => {
      const name = fileNodeName(obj);
      if (!name || obj.userData?.__asMannequin) return;
      const existing = byName.get(name);
      if (!existing || (obj instanceof THREE.Bone && !(existing instanceof THREE.Bone))) byName.set(name, obj);
    });
    for (const [slot, name] of Object.entries(this.options.boneMap ?? {})) {
      const node = byName.get(name);
      if (node) this.bones.set(slot, node);
    }
    const slots = new Map([...this.bones].map(([slot, node]) => [node, slot]));
    for (const [slot, node] of this.bones) {
      let above = node.parent;
      while (above && !slots.has(above)) above = above.parent;
      this.parents.set(slot, above ? slots.get(above)! : null);
      this.rest.set(slot, { rotation: node.quaternion.toArray(), translation: node.position.toArray() });
    }
    this.syncVisibility();
  }

  public setOptions(next: PoseGizmoOptions) {
    const before = this.options;
    this.options = next;
    if (next.keys !== before.keys || next.lastFrame !== before.lastFrame || next.loop !== before.loop || next.fps !== before.fps) {
      this.tracks = null;
      this.pathsStale = true;
    }
    if (this.root && rigMapKey(next.boneMap) !== rigMapKey(before.boneMap)) this.bindRig(this.root, this.floorY, this.clip);
    this.syncVisibility();
    this.onInvalidate();
  }

  /** The motion without its keys, for a joint of the body at a frame. */
  public readonly motionAt = (slot: string, path: KeyPath, frame: number): readonly number[] | null => {
    const node = this.bones.get(slot);
    if (!node) return null;
    const id = `${slot} ${path}`;
    let sampler = this.samplers.get(id);
    if (sampler === undefined) {
      const name = `${node.name}.${path === "rotation" ? "quaternion" : "position"}`;
      const track = this.clip?.tracks.find((one) => one.name === name) as (THREE.KeyframeTrack & { createInterpolant(): THREE.Interpolant }) | undefined;
      sampler = track?.createInterpolant() ?? null;
      this.samplers.set(id, sampler);
    }
    // The last frame is the end of the clip, which may come a little before or after its even step.
    const seconds = this.clip && frame >= this.options.lastFrame ? this.clip.duration : frame / this.options.fps;
    return sampler ? Array.from(sampler.evaluate(seconds) as ArrayLike<number>) : this.rest.get(slot)![path];
  };

  /** Puts the keys, and what is being dragged, on the pose of the motion. */
  public applyKeys(seconds: number) {
    if (!this.root) return;
    const { fps, lastFrame } = this.options;
    const frame = this.clip && seconds > this.clip.duration - 1e-4 ? lastFrame : Math.min(lastFrame, seconds * fps);
    this.tracks ??= keyedTracks(this.options.keys, this.motionAt);
    const written = new Set<string>();
    const write = (slot: string, path: KeyPath, value: readonly number[]) => {
      const node = this.bones.get(slot)!;
      if (path === "rotation") node.quaternion.fromArray(value as number[]).normalize();
      else node.position.fromArray(value as number[]);
      written.add(`${slot} ${path}`);
    };
    for (const track of this.tracks) write(track.bone, track.path, keyedPose(track, this.motionAt(track.bone, track.path, frame)!, this.options, frame));
    for (const pose of this.drag?.poses.values() ?? []) {
      if (pose.rotation) write(pose.bone, "rotation", pose.rotation);
      if (pose.translation) write(pose.bone, "translation", pose.translation);
    }
    const now = new Set(written);
    for (const id of this.written) {
      const [slot, path] = id.split(" ") as [string, KeyPath];
      if (!now.has(id)) write(slot, path, this.motionAt(slot, path, frame)!);
    }
    this.written = now;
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
    if (mixer && clip && clip.duration > 0 && this.pathsStale && this.options.showTrajectories && !this.drag && this.bones.size >= 4) {
      this.pathsStale = false;
      this.sampleTrajectoriesFromClip(mixer, clip, curTime, action);
    }
    if (!this.drag) {
      if (this.options.showGhosting && !this.pureHidden && mixer && clip && clip.duration > 0.25) this.rebuildGhosts(mixer, clip, curTime, action);
      else this.ghostGroup.visible = false;
    }
    this.root.updateWorldMatrix(true, true);
    this.updateComVisuals();
    this.syncJoints(curTime);
  }

  /** 纯享播放: while playing, hide every analysis overlay (CoM, trajectories, ghosts); restore on pause. */
  private get pureHidden(): boolean {
    return this.options.hideHandlesWhilePlaying && this.isPlayingNow && !this.drag;
  }

  private syncVisibility() {
    const hasRig = this.bones.size >= 4;
    const pure = this.pureHidden;
    this.comGroup.visible = hasRig && this.options.showCom && !pure;
    this.trajGroup.visible = this.options.showTrajectories && !pure && this.trajGroup.children.length > 0;
    this.ghostGroup.visible = hasRig && this.options.showGhosting && !pure && this.ghostGroup.children.length > 0;
  }

  /** How a joint is posed: moving it means something where a limb or the whole body follows. */
  public static modeFor(slot: string, wanted: GizmoTransformMode, joints: readonly string[]): GizmoTransformMode {
    const moves = slot === "hips" || limbOf(slot)?.every((one) => joints.includes(one));
    return moves ? wanted : "rotate";
  }

  private place(slot: string) {
    return this.bones.get(slot)!.getWorldPosition(new THREE.Vector3());
  }

  /** The hands whose fingers show: one that is chosen, or near enough for its fingers to stand apart. */
  private openHands(): Set<string> {
    const { selected } = this.options, open = new Set<string>();
    if (selected) open.add(handOf(selected) ?? selected);
    const { width, height } = this.domElement.getBoundingClientRect();
    const onScreen = (slot: string) => {
      const p = this.place(slot).project(this.camera);
      return p.z > 1 ? null : new THREE.Vector2((p.x * width) / 2, (p.y * height) / 2);
    };
    for (const slot of this.bones.keys()) {
      const hand = handOf(slot);
      if (!hand || open.has(hand) || !this.bones.has(hand)) continue;
      const a = onScreen(slot), b = onScreen(hand);
      if (a && b && a.distanceTo(b) > HAND_NEAR) open.add(hand);
    }
    return open;
  }

  private syncJoints(seconds: number) {
    const { bones, joints, selected, enabled, keys, fps, transformMode } = this.options;
    if (bones === "never" || (bones === "paused" && this.isPlayingNow) || !this.bones.size) {
      this.markers.set(new Map());
      if (!this.drag) this.handle.detach();
      return;
    }
    const frame = Math.round(seconds * fps), open = this.openHands();
    const keyed = new Set(keys.filter((key) => momentOf(key.frame, this.options) === momentOf(frame, this.options)).map((key) => key.bone));
    const marks = new Map<string, JointMark>();
    for (const slot of this.bones.keys()) {
      const hand = handOf(slot), usable = enabled && joints.includes(slot);
      if (hand && !open.has(hand)) continue;
      const radius = !usable ? 3 : slot === selected ? 7 : hand ? 3.5 : 5;
      marks.set(slot, {
        at: this.place(slot), parent: this.parents.get(slot), fixed: !usable, radius: radius + (usable && slot === this.hovered ? 2 : 0),
        color: !usable ? COLORS.fixed : slot === selected ? COLORS.selected : keyed.has(slot) ? COLORS.keyed : COLORS.joint,
      });
    }
    this.markers.set(marks);
    if (this.drag) return;
    if (!enabled || this.isPlayingNow || !selected || !joints.includes(selected) || !this.bones.has(selected)) {
      this.handle.detach();
      return;
    }
    const bone = this.bones.get(selected)!;
    bone.getWorldPosition(this.handle.proxy.position);
    bone.getWorldQuaternion(this.handle.proxy.quaternion);
    this.handle.setMode(PoseRigController.modeFor(selected, transformMode, joints));
    if (!this.handle.attached) this.handle.attach();
  }

  private beginDrag() {
    if (!this.root) return;
    this.root.updateWorldMatrix(true, true);
    const feet = new Map<string, { at: THREE.Vector3; turn: THREE.Quaternion }>();
    for (const [slot, locked] of [["left_foot", this.options.lockLeftFoot], ["right_foot", this.options.lockRightFoot]] as const) {
      if (locked && this.limb(slot)) feet.set(slot, { at: this.place(slot), turn: this.bones.get(slot)!.getWorldQuaternion(new THREE.Quaternion()) });
    }
    this.drag = {
      at: this.handle.proxy.position.clone(),
      turn: this.handle.proxy.quaternion.clone(),
      start: new Map([...this.bones].map(([slot, node]) => [slot, { turn: node.quaternion.clone(), at: node.position.clone() }])),
      feet,
      poses: new Map(),
    };
  }

  private limb(slot: string): Limb | null {
    const [upper, mid, end] = [...(limbOf(slot) ?? []), slot].map((one) => this.options.joints.includes(one) && this.bones.get(one));
    return upper && mid && end ? { upper, mid, end } : null;
  }

  /** The side a straight limb bends to: elbows back and down, knees forward. Forward is read off where left and right are. */
  private bendSide(arm: boolean): THREE.Vector3 {
    const left = this.bones.get("left_upper_leg"), right = this.bones.get("right_upper_leg");
    const across = left && right ? this.place("left_upper_leg").sub(this.place("right_upper_leg")) : new THREE.Vector3(1, 0, 0);
    const forward = across.cross(new THREE.Vector3(0, 1, 0)).setY(0).normalize();
    return arm ? forward.negate().setY(-0.55).normalize() : forward;
  }

  /** Every step starts from the poses at the start of the drag, so that nothing adds up on the way. */
  private solveDrag(drag: NonNullable<PoseRigController["drag"]>) {
    const slot = this.options.selected, bone = slot && this.bones.get(slot);
    if (!this.root || !slot || !bone) return;
    for (const [name, start] of drag.start) {
      const node = this.bones.get(name)!;
      node.quaternion.copy(start.turn);
      node.position.copy(start.at);
    }
    this.root.updateWorldMatrix(true, true);
    drag.poses.clear();
    const turned = (name: string) => drag.poses.set(name, { bone: name, rotation: this.bones.get(name)!.quaternion.toArray() as Quat, translation: null });
    const target = this.handle.proxy.position, limb = this.limb(slot);
    if (this.handle.mode === "rotate") {
      turnInWorld(bone, this.handle.proxy.quaternion.clone().multiply(drag.turn.clone().invert()));
      turned(slot);
    } else if (slot === "hips") {
      placeInWorld(bone, target);
      drag.poses.set(slot, { bone: slot, rotation: null, translation: bone.position.toArray() as Vec3 });
      for (const [foot, planted] of drag.feet) {
        const leg = this.limb(foot)!;
        bendLimb(leg, planted.at, this.bendSide(false));
        turnInWorld(leg.end, planted.turn.clone().multiply(leg.end.getWorldQuaternion(new THREE.Quaternion()).invert()));
        [...limbOf(foot)!, foot].forEach(turned);
      }
    } else if (limb) {
      const arm = laneOf(slot) === "arms";
      const body = arm && LEANS.find((name) => this.options.joints.includes(name) && this.bones.get(name)?.getObjectById(limb.upper.id));
      if (body && leanToReach(this.bones.get(body)!, limb, target)) turned(body);
      bendLimb(limb, target, this.bendSide(arm));
      limbOf(slot)!.forEach(turned);
    }
  }

  private endDrag() {
    const poses = [...(this.drag?.poses.values() ?? [])];
    this.drag = null;
    if (poses.length && this.press.moved > CLICK_PX) this.onPoseCommit(poses);
  }

  private computeComWorld(out: THREE.Vector3): boolean {
    const weights: Array<[string, number]> = [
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

  private rebuildTrajectories(data: Trajectories | null) {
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
    const tracks: Array<[keyof Trajectories, number]> = [
      ["com", 0xe08e00],
      ["left_hand", 0x1fa055],
      ["right_hand", 0xe0365a],
      ["left_foot", 0x0f9b8e],
      ["right_foot", 0xc0397a],
    ];
    for (const [key, color] of tracks) {
      const ptsRaw = data[key];
      if (ptsRaw.length < 2) continue;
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
    const sampled: Trajectories = {
      com: [],
      left_hand: [],
      right_hand: [],
      left_foot: [],
      right_foot: [],
    };
    const tmp = new THREE.Vector3();
    const com = new THREE.Vector3();
    const tracked = ["left_hand", "right_hand", "left_foot", "right_foot"] as const;

    for (let i = 0; i <= steps; i++) {
      const t = (i / steps) * clip.duration;
      if (action) {
        action.time = t;
        mixer.update(0);
      } else {
        mixer.setTime(t);
      }
      this.applyKeys(t);
      this.root.updateWorldMatrix(true, true);
      if (this.computeComWorld(com)) {
        sampled.com.push([com.x, com.y, com.z]);
      }
      for (const slot of tracked) {
        const bone = this.bones.get(slot);
        if (!bone) continue;
        bone.getWorldPosition(tmp);
        sampled[slot].push([tmp.x, tmp.y, tmp.z]);
      }
    }

    // Restore exact playback frame cleanly
    if (action) {
      action.time = curTime;
      mixer.update(0);
    } else {
      mixer.setTime(curTime);
    }
    this.applyKeys(curTime);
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
    const pairs: Array<[string, string]> = [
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
      this.applyKeys(wrapped);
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
    this.applyKeys(curTime);
    this.root.updateWorldMatrix(true, true);
    this.ghostGroup.visible = true;
  }

  private onPointerDown = (e: PointerEvent) => {
    this.press = { x: e.clientX, y: e.clientY, moved: 0, onHandle: this.handle.axis !== null };
  };

  private onPointerMove = (e: PointerEvent) => {
    if (e.buttons) {
      this.press.moved = Math.max(this.press.moved, Math.hypot(e.clientX - this.press.x, e.clientY - this.press.y));
      return;
    }
    const hovered = this.options.enabled ? this.markers.pick(e) : null;
    if (hovered === this.hovered) return;
    this.hovered = hovered;
    this.domElement.style.cursor = hovered ? "pointer" : "";
    this.domElement.title = hovered ? jointLabel(hovered) : "";
    this.onInvalidate();
  };

  /** A click on a joint picks it, also where the handles of the chosen one lie over it; one beside everything lets go. */
  private onPointerUp = (e: PointerEvent) => {
    if (!this.options.enabled || !this.markers.visible || e.button !== 0 || this.press.moved > CLICK_PX) return;
    const slot = this.markers.pick(e);
    if (slot || !this.press.onHandle) this.onSelectBone(slot);
  };

  public dispose() {
    this.domElement.removeEventListener("pointerdown", this.onPointerDown);
    this.domElement.removeEventListener("pointermove", this.onPointerMove);
    this.domElement.removeEventListener("pointerup", this.onPointerUp);
    this.domElement.style.cursor = "";
    this.domElement.title = "";
    this.markers.dispose();
    this.rebuildTrajectories(null);
    this.handle.dispose();
    this.scene.remove(this.comGroup);
    this.scene.remove(this.trajGroup);
    this.scene.remove(this.ghostGroup);
  }
}
