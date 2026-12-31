import type { VfxGraph } from "./vfx";

export type VfxCategory = "战斗特效" | "环境特效" | "交互特效";

export type Vec3 = [number, number, number];
export type ActorRole = "character" | "prop" | "environment";
export type AudioCategory = "sfx" | "ambient" | "voice";

export interface SocketBinding {
  actorId: string;
  boneName: string;
  mode: "follow" | "detach_at_start";
}

/** An effect that was timed to an event of an actor. */
export interface TriggerEvent {
  actorId: string;
  eventName: string;
  marker?: string;
  frameOffset?: number;
}

/** Lets an actor move an outside point of an effect: a bone, or `Root` for the actor itself. */
export interface PointBinding {
  point: string;
  actorId: string;
  boneName: string;
  /** Metres along the axes of the bone, for a place that is no bone, such as the end of something it holds. */
  offset?: [number, number, number];
}

/** Lets layers of an effect lie on an actor or leave its surface. */
export interface BodyBinding {
  body: string;
  actorId: string;
}

/** What is heard because of an actor or effect: at which of its moments, and which sounds take turns there. The daemon
 * deals them out as clips of the time line (core_daemon/sound_design/deal.py). */
export interface RowSound {
  id: string;
  name?: string;
  /** Sounds of the library. Empty while the sound is missing. */
  audioIds: string[];
  /** The sound that is wanted, in words. */
  request?: string;
  /** `contacts`: each time a foot of an actor meets the ground. */
  when: { type: "start" } | { type: "contacts" } | { type: "marker"; name: string };
  /** Frames from the moment to the sound; negative lets it begin before. */
  delay?: number;
  volume: number;
  /** Decibels that weak moments and chance make it quieter. */
  spread: number;
  seed: number;
}

export interface SceneActor {
  id: string;
  assetId: string;
  name: string;
  /** What it is to the camera; without it nobody said. */
  role?: ActorRole;
  x: number;
  y: number;
  z: number;
  rotation: number;
  scale: number;
  /** The point of the model, in its own units, that is put at x, y, z. */
  pivot: Vec3;
  visible: boolean;
  clipIndex: number;
  startFrame: number;
  speed: number;
  loop: boolean;
  clipName?: string;
  events?: { name: string; frame: number; socket?: string }[];
  sounds?: RowSound[];
}

export interface SceneAudioClip {
  id: string;
  audioId: string;
  name: string;
  url: string;
  startFrame: number;
  durationSec: number;
  volume: number;
  muted: boolean;
  category: AudioCategory;
  prompt?: string;
  waveform?: number[];
  /** The sound of an actor or effect it was dealt from. Without it a person put it there. */
  by?: { row: string; sound: string };
}

/** A place where a sound is still missing that belongs to no actor or effect. */
export interface SceneAudioCue {
  id: string;
  startFrame: number;
  name: string;
  /** The sound that is wanted, in words. */
  request: string;
}

export interface Asset {
  id: string;
  name: string;
  color: string;
  category: VfxCategory;
  tags?: string[];
  description: string;
  vfx?: VfxGraph;
}

/** An effect as a file: what the daemon hands out as a source and takes in again. */
export interface EffectSource {
  name: string;
  category: VfxCategory;
  color: string;
  tags?: string[];
  description?: string;
  graph: VfxGraph;
}

export interface UnavailableInfo {
  code: string;
  detail: string;
  assetId?: string;
  subscriptionLapsed?: boolean;
  subscriptionRequired?: boolean;
}

export interface SceneItem {
  id: string;
  assetId: string;
  name: string;
  category?: VfxCategory;
  color?: string;
  anchor?: "preview";
  /** Held by an actor: x, y, z then count from the bone, along its axes. */
  socketBinding?: SocketBinding;
  triggerEvent?: TriggerEvent;
  /** Outside points of the design that actors move; the others move as the design's preview says. */
  pointBindings?: PointBinding[];
  /** The actors that are the outside models of the design; for the others stands what the design's preview says. */
  bodyBindings?: BodyBinding[];
  x: number;
  y: number;
  z: number;
  scale: number;
  intensity: number;
  startFrame: number;
  visible: boolean;
  rotation: number;
  sounds?: RowSound[];
  vfx?: VfxGraph;
  originPreset?: string;
  previewOnly?: boolean;
  unavailable?: UnavailableInfo;
  quality?: "low" | "medium" | "high";
  tags?: string[];
  description?: string;
}

/** An interface over the picture. */
export interface SceneUi {
  id: string;
  projectId: string;
  artboardId: string;
  from: number;
  to: number;
  order: number;
}

export interface Lens {
  mm: number;
  sensor?: number;
  fStop?: number;
  focus?: "subject" | number;
}
/** An actor or an effect, or what hangs on a bone of an actor. */
export type Subject = string | { actor: string; bone: string };
export interface Framing {
  subjects?: Subject[];
  fill: number;
  height?: [number, number];
  side: number;
  tilt: number;
  roll?: number;
  offset?: [number, number];
  follow: "start" | "always";
}
export interface Pose {
  position: Vec3;
  target: Vec3;
  roll?: number;
}
/** One camera of the scene, until the next one begins: found from what is to be seen (`frame`) or put somewhere (`pose`). */
export interface Shot {
  id: string;
  name: string;
  from: number;
  lens: Lens;
  frame?: Framing;
  pose?: Pose;
  move?: { to: { lens?: Partial<Lens>; frame?: Partial<Framing>; pose?: Partial<Pose> }; ease: string };
  /** Frames it goes over from the shot before. Left out it is a cut. */
  blend?: number;
}

/** A scene as it is stored: core_daemon/scene_design/schema.py says what every field means and may hold. */
export interface PlayerAction {
  key: string;
  clipIndex?: number;
  itemIds: string[];
  interfaceIds: string[];
  audioIds: string[];
  actionFrom: number;
  actionTo: number;
  actionSpeed: number;
}
export interface ScenePlayer {
  actorId: string;
  idleClip?: number;
  moveClip?: number;
  metresPerSecond: number;
  cameraPosition: Vec3;
  cameraTarget: Vec3;
  actions: PlayerAction[];
}
export interface SceneControls {
  actorId: string;
  keys: Record<"forward" | "backward" | "left" | "right", string>;
  hudIds: string[];
  players: ScenePlayer[];
}

export interface Scene {
  controls?: SceneControls;
  version: 2;
  name: string;
  fps: number;
  frames: number;
  /** Size of the picture in pixels. */
  frame: { width: number; height: number };
  actors: SceneActor[];
  items: SceneItem[];
  audioClips: SceneAudioClip[];
  audioCues?: SceneAudioCue[];
  ui: SceneUi[];
  shots: Shot[];
  /** Ground, sky and lamps. */
  set: Record<string, unknown>;
  customAssets?: Asset[];
}

/** The camera of every frame, one row of numbers after the other (core_daemon/scene_design/camera.py). */
export interface CameraTrack {
  width: number;
  height: number;
  fps: number;
  frames: number;
  position: number[];
  rotation: number[];
  /** Degrees from the lower to the upper edge of the picture. */
  fov: number[];
  /** Metres from the lens. */
  focus: number[];
  /** Frames the picture jumps to. Into every other frame it goes over evenly. */
  cuts: number[];
  /** `to` is the last frame of the shot. */
  shots: { id: string; from: number; to: number; fStop: number | null }[];
  findings: ShotFinding[];
}
export interface ShotFinding {
  code: string;
  shotId: string;
  frame: number;
  what: string;
}

export interface SavedSceneSummary {
  id: string;
  name: string;
  description: string;
  actorCount: number;
  vfxCount: number;
  audioCount: number;
  createdAt: number;
  updatedAt: number;
  revision: number;
  projectId?: string;
}
