import type { VfxGraph } from "./vfx";

export type VfxCategory = "战斗特效" | "环境特效" | "交互特效";

export type ActorRole = "character" | "prop" | "environment";
export type AudioCategory = "sfx" | "ambient" | "voice";

export interface SocketBinding {
  actorId: string;
  boneName: string;
  mode: "follow" | "detach_at_start";
}

/** Lets an actor move an outside point of an effect: a bone, or `Root` for the actor itself. */
export interface PointBinding {
  point: string;
  actorId: string;
  boneName: string;
  /** Metres along the axes of the bone, for a place that is no bone, such as the end of something it holds. */
  offset?: [number, number, number];
}

export const SOUND_WEIGHTS = ["light", "medium", "heavy"] as const;

/** The sound chosen for an actor or an effect; auto-foley places it (core_daemon/sfx_engine.py, `sound`). */
export interface RowSoundSpec {
  soundClass: string;
  /** One of the class's materials, "" for a class without any. */
  material: string;
  weight: "light" | "medium" | "heavy";
  /** Frames after the start of the row. */
  at?: number;
  /** Marker of the effect it plays at, instead of `at`. */
  marker?: string;
  volume?: number;
  durationSec?: number;
  name?: string;
}

export interface SceneActor {
  id: string;
  assetId: string;
  name: string;
  role: ActorRole;
  x: number;
  y: number;
  z: number;
  rotation: number;
  scale: number;
  visible: boolean;
  clipIndex: number;
  startFrame: number;
  speed: number;
  loop: boolean;
  /** What the actor walks on and how heavily: auto-foley places footsteps only when both are chosen. */
  surface?: string;
  footstepWeight?: "light" | "medium" | "heavy";
  sound?: RowSoundSpec;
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
  waveform: number[];
}

export interface SceneAudioCue {
  id: string;
  startFrame: number;
  soundClass: string;
  material?: string;
  weight?: string;
  name: string;
  reason: string;
  unfilledReason: string;
  linkedTargetName?: string;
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
  category: VfxCategory;
  color: string;
  /** x and z are local offsets when a preview anchor or socketBinding is bound. */
  anchor?: "preview";
  socketBinding?: SocketBinding;
  /** Outside points of the design that actors move; the others move as the design's preview says. */
  pointBindings?: PointBinding[];
  x: number;
  y: number;
  z: number;
  scale: number;
  intensity: number;
  startFrame: number;
  visible: boolean;
  rotation: number;
  sound?: RowSoundSpec;
  vfx?: VfxGraph;
  originPreset?: string;
  previewOnly?: boolean;
  unavailable?: UnavailableInfo;
}

export interface Composition {
  id: string;
  name: string;
  items: SceneItem[];
  actors?: SceneActor[];
  audioClips?: SceneAudioClip[];
  audioCues?: SceneAudioCue[];
  customAssets?: Asset[];
  savedAt: number;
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
  projectId?: string;
}
