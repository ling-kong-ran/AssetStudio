import type { PublishTarget } from "../coreApi";
import { t } from "../i18n";
import type { ProductionAsset } from "../useProduction";
import type { ActorPatch, AudioPatch, ItemPatch } from "../commandBus";
import type { ActorRole, AudioCategory, SceneAudioClip, SceneAudioCue, SocketBinding } from "../types";

/* Data, constants and pure helpers of the scene director (moved out of SceneDirectorStudio.tsx). */

export type HoldMode = SocketBinding["mode"];
export type AssetsTab = "models" | "animated" | "vfx" | "sfx";
export type InspectorTab = "inspector" | "ai" | "export";
/** What the drawer column shows; null means the drawer is closed. */
export type DrawerId = "outline" | "assets";
/** What the stage looks through. Only the shots are part of the scene. */
export type StageView = "shots" | "free" | "top";

/** How a scene gets into an engine. */
export type SceneWay = "project" | "package" | "send";
/** What an export or a delivery of a scene answers (core_daemon/scene_design/engines). */
export interface SceneExported {
  target: PublishTarget;
  path: string;
  /** What to open. A delivery has none. */
  open?: string;
  /** What the engine does differently, and what stayed out. */
  notes: string[];
  counts: { models: number; vfx: number; audio: number; interfaces: number; shots: number };
  updated?: boolean;
  reused?: boolean;
}

export interface AiFrameEditResponse {
  summary: string;
  vfxPatches: Array<{ id: string } & ItemPatch>;
  actorPatches: Array<{ id: string } & ActorPatch>;
  audioPatches: Array<{ id: string } & AudioPatch>;
  audioToAdd: Array<Partial<SceneAudioClip> & { audioId: string; url: string }>;
  audioCues: SceneAudioCue[];
}

export interface DragPayload {
  kind: "model" | "vfx" | "sfx";
  id: string;
  name: string;
  role?: ActorRole;
  url?: string;
  durationSec?: number;
  category?: AudioCategory;
  waveform?: number[];
}

export interface DraggingTimelineClip {
  kind: "actor" | "vfx" | "audio" | "cue";
  id: string;
  initialStartFrame: number;
  previewStartFrame: number;
  startX: number;
  laneWidth: number;
  moved: boolean;
}

export interface NearbyAttachSuggestion {
  itemId: string;
  itemName: string;
  actorId: string;
  actorName: string;
}

export interface FrameEditPopover {
  frame: number;
  instruction: string;
  screenshotDataUrl?: string;
  busy: boolean;
  summary: string;
}

export const DRAG_MIME = "application/x-assetstudio-drag";
export const RAIL_STORAGE_KEY = "asset-studio.v1.sd-rail-collapsed";
export const SECTIONS_STORAGE_KEY = "asset-studio.v1.sd-sections";

export const HOLD_MODES: ReadonlyArray<{ id: HoldMode; title: string; desc: string }> = [
  {
    id: "follow",
    get title() { return t("一直跟着骨骼"); },
    get desc() { return t("每一帧都停在骨骼的位置上。"); },
  },
  {
    id: "detach_at_start",
    get title() { return t("开始后留在原地"); },
    get desc() { return t("停在起始帧时骨骼所在的位置，之后不再移动。"); },
  },
];

export const ENGINE_EXPORT_TARGETS: ReadonlyArray<{
  id: PublishTarget;
  label: string;
  sub: string;
}> = [
  { id: "godot", label: "Godot 4", get sub() { return t("场景和 AnimationPlayer 时间轴"); } },
  { id: "blender", label: "Blender", get sub() { return t("场景文件和时间线"); } },
  { id: "unity", label: "Unity", get sub() { return t("场景和 Timeline"); } },
  { id: "unreal", label: "Unreal UE5", get sub() { return t("关卡和 Level Sequence"); } },
];

export function aiDirectorSuggestions(): string[] {
  return [
    t("把当前选中特效调亮一倍并提前 4 帧触发"),
    t("在当前帧加一声铃铛音效"),
    t("将特效放大到 1.4 倍并微调至金橙色"),
    t("将选中角色的播放速度设为 1.2 倍"),
  ];
}

/* ---------- time ---------- */

/** The time line of a scene, with a short hatched stretch behind its end. */
export function timeScale(fps: number, frames: number) {
  const span = frames + Math.max(6, Math.round(frames / 30));
  const clamp = (f: number) => (Number.isFinite(f) ? Math.max(0, Math.min(frames - 1, Math.round(f))) : 0);
  const digits = String(Math.max(99, Math.ceil(fps) - 1)).length;
  return {
    fps,
    frames,
    last: frames - 1,
    span,
    clamp,
    /** Seconds and frames, with the minutes in front once there are any. */
    clock(f: number): string {
      const at = clamp(f), seconds = Math.floor(at / fps), minutes = Math.floor(seconds / 60);
      const rest = `${String(seconds % 60).padStart(2, "0")}:${String(Math.floor(at - seconds * fps)).padStart(digits, "0")}`;
      return minutes ? `${minutes}:${rest}` : rest;
    },
    /** Where a frame begins, in percent of the lane. */
    x: (f: number) => (Math.max(0, Math.min(span, f)) / span) * 100,
    /** The frame at a share (0–1) of the lane. */
    at: (ratio: number) => clamp(Math.floor(Math.max(0, Math.min(1, ratio)) * span)),
    /** Frames that so many seconds take. */
    length: (seconds: number) => Math.max(1, Math.round(seconds * fps)),
  };
}
export type TimeScale = ReturnType<typeof timeScale>;

export function fNum(f: number): string {
  return String(f).padStart(3, "0");
}

/* ---------- assets ---------- */

export function isAnimatedModel(asset: ProductionAsset): boolean {
  if (
    asset.category === "character_anim" ||
    asset.category === "rigged_char" ||
    asset.category === "motion_clip"
  ) {
    return true;
  }
  if ((asset.skinCount ?? 0) > 0 || (asset.animationCount ?? 0) > 0) {
    return true;
  }
  const op =
    asset.operation && typeof asset.operation === "object"
      ? (asset.operation as Record<string, unknown>)
      : null;
  if (op) {
    const skins = Number(op.skinCount ?? op.skin_count ?? 0);
    const anims = Number(op.animationCount ?? op.animation_count ?? 0);
    if (skins > 0 || anims > 0) return true;
  }
  return false;
}

/** What a model from the library begins as. The inspector changes it. */
export const roleOf = (asset: ProductionAsset): ActorRole => (isAnimatedModel(asset) ? "character" : "prop");

export function readStoredMap<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch {
    // Browser localStorage can be unavailable or contain corrupt UI preference JSON.
    return fallback;
  }
}

export function writeStored(key: string, value: unknown) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // storage can be unavailable (private mode); the preference is then per session
  }
}
