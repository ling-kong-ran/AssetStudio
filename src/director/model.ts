import type { DirectorCameraPreset } from "../Viewport";
import type { PublishTarget } from "../coreApi";
import { t } from "../i18n";
import type { ProductionAsset } from "../useProduction";
import type { ActorRole, AudioCategory, SceneItem } from "../types";
import type { ActorPatch, AudioPatch } from "../commandBus";
import { FPS, LAST_FRAME, MAX_INTENSITY } from "../sceneLimits";
import type { VfxLayer } from "../vfx";

/* Data, constants and pure helpers of the scene director (moved out of SceneDirectorStudio.tsx). */

export type StageEnvironmentId = "studio" | "saltlake" | "aurora" | "lava" | "starport" | "sanctum";
export type VfxBindingMode = "follow" | "detach_at_start" | "align_motion_dir";
export type AssetsTab = "models" | "animated" | "vfx" | "sfx";
export type InspectorTab = "inspector" | "ai" | "export";
/** What the drawer column shows; null means the drawer is closed. */
export type DrawerId = "outline" | "assets" | "environment" | "camera";

export interface SfxLibraryEntry {
  id: string;
  name: string;
  url: string;
  durationSec: number;
  category: AudioCategory;
  prompt?: string;
  waveform: number[];
  projectId?: string;
}

export interface ExportBundleResponse {
  warnings?: string[];
  counts?: { models: number; audio: number; vfx: number };
  projectPath?: string;
  ok?: boolean;
  bundlePath?: string;
  path?: string;
  outputDir?: string;
  target?: string;
  sceneName?: string;
  summary?: string;
  manifest?: Record<string, unknown>;
  files?: string[];
}

export interface AiFrameEditResponse {
  ok?: boolean;
  summary?: string;
  reply?: string;
  vfxPatches?: Array<{ id: string; patch: Record<string, unknown> }>;
  audioToAdd?: Array<{
    id?: string;
    audioId?: string;
    name?: string;
    url?: string;
    startFrame?: number;
    durationSec?: number;
    volume?: number;
    category?: AudioCategory;
    prompt?: string;
    waveform?: number[];
  }>;
  audioPatches?: Array<{ id: string; patch: Record<string, unknown> }>;
  actorPatches?: Array<{ id: string; patch: Record<string, unknown> }>;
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
  kind: "actor" | "vfx" | "audio";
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
export const BIND_MODE_STORAGE_KEY = "asset-studio.v1.sd-bind-modes";
export const ENV_STORAGE_KEY = "asset-studio.v2.sd-stage-env";
export const QUALITY_STORAGE_KEY = "asset-studio.v1.sd-stage-quality";
export const CINEMATIC_STORAGE_KEY = "asset-studio.v1.sd-stage-post";
export const RAIL_STORAGE_KEY = "asset-studio.v1.sd-rail-collapsed";
export const SECTIONS_STORAGE_KEY = "asset-studio.v1.sd-sections";

export const STANDARD_BONES = [
  "Root",
  "RightHand",
  "LeftHand",
  "Chest",
  "Head",
  "Hips",
  "RightFoot",
  "LeftFoot",
] as const;

export const ENVIRONMENT_PRESETS: ReadonlyArray<{
  id: StageEnvironmentId;
  label: string;
  desc: string;
  /** Small render of the empty stage (public/stage/<id>/thumb.jpg). */
  thumb: string;
}> = [
  {
    id: "studio",
    get label() { return t("无缝影棚"); },
    get desc() { return t("实体 3D 弧形无影墙 + 标定地面圆盘 + 三点柔光箱"); },
    thumb: "./stage/studio/thumb.jpg",
  },
  {
    id: "saltlake",
    get label() { return t("镜面盐湖"); },
    get desc() { return t("日落时积水的盐沼：实时倒影、微波涟漪、低角度长影"); },
    thumb: "./stage/saltlake/thumb.jpg",
  },
  {
    id: "aurora",
    get label() { return t("极光雪原"); },
    get desc() { return t("夜色雪原：流动的极光与星空、飘雪、闪烁的雪面"); },
    thumb: "./stage/aurora/thumb.jpg",
  },
  {
    id: "lava",
    get label() { return t("熔岩裂谷"); },
    get desc() { return t("玄武岩间流动的熔岩裂缝、升腾火星、被火光映红的烟幕"); },
    thumb: "./stage/lava/thumb.jpg",
  },
  {
    id: "starport",
    get label() { return t("星港甲板"); },
    get desc() { return t("面向太空的舰船甲板：金属倒影、灯带、缓缓自转的行星与星云"); },
    thumb: "./stage/starport/thumb.jpg",
  },
  {
    id: "sanctum",
    get label() { return t("圣殿光束"); },
    get desc() { return t("高窗投下的光柱、光中浮尘、摇曳的火把与幽深石殿"); },
    thumb: "./stage/sanctum/thumb.jpg",
  },
];

export const STAGE_ENVIRONMENT_IDS: readonly StageEnvironmentId[] = ENVIRONMENT_PRESETS.map((env) => env.id);

export function parseEnvironmentId(raw: unknown): StageEnvironmentId | null {
  if (typeof raw !== "string") return null;
  return ENVIRONMENT_PRESETS.some((env) => env.id === raw) ? (raw as StageEnvironmentId) : null;
}

export function normalizeEnvironmentId(raw: unknown): StageEnvironmentId {
  const parsed = parseEnvironmentId(raw);
  if (!parsed) {
    throw new Error(
      `Unknown stage environment '${String(raw ?? "")}'; expected one of: ${STAGE_ENVIRONMENT_IDS.join(", ")}`,
    );
  }
  return parsed;
}

export const CAMERA_PRESETS: ReadonlyArray<{
  id: DirectorCameraPreset;
  label: string;
  /** Technical readout on the frame guide (not translated). */
  readout: string;
  title: string;
}> = [
  { id: "director", get label() { return t("主镜"); }, readout: "CAM-A · 35mm", get title() { return t("3/4 电影主镜视角"); } },
  { id: "closeup", get label() { return t("特写"); }, readout: "CAM-B · 85mm", get title() { return t("低机位戏剧特写"); } },
  { id: "top", get label() { return t("俯拍"); }, readout: "CAM-TOP · TAC", get title() { return t("战术俯拍总览"); } },
  { id: "orbit", get label() { return t("环绕"); }, readout: "CAM-ORB · RIG", get title() { return t("英雄环绕摇臂镜头"); } },
];

export const BINDING_MODE_OPTIONS: ReadonlyArray<{
  id: VfxBindingMode;
  title: string;
  short: string;
  desc: string;
}> = [
  {
    id: "follow",
    get title() { return t("全程跟随骨骼"); },
    get short() { return t("跟随"); },
    get desc() { return t("蓄力火球 / 武器附魔，每帧实时锁定骨骼位置。"); },
  },
  {
    id: "detach_at_start",
    get title() { return t("触发帧脱离原地"); },
    get short() { return t("脱离"); },
    get desc() { return t("砸地冲击波 / 剑气波 / 脚底扬尘，在起始帧采样脱离。"); },
  },
  {
    id: "align_motion_dir",
    get title() { return t("对齐挥动方向"); },
    get short() { return t("挥动方向"); },
    get desc() { return t("顺着 F-1 → F 骨骼挥动切线方向释放刀光与弹道。"); },
  },
];

export const ENGINE_EXPORT_TARGETS: ReadonlyArray<{
  id: PublishTarget;
  label: string;
  sub: string;
}> = [
  { id: "godot", label: "Godot 4", get sub() { return t("可运行工程 · 场景与音轨"); } },
  { id: "blender", label: "Blender", get sub() { return t("模型、动作与声音装配脚本"); } },
  { id: "unity", label: "Unity", get sub() { return t("交换包 · 手动导入"); } },
  { id: "unreal", label: "Unreal UE5", get sub() { return t("交换包 · 手动导入"); } },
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

/** Frames in the scene (0 … LAST_FRAME). */
export const SCENE_FRAMES = LAST_FRAME + 1;
/** The timeline draws a short hatched stretch after the scene end. */
export const TIMELINE_TAIL = 6;
const TIMELINE_SPAN = SCENE_FRAMES + TIMELINE_TAIL;

export function clampFrame(f: number): number {
  if (!Number.isFinite(f)) return 0;
  return Math.max(0, Math.min(LAST_FRAME, Math.round(f)));
}

export function fNum(f: number): string {
  return String(f).padStart(3, "0");
}

export function formatClock(f: number): string {
  const safe = clampFrame(f);
  const sec = Math.floor(safe / FPS);
  const rem = safe % FPS;
  return `${String(sec).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
}

/** Position of a frame boundary on the timeline, in percent of the lane width. */
export function frameX(f: number): number {
  return (Math.max(0, Math.min(TIMELINE_SPAN, f)) / TIMELINE_SPAN) * 100;
}

/** Frame under a horizontal ratio (0–1) of the lane width. */
export function ratioToFrame(ratio: number): number {
  return clampFrame(Math.floor(Math.max(0, Math.min(1, ratio)) * TIMELINE_SPAN));
}

/** Frames per lane width, for drag deltas. */
export function framesPerLane(): number {
  return TIMELINE_SPAN;
}

export function durationFrames(durationSec: number): number {
  return Math.max(6, Math.round(Math.max(0.2, durationSec) * FPS));
}

export function defaultWaveform(seedText: string, bars = 28): number[] {
  let h = 2166136261;
  for (let i = 0; i < seedText.length; i++) {
    h ^= seedText.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const out: number[] = [];
  for (let i = 0; i < bars; i++) {
    h = (Math.imul(1664525, h) + 1013904223) >>> 0;
    const env = Math.sin(((i + 0.5) / bars) * Math.PI);
    const val = 0.22 + ((h % 1000) / 1000) * 0.78 * (0.45 + 0.55 * env);
    out.push(Number(val.toFixed(2)));
  }
  return out;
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

export function inferActorRole(asset: ProductionAsset): ActorRole {
  if (asset.category === "scene_prop") return "environment";
  if (asset.category === "weapon_prop") return "prop";
  return "character";
}

export function collectLayerKeyframes(layer: VfxLayer): number[] {
  const set = new Set<number>();
  for (const node of layer.nodes) {
    for (const keys of Object.values(node.keys)) {
      for (const k of keys) {
        if (Number.isInteger(k.frame)) set.add(k.frame);
      }
    }
  }
  return Array.from(set).sort((a, b) => a - b);
}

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

/* ---------- patches from the AI frame edit ---------- */

export function sanitizeItemPatch(raw: Record<string, unknown>): Partial<SceneItem> {
  const out: Partial<SceneItem> = {};
  if (typeof raw.name === "string" && raw.name.trim()) out.name = raw.name.trim().slice(0, 80);
  if (typeof raw.color === "string" && /^#[0-9a-f]{6}$/i.test(raw.color)) out.color = raw.color;
  if (typeof raw.visible === "boolean") out.visible = raw.visible;
  if (typeof raw.x === "number" && Number.isFinite(raw.x)) out.x = Math.max(-100, Math.min(100, raw.x));
  if (typeof raw.y === "number" && Number.isFinite(raw.y)) out.y = Math.max(-20, Math.min(40, raw.y));
  if (typeof raw.z === "number" && Number.isFinite(raw.z)) out.z = Math.max(-100, Math.min(100, raw.z));
  if (typeof raw.rotation === "number" && Number.isFinite(raw.rotation)) out.rotation = raw.rotation;
  if (typeof raw.scale === "number" && Number.isFinite(raw.scale)) {
    out.scale = Math.max(0.05, Math.min(10, raw.scale));
  }
  if (typeof raw.intensity === "number" && Number.isFinite(raw.intensity)) {
    out.intensity = Math.max(0, Math.min(MAX_INTENSITY, raw.intensity));
  }
  if (typeof raw.startFrame === "number" && Number.isFinite(raw.startFrame)) {
    out.startFrame = clampFrame(raw.startFrame);
  }
  return out;
}

export function sanitizeActorPatch(raw: Record<string, unknown>): ActorPatch {
  const out: ActorPatch = {};
  if (typeof raw.name === "string" && raw.name.trim()) out.name = raw.name.trim().slice(0, 80);
  if (typeof raw.visible === "boolean") out.visible = raw.visible;
  if (typeof raw.loop === "boolean") out.loop = raw.loop;
  if (typeof raw.x === "number" && Number.isFinite(raw.x)) out.x = raw.x;
  if (typeof raw.y === "number" && Number.isFinite(raw.y)) out.y = raw.y;
  if (typeof raw.z === "number" && Number.isFinite(raw.z)) out.z = raw.z;
  if (typeof raw.rotation === "number" && Number.isFinite(raw.rotation)) out.rotation = raw.rotation;
  if (typeof raw.scale === "number" && Number.isFinite(raw.scale)) out.scale = Math.max(0.05, Math.min(15, raw.scale));
  if (typeof raw.speed === "number" && Number.isFinite(raw.speed)) out.speed = Math.max(0.1, Math.min(4, raw.speed));
  if (typeof raw.clipIndex === "number" && Number.isFinite(raw.clipIndex)) {
    out.clipIndex = Math.max(0, Math.round(raw.clipIndex));
  }
  if (typeof raw.startFrame === "number" && Number.isFinite(raw.startFrame)) {
    out.startFrame = clampFrame(raw.startFrame);
  }
  return out;
}

export function sanitizeAudioPatch(raw: Record<string, unknown>): AudioPatch {
  const out: AudioPatch = {};
  if (typeof raw.name === "string" && raw.name.trim()) out.name = raw.name.trim().slice(0, 80);
  if (typeof raw.muted === "boolean") out.muted = raw.muted;
  if (typeof raw.volume === "number" && Number.isFinite(raw.volume)) {
    out.volume = Math.max(0, Math.min(1.5, raw.volume));
  }
  if (typeof raw.startFrame === "number" && Number.isFinite(raw.startFrame)) {
    out.startFrame = clampFrame(raw.startFrame);
  }
  return out;
}

export function normalizeSfxEntry(raw: Record<string, unknown>): SfxLibraryEntry | null {
  const id = String(raw.id ?? raw.audioId ?? "").trim();
  if (!id) return null;
  const name = String(raw.name ?? raw.prompt ?? t("游戏音效")).trim();
  const url = String(raw.url ?? `/__studio/api/audio/${encodeURIComponent(id)}/file`);
  const durationSec =
    typeof raw.durationSec === "number" && Number.isFinite(raw.durationSec)
      ? Math.max(0.25, raw.durationSec)
      : typeof raw.duration_sec === "number" && Number.isFinite(raw.duration_sec)
        ? Math.max(0.25, raw.duration_sec)
        : 1.8;
  const catRaw = raw.category;
  if (catRaw !== "sfx" && catRaw !== "ambient" && catRaw !== "voice") {
    throw new Error(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
  }
  const category: AudioCategory = catRaw;
  const waveform =
    Array.isArray(raw.waveform) && raw.waveform.length > 0
      ? raw.waveform.map((n) => (typeof n === "number" && Number.isFinite(n) ? n : 0.4))
      : defaultWaveform(id + name);
  return {
    id,
    name,
    url,
    durationSec,
    category,
    prompt: typeof raw.prompt === "string" ? raw.prompt : undefined,
    waveform,
    projectId: typeof raw.projectId === "string" ? raw.projectId : undefined,
  };
}
