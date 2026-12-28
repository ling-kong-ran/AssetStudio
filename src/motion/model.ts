import { t, tc, tcName } from "../i18n";
import type { ProductionAsset } from "../useProduction";
import type { PresetEntry } from "../presets";

export type MotionCategory = "locomotion" | "combat" | "interact" | "uncategorised";
export type MotionCategoryFilter = "all" | MotionCategory;
export type MotionGlyph = "walk" | "run" | "jump" | "combat" | "wave" | "pose" | "idle";

export interface SequenceEntry {
  uid: string;
  assetId: string;
  name: string;
  clipIndex?: number;
  speed: number;
  blendFrames: number;
}

export interface MotionPreset extends PresetEntry {
  id: string;
  name: string;
  duration: number;
  description: string;
  motionCategory?: string | null;
  skeletonStandard?: string | null;
}

export interface AiEngineStatus {
  textToMotion: {
    active: string;
    providers: Array<{ id: string; label: string; available: boolean; reason?: string }>;
  };
  videoMocap: {
    active: string;
    scipySmoothing: boolean;
    gvhmrAvailable: boolean;
  };
}

export type BoneReference = string | { assetId: string; node: number };

export interface RigMapInfo {
  modelId: string;
  rigType: string;
  skeletonStandard: string | null;
  availableStandards: string[];
  vrmDetected: boolean;
  needsRigMap: boolean;
  jointCount: number;
  hierarchy: Array<{ name: string; node: number; reference: BoneReference }>;
  mappingIssues: Record<string, string>;
  slots: Array<{ canonical: string; label: string; group: string }>;
  spatialProposal: Record<string, BoneReference>;
  spatialSlots: string[];
  savedMap: Record<string, BoneReference>;
  effectiveMap: Record<string, BoneReference>;
  effectiveNodes: Record<string, number>;
  coverage: { matched: number; total: number; missing: string[] };
}

export function cleanMotionTitle(raw: string): string {
  return raw.replace(/\.glb$/i, "").trim();
}

/**
 * Display title of a stored motion or model name: cleaned, with a built-in clip name translated,
 * also after the "<model>_" prefix a retargeted clip gets ("Hero_自然行走循环"). Display only.
 */
export function motionTitle(raw: string): string {
  const title = cleanMotionTitle(raw);
  const shown = tcName(title);
  if (shown !== title) return shown;
  const cut = title.lastIndexOf("_");
  const tail = title.slice(cut + 1);
  return cut > 0 && tc(tail) !== tail ? title.slice(0, cut + 1) + tc(tail) : title;
}

/** Library bucket, kind label and row glyph from the asset's explicit `motionCategory` metadata field. */
export function classifyMotion(asset: Pick<ProductionAsset, "motionCategory"> | Pick<MotionPreset, "motionCategory">): { bucket: MotionCategory; badge: string; glyph: MotionGlyph } {
  const cat = String(asset.motionCategory ?? "").trim().toLowerCase();
  if (cat === "locomotion") {
    return { bucket: "locomotion", badge: t("移动"), glyph: "walk" };
  }
  if (cat === "combat") {
    return { bucket: "combat", badge: t("战斗"), glyph: "combat" };
  }
  if (cat === "interact") {
    return { bucket: "interact", badge: t("互动"), glyph: "wave" };
  }
  return { bucket: "uncategorised", badge: t("未分类"), glyph: "idle" };
}

export const QUICK_PROMPTS = [
  "向前自然行走两步，然后停下挥手打招呼", // i18n-ignore: example prompt text
  "快速奔跑后停下叉腰展示", // i18n-ignore: example prompt text
  "缓慢潜行前进然后原地起跳落地", // i18n-ignore: example prompt text
  "高举法杖召唤咏唱后重击砸地", // i18n-ignore: example prompt text
];

export const QUICK_PROMPT_LABELS: Record<string, string> = {
  get "向前自然行走两步，然后停下挥手打招呼"() { return t("走两步后挥手"); }, // i18n-ignore: key is the example prompt text
  get "快速奔跑后停下叉腰展示"() { return t("奔跑后叉腰"); }, // i18n-ignore: key is the example prompt text
  get "缓慢潜行前进然后原地起跳落地"() { return t("潜行后起跳"); }, // i18n-ignore: key is the example prompt text
  get "高举法杖召唤咏唱后重击砸地"() { return t("施法后重击"); }, // i18n-ignore: key is the example prompt text
};

/** Explicit finger poses for preview and retargeting (empty = keep original fingers). */
export function handPoseOptions() {
  return [
    { value: "", label: t("保持原手指（不修改）") },
    { value: "fist", label: t("紧握拳头") },
    { value: "weapon_grip", label: t("武器握持") },
    { value: "relaxed", label: t("自然微曲") },
    { value: "open_wave", label: t("招手张掌") },
    { value: "cast_claw", label: t("施法爪势") },
    { value: "point", label: t("食指指向") },
    { value: "bow_draw", label: t("拉弓勾弦") },
    { value: "gun_trigger", label: t("握枪扳机") },
  ];
}

/** One-click pairs of explicit left and right hand poses. */
export function handPosePresets(): Array<{ label: string; left: string; right: string }> {
  return [
    { label: t("保持原手指"), left: "", right: "" },
    { label: t("双拳紧握"), left: "fist", right: "fist" },
    { label: t("自然放松"), left: "relaxed", right: "relaxed" },
    { label: t("持械握姿"), left: "relaxed", right: "weapon_grip" },
    { label: t("施法张爪"), left: "cast_claw", right: "cast_claw" },
  ];
}

/** "F012": the frame readout of the stage and the dope sheet. */
export function frameLabel(frame: number): string {
  return "F" + String(Math.max(0, Math.round(frame))).padStart(3, "0");
}
