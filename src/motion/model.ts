import { t, tc, tcName } from "../i18n";
import type { ProductionAsset } from "../useProduction";
import type { PresetEntry } from "../presets";

export type MotionCategory = "locomotion" | "combat" | "interact" | "showcase";
export type MotionCategoryFilter = "all" | MotionCategory;
export type MotionGlyph = "walk" | "run" | "jump" | "combat" | "wave" | "pose" | "idle";

export interface SequenceEntry {
  uid: string;
  assetId: string;
  name: string;
  speed: number;
  blendFrames: number;
}

export interface MotionPreset extends PresetEntry {
  id: string;
  name: string;
  duration: number;
  description: string;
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

export interface RigMapInfo {
  modelId: string;
  skeletonKind: string;
  jointCount: number;
  targetBones: string[];
  slots: Array<{ canonical: string; label: string; group: string }>;
  autoMap: Record<string, string>;
  spatialSlots: string[];
  savedMap: Record<string, string>;
  effectiveMap: Record<string, string>;
  coverage: { matched: number; total: number; missing: string[] };
}

export function cleanMotionTitle(raw: string): string {
  return raw
    .replace(/\.glb$/i, "")
    .replace(/（2-Bone IK防滑）/g, "") // i18n-ignore: strips suffixes of stored motion names
    .replace(/（通用空手）/g, "") // i18n-ignore: strips suffixes of stored motion names
    .replace(/（互动动作）/g, "") // i18n-ignore: strips suffixes of stored motion names
    .replace(/（叉腰回眸）/g, "") // i18n-ignore: strips suffixes of stored motion names
    .trim();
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

/** Library bucket, kind label and row glyph of a motion, from its name and tags. */
export function classifyMotion(asset: ProductionAsset): { bucket: MotionCategory; badge: string; glyph: MotionGlyph } {
  const txt = `${asset.name} ${(asset.tags ?? []).join(" ")}`.toLowerCase();
  if (/奔跑|冲刺|run|sprint|dash/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "locomotion", badge: t("奔跑"), glyph: "run" };
  }
  if (/行走|走路|步态|蹲走|潜行|横移|后退|walk|sneak|strafe/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "locomotion", badge: t("移动"), glyph: "walk" };
  }
  if (/起跳|跳跃|jump|翻滚|闪避|侧闪|后跳|dodge|evade|roll/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "locomotion", badge: t("机动"), glyph: "jump" };
  }
  if (/攻击|技能|挥砍|斩|劈|刺|法杖|重击|召唤|战斗|大剑|双刀|长枪|拳|踢|拉弓|射击|手枪|火球|奥术|格挡|受击|倒地|slam|cast|combat|vortex|combo|sword|spear|bow|punch|kick|shield|hit|death/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "combat", badge: t("战斗"), glyph: "combat" };
  }
  if (/招手|挥手|打招呼|互动|欢呼|拾取|坐姿|交谈|鼓掌|思考|wave|greet|cheer|pickup|sit|clap|think/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "interact", badge: t("互动"), glyph: "wave" };
  }
  if (/摆拍|展示|海滩|走秀|catwalk|pose|showcase/.test(txt)) { // i18n-ignore: matches Chinese motion names and tags
    return { bucket: "showcase", badge: t("展示"), glyph: "pose" };
  }
  return { bucket: "showcase", badge: t("待机"), glyph: "idle" };
}

// i18n-ignore: example prompts are sent to the motion planner, which matches Chinese text
export const QUICK_PROMPTS = [
  "向前自然行走两步，然后停下挥手打招呼", // i18n-ignore: prompt sent to the motion planner
  "快速奔跑后停下叉腰展示", // i18n-ignore: prompt sent to the motion planner
  "缓慢潜行前进然后原地起跳落地", // i18n-ignore: prompt sent to the motion planner
  "高举法杖召唤咏唱后重击砸地", // i18n-ignore: prompt sent to the motion planner
];

export const QUICK_PROMPT_LABELS: Record<string, string> = {
  get "向前自然行走两步，然后停下挥手打招呼"() { return t("走两步后挥手"); }, // i18n-ignore: key is the planner prompt text
  get "快速奔跑后停下叉腰展示"() { return t("奔跑后叉腰"); }, // i18n-ignore: key is the planner prompt text
  get "缓慢潜行前进然后原地起跳落地"() { return t("潜行后起跳"); }, // i18n-ignore: key is the planner prompt text
  get "高举法杖召唤咏唱后重击砸地"() { return t("施法后重击"); }, // i18n-ignore: key is the planner prompt text
};

/** Finger poses the preview and the retarget understand. */
export function handPoseOptions() {
  return [
    { value: "auto", label: t("智能自动") },
    { value: "source", label: t("原动画手指") },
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

/** One-click pairs of left and right hand poses. */
export function handPosePresets(): Array<{ label: string; left: string; right: string }> {
  return [
    { label: t("智能匹配"), left: "auto", right: "auto" },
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
