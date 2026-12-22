import { t } from "../i18n";
import { SOUND_WEIGHTS } from "../types";

/* Data shapes and pure helpers of the SFX workshop (types match core_daemon/sfx_engine.py). */

export interface SfxToSceneClip {
  id: string;
  name: string;
  url: string;
  durationSec: number;
  waveform?: number[];
  targetFrame?: number;
}

/** What a sound is for: a fixed vocabulary shared with auto-foley and the director (core_daemon/sfx_classes.py). */
export interface SoundClass {
  id: string;
  loop: boolean;
  materials: string[];
  /** The materials no enabled sound source can make; they are shown but cannot be chosen. */
  unavailableMaterials: string[];
  lengthSec: [number, number];
  loudness: number;
}

/** An explicit sound to render: a class, one of its materials ("" for a class without any) and a weight. */
export interface SoundSpec {
  soundClass: string;
  material: string;
  weight: string;
}

/** One layer of a rendered sound: a recipe voice or a library source, after its gain, offset and pitch. */
export interface LayerInfo {
  role: string;
  gainDb: number;
  offsetMs: number;
  enabled?: boolean;
  source?: string;
  pitchSt?: number;
  startMs?: number;
  waveform?: number[];
}

/** The user's changes to a layer, sent back on re-render (keyed by role). */
export interface LayerOverride {
  gainDb: number;
  offsetMs: number;
  enabled: boolean;
}
export type LayerOverrides = Record<string, LayerOverride>;

export interface SfxParams {
  weight: number;
  brightness: number;
  tightness: number;
  distance: number;
}

export interface GateFailure {
  code: string;
  value: unknown;
  limit: unknown;
}

export interface GateResult {
  pass: boolean;
  failures: GateFailure[];
  measures?: Record<string, number | null>;
}

export interface MasterReadout {
  lufsI?: number;
  lufsMMax?: number;
  truePeakDb?: number;
  tailDb?: number;
  durationSec?: number;
}

export interface Mastering {
  before: MasterReadout;
  after: MasterReadout;
  gainDb: number;
  limiterDb: number;
}

/** A stored sound this version cannot read. It is left out of the list and can only be deleted. */
export interface UnreadableSfx {
  id: string;
  name: string;
  detail: string;
}

export interface SfxRecord {
  id: string;
  name: string;
  prompt: string;
  category: string;
  archetype: string;
  durationSec: number;
  sampleRate: number;
  size: number;
  waveform: number[];
  spectrum?: number[];
  soundClass?: string;
  material?: string;
  weight?: string;
  seed?: number;
  layers?: LayerInfo[];
  params?: SfxParams;
  loop?: boolean;
  url: string;
  fileRoute?: string;
  engine?: string;
  warnings?: string[];
  gate?: GateResult | null;
  mastering?: Mastering | null;
  selection?: { selection?: { method?: string; order?: string[] } } | null;
  createdAt?: number;
  projectId?: string;
}

export interface EngineStatus {
  sources: string[];
  library?: { configured: boolean; sources: number };
  judge?: { mode: string; available: boolean };
  oggEncoder?: boolean;
}

export const DEFAULT_PARAMS: SfxParams = { weight: 50, brightness: 0, tightness: 50, distance: 0 };
export const WEIGHTS = SOUND_WEIGHTS;

export function engineName(engine: string | undefined): string {
  switch (engine) {
    case "recipe": return t("内置配方");
    case "layered": return t("采样分层");
    case "mastered": return t("母带处理");
    case "imported": return t("导入 WAV");
    case "legacy": return t("旧版合成");
    default: return t("来源未知");
  }
}

export function classLabel(id: string | undefined): string {
  switch (id) {
    case "footstep": return t("脚步");
    case "swing": return t("挥击");
    case "impact": return t("撞击");
    case "shot": return t("射击");
    case "explosion": return t("爆炸");
    case "cast": return t("施法");
    case "charge": return t("蓄力");
    case "land": return t("落地");
    case "roll": return t("翻滚");
    case "shatter": return t("碎裂");
    case "mechanism": return t("机关");
    case "ui_click": return t("界面点击");
    case "pickup": return t("拾取");
    case "ambience": return t("环境循环");
    default: return id ?? "";
  }
}

export function materialLabel(id: string): string {
  const names: Record<string, () => string> = {
    stone: () => t("石面"), grass: () => t("草地"), wood: () => t("木头"), metal: () => t("金属"), snow: () => t("雪地"),
    carpet: () => t("地毯"), water: () => t("水"), dirt: () => t("泥土"), blade: () => t("刀刃"), blunt: () => t("钝器"),
    cloth: () => t("布料"), flesh: () => t("肉体"), soft: () => t("软物"), pistol: () => t("手枪"), rifle: () => t("步枪"),
    shotgun: () => t("霰弹枪"), laser: () => t("激光"), fire: () => t("火"), ice: () => t("冰"), lightning: () => t("雷电"),
    arcane: () => t("奥术"), holy: () => t("神圣"), energy: () => t("能量"), leather: () => t("皮革"), glass: () => t("玻璃"),
    coin: () => t("硬币"), gem: () => t("宝石"), item: () => t("物品"), dungeon: () => t("地牢"), wind: () => t("风"),
    rain: () => t("雨"),
  };
  return names[id]?.() ?? id;
}

export function materialAvailable(cls: SoundClass, id: string): boolean {
  return !cls.unavailableMaterials.includes(id);
}

/** A material in a list of choices: one without a sound source says so. */
export function materialChoiceLabel(cls: SoundClass, id: string): string {
  return materialAvailable(cls, id) ? materialLabel(id) : t("{material}（还没有声音）", { material: materialLabel(id) });
}

/** The material a class starts with in the SFX workshop: the first one that has a sound, "" for a class without materials. */
export function firstMaterial(cls: SoundClass): string {
  return cls.materials.find((id) => materialAvailable(cls, id)) ?? "";
}

export function weightLabel(id: string): string {
  return id === "light" ? t("轻") : id === "heavy" ? t("重") : t("中");
}

export function roleLabel(role: string): string {
  const names: Record<string, () => string> = {
    body: () => t("主体"), onset: () => t("起势"), transient: () => t("瞬态"), tail: () => t("尾音"), ring: () => t("金属余韵"),
    low: () => t("低频冲击"), air: () => t("空气尾音"), crack: () => t("脆响"), cloth: () => t("衣料"), debris: () => t("碎屑"),
    roar: () => t("轰鸣"), rise: () => t("上升"), sparkle: () => t("闪光"), splash: () => t("水花"), gear: () => t("装备"),
    hit: () => t("撞击点"), mech: () => t("机械"),
  };
  return names[role]?.() ?? role;
}

/** Why a sound failed the technical gate, in words (codes come from core_daemon/sfx_quality.py). */
export function gateFailureLabel(code: string): string {
  switch (code) {
    case "truePeak": return t("真峰值超过 −1 dBTP");
    case "clipped": return t("有削波采样");
    case "tail": return t("结尾没有衰减到 −60 dB");
    case "leadSilence": return t("开头有静音");
    case "monoLoss": return t("合成单声道后变薄");
    case "events": return t("声音事件数不对");
    case "length": return t("长度超出这一类的范围");
    case "loudness": return t("响度偏离这一类的目标");
    case "dc": return t("有直流偏移");
    case "silent": return t("没有声音");
    case "loopSeam": return t("循环接缝不够平滑");
    default: return code;
  }
}

/** Layer tones cycle through the content tokens (tokens.css "content colours"), never the amber accent. */
export type LayerTone = "motion" | "sfx" | "vfx" | "note";
const TONES: LayerTone[] = ["sfx", "motion", "vfx", "note"];
export function layerTone(index: number): LayerTone {
  return TONES[index % TONES.length];
}

export interface VuTelemetry {
  l: number;
  r: number;
  peakL: number;
  peakR: number;
  clipL: boolean;
  clipR: boolean;
}

export const VU_SEGMENTS = 18;

export function overridesFrom(layers: LayerInfo[] | undefined): LayerOverrides {
  const out: LayerOverrides = {};
  for (const l of layers ?? []) out[l.role] = { gainDb: 0, offsetMs: 0, enabled: l.enabled !== false };
  return out;
}

/** Overrides with solo applied: a soloed set mutes every other layer. */
export function effectiveOverrides(overrides: LayerOverrides, solo: Record<string, boolean>): LayerOverrides {
  const anySolo = Object.values(solo).some(Boolean);
  const out: LayerOverrides = {};
  for (const [role, o] of Object.entries(overrides)) out[role] = { ...o, enabled: anySolo ? Boolean(solo[role]) && o.enabled : o.enabled };
  return out;
}

export function toApiRoute(url: string | undefined, id: string): string {
  if (url && url.startsWith("/__studio/api/")) {
    return url.slice("/__studio/api".length);
  }
  if (url && (url.startsWith("/production/") || url.startsWith("/audio/"))) {
    return url;
  }
  return `/production/sfx/file/${encodeURIComponent(id)}`;
}

export function toPlayableUrl(url: string | undefined, id: string): string {
  if (
    url &&
    (url.startsWith("/__studio/api/") ||
      url.startsWith("http://") ||
      url.startsWith("https://") ||
      url.startsWith("blob:"))
  ) {
    return url;
  }
  return `/__studio/api${toApiRoute(url, id)}`;
}

/** The scene drag/send payload of a rendered clip. */
export function clipPayload(clip: SfxRecord) {
  return {
    kind: "sfx" as const,
    id: clip.id,
    name: clip.name,
    url: toPlayableUrl(clip.url, clip.id),
    durationSec: clip.durationSec,
    category: "sfx" as const,
    prompt: clip.prompt,
    waveform: clip.waveform,
  };
}

export function downloadClipFile(clip: SfxRecord) {
  const a = document.createElement("a");
  a.href = toPlayableUrl(clip.url, clip.id);
  a.download = `${clip.name.replace(/[\\/:*?"<>|]/g, "_") || clip.id}.wav`;
  a.click();
}

export function randomSeed(): number {
  return Math.floor(Math.random() * 899999) + 100000;
}

export function formatTimecode(sec: number): string {
  const totalMs = Math.round(Math.max(0, Number.isFinite(sec) ? sec : 0) * 1000);
  const mins = Math.floor(totalMs / 60000);
  const remSec = Math.floor(totalMs / 1000) % 60;
  const ms = totalMs % 1000;
  return `${String(mins).padStart(2, "0")}:${String(remSec).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

export function sampleBipolarMiniPath(wf: number[] | undefined, gainScale = 1): string {
  if (!wf || wf.length < 2) return "";
  const points = wf.length;
  const vals = wf.map((peak) => Math.min(1, Math.max(0, peak * gainScale)));
  const w = 100;
  const mid = 50;
  const maxH = 44;
  const topPts: string[] = [];
  const botPts: string[] = [];
  for (let i = 0; i < points; i++) {
    const x = ((i / (points - 1)) * w).toFixed(2);
    const dy = vals[i] * maxH;
    topPts.push(`${x},${(mid - dy).toFixed(2)}`);
    botPts.unshift(`${x},${(mid + dy).toFixed(2)}`);
  }
  return `M ${topPts[0]} L ${topPts.slice(1).join(" L ")} L ${botPts.join(" L ")} Z`;
}

export function computePcmEnvelope(buf: AudioBuffer, buckets = 240): { max: number[]; rms: number[] } {
  const ch0 = buf.getChannelData(0);
  const ch1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : null;
  const len = ch0.length;
  const maxArr = new Array<number>(buckets).fill(0);
  const rmsArr = new Array<number>(buckets).fill(0);
  if (len === 0) return { max: maxArr, rms: rmsArr };

  for (let b = 0; b < buckets; b++) {
    const start = Math.floor((b / buckets) * len);
    const end = Math.min(len, Math.floor(((b + 1) / buckets) * len));
    let pk = 0;
    let sumSq = 0;
    let cnt = 0;
    for (let i = start; i < end; i++) {
      const left = ch0[i];
      const right = ch1 ? ch1[i] : left;
      pk = Math.max(pk, Math.abs(left), Math.abs(right));
      sumSq += (left * left + right * right) / 2;
      cnt++;
    }
    maxArr[b] = Math.min(1, pk);
    rmsArr[b] = Math.min(1, cnt > 0 ? Math.sqrt(sumSq / cnt) : 0);
  }
  return { max: maxArr, rms: rmsArr };
}

export function linearToMeterRatio(lin: number): number {
  if (lin <= 0.0005) return 0;
  const db = 20 * Math.log10(lin);
  // Map -54 dB .. 0 dB -> 0 .. 1
  return Math.max(0, Math.min(1, (db + 54) / 54));
}

/** Read a design token from the element's computed style (canvas drawing follows the theme). */
export function tokenOf(el: Element, name: string, fallback = "#888"): string {
  return getComputedStyle(el).getPropertyValue(name).trim() || fallback;
}
