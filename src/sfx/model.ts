import { t } from "../i18n";
import type { FieldSpecs } from "../shell/FormatFields";
import type { PresetEntry } from "../presets";

/* What the sound workshop gets from core_daemon/sound_design and how it reads it. */

export type SoundCategory = "sfx" | "ambient" | "voice";
export const CATEGORIES: readonly SoundCategory[] = ["sfx", "ambient", "voice"];
export const categoryLabel = (category: SoundCategory): string => ({ sfx: t("效果"), ambient: t("环境"), voice: t("人声和动物") })[category];

/** An entry of the library. Those of one `group` are takes of the same sound; "" stands alone. */
export interface SfxRecord {
  id: string;
  name: string;
  prompt: string;
  category: SoundCategory;
  durationSec: number;
  sampleRate: number;
  size: number;
  waveform: number[];
  createdAt: number;
  loop: boolean;
  designed: boolean;
  group: string;
  seed: number;
  tags: string[];
  source: "design" | "imported" | "sfx_recipe" | "sfx_layered" | "mastered";
  warnings: string[];
  url: string;
  projectId?: string;
}
export interface UnreadableSfx { id: string; name: string; detail: string }

/** A number, or keys [part of the layer's length, value]. */
export type Curve = number | [number, number][];
export interface SoundLayer {
  name: string;
  start?: number;
  seconds?: number;
  gain: Curve;
  source: { type: string; events?: { t: number }[]; clip?: string } & Record<string, unknown>;
  [field: string]: unknown;
}
export interface SoundMark { t: number; name: string; shows: string; onset?: boolean }
export interface SoundDesign {
  seconds: number;
  loop: boolean;
  loudness: number;
  marks?: SoundMark[];
  layers: SoundLayer[];
  [field: string]: unknown;
}
/** Where a recording a layer plays comes from: one that ships with the app, one of the library, one kept with a design. */
export type ClipSource = { presetId: string } | { audioId: string } | { recording: string };
export type Clips = Record<string, ClipSource>;

/** What was measured about a sound; decibels are relative to full scale, those of `octaves` to the loudest one. */
export interface Heard {
  seconds: number;
  loudness: number;
  peak: number;
  loudestAt: number;
  onsets: number[];
  octaves: Record<string, number>;
  layers: Record<string, { loudness: number; loudestAt: number }>;
}
/** What is wrong with a sound: `part` is a layer or a mark, `what` a sentence that names it, `fails` keeps it from being finished. */
export interface SoundIssue { part: string; at: number | null; what: string; fails: boolean }
export interface Rendered { audio: string; picture: string; seconds: number; heard: Heard; issues: SoundIssue[] }

/** A finished sound of `/production/presets`. */
export interface SoundPreset extends PresetEntry { category: SoundCategory; loop: boolean; seconds: number }
export interface SoundFormat {
  fields: FieldSpecs;
  /** Decibels at which nothing is left. */
  silent: number;
  /** Sources whose pitch can move, and filters that have a gain. */
  pitched: string[];
  withGain: string[];
  maxTakes: number;
  presets: { id: string; assetId: string; category: SoundCategory; design: SoundDesign }[];
}

export interface SfxToSceneClip {
  id: string;
  name: string;
  url: string;
  durationSec: number;
  category: SoundCategory;
  waveform: number[];
}

/** Rows of the library: the takes of one sound together, the newest sound first as the daemon lists them. */
export function grouped(items: SfxRecord[]): SfxRecord[][] {
  const rows = new Map<string, SfxRecord[]>();
  for (const item of items) {
    const key = item.group || item.id;
    rows.set(key, [...(rows.get(key) ?? []), item]);
  }
  return [...rows.values()].map((row) => row.sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true })));
}

export const lengthOf = (layer: SoundLayer, seconds: number) => layer.seconds ?? Math.max(0, seconds - (layer.start ?? 0));
/** The value of a curve at a part of the layer's length. */
export function at(curve: Curve, u: number): number {
  if (typeof curve === "number") return curve;
  const after = curve.findIndex(([time]) => time >= u);
  if (after === 0) return curve[0][1];
  if (after < 0) return curve[curve.length - 1][1];
  const [a, from] = curve[after - 1], [b, to] = curve[after];
  return from + ((to - from) * (u - a)) / (b - a);
}

/** Characters of the name of a sound that is made here, whose takes get a number behind it, and of an entry of the library. */
export const MADE_NAME = 48, ENTRY_NAME = 64;
/** The first `most` characters, none of them torn in two as `slice` would tear an emoji. */
export const shorten = (words: string, most: number) => Array.from(words).slice(0, most).join("");
/** A name of at most `most` characters that is not taken: "wind", "wind 2", ... */
export function freeName(name: string, taken: string[], most: number): string {
  let free = shorten(name, most);
  for (let n = 2; taken.includes(free); n++) free = `${shorten(name, most - `${n}`.length - 1)} ${n}`;
  return free;
}

export type LayerTone = "motion" | "sfx" | "vfx" | "note";
/** The colour of a layer tells what makes its sound. */
export const layerTone = (source: string): LayerTone => (({ tone: "motion", clip: "sfx", hits: "vfx" }) as Record<string, LayerTone>)[source] ?? "note";

export const fileRoute = (id: string, format: "wav" | "ogg" = "wav") => `/production/sfx/file/${encodeURIComponent(id)}${format === "ogg" ? "?format=ogg" : ""}`;
export const clipPayload = (clip: SfxRecord) => ({
  kind: "sfx" as const, id: clip.id, name: clip.name, url: clip.url, durationSec: clip.durationSec, category: clip.category, prompt: clip.prompt, waveform: clip.waveform,
});

export const randomSeed = () => Math.floor(Math.random() * 2 ** 31);

export function formatTimecode(sec: number): string {
  const ms = Math.round(Math.max(0, sec) * 1000), two = (n: number) => String(n).padStart(2, "0");
  return `${two(Math.floor(ms / 60000))}:${two(Math.floor(ms / 1000) % 60)}.${String(ms % 1000).padStart(3, "0")}`;
}

export function saveFile(bytes: ArrayBuffer, type: string, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([bytes], { type }));
  link.download = name.replace(/[\\/:*?"<>|]/g, "_");
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 15000);
}

// ---------------------------------------------------------------------------------------------------- drawing
export interface VuTelemetry { l: number; r: number; peakL: number; peakR: number; clipL: boolean; clipR: boolean }
export const VU_SEGMENTS = 18;

export function miniWave(points: number[] | undefined): string {
  if (!points?.length) return "";
  const step = 100 / Math.max(1, points.length - 1), tall = points.map((v) => Math.min(1, Math.abs(v)) * 48);
  const top = tall.map((v, i) => `${i ? "L" : "M"}${(i * step).toFixed(2)},${(50 - v).toFixed(2)}`);
  const back = tall.map((v, i) => `L${(i * step).toFixed(2)},${(50 + v).toFixed(2)}`).reverse();
  return `${top.join("")}${back.join("")}Z`;
}

export interface Envelope { max: number[]; rms: number[] }
export function envelopeOf(buffer: AudioBuffer, buckets: number): Envelope {
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, i) => buffer.getChannelData(i));
  const max: number[] = [], rms: number[] = [];
  for (let b = 0; b < buckets; b++) {
    const from = Math.floor((b * buffer.length) / buckets), to = Math.max(from + 1, Math.floor(((b + 1) * buffer.length) / buckets));
    let peak = 0, sum = 0, n = 0;
    for (const data of channels) {
      for (let i = from; i < to; i++) {
        const v = Math.abs(data[i] ?? 0);
        if (v > peak) peak = v;
        sum += v * v;
        n++;
      }
    }
    max.push(peak);
    rms.push(Math.sqrt(sum / Math.max(1, n)));
  }
  return { max, rms };
}

/** Linear level on the meter: -48 dB is its bottom. */
export function linearToMeterRatio(level: number): number {
  return level <= 0.0001 ? 0 : Math.max(0, Math.min(1, (20 * Math.log10(level) + 48) / 48));
}
export const tokenOf = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
