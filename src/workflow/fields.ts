import { getLocale, t } from "../i18n";
import type { AgentAttachment } from "../agentAttachments";
import type { DeclaredField, Said } from "./types";

/**
 * A field a person fills in, of the start form of a paid workflow or of a question of a run. Both are declared by the
 * daemon (core_daemon/workflow/package/forms.py, kinds/person.py) and drawn by AskedFields.tsx.
 */
export interface AskedField {
  id: string;
  label: string;
  /** What one value is: "text", "number", "segment" (yes or no), "select" (one of `options`), or a format such as "color", "picture", "model-asset". */
  type: string;
  /** The value is a list of these. */
  many?: boolean;
  /** It may be left empty: the value is then null. */
  optional?: boolean;
  /** What it has while nobody has filled it in. Undefined or null: it has to be filled in, unless it is optional. */
  value?: unknown;
  options?: Array<{ id: string | number | boolean; label: string }>;
  min?: number; max?: number; step?: number; unit?: string;
  /** How long a text, how many entries a list may be. */
  least?: number; most?: number;
  /** A text that may have several lines. */
  long?: boolean;
}

/** A file that was filled in. What the daemon gets of it is `type` and `path`; the rest is for its chip. */
export interface FilledFile { type: string; path: string; shown?: AgentAttachment }

/** The kinds of files a field may ask for, with the endings the daemon knows of each (core_daemon/workflow/files.py). */
export const FILE_ENDINGS: Record<string, string[]> = {
  picture: [".png", ".jpg", ".jpeg", ".webp", ".gif"],
  model: [".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz"],
  sound: [".wav", ".mp3", ".ogg", ".flac"],
  video: [".mp4", ".webm", ".mov"],
  file: [],
};

/** From this length on a text gets a box with several lines. */
const LONG = 400;
const ONE = { string: "text", integer: "number", number: "number", boolean: "segment" } as Record<string, string>;

/** A text of a package in the language of the page: Chinese for Taiwan, English for every other language it lacks. */
export function saidIn(texts: Said, locale: string = getLocale()): string {
  return texts[locale] ?? texts[locale === "zh-TW" ? "zh-CN" : "en"];
}

const yesOrNo = () => [{ id: true, label: t("是") }, { id: false, label: t("否") }];

/** A field of a start form. A type the page does not know keeps its name, and AskedFields says so in its place. */
export function declaredField(id: string, field: DeclaredField): AskedField {
  const kinds = [field.type].flat();
  const kind = kinds.find((one) => one !== "null") ?? "null";
  const entry = kind === "array" && field.items ? field.items : field;
  const one = kind === "array" ? [entry.type].flat().find((name) => name !== "null") ?? "null" : kind;
  const type = entry.enum ? "select" : entry.format ?? ONE[one] ?? one;
  const [least, most] = kind === "array" ? [field.minItems, field.maxItems] : [field.minLength, field.maxLength];
  return {
    id, label: saidIn(field.label), type, many: kind === "array", optional: kinds.includes("null"), value: field.default,
    options: entry.enum ? entry.enum.map((value) => ({ id: value, label: field.names?.[String(value)] ? saidIn(field.names[String(value)]) : String(value) }))
      : type === "segment" ? yesOrNo() : undefined,
    min: entry.minimum, max: entry.maximum, step: one === "integer" ? 1 : undefined, least, most,
    long: type === "text" && !((entry.maxLength ?? Infinity) < LONG),
  };
}

/** A field as a question of a run has it. Of a list, `items` says what one entry is. */
export interface QuestionField extends Omit<AskedField, "many"> { items?: string }

export function questionField({ items, ...field }: QuestionField): AskedField {
  if (field.type !== "array") return { ...field, long: field.type === "text" && !((field.most ?? Infinity) < LONG) };
  return { ...field, many: true, type: field.options ? "select" : items ?? "array", options: field.options ?? (items === "segment" ? yesOrNo() : undefined) };
}

const nothing = (value: unknown) => value === undefined || value === null || value === "" || (Array.isArray(value) && value.length === 0);

/** It has nothing that it needs: nobody has filled it in, and it neither may be empty nor has something to begin with. */
export function isOpen(field: AskedField, value: unknown): boolean {
  if (!nothing(value)) return Array.isArray(value) && value.some(nothing);
  if (field.optional) return false;
  // An empty text and an empty list are values too, where the field has something to begin with.
  return !(field.many || field.type === "text") || field.value === undefined || field.value === null || (field.least ?? 0) > 0;
}

/** Why what stands there cannot be taken, or "". */
export function wrongWith(field: AskedField, value: unknown): string {
  if (isOpen(field, value)) return Array.isArray(value) && value.length ? t("有一项还空着") : t("需要填写");
  if (nothing(value)) return "";
  const { least = 0, most = Infinity, min = -Infinity, max = Infinity } = field;
  if (Array.isArray(value)) {
    if (value.length < least) return t("至少要 {n} 项", { n: least });
    if (value.length > most) return t("最多 {n} 项", { n: most });
  } else if (field.type === "text") {
    if ((value as string).length < least) return t("至少要 {n} 个字", { n: least });
    if ((value as string).length > most) return t("最多 {n} 个字", { n: most });
  }
  if (field.type === "number") {
    for (const one of [value].flat() as number[]) {
      if (!Number.isFinite(one) || one < min || one > max) return t("要在这个范围里：{range}", { range: rangeOf(field) });
      if (field.step === 1 && !Number.isInteger(one)) return t("要填整数");
    }
  }
  return "";
}

/** "1–4", "≥ 1", "≤ 4", or "" without a limit. */
export function rangeOf({ min, max }: Pick<AskedField, "min" | "max">): string {
  if (min === undefined && max === undefined) return "";
  return max === undefined ? `≥ ${min}` : min === undefined ? `≤ ${max}` : `${min}–${max}`;
}

const isFilled = (value: unknown): value is FilledFile => typeof value === "object" && value !== null && "path" in value;

/** What the daemon gets of a value: a file without what its chip shows, and null for what is left empty. */
export function handedIn(field: AskedField, value: unknown): unknown {
  if (Array.isArray(value)) return value.map((one) => handedIn({ ...field, many: false }, one));
  if (isFilled(value)) return { type: value.type, path: value.path };
  return value === undefined || (value === "" && field.optional) ? null : value;
}
