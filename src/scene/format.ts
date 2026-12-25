import { useEffect, useState } from "react";
import blankScene from "../../core_daemon/scene_design/blank.json" with { type: "json" };
import { apiJson } from "../coreApi";
import { t } from "../i18n";
import type { Scene } from "../types";

/**
 * The definitions behind a scene, as the daemon has them (core_daemon/scene_design/schema.py). The forms of the director
 * are built from them and the workspace checks its values with them, so both always hold what the daemon takes.
 */
export type SceneField = { optional?: boolean; nullable?: boolean; help?: string; unit?: string; standard?: unknown } & (
  | { type: "number" | "integer"; min: number; max: number }
  | { type: "vector"; min: number; max: number; size: number; rising?: boolean }
  | { type: "choice"; options: string[] }
  | { type: "group"; fields: SceneFields }
  /** `kinds`: the fields a row has beside `fields` because of its `type`. */
  | { type: "rows"; fields: SceneFields; kinds?: Record<string, SceneFields>; least?: number; most: number | null; once?: string }
  | { type: "variant"; options: Record<string, SceneFields> }
  | { type: "text" | "words" | "names" | "numbers" | "frames" | "subjects"; most: number | null }
  | { type: "flag" | "color" | "haze" | "picture" | "model" | "focus" | "actor" | "design" | "designs" }
);
export type SceneFields = Record<string, SceneField>;
export type SceneParts = "actors" | "items" | "audioClips" | "audioCues" | "ui" | "shots";
export type SceneFormat = { version: number; longest: number; eases: string[]; scene: SceneFields; blank: Omit<Scene, "name"> };

/** A new scene: the same file the daemon starts from. */
export const blank = (name: string): Scene => ({ ...structuredClone(blankScene as unknown as Omit<Scene, "name">), name });

let loaded: Promise<SceneFormat> | undefined;
let known: SceneFormat | null = null;
export function loadSceneFormat(): Promise<SceneFormat> {
  loaded ??= apiJson<SceneFormat>("/production/scene/format").then(
    (format) => (known = format),
    (error) => {
      loaded = undefined;
      throw error;
    },
  );
  return loaded;
}

/** The fields of one row of a list, null until the format is here. */
export const rowFields = (part: SceneParts): SceneFields | null => (known?.scene[part] as { fields: SceneFields } | undefined)?.fields ?? null;
export const sceneFormat = () => known;

/** The format, null until it has arrived, or why it did not. */
export function useSceneFormat(): { format: SceneFormat | null; error: string } {
  const [state, setState] = useState<{ format: SceneFormat | null; error: string }>({ format: known, error: "" });
  useEffect(() => {
    let live = true;
    loadSceneFormat().then(
      (format) => live && setState({ format, error: "" }),
      (error) => live && setState({ format: null, error: error instanceof Error ? error.message : String(error) }),
    );
    return () => {
      live = false;
    };
  }, []);
  return state;
}

export type SceneProblem = { path: string; message: string };
/** Ids a value may name. Left out, ties to other rows are not looked at. */
export type Named = { actors: ReadonlySet<string>; items: ReadonlySet<string> };
type Say = (path: string, message: string) => void;
const object = (value: unknown): value is Record<string, unknown> => value !== null && typeof value === "object" && !Array.isArray(value);
/** `most` null: as many as wanted. */
const within = (size: number, most: number | null) => most === null || size <= most;
const text = (value: unknown, most: number | null): boolean => typeof value === "string" && value.trim() !== "" && within(value.length, most);
const HEX = /^#[0-9a-fA-F]{6}$/;

function inRange(value: unknown, spec: { min: number; max: number }, path: string, say: Say, whole = false) {
  if (typeof value !== "number" || !Number.isFinite(value) || (whole && !Number.isInteger(value))) say(path, whole ? t("需要整数") : t("需要数字"));
  else if (value < spec.min || value > spec.max) say(path, t("需要在 {min} 到 {max} 之间", { min: spec.min, max: spec.max }));
}

const KINDS: { [K in SceneField["type"]]: (value: unknown, spec: SceneField & { type: K }, path: string, say: Say, named?: Named) => void } = {
  number: (value, spec, path, say) => inRange(value, spec, path, say),
  integer: (value, spec, path, say) => inRange(value, spec, path, say, true),
  vector(value, spec, path, say) {
    if (!Array.isArray(value) || value.length !== spec.size) return say(path, t("需要 {n} 个数字", { n: spec.size }));
    value.forEach((v, i) => inRange(v, spec, `${path}[${i}]`, say));
    if (spec.rising && value[0] > value[1]) say(path, t("起点不能大于终点"));
  },
  choice: (value, spec, path, say) => {
    if (!spec.options.includes(value as string)) say(path, t("只能是 {options}", { options: spec.options.join(", ") }));
  },
  flag: (value, _spec, path, say) => void (typeof value === "boolean" || say(path, t("需要 true 或 false"))),
  color: (value, _spec, path, say) => void ((typeof value === "string" && HEX.test(value)) || say(path, t("颜色写成 #RRGGBB"))),
  haze: (value, spec, path, say) => void (value === "sky" || KINDS.color(value, spec as never, path, say)),
  focus: (value, _spec, path, say) => void (value === "subject" || inRange(value, { min: 0.01, max: 10000 }, path, say)),
  picture: (value, _spec, path, say) => void (text(value, 160) || say(path, t("需要素材的 id"))),
  model: (value, _spec, path, say) => void (text(value, 160) || say(path, t("需要素材的 id"))),
  text: (value, spec, path, say) => void (text(value, spec.most) || say(path, spec.most === null ? t("不能是空的") : t("需要 1 到 {n} 个字符", { n: spec.most }))),
  words: (value, _spec, path, say) => void (typeof value === "string" || say(path, t("需要文字"))),
  names: (value, spec, path, say) => listed(value, spec.most, path, say, (one) => typeof one === "string"),
  numbers: (value, spec, path, say) => listed(value, spec.most, path, say, Number.isFinite),
  frames: (value, spec, path, say) => listed(value, spec.most, path, say, (one) => Number.isInteger(one) && (one as number) >= 0),
  design: (value, _spec, path, say) => void (object(value) || say(path, t("需要对象"))),
  designs: (value, _spec, path, say) => listed(value, null, path, say, (one) => object(one) && typeof one.id === "string"),
  actor: (value, _spec, path, say, named) => void (!named || named.actors.has(value as string) || say(path, t("场景里没有角色 {id}", { id: String(value) }))),
  subjects(value, _spec, path, say, named) {
    if (!Array.isArray(value) || !value.length) return say(path, t("需要至少 {least} 项", { least: 1 }));
    value.forEach((one, i) => {
      const id = object(one) ? one.actor : one;
      if (object(one) ? !text(one.bone, 160) || typeof id !== "string" : typeof id !== "string") say(`${path}[${i}]`, t("需要角色或特效的 id，或者 {actor, bone}"));
      else if (named && !named.actors.has(id as string) && (object(one) || !named.items.has(id as string))) say(`${path}[${i}]`, t("场景里没有 {id}", { id: String(id) }));
    });
  },
  group: (value, spec, path, say, named) => checkFields(value, spec.fields, path, say, named),
  rows(value, spec, path, say, named) {
    const least = spec.least ?? 1;
    if (!Array.isArray(value) || value.length < least || !within(value.length, spec.most))
      return say(path, spec.most === null ? t("需要至少 {least} 项", { least }) : t("需要 {least} 到 {most} 项", { least, most: spec.most }));
    value.forEach((row, i) => checkFields(row, { ...spec.fields, ...spec.kinds?.[row?.type] }, `${path}[${i}]`, say, named));
    const once = spec.once;
    if (once) value.forEach((row, i) => value.findIndex((other) => other?.[once] === row?.[once]) < i && say(`${path}[${i}].${once}`, t("{id} 重复", { id: String(row?.[once]) })));
  },
  variant(value, spec, path, say, named) {
    const fields = object(value) ? spec.options[value.type as string] : undefined;
    if (!fields) return say(`${path}.type`, t("只能是 {options}", { options: Object.keys(spec.options).join(", ") }));
    const { type: _type, ...rest } = value as Record<string, unknown>;
    checkFields(rest, fields, path, say, named);
  },
};

function listed(value: unknown, most: number | null, path: string, say: Say, fits: (one: unknown) => boolean) {
  if (!Array.isArray(value) || !within(value.length, most) || !value.every(fits)) say(path, t("列表里有不能用的内容"));
}

function check(value: unknown, spec: SceneField, path: string, say: Say, named?: Named) {
  if (value == null && (spec.optional || spec.nullable)) return;
  (KINDS[spec.type] as (value: unknown, spec: SceneField, path: string, say: Say, named?: Named) => void)(value, spec, path, say, named);
}

function checkFields(value: unknown, fields: SceneFields, path: string, say: Say, named?: Named) {
  if (!object(value)) return say(path, t("需要对象"));
  for (const key of Object.keys(value)) if (!Object.hasOwn(fields, key)) say(path, t("不认识的字段 {field}；可用 {fields}", { field: key, fields: Object.keys(fields).join(", ") }));
  for (const [key, spec] of Object.entries(fields)) {
    if (value[key] !== undefined) check(value[key], spec, `${path}.${key}`, say, named);
    else if (!spec.optional && !spec.nullable) say(path, t("缺少字段 {field}", { field: key }));
  }
}

/** What is wrong with one field of a scene or with one row of a list of it. Nothing before the format has arrived: the
 * daemon checks everything again. */
export function wrongField(key: keyof Scene, value: unknown, named?: Named): SceneProblem[] {
  const found: SceneProblem[] = [];
  if (known?.scene[key]) check(value, known.scene[key], key, (path, message) => found.push({ path, message }), named);
  return found;
}
export function wrongRow(part: SceneParts, row: unknown, named?: Named): SceneProblem[] {
  const found: SceneProblem[] = [], fields = rowFields(part);
  if (fields) checkFields(row, fields, part, (path, message) => found.push({ path, message }), named);
  return found;
}
