import { useState, type ReactNode } from "react";
import { ArrowDown, ArrowUp, Copy, Plus, RotateCcw, Trash2, X } from "lucide-react";
import { formatNumber, t, useT } from "../i18n";
import CurvePlot, { type CurveKey } from "./CurvePlot";
import NumField from "./NumField";
import { CheckRow, Select, type SelectOption } from "./Plate";
import "./fields.css";

/**
 * Forms for anything that core_daemon/formats.py declares, built from the tables a format route hands out. A form knows
 * the kinds of formats.py; the kinds a format has of its own come as `editors`. Nothing is filled in: a field that is not
 * there is not shown until it is added, and a part is handed on when everything it needs is there.
 */
export interface FieldSpec {
  type: string;
  help?: string;
  optional?: boolean;
  min?: number;
  max?: number;
  unit?: string;
  size?: number;
  rising?: boolean;
  most?: number | null;
  /** A text that may run over several lines. */
  long?: boolean;
  least?: number;
  /** The field of a list that no two parts may have in common. */
  once?: string;
  /** Words of a choice, or the field sets of a variant by `type`. */
  options?: string[] | Record<string, FieldSpecs>;
  fields?: FieldSpecs;
  /** Of a list: the fields a part has beside `fields` because of its `type`. */
  kinds?: Record<string, FieldSpecs>;
}
export type FieldSpecs = Record<string, FieldSpec>;
export type FieldValues = Record<string, unknown>;

/** What one format brings: its words, its own kinds, and what a field begins with when a person adds it. */
export interface FieldForm {
  label: (owner: string, name: string) => string;
  hint?: (owner: string, name: string) => string | undefined;
  option: (name: string) => string;
  /** What the single numbers of a vector are called. */
  axes?: (owner: string, name: string) => string[] | undefined;
  editors?: Record<string, FieldEditor>;
  /** Undefined opens the field empty. A part that lacks something waits until a person has given it. */
  begin?: (owner: string, name: string, spec: FieldSpec) => unknown;
  /** Whether a missing field can stand beside those that are there. */
  fits?: (owner: string, name: string, values: FieldValues) => boolean;
}
export interface EditorProps {
  value: any;
  spec: FieldSpec;
  owner: string;
  name: string;
  label: string;
  form: FieldForm;
  /** Why the last change was refused, by the place inside of this field. */
  said?: Said;
  onChange: (value: unknown) => void;
}
export type FieldEditor = (props: EditorProps) => ReactNode;

const UNITS: Record<string, () => string> = { deg: () => "°", times: () => "×", shares: () => "%", frames: () => t("帧"), "frames per second": () => "FPS", semitones: () => t("半音"), cents: () => t("音分"), "dB per octave": () => t("dB/八度") };
export const unitLabel = (unit?: string) => (unit && UNITS[unit]?.()) ?? unit;

// ---------------------------------------------------------------------------------------------------- numbers
type Limits = Pick<FieldSpec, "type" | "min" | "max" | "unit">;
const digitsOf = (spec: Limits, by: number) => (spec.type === "integer" ? 0 : by === 100 ? 1 : spec.unit === "s" ? 3 : spec.min && spec.min > 0 ? Math.max(2, Math.ceil(-Math.log10(spec.min))) : 2);
function stepOf(spec: Limits, by: number): number {
  if (spec.type === "integer" || by === 100) return 1;
  const span = (spec.max ?? Infinity) - (spec.min ?? -Infinity);
  return spec.unit === "s" ? 0.01 : spec.unit === "m" || span <= 10 ? 0.05 : span <= 90 ? 0.1 : 1;
}

/** One number within its limits. `bare` leaves the unit out. */
export function Amount({ value, spec, label, bare, onChange }: { value?: number; spec: Limits; label: string; bare?: boolean; onChange: (value: number) => void }) {
  const by = spec.unit === "shares" ? 100 : 1;
  return (
    <NumField label={label} trim digits={digitsOf(spec, by)} step={stepOf(spec, by)} min={spec.min === undefined ? undefined : spec.min * by} max={spec.max === undefined ? undefined : spec.max * by}
      unit={bare ? undefined : unitLabel(spec.unit)} value={value === undefined ? undefined : value * by} onChange={(next) => onChange(by === 1 ? next : Number((next / by).toFixed(6)))} />
  );
}

/** Numbers that only make sense together. */
function Vector({ value, spec, owner, name, label, form, onChange }: EditorProps) {
  const [draft, setDraft] = useState<(number | undefined)[]>([]);
  const axes = form.axes?.(owner, name);
  const shown = Array.from({ length: spec.size! }, (_, i) => draft[i] ?? (value as number[] | undefined)?.[i]);
  return (
    <div className="ff-vector" data-size={spec.size}>
      {shown.map((one, i) => (
        <label key={i} className="ff-axis">
          {axes?.[i] && <span>{axes[i]}</span>}
          <Amount value={one} spec={spec} label={`${label} ${axes?.[i] ?? i + 1}`} bare={spec.size! > 2 || !!axes} onChange={(next) => {
            const all = shown.map((old, j) => (j === i ? next : old));
            const whole = all.every((n) => n !== undefined);
            setDraft(whole ? [] : all);
            // Pushed over the other end, both go along.
            if (whole) onChange(spec.rising && all[0]! > all[1]! ? [next, next] : all);
          }} />
        </label>
      ))}
    </div>
  );
}

/** One number, or the lowest and the highest one. */
function Range({ value, spec, label, onChange }: EditorProps) {
  const t = useT();
  const pair = Array.isArray(value);
  const [low, high] = pair ? (value as number[]) : [value as number | undefined, value as number | undefined];
  return (
    <div className="ff-stack">
      {pair ? (
        <div className="ff-vector" data-size={2}>
          <label className="ff-axis"><span>{t("从")}</span><Amount bare value={low} spec={spec} label={t("{name}最小", { name: label })} onChange={(next) => onChange([next, Math.max(next, high!)])} /></label>
          <label className="ff-axis"><span>{t("到")}</span><Amount bare value={high} spec={spec} label={t("{name}最大", { name: label })} onChange={(next) => onChange([Math.min(next, low!), next])} /></label>
        </div>
      ) : <Amount value={low} spec={spec} label={label} onChange={onChange} />}
      {low !== undefined && <CheckRow checked={pair} onChange={(on) => onChange(on ? [low, low] : low)}>{t("在两个值之间随机")}</CheckRow>}
    </div>
  );
}

const SHARE: Limits = { type: "number", min: 0, max: 1, unit: "shares" };
/** One number, or keys [part of the time, number]: drawn, and the picked one in numbers. */
function Curve({ value, spec, label, onChange }: EditorProps) {
  const t = useT();
  const [picked, setPicked] = useState(0);
  if (!Array.isArray(value)) {
    return (
      <div className="ff-stack">
        <Amount value={value} spec={spec} label={label} onChange={onChange} />
        {value !== undefined && <CheckRow checked={false} onChange={() => onChange([[0, value], [1, value]])}>{t("随时间变化")}</CheckRow>}
      </div>
    );
  }
  const keys = value as CurveKey[], i = Math.min(picked, keys.length - 1), [at, one] = keys[i];
  const put = (key: CurveKey) => onChange(keys.map((old, j) => (j === i ? key : old)));
  return (
    <div className="ff-stack">
      <CurvePlot keys={keys} label={label} min={spec.min!} max={spec.max!} octaves={spec.unit === "Hz" && spec.min! > 0} picked={i} onPick={setPicked} onChange={onChange} />
      <div className="ff-key">
        <Amount value={at} label={t("{name} 第 {n} 点的时间", { name: label, n: String(i + 1) })} onChange={(next) => put([next, one])}
          spec={{ ...SHARE, min: i ? keys[i - 1][0] + 0.005 : 0, max: i < keys.length - 1 ? keys[i + 1][0] - 0.005 : 1 }} />
        <Amount value={one} label={t("{name} 第 {n} 点", { name: label, n: String(i + 1) })} spec={spec} onChange={(next) => put([at, next])} />
        <button type="button" className="ibtn cmp" disabled={keys.length < 2} aria-label={t("去掉第 {n} 点", { n: String(i + 1) })} onClick={() => onChange(keys.filter((_, j) => j !== i))}><X className="i sm" /></button>
      </div>
      <CheckRow checked onChange={() => onChange(keys[0][1])}>{t("随时间变化")}</CheckRow>
    </div>
  );
}

// ---------------------------------------------------------------------------------------------------- choices and words
const OPEN = "";
/** One of several; what is not chosen yet says so. */
export function Choice({ value, label, options, onChange }: { value?: string; label: string; options: SelectOption[]; onChange: (value: unknown) => void }) {
  const t = useT();
  return (
    <Select className="fill" label={label} value={value ?? OPEN} onChange={(next) => next !== OPEN && onChange(next)}
      options={[...(value === undefined ? [{ value: OPEN, label: t("请选择") }] : []), ...options]} />
  );
}

/** From this length on a text may have several lines. */
const LONG = 400;
/** A text that must say something is only handed on when it does. `late` hands it on when the field is left. */
export function Words({ value, spec, label, late, onChange }: { value?: string; spec: FieldSpec; label: string; late?: boolean; onChange: (value: unknown) => void }) {
  const [draft, setDraft] = useState<string | null>(null);
  const put = (text: string) => {
    if (text !== "" || spec.type !== "text") onChange(text);
    else if (spec.optional) onChange(undefined);
  };
  const shown = draft ?? value ?? "";
  const field = {
    "aria-label": label, maxLength: spec.most ?? undefined, value: shown, onFocus: () => setDraft(value ?? ""),
    onChange: (e: { target: { value: string } }) => {
      setDraft(e.target.value);
      if (!late) put(e.target.value);
    },
    onBlur: () => {
      if (late && draft !== null && draft !== (value ?? "")) put(draft);
      setDraft(null);
    },
  };
  if (spec.long || (spec.most ?? 0) >= LONG) return <textarea className="input fill ff-words" rows={Math.min(6, Math.max(1, shown.split("\n").length))} {...field} />;
  return <label className="input fill"><input type="text" {...field} onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} /></label>;
}

// ---------------------------------------------------------------------------------------------------- colors
const HEX = /^#(?:[0-9a-f]{6}|[0-9a-f]{8})$/i;
/** Opens the color picker; the opacity stays. */
export function Swatch({ value, label, onChange }: { value?: string; label: string; onChange: (color: string) => void }) {
  return (
    <label className="ff-color">
      <input type="color" value={value?.slice(0, 7) ?? "#000000"} aria-label={label} onChange={(e) => onChange(e.target.value.toUpperCase() + (value?.slice(7) ?? ""))} />
      <span className="ff-chip" style={{ ["--chip" as string]: value ?? "transparent" }} />
    </label>
  );
}

/** A color from the picker or typed as #RRGGBB; with `alpha` its opacity as well. `plain` leaves out the picker. */
export function ColorField({ value, label, alpha, plain, onChange }: { value?: string; label: string; alpha?: boolean; plain?: boolean; onChange: (color: string) => void }) {
  const t = useT();
  const [draft, setDraft] = useState<string | null>(null);
  const share = value && value.length > 7 ? parseInt(value.slice(7), 16) : 255;
  return (
    <span className="ff-color-field">
      {!plain && <Swatch value={value} label={label} onChange={onChange} />}
      <label className={"input fill ff-hex" + (draft !== null && !HEX.test(draft) ? " is-invalid" : "")}>
        <input type="text" className="num" aria-label={t("{name}的色值", { name: label })} value={draft ?? value?.slice(0, 7).toUpperCase() ?? ""} placeholder="#RRGGBB" maxLength={alpha ? 9 : 7}
          onFocus={(e) => { setDraft(value?.slice(0, 7).toUpperCase() ?? ""); e.currentTarget.select(); }}
          onChange={(e) => {
            const typed = e.target.value.trim();
            setDraft(typed);
            if (HEX.test(typed)) onChange(typed.toUpperCase() + (typed.length === 7 ? (value?.slice(7) ?? "") : ""));
          }}
          onBlur={() => setDraft(null)} onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()} />
      </label>
      {alpha && value && (
        <NumField label={t("{name}的不透明度", { name: label })} unit="%" min={0} max={100} value={Math.round(share / 2.55)} onChange={(percent) => {
          const byte = Math.round(percent * 2.55);
          onChange(value.slice(0, 7) + (byte === 255 ? "" : byte.toString(16).padStart(2, "0").toUpperCase()));
        }} />
      )}
    </span>
  );
}

// ---------------------------------------------------------------------------------------------------- parts
/** The fields that one part of a list has. */
const fieldsOf = (spec: FieldSpec, row: FieldValues): FieldSpecs => ({ ...spec.fields!, ...spec.kinds?.[row.type as string] });

/** Whether everything a field needs is there. */
function whole(spec: FieldSpec, value: unknown): boolean {
  if (value === undefined) return false;
  const all = (fields: FieldSpecs, row: FieldValues) => Object.entries(fields).every(([name, inner]) => (row[name] === undefined ? inner.optional : whole(inner, row[name])));
  if (spec.type === "group") return all(spec.fields!, value as FieldValues);
  if (spec.type === "rows") return (value as FieldValues[]).every((row) => all(fieldsOf(spec, row), row));
  if (spec.type === "variant") return all((spec.options as Record<string, FieldSpecs>)[(value as { type: string }).type] ?? {}, value as FieldValues);
  return true;
}

/** What is there when a part is added: what its fields begin with, as far as they do. */
function begun(form: FieldForm, owner: string, fields: FieldSpecs): FieldValues {
  return Object.fromEntries(Object.entries(fields).flatMap(([name, spec]) => {
    if (spec.optional) return [];
    // A box that is not ticked says no.
    const first = started(form, owner, name, spec) ?? (spec.type === "flag" ? false : undefined);
    return first === undefined ? [] : [[name, first]];
  }));
}
export function started(form: FieldForm, owner: string, name: string, spec: FieldSpec): unknown {
  return form.begin?.(owner, name, spec) ?? (spec.type === "group" ? begun(form, name, spec.fields!) : spec.type === "rows" ? [begun(form, name, spec.fields!)] : undefined);
}

/** Says what a part still needs before it is handed on. */
function Lacks({ form, owner, fields, values }: { form: FieldForm; owner: string; fields: FieldSpecs; values: FieldValues }) {
  const t = useT();
  const names = Object.entries(fields).filter(([name, spec]) => !spec.optional && !whole(spec, values[name])).map(([name]) => form.label(owner, name));
  return names.length ? <p className="ff-lacks" role="status">{t("填完才会生效，还差：{names}", { names: names.join(t("、")) })}</p> : null;
}

type Said = Record<string, string>;
/** What was said about places inside of a field: `gain[1]` or `stroke.width` seen from there. */
const below = (said: Said | undefined, name: string): Said => Object.fromEntries(Object.entries(said ?? {}).flatMap(([path, words]) =>
  (path.startsWith(`${name}.`) ? [[path.slice(name.length + 1), words]] : path.startsWith(`${name}[`) ? [[path.slice(name.length), words]] : [])));

function Group({ value, spec, name, form, said, onChange }: EditorProps) {
  const [draft, setDraft] = useState<FieldValues | null>(whole(spec, value) ? null : (value as FieldValues | undefined) ?? {});
  const shown = draft ?? (value as FieldValues);
  return (
    <div className="ff-group">
      <FormatFields form={form} owner={name} specs={spec.fields!} values={shown} said={said} onChange={(field, next) => {
        const all = { ...shown, [field]: next };
        if (next === undefined) delete all[field];
        const ready = whole(spec, all);
        setDraft(ready ? null : all);
        if (ready) onChange(all);
      }} />
      <Lacks form={form} owner={name} fields={spec.fields!} values={shown} />
    </div>
  );
}

/** What tells parts without a name apart: their first number. */
function brief(fields: FieldSpecs, row: FieldValues): string {
  const first = Object.keys(fields).find((name) => typeof row[name] === "number");
  if (!first) return "";
  const { unit } = fields[first], value = row[first] as number;
  return `${formatNumber(unit === "shares" ? value * 100 : value, { maximumFractionDigits: 2 })} ${unitLabel(unit) ?? ""}`.trim();
}

/** A list of parts: each can be opened, moved and taken away. */
function Rows({ value, spec, name, label, form, said, onChange }: EditorProps) {
  const t = useT();
  const kept = (value as FieldValues[] | undefined) ?? [];
  const [draft, setDraft] = useState<FieldValues[] | null>(null);
  const rows = draft ?? kept;
  const [open, setOpen] = useState<number | null>(rows.length === 1 ? 0 : null);
  const put = (next: FieldValues[]) => {
    const ready = whole(spec, next);
    setDraft(ready ? null : next);
    if (ready) onChange(next);
  };
  const moved = (from: number, to: number) => {
    const next = [...rows];
    next.splice(to, 0, ...next.splice(from, 1));
    put(next);
    setOpen((cur) => (cur === from ? to : cur === to ? from : cur));
  };
  /** The same once more behind it, under a name that is still free. */
  const copy = (at: number) => {
    const next = structuredClone(rows[at]), { once } = spec;
    if (once && typeof next[once] === "string") {
      const base = (next[once] as string).replace(/-\d+$/, "");
      let n = 2;
      while (rows.some((row) => row[once] === `${base}-${n}`)) n++;
      next[once] = `${base}-${n}`;
    }
    put([...rows.slice(0, at + 1), next, ...rows.slice(at + 1)]);
    setOpen(at + 1);
  };
  const titled = Object.keys(spec.fields!).find((field) => ["text", "string"].includes(spec.fields![field].type));
  return (
    <div className="ff-rows">
      {rows.map((row, i) => (
        <div key={i} className={"ff-part" + (open === i ? " is-open" : "")}>
          <div className="ff-part-head">
            <button type="button" className="ff-part-name" aria-expanded={open === i} onClick={() => setOpen(open === i ? null : i)}>
              <span className="num">{i + 1}</span><span className="trunc">{(titled && (row[titled] as string)) || label}</span>{!titled && <span className="num">{brief(spec.fields!, row)}</span>}
            </button>
            <button type="button" className="ibtn cmp" disabled={!i} aria-label={t("上移第 {n} 项", { n: String(i + 1) })} onClick={() => moved(i, i - 1)}><ArrowUp className="i sm" /></button>
            <button type="button" className="ibtn cmp" disabled={i === rows.length - 1} aria-label={t("下移第 {n} 项", { n: String(i + 1) })} onClick={() => moved(i, i + 1)}><ArrowDown className="i sm" /></button>
            <button type="button" className="ibtn cmp" disabled={rows.length >= (spec.most ?? Infinity) || !!draft} aria-label={t("复制第 {n} 项", { n: String(i + 1) })} onClick={() => copy(i)}><Copy className="i sm" /></button>
            <button type="button" className="ibtn cmp is-danger" disabled={rows.length <= (spec.least ?? 1)} aria-label={t("删除第 {n} 项", { n: String(i + 1) })}
              onClick={() => { setOpen(null); put(rows.filter((_, j) => j !== i)); }}><Trash2 className="i sm" /></button>
          </div>
          {open === i && <>
            <FormatFields form={form} owner={name} specs={fieldsOf(spec, row)} values={row} said={below(said, `[${i}]`)} onChange={(field, next) => {
              const all: FieldValues = { ...row, [field]: next };
              if (next === undefined) delete all[field];
              // Of another kind it keeps what both have.
              const has = fieldsOf(spec, all);
              put(rows.map((old, j) => (j === i ? Object.fromEntries(Object.entries(all).filter(([one]) => one in has)) : old)));
            }} />
            <Lacks form={form} owner={name} fields={fieldsOf(spec, row)} values={row} />
          </>}
        </div>
      ))}
      <button type="button" className="btn btn-quiet has-icon ff-add" disabled={rows.length >= (spec.most ?? Infinity) || !!draft} onClick={() => {
        setOpen(rows.length);
        put([...rows, begun(form, name, spec.fields!)]);
      }}><Plus className="i sm" />{t("加一项")}</button>
    </div>
  );
}

/** A part whose `type` says which fields it has. What both types know stays when the type changes. */
function Variant({ value, spec, label, form, said, onChange }: EditorProps) {
  const sets = spec.options as Record<string, FieldSpecs>;
  const [draft, setDraft] = useState<FieldValues | null>(null);
  const shown = draft ?? (value as FieldValues | undefined);
  const put = (all: FieldValues) => {
    const ready = whole(spec, all);
    setDraft(ready ? null : all);
    if (ready) onChange(all);
  };
  return (
    <div className="ff-group">
      <Choice value={shown?.type as string | undefined} label={label} options={Object.keys(sets).map((type) => ({ value: type, label: form.option(type) }))} onChange={(type) => {
        const fields = sets[type as string];
        const same = Object.entries(shown ?? {}).filter(([field]) => fields[field] && fields[field].type === sets[shown!.type as string]?.[field]?.type);
        put({ type, ...begun(form, type as string, fields), ...Object.fromEntries(same) });
      }} />
      {shown && <FormatFields form={form} owner={shown.type as string} specs={sets[shown.type as string]} values={shown} said={said} onChange={(field, next) => {
        const all = { ...shown, [field]: next };
        if (next === undefined) delete all[field];
        put(all);
      }} />}
      {shown && <Lacks form={form} owner={shown.type as string} fields={sets[shown.type as string]} values={shown} />}
    </div>
  );
}

const EDITORS: Record<string, FieldEditor> = {
  number: Amount,
  integer: Amount,
  vector: Vector,
  range: Range,
  curve: Curve,
  text: Words,
  string: Words,
  color: ({ value, label, onChange }) => <ColorField value={value} label={label} onChange={onChange} />,
  choice: ({ value, spec, label, form, onChange }) => <Choice value={value} label={label} onChange={onChange} options={(spec.options as string[]).map((one) => ({ value: one, label: form.option(one) }))} />,
  flag: ({ value, spec, label, onChange }) => <CheckRow checked={!!value} onChange={(on) => onChange(on || !spec.optional ? on : undefined)}>{label}</CheckRow>,
  group: Group,
  rows: Rows,
  variant: Variant,
};
/** They get the whole width, below their name, and show themselves what was said about their fields. */
const PARTS = ["group", "rows", "variant"];

/** What changes one field, without its name: for a panel that has its own heads. */
export function FieldValue(props: EditorProps) {
  const Edit = { ...EDITORS, ...props.form.editors }[props.spec.type];
  return <Edit {...props} />;
}

/** So many fields can be added from buttons of their own, more come from a list. */
const FEW = 4;

/** The fields of one part. Optional ones are there when they have a value, and can be added. */
export default function FormatFields({ form, owner, specs, values, onChange, said = {}, addable, more, differs, wide = [] }: {
  form: FieldForm;
  /** Whose fields they are, for names that mean something else in one place. */
  owner: string;
  specs: FieldSpecs;
  values: FieldValues;
  /** Undefined takes the field away. */
  onChange: (name: string, value: unknown) => void;
  /** Why the last change was refused, by the path below this part: `gain`, `stroke.width`, `paths[2].d`. */
  said?: Said;
  /** Which of the missing fields can be added now, all when left out. */
  addable?: (name: string, spec: FieldSpec) => boolean;
  /** What the list of fields to add is called. */
  more?: string;
  /** For a part that says only what is different from another one: which fields differ, and how to have the original back.
   * One that differs and has no value goes without it. */
  differs?: { has: (name: string) => boolean; reset: (name: string) => void };
  /** Kinds of the format's own that get the whole width. */
  wide?: string[];
}) {
  const t = useT();
  const [opened, setOpened] = useState<FieldValues>({});
  const editors = { ...EDITORS, ...form.editors };
  const names = Object.keys(specs).filter((name) => editors[specs[name].type]);
  const shown = names.filter((name) => !specs[name].optional || values[name] !== undefined || name in opened || differs?.has(name));
  const free = names.filter((name) => !shown.includes(name) && (!addable || addable(name, specs[name])) && (!form.fits || form.fits(owner, name, values)));
  const add = (name: string) => {
    const spec = specs[name], first = started(form, owner, name, spec);
    if (whole(spec, first)) onChange(name, first);
    else setOpened((cur) => ({ ...cur, [name]: first }));
  };
  const close = (name: string) => setOpened((cur) => Object.fromEntries(Object.entries(cur).filter(([one]) => one !== name)));
  const label = more ?? t("添加属性");
  const elsewhere = Object.entries(said).filter(([path]) => !shown.includes(path.split(/[.[]/)[0]));
  return (
    <>
      {shown.map((name) => {
        const spec = specs[name], words = form.label(owner, name), Edit = editors[spec.type], changed = !!differs?.has(name);
        const without = changed && spec.optional && values[name] === undefined;
        const isPart = PARTS.includes(spec.type), isWide = isPart || wide.includes(spec.type);
        const inner = below(said, name), here = [said[name], ...(isPart ? [] : Object.values(inner))].filter(Boolean).join(t("；"));
        const put = (value: unknown) => {
          if (name in opened && value !== undefined) close(name);
          onChange(name, value);
        };
        const off = t("去掉「{name}」", { name: words }), back = t("「{name}」改回原来的", { name: words });
        const tools = (
          <>
            {changed && <button type="button" className="ibtn cmp ff-back" aria-label={back} title={back} onClick={() => differs!.reset(name)}><RotateCcw className="i sm" /></button>}
            {spec.optional && spec.type !== "flag" && !without && (
              <button type="button" className="ibtn cmp ff-off" aria-label={off} title={off} onClick={() => { close(name); if (values[name] !== undefined) onChange(name, undefined); }}><X className="i sm" /></button>
            )}
          </>
        );
        const edit = without && spec.type !== "flag" ? <span className="ff-none">{t("没有")}</span>
          : <Edit value={values[name] ?? opened[name]} spec={spec} owner={owner} name={name} label={words} form={form} said={inner} onChange={put} />;
        return (
          <div key={name} className={(isWide ? "ff-wide" : "prop top") + (changed ? " is-changed" : "") + (here ? " is-refused" : "")} data-field={`${owner}.${name}`}>
            <span className="k" title={form.hint?.(owner, name)}>{spec.type === "flag" ? "" : words}</span>
            {isWide && <span className="ff-tools">{tools}</span>}
            <div className="v">{edit}{!isWide && tools}</div>
            {here && <p className="ff-said" role="alert">{here}</p>}
          </div>
        );
      })}
      {elsewhere.map(([path, words]) => <p key={path} className="ff-said" role="alert">{path ? t("{name}：{text}", { name: form.label(owner, path), text: words }) : words}</p>)}
      {free.length > FEW ? (
        <Select className="ff-more" label={label} value={OPEN} display={<><Plus className="i sm" />{label}</>} onChange={(name) => name !== OPEN && add(name)}
          options={[{ value: OPEN, label }, ...free.map((name) => ({ value: name, label: form.label(owner, name) }))]} />
      ) : free.length > 0 && (
        <div className="ff-chips" role="group" aria-label={label}>
          {free.map((name) => (
            <button key={name} type="button" className="btn btn-quiet has-icon" title={form.hint?.(owner, name)} onClick={() => add(name)}><Plus className="i sm" />{form.label(owner, name)}</button>
          ))}
        </div>
      )}
    </>
  );
}
