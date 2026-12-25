import { createContext, useContext } from "react";
import { X } from "lucide-react";
import { useT } from "../i18n";
import FormatFields, { Amount, Choice, ColorField, type EditorProps, type FieldForm } from "../shell/FormatFields";
import type { Subject } from "../types";
import type { SceneField, SceneFields } from "./format";
import { axisLabels, fieldHint, fieldLabel, optionLabel } from "./labels";

/** Forms for the parts of a scene, built from the tables it is checked with (`GET /production/scene/format`). */
export type Values = Record<string, unknown>;
/** What a shot can be of. */
export interface Things {
  actors: { id: string; name: string; bones: string[] }[];
  items: { id: string; name: string }[];
  /** Metres from the lens to what the camera is sharp on now, null while that is not known. */
  away: number | null;
}
const ThingsContext = createContext<Things>({ actors: [], items: [], away: null });

const METRES = { type: "number", min: 0.01, max: 10000, unit: "m" };
function Focus({ value, label, onChange }: EditorProps) {
  const t = useT();
  const { away } = useContext(ThingsContext);
  return (
    <>
      <select className="fill" aria-label={label} value={value === "subject" ? "subject" : "distance"} onChange={(e) => onChange(e.target.value === "subject" ? "subject" : away)}>
        <option value="subject">{optionLabel("subject")}</option>
        <option value="distance" disabled={away === null}>{t("固定距离")}</option>
      </select>
      {typeof value === "number" && <Amount value={value} spec={METRES} label={t("对焦距离")} onChange={onChange} />}
    </>
  );
}

const ownerOf = (subject: Subject) => (typeof subject === "string" ? subject : subject.actor);
const same = (a: Subject, b: Subject) => JSON.stringify(a) === JSON.stringify(b);
function Subjects({ value, label, onChange }: EditorProps) {
  const t = useT();
  const things = useContext(ThingsContext);
  const rows = value as Subject[], all = [...things.actors, ...things.items];
  const put = (i: number, next: Subject | null) => onChange(rows.flatMap((row, k) => (k !== i ? [row] : next === null ? [] : [next])));
  const free = all.filter((one) => !rows.some((row) => row === one.id));
  return (
    <div className="scene-subjects">
      {rows.map((row, i) => {
        const bones = things.actors.find((one) => one.id === ownerOf(row))?.bones ?? [], bone = typeof row === "string" ? "" : row.bone;
        return (
          <div key={JSON.stringify(row)} className="scene-subject">
            <span className="name" title={all.find((one) => one.id === ownerOf(row))?.name}>{all.find((one) => one.id === ownerOf(row))?.name ?? ownerOf(row)}</span>
            {(bones.length > 0 || bone) && (
              <select aria-label={t("{name}的哪一部分", { name: ownerOf(row) })} value={bone} onChange={(e) => {
                const next: Subject = e.target.value ? { actor: ownerOf(row), bone: e.target.value } : ownerOf(row);
                if (!rows.some((other) => same(other, next))) put(i, next);
              }}>
                <option value="">{t("整个")}</option>
                {bone && !bones.includes(bone) && <option value={bone}>{bone}</option>}
                {bones.map((one) => <option key={one} value={one}>{one}</option>)}
              </select>
            )}
            {rows.length > 1 && (
              <button type="button" className="ibtn cmp" title={t("移除")} aria-label={t("移除")} onClick={() => put(i, null)}><X className="i sm" aria-hidden /></button>
            )}
          </div>
        );
      })}
      {free.length > 0 && (
        <select className="fill" aria-label={t("{name}：再加一个", { name: label })} value="" onChange={(e) => e.target.value && onChange([...rows, e.target.value])}>
          <option value="">{t("再加一个…")}</option>
          {free.map((one) => <option key={one.id} value={one.id}>{one.name}</option>)}
        </select>
      )}
    </div>
  );
}

/** The colour of the haze: one of its own, or that of what is behind it. */
function Haze({ value, label, onChange }: EditorProps) {
  const t = useT();
  const own = typeof value === "string" && value !== "sky";
  return (
    <>
      <Choice value={value === undefined ? undefined : own ? "own" : "sky"} label={label} onChange={(kind) => onChange(kind === "sky" ? "sky" : own ? value : "#FFFFFF")}
        options={[{ value: "sky", label: t("取背后的颜色") }, { value: "own", label: t("自选颜色") }]} />
      {own && <ColorField value={value} label={label} onChange={onChange} />}
    </>
  );
}

export const FORM: FieldForm = {
  label: fieldLabel,
  hint: fieldHint,
  option: optionLabel,
  axes: (_owner, name) => axisLabels(name),
  editors: { focus: Focus, subjects: Subjects, haze: Haze },
};

/** The fields of a group. Those that may be left out are only shown when they are there, and can be added; `begin` says
 * with what, undefined when that is not possible now. */
export function Fields({ owner, specs, value, things, begin, more, onChange }: {
  owner: string;
  specs: SceneFields;
  value: Values;
  things: Things;
  begin: (name: string, spec: SceneField) => unknown;
  /** What the choice of further fields says. */
  more?: string;
  onChange: (value: Values) => void;
}) {
  const t = useT();
  const first = (name: string) => begin(name, specs[name]);
  return (
    <ThingsContext.Provider value={things}>
      <FormatFields form={{ ...FORM, begin: (_owner, name) => first(name) }} owner={owner} specs={specs} values={value} more={more ?? t("更多设置")} addable={(name) => first(name) !== undefined}
        onChange={(name, next) => onChange(next === undefined ? Object.fromEntries(Object.entries(value).filter(([key]) => key !== name)) : { ...value, [name]: next })} />
    </ThingsContext.Provider>
  );
}
