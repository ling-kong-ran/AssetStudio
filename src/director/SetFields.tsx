import { useEffect, useRef, useState } from "react";
import { Box, Plus, TriangleAlert, Upload, X } from "lucide-react";
import { apiJson } from "../coreApi";
import { tcName, useT } from "../i18n";
import { presetDescription, presetName, usePresetList, type PresetEntry } from "../presets";
import { FORM } from "../scene/Fields";
import type { SceneField, SceneFields } from "../scene/format";
import { setAxes, setHint, setLabel, setOption } from "../scene/setLabels";
import { FieldValue, type EditorProps, type FieldForm, type FieldSpec } from "../shell/FormatFields";
import type { Scene } from "../types";
import { presetThumbUrl } from "../vfxPresets";
import { useDaemonImage, useSeen } from "../workflow/ui";
import { Section } from "./controls";
import { useDirectorContext } from "./useDirector";
import MaterialButton from "../materials/MaterialButton";

/** A set that ships with the app: values that become those of the scene. */
interface SetPreset extends PresetEntry {
  assetId: string;
  description?: string;
  set: Scene["set"];
}

/** A picture of this computer that joins the library. */
function Picture({ value, label, onChange }: EditorProps) {
  const t = useT();
  const file = useRef<HTMLInputElement>(null);
  const [state, setState] = useState<{ busy: boolean; error: string }>({ busy: false, error: "" });
  const importPicture = async (chosen: File) => {
    onChange((await apiJson<{ id: string }>("/production/scene/pictures", { method: "POST", body: chosen })).id);
  };
  const add = async (chosen: File) => {
    setState({ busy: true, error: "" });
    try {
      await importPicture(chosen);
      setState({ busy: false, error: "" });
    } catch (error) {
      setState({ busy: false, error: error instanceof Error ? error.message : String(error) });
    }
  };
  return (
    <div className="ff-stack">
      <button type="button" className="btn btn-secondary has-icon" disabled={state.busy} aria-label={label} title={value} onClick={() => file.current?.click()}>
        <Upload className="i sm" aria-hidden />
        <span className="trunc">{state.busy ? t("正在加入图片") : value ? t("换一张图片") : t("选择图片")}</span>
      </button>
      <MaterialButton disabled={state.busy} onPick={importPicture} />
      <input ref={file} type="file" hidden accept=".png,.jpg,.jpeg,.webp,.hdr" onChange={(e) => {
        const [chosen] = e.target.files ?? [];
        e.target.value = "";
        if (chosen) void add(chosen);
      }} />
      {state.error && <p className="ff-said" role="alert">{state.error}</p>}
    </div>
  );
}

function Model({ value, label, onChange }: EditorProps) {
  const t = useT();
  const { collapsedModels, models } = useDirectorContext();
  const offered = value === undefined || collapsedModels.some((one) => one.id === value), listed = models.find((one) => one.id === value)?.name;
  // One that is not listed is of another project or an earlier version, which have a name in the history, or it was deleted.
  const [found, setFound] = useState<{ id?: string; name?: string; gone?: boolean }>({});
  useEffect(() => {
    if (offered || listed) return;
    let live = true;
    void apiJson<{ revisions: Array<{ asset: string; name: string }> }>("/assets/" + encodeURIComponent(value) + "/history").then(
      ({ revisions }) => live && setFound({ id: value, name: revisions.find((one) => one.asset === value)?.name }),
      (error) => live && setFound({ id: value, gone: error.status === 404 }),
    );
    return () => { live = false; };
  }, [value, offered, listed]);
  const gone = !offered && !listed && found.id === value && found.gone, name = listed ?? (found.id === value ? found.name : undefined);
  return (
    <div className="ff-stack">
      <select className="fill" aria-label={label} value={value ?? ""} onChange={(e) => e.target.value && onChange(e.target.value)}>
        {value === undefined && <option value="">{t("请选择")}</option>}
        {!offered && <option value={value}>{gone ? t("已删除的模型（{id}）", { id: value }) : name ? tcName(name) : value}</option>}
        {collapsedModels.map((one) => <option key={one.id} value={one.id}>{tcName(one.name)}</option>)}
      </select>
      {gone && <p className="ff-said" role="alert">{t("模型 {id} 已经不在素材库里，布景里放不了它。换一个，或去掉这一项。", { id: value })}</p>}
    </div>
  );
}

const SET_FORM: FieldForm = {
  label: setLabel,
  hint: setHint,
  option: setOption,
  axes: setAxes,
  editors: { ...FORM.editors, picture: Picture, model: Model },
  // Of the two things that can be dealt out a row has one, and a lamp has one kind of colour.
  fits: (owner, name, values) => {
    const other = ({ spread: { asset: "solid", solid: "asset" }, lights: { color: "kelvin", kelvin: "color" } } as Record<string, Record<string, string>>)[owner]?.[name];
    return !other || values[other] === undefined;
  },
};
function SetThumb({ route }: { route?: string }) {
  const [ref, seen] = useSeen<HTMLSpanElement>(), url = useDaemonImage(seen ? route : null);
  return <span ref={ref} className="thumb">{url ? <img src={url} alt="" /> : <Box className="i thumb-ph" aria-hidden />}</span>;
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** Where the scene is: the sets that ship with the app as a beginning, and every value of the one the scene has. */
export default function SetFields({ specs }: { specs: SceneFields }) {
  const t = useT();
  const d = useDirectorContext();
  const { set } = d.studio;
  const { presets, error, skipped } = usePresetList<SetPreset>("/production/presets?family=set");
  const [open, setOpen] = useState<string | null>(null);
  const notes = d.builtSet && !d.setPending ? d.builtSet.about.notes : [];
  const put = (name: string, value: unknown) =>
    d.changeScene({ set: value === undefined ? Object.fromEntries(Object.entries(set).filter(([key]) => key !== name)) : { ...set, [name]: value } });
  return (
    <>
      <Section id="scene.set" title={t("布景")} collapsed={Boolean(d.collapsedSections["scene.set"])} onToggle={d.toggleSection}>
        {error && <div className="banner error">{error}</div>}
        {skipped && <p className="set-note" role="status"><TriangleAlert className="i sm" aria-hidden />{skipped}</p>}
        <div className="cards sets" role="group" aria-label={t("自带的布景")}>
          {presets.map((one) => {
            const on = same(one.set, set);
            return (
              <button key={one.id} type="button" className={`card${on ? " is-selected" : ""}`} aria-pressed={on} title={presetDescription(one)}
                onClick={() => on || d.changeScene({ set: structuredClone(one.set) })}>
                <SetThumb route={presetThumbUrl(one)} />
                <span className="info"><span className="title">{presetName(one)}</span></span>
              </button>
            );
          })}
        </div>
        <p className="section-note">{t("选一个会换掉整个布景，之后每一项都能单独改。")}</p>
        {notes.map((note) => <p key={note} className="set-note" role="status"><TriangleAlert className="i sm" aria-hidden />{note}</p>)}
      </Section>
      {Object.entries(specs).map(([name, spec]) => {
        const value = set[name], id = `set.${name}`;
        return (
          <Part key={name} name={name} spec={spec} value={value} collapsed={open !== id} onToggle={() => setOpen(open === id ? null : id)} onChange={(next) => put(name, next)} />
        );
      })}
    </>
  );
}

/** One part of the set below a head of its own. One that may be missing is added and taken away there. */
function Part({ name, spec, value, collapsed, onToggle, onChange }: { name: string; spec: SceneField; value: unknown; collapsed: boolean; onToggle: () => void; onChange: (value: unknown) => void }) {
  const t = useT();
  const title = setLabel("set", name), rows = spec.type === "rows", there = rows || !spec.optional || value !== undefined;
  return (
    <Section id={`set.${name}`} title={title} count={rows ? ((value as unknown[] | undefined)?.length ?? 0) : undefined} collapsed={collapsed} onToggle={onToggle} summary={there ? undefined : t("没有")}
      actions={!rows && spec.optional && value !== undefined && (
        <button type="button" className="ibtn cmp" title={t("去掉「{name}」", { name: title })} aria-label={t("去掉「{name}」", { name: title })} onClick={() => onChange(undefined)}><X className="i sm" /></button>
      )}>
      {!collapsed && <PartValue name={name} title={title} spec={spec} value={value} there={there} onChange={onChange} />}
    </Section>
  );
}

function PartValue({ name, title, spec, value, there, onChange }: { name: string; title: string; spec: SceneField; value: unknown; there: boolean; onChange: (value: unknown) => void }) {
  const t = useT();
  const [begun, setBegun] = useState(false);
  const hint = setHint("set", name);
  return (
    <div className="set-part">
      {hint && <p className="section-note">{hint}</p>}
      {there || begun
        ? <FieldValue key={String(value === undefined)} value={value} spec={spec as FieldSpec} owner="set" name={name} label={title} form={SET_FORM} onChange={(next) => onChange(spec.optional && Array.isArray(next) && !next.length ? undefined : next)} />
        : <button type="button" className="btn btn-quiet has-icon" onClick={() => setBegun(true)}><Plus className="i sm" aria-hidden />{t("加上")}</button>}
    </div>
  );
}
