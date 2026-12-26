import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ChevronDown, Loader2, Paperclip, Plus, X } from "lucide-react";
import { AttachmentChip } from "../AttachmentChip";
import { uploadAgentAttachment } from "../agentAttachments";
import { apiJson } from "../coreApi";
import { formatList, tcName, useT } from "../i18n";
import { ColorField } from "../shell/FormatFields";
import { belongsToMode, messageOf, type ProductionAsset } from "../useProduction";
import { FILE_ENDINGS, rangeOf, type AskedField, type FilledFile } from "./fields";

/** A new value, or what becomes of the one that stands there when it is put in: a file may arrive after other changes. */
export type Change = (next: unknown | ((now: unknown) => unknown)) => void;
interface ControlProps { field: AskedField; value: unknown; disabled?: boolean; onChange: Change }

/**
 * The control of a field a person fills in, the same in the start form of a paid workflow and in the questions of a
 * run. A type it does not know is named in its place; nothing else stands in for it.
 */
export function FieldControl(props: ControlProps) {
  const t = useT();
  const { field: f, value, disabled, onChange } = props;
  if (f.type in FILE_ENDINGS) return <FileControl {...props} />;
  if (f.many) return f.type === "select" ? <Several {...props} /> : <ListControl {...props} />;
  switch (f.type) {
    case "text":
      return f.long
        ? <textarea className="input fill ff-words" rows={2} aria-label={f.label} disabled={disabled} value={String(value ?? "")} placeholder={t("填写")} onChange={(e) => onChange(e.target.value)} />
        : <label className="input fill"><input aria-label={f.label} disabled={disabled} value={String(value ?? "")} placeholder={t("填写")} onChange={(e) => onChange(e.target.value)} /></label>;
    case "number":
      return <NumberControl {...props} />;
    case "segment":
      return (
        <span className="seg" role="radiogroup" aria-label={f.label}>
          {f.options?.map((o) => <button key={String(o.id)} type="button" role="radio" disabled={disabled} aria-checked={value === o.id} className={value === o.id ? "is-active" : undefined} onClick={() => onChange(o.id)}>{o.label}</button>)}
        </span>
      );
    case "select":
      return <Pick field={f} value={value} disabled={disabled} options={f.options ?? []} onChange={onChange} />;
    case "color":
      return (
        <span className="wf-clearable">
          <ColorField value={typeof value === "string" ? value : undefined} label={f.label} onChange={onChange} />
          {f.optional && typeof value === "string" && <Clear label={f.label} disabled={disabled} onClick={() => onChange(null)} />}
        </span>
      );
    case "model-asset": case "motion": case "scene":
      return <AssetControl {...props} />;
    default:
      return <span className="wf-unknown" role="alert">{t("这个版本的应用填不了「{type}」类型的内容", { type: f.type })}</span>;
  }
}

function Clear({ label, disabled, onClick }: { label: string; disabled?: boolean; onClick: () => void }) {
  const t = useT();
  const say = t("清空「{name}」", { name: label });
  return <button type="button" className="ibtn cmp" aria-label={say} title={say} disabled={disabled} onClick={onClick}><X className="i sm" /></button>;
}

/** With limits the browser's own number box, which steps; else what is typed stays, so "-" and "0." can be continued. The
 *  form gets the number, or "" while there is none. */
function NumberControl({ field: f, value, disabled, onChange }: ControlProps) {
  const range = rangeOf(f), about = [range, f.unit].filter(Boolean).join(" ");
  const [text, setText] = useState(String(value ?? ""));
  if (range || f.step === 1) {
    return (
      <label className="nf fill">
        <input type="number" className="v" aria-label={f.label} min={f.min} max={f.max} step={f.step ?? "any"} disabled={disabled}
          value={String(value ?? "")} onChange={(e) => onChange(e.currentTarget.value === "" ? "" : e.currentTarget.valueAsNumber)} />
        {about && <span className="u">{about}</span>}
      </label>
    );
  }
  return (
    <label className="nf fill">
      <input className="v" inputMode="decimal" aria-label={f.label} disabled={disabled} value={text} onChange={(e) => {
        const next = e.target.value.replace(/[^\d.-]/g, "");
        setText(next);
        onChange(next === "" || !Number.isFinite(Number(next)) ? "" : Number(next));
      }} />
      {about && <span className="u">{about}</span>}
    </label>
  );
}

const NONE = "";
/** One of several. What is not chosen yet says so; an optional one can be left out again. */
function Pick({ field: f, value, options, disabled, onChange }: ControlProps & { options: Array<{ id: string | number | boolean; label: string }> }) {
  const t = useT();
  const shown = options.find((o) => o.id === value);
  const open = value === undefined || value === null || value === "";
  return (
    <label className={"input select fill" + (disabled ? " is-disabled" : "")}>
      <span className="sel-val" title={shown?.label}>{shown?.label ?? (open ? f.optional ? t("不指定") : t("请选择") : String(value))}</span>
      <ChevronDown className="i chev" aria-hidden="true" />
      <select aria-label={f.label} disabled={disabled} value={shown ? String(shown.id) : NONE}
        onChange={(e) => onChange(e.target.value === NONE ? null : options.find((o) => String(o.id) === e.target.value)!.id)}>
        {f.optional ? <option value={NONE}>{t("不指定")}</option> : !shown && <option value={NONE} disabled>{open ? t("请选择") : String(value)}</option>}
        {options.map((o) => <option key={String(o.id)} value={String(o.id)}>{o.label}</option>)}
      </select>
    </label>
  );
}

const listOf = (value: unknown) => (Array.isArray(value) ? value : []);

/** Several of the choices, in the order they are offered in. */
function Several({ field: f, value, disabled, onChange }: ControlProps) {
  const on = listOf(value);
  return (
    <span className="chips" role="group" aria-label={f.label}>
      {f.options?.map((o) => {
        const chosen = on.includes(o.id);
        return (
          <button key={String(o.id)} type="button" className={"chip outline" + (chosen ? " is-active" : "")} aria-pressed={chosen}
            disabled={disabled || (!chosen && on.length >= (f.most ?? Infinity))}
            onClick={() => onChange(f.options!.map((one) => one.id).filter((id) => (id === o.id ? !chosen : on.includes(id))))}>{o.label}</button>
        );
      })}
    </span>
  );
}

/** A list of texts, numbers, colours or assets: one control for each, and one more on request. */
function ListControl({ field: f, value, disabled, onChange }: ControlProps) {
  const t = useT();
  const all = listOf(value);
  const put = (n: number, next: unknown) => onChange((now: unknown) => listOf(now).map((one, i) => (i === n ? (typeof next === "function" ? next(one) : next) : one)));
  return (
    <span className="ff-stack">
      {all.map((one, n) => (
        <span key={n} className="wf-clearable">
          <FieldControl field={{ ...f, many: false, optional: false, label: `${f.label} ${n + 1}` }} value={one} disabled={disabled} onChange={(next) => put(n, next)} />
          <button type="button" className="ibtn cmp" disabled={disabled} aria-label={t("移除 {name}", { name: `${f.label} ${n + 1}` })} title={t("移除 {name}", { name: `${f.label} ${n + 1}` })}
            onClick={() => onChange((now: unknown) => listOf(now).filter((_, i) => i !== n))}><X className="i sm" /></button>
        </span>
      ))}
      {all.length < (f.most ?? Infinity) && (
        <button type="button" className="btn btn-quiet has-icon ff-add" disabled={disabled} aria-label={t("添加{name}", { name: f.label })} onClick={() => onChange((now: unknown) => [...listOf(now), f.type === "text" ? "" : null])}><Plus className="i" />{t("添加")}</button>
      )}
    </span>
  );
}

// ---------------------------------------------------------------------------------------------------- files

/** Takes files into a field: uploads them one after the other and puts each in when it is there. */
export function useFiles(field: AskedField | null, value: unknown, onChange: Change): { busy: boolean; error: string; take: (files: File[]) => void; clearError: () => void } {
  const t = useT();
  const [running, setRunning] = useState(0);
  const [error, setError] = useState("");
  const live = useRef({ onChange, there: 0 });
  live.current = { onChange, there: filesOf(value).length };
  const coming = useRef(0);
  const take = (files: File[]) => {
    if (!files.length) return;
    if (!field) return setError(t("这个工作流的表单里没有放图片的地方"));
    const endings = FILE_ENDINGS[field.type], problems: string[] = [];
    const fitting = files.filter((file) => {
      const fits = !endings.length || endings.some((one) => file.name.toLowerCase().endsWith(one));
      if (!fits) problems.push(t("「{name}」用不了，这里要的是 {endings}", { name: file.name, endings: formatList(endings, "disjunction") }));
      return fits;
    });
    // One file takes the place of the one before it; of a list, those that are still on their way count.
    const most = field.many ? field.most ?? Infinity : 1, room = field.many ? Math.max(0, most - live.current.there - coming.current) : 1;
    const good = fitting.slice(0, room), over = fitting.slice(room);
    if (over.length) problems.push(t("最多 {n} 个文件，没有加入：{names}", { n: most, names: over.map((file) => file.name).join(", ") }));
    setError("");
    setRunning((n) => n + 1);
    coming.current += good.length;
    void (async () => {
      for (const file of good) {
        try {
          const shown = await uploadAgentAttachment(file);
          const one: FilledFile = { type: field.type, path: shown.path, shown };
          live.current.onChange(field.many ? (now: unknown) => [...listOf(now), one] : one);
        } catch (err) { problems.push(messageOf(err)); }
        coming.current -= 1;
      }
      setRunning((n) => n - 1);
      setError(problems.join("\n"));
    })();
  };
  return { busy: running > 0, error, take, clearError: () => setError("") };
}

export const filesOf = (value: unknown): FilledFile[] => (Array.isArray(value) ? value : value ? [value] : []) as FilledFile[];

/** What was filled in, each with the way to take it off. */
export function FileChips({ value, busy, disabled, onChange }: { value: unknown; busy: boolean; disabled?: boolean; onChange: Change }) {
  const t = useT();
  return (
    <>
      {filesOf(value).map((one) => (
        <AttachmentChip key={one.path} file={one.shown ?? { id: one.path, path: one.path, name: one.path.split(/[\\/]/).pop()!, size: 0, mime: "", kind: "file" }}
          onRemove={disabled ? undefined : () => onChange((now: unknown) => (Array.isArray(now) ? now.filter((f) => f.path !== one.path) : null))} />
      ))}
      {busy && <span className="tag outline wa-attach-chip"><Loader2 className="i xs spin" aria-hidden="true" /><span>{t("正在添加文件…")}</span></span>}
    </>
  );
}

function FileControl({ field: f, value, disabled, onChange }: ControlProps) {
  const t = useT();
  const { busy, error, take } = useFiles(f, value, onChange);
  const input = useRef<HTMLInputElement>(null);
  const there = filesOf(value);
  return (
    <span className="wf-files">
      <FileChips value={value} busy={busy} disabled={disabled} onChange={onChange} />
      {(f.many ? there.length < (f.most ?? Infinity) : !there.length) && (
        <button type="button" className="btn btn-secondary has-icon" disabled={disabled || busy} aria-label={t("选择文件：{name}", { name: f.label })} onClick={() => input.current?.click()}><Paperclip className="i" />{t("选择文件")}</button>
      )}
      <input ref={input} type="file" hidden multiple={f.many} accept={FILE_ENDINGS[f.type].join(",") || undefined}
        onChange={(e) => { const picked = Array.from(e.target.files ?? []); e.target.value = ""; take(picked); }} />
      {error && <span className="wf-field-said" role="alert">{error}</span>}
    </span>
  );
}

// ---------------------------------------------------------------------------------------------------- assets

const readAssets = async (type: string): Promise<Array<{ id: string; label: string }>> => {
  const rows = type === "scene" ? (await apiJson<{ scenes: Array<{ id: string; name: string }> }>("/scenes")).scenes
    : (await apiJson<{ assets: ProductionAsset[] }>("/assets")).assets.filter((one) => belongsToMode(one, type === "motion" ? "motion" : "model"));
  return rows.map((one) => ({ id: one.id, label: tcName(one.name) }));
};

/** Something of the person's library, by its name. */
function AssetControl({ field: f, value, disabled, onChange }: ControlProps) {
  const t = useT();
  const [found, setFound] = useState<Array<{ id: string; label: string }> | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let alive = true;
    const read = () => void readAssets(f.type).then((rows) => { if (alive) { setFound(rows); setError(""); } }, (err) => { if (alive) setError(messageOf(err)); });
    read();
    window.addEventListener("studio-assets-changed", read);
    return () => { alive = false; window.removeEventListener("studio-assets-changed", read); };
  }, [f.type]);
  if (error) return <span className="wf-field-said" role="alert">{t("素材没有读到：{message}", { message: error })}</span>;
  if (found && !found.length && !value) return <span className="wf-field-none">{t("素材库里还没有可以选的")}</span>;
  return <Pick field={f} value={value} options={found ?? []} disabled={disabled || !found} onChange={onChange} />;
}

// ---------------------------------------------------------------------------------------------------- one field with its label

/** A field of a start form: its label above the control, and under it why what stands there cannot be taken. */
export function LabelledField({ field, value, said, disabled, onChange }: ControlProps & { said?: string }) {
  const t = useT();
  const id = useId();
  const row = !!field.many || field.long || field.type in FILE_ENDINGS;
  let mark: ReactNode = null;
  if (field.optional) mark = <span className="wf-field-opt">{t("可不填")}</span>;
  return (
    <div className={"wf-field" + (row ? " is-wide" : "") + (said ? " is-refused" : "")} data-field={field.id} role="group" aria-labelledby={id}>
      <span className="wf-field-label" id={id}><span>{field.label}</span>{mark}</span>
      <div className="wf-field-ctl"><FieldControl field={field} value={value} disabled={disabled} onChange={onChange} /></div>
      {said && <span className="wf-field-said" role="alert">{said}</span>}
    </div>
  );
}
