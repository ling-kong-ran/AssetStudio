import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, Check, LogIn, Minimize2, RotateCcw, TriangleAlert, CircleCheck, ZoomIn } from "lucide-react";
import { useT } from "../i18n";
import { openExternalUrl, openProvider } from "../coreApi";
import { DaemonImage, Modal, runFileUrl, useDaemonImage } from "./ui";
import { GateBar, optionClass } from "./StageApprovalBar";
import type { InterruptItem, InterruptOption, InterruptRequest, ResumeDecision } from "./types";

type Send = (decision: Omit<ResumeDecision, "interruptId">) => void;
interface ItemState { ok: boolean; note: string; backend?: string }
interface BackendChoice { id: string; label: string }
interface FormField { id: string; label: string; type?: "select" | "number" | "text" | "segment"; options?: Array<{ id: string; label: string }>; value?: unknown; unit?: string; min?: number; max?: number; step?: number }

const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);
const backendChoices = (item: InterruptItem): BackendChoice[] => {
  const raw = item.meta?.backendOptions;
  return Array.isArray(raw) ? raw.filter((o): o is BackendChoice => !!o && typeof o.id === "string" && typeof o.label === "string") : [];
};
const currentBackend = (item: InterruptItem) => str(item.editableFields?.backend) ?? str(item.meta?.backend);
const reviewPriority = (item: InterruptItem) => item.status === "error" ? 0 : item.status === "warning" ? 1 : 2;

export default function InterruptOverlay({ request: raw, more, busy, error, onSend, onCollapse }: {
  request: InterruptRequest;
  more: number;
  busy: boolean;
  error?: string;
  onSend: Send;
  onCollapse: () => void;
}) {
  const t = useT();
  // The daemon names pictures by their path in the run's folder; the page fetches them through the run's file route.
  const request = useMemo<InterruptRequest>(() => ({
    ...raw,
    items: raw.items.map((it) => (it.imageUrl ? { ...it, imageUrl: runFileUrl(raw.runId, it.imageUrl) } : it)),
    data: raw.data && typeof raw.data.referenceUrl === "string"
      ? { ...raw.data, referenceUrl: runFileUrl(raw.runId, raw.data.referenceUrl) }
      : raw.data,
  }), [raw]);
  const form = request.kind === "form_confirm";
  const audio = request.kind === "audio_review";
  // Only the effect review carries per-layer numbers; other viewport reviews (3D, motion) stay galleries.
  const layersMode = request.kind === "viewport_review" && request.items.some((i) => i.editableFields);
  const [pick, setPick] = useState<string | null>(null);
  const [edits, setEdits] = useState<Record<string, Record<string, number>>>({});
  const [color, setColor] = useState<string | null>(null);
  const [items, setItems] = useState<Record<string, ItemState>>({});
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [note, setNote] = useState("");
  const [zoom, setZoom] = useState<InterruptItem | "reference" | null>(null);
  const root = useRef<HTMLElement>(null);
  const fields = useMemo(() => (Array.isArray(request.data?.fields) ? (request.data!.fields as FormField[]) : []), [request.data]);
  const [alternate, setAlternate] = useState(false);
  const altPath = str(request.data?.alternateUrl);
  const reference = alternate && altPath ? runFileUrl(raw.runId, altPath) : str(request.data?.referenceUrl);

  useEffect(() => { setAlternate(false); setZoom(null); setItems({}); setValues({}); setNote(""); setPick(null); setEdits({}); setColor(null); }, [request.interruptId]);
  useEffect(() => { root.current?.focus(); }, [request.interruptId]);
  useEffect(() => {
    if (zoom) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape" && root.current?.contains(document.activeElement)) { e.stopPropagation(); onCollapse(); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [zoom, onCollapse]);

  const state = (it: InterruptItem): ItemState => items[it.id] ?? { ok: true, note: "", backend: currentBackend(it) };
  const patch = (it: InterruptItem, p: Partial<ItemState>) => setItems((cur) => ({ ...cur, [it.id]: { ...state(it), ...p } }));
  const bad = audio || layersMode ? [] : request.items.filter((it) => !state(it).ok);
  const missing = bad.some((it) => !state(it).note.trim());

  const decisions = () => Object.fromEntries(request.items.map((it) => {
    const s = state(it);
    const d: { accept: boolean; note?: string; backend?: string; pick?: boolean } = { accept: audio ? it.id === pick : s.ok };
    if (audio && it.id === pick) d.pick = true;
    if (!audio && !s.ok && s.note.trim()) d.note = s.note.trim();
    if (s.backend && s.backend !== currentBackend(it)) d.backend = s.backend;
    return [it.id, d];
  }));
  const send = (o: InterruptOption) => {
    const d: Omit<ResumeDecision, "interruptId"> = { action: o.action };
    if (request.items.length > 0 && !layersMode) d.itemDecisions = decisions();
    if (fields.length > 0) d.formValues = { ...Object.fromEntries(fields.map((f) => [f.id, f.value])), ...values };
    if (layersMode && o.action === "revise") {
      const changed = Object.fromEntries(Object.entries(edits).filter(([, v]) => Object.keys(v).length > 0));
      d.formValues = { ...(d.formValues ?? {}), ...(Object.keys(changed).length > 0 ? { layers: changed } : {}), ...(color ? { color } : {}) };
    }
    if (note.trim()) d.note = note.trim();
    onSend(d);
  };

  const outOfBounds = fields.some(f => {
    if (f.type !== "number") return false;
    if (f.min == null && f.max == null) return values[f.id] === "" && typeof f.value === "number";
    const x = values[f.id] ?? f.value;
    return typeof x !== "number" || !Number.isFinite(x) || x < (f.min ?? -Infinity) ||
      x > (f.max ?? Infinity) || (f.step === 1 && !Number.isInteger(x));
  });
  const gallery = !form && !layersMode;
  const changed = Object.values(edits).some((v) => Object.keys(v).length > 0) || color !== null;
  const invalidEdits = layersMode && request.items.some((it) => invalidLayerEdit(it, edits[it.id]));
  const approve = request.options.find((o) => o.action === "approve");
  const revise = request.options.find((o) => o.action === "revise");
  const replanOnly = !revise && request.options.some((o) => o.action === "replan");
  const rest = request.options.filter((o) => o !== approve && o !== revise);
  const needsNote = request.options.some((o) => o.requiresNote && o.action !== "revise") || audio || layersMode;
  const cols = gallery && !audio && request.items.length > 0;

  return (
    <section ref={root} tabIndex={-1} className={"wf-overlay" + (form ? " is-form" : "")} role="dialog" aria-label={request.title}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          <h2 className="wf-ov-title"><i className="wf-tally" />{request.title}</h2>
          <div className="wf-ov-sub">{request.summary}{more > 0 && <> {t("还有 {n} 项在等你。", { n: more })}</>}</div>
        </div>
        {gallery && reference && (
          <button type="button" className="wf-concept" aria-label={t("查看参考图")} title={t("查看参考图")} onClick={() => setZoom("reference")}>
            <DaemonImage src={reference} alt={t("参考图")} />
          </button>
        )}
        <button type="button" className="ibtn" aria-label={t("收起，先看视口")} title={t("收起，先看视口")} onClick={onCollapse}><Minimize2 className="i" /></button>
      </header>
      <div className="wf-ov-body">
        {form ? (
          <div className={"wf-form" + (request.data?.referenceFit === "contain" ? " wf-form-fit" : "")} style={reference ? undefined : { gridTemplateColumns: "minmax(0, 1fr)" }}>
            {reference && (request.data?.referenceFit === "contain" ?
              <div className="wf-form-angles">
              <button type="button" className="wf-form-reference" aria-label={t("查看参考图")} onClick={() => setZoom("reference")}>
                <DaemonImage src={reference} alt={t("参考图")} />
              </button>
              {altPath && <div className="wf-form-views" role="group" aria-label={t("预演视角")}>
                <button type="button" className="btn btn-ghost" aria-pressed={!alternate} onClick={() => setAlternate(false)}>{t("游戏视角")}</button>
                <button type="button" className="btn btn-ghost" aria-pressed={alternate} onClick={() => setAlternate(true)}>{t("俯视")}</button>
              </div>}
              </div> : <DaemonImage src={reference} alt={t("参考图")} />)}
            <div className="wf-fields">
              {error && <div className="wf-audit bad" role="alert">{error}</div>}
              {fields.map((f) => <FieldRow key={f.id} f={f} value={values[f.id] ?? f.value} onChange={(v) => setValues((c) => ({ ...c, [f.id]: v }))} />)}
              {request.items.length > 0 && (
                <div className="prop top"><span className="k">{str(request.data?.itemsLabel) ?? t("包含")}</span>
                  <ul className="wf-split">
                    {request.items.map((it) => <li key={it.id}><span>{it.label}</span>{str(it.meta?.tag) && <span className="meta">{String(it.meta!.tag)}</span>}</li>)}
                  </ul>
                </div>
              )}
            </div>
          </div>
        ) : layersMode ? (
          <LayersBody key={request.interruptId} request={request} edits={edits} onZoom={setZoom}
            onEdit={(it, k, v) => setEdits((c) => {
              const row = { ...(c[it.id] ?? {}) };
              if (Math.abs(v - Number(it.editableFields?.[k])) < 1e-10) delete row[k];
              else row[k] = v;
              return { ...c, [it.id]: row };
            })} color={color} onColor={setColor} />
        ) : (
          <div className="wf-cards-wrap">
            {error && <div className="wf-audit bad" role="alert">{error}</div>}
            {fields.length > 0 && <div className="wf-fields wf-gallery-fields">{fields.map((f) => <FieldRow key={f.id} f={f} value={values[f.id] ?? f.value} onChange={(v) => setValues((c) => ({ ...c, [f.id]: v }))} />)}</div>}
          <div className="wf-cards">
            {(request.domain === "model_3d" && gallery
              ? [...request.items].sort((a, b) => reviewPriority(a) - reviewPriority(b))
              : request.items).map((it) => (
              <Card key={it.id} it={it} s={state(it)} onPatch={(p) => patch(it, p)} onZoom={() => setZoom(it)} audio={audio} runId={request.runId} picked={pick === it.id} onPick={() => setPick(pick === it.id ? null : it.id)} />
            ))}
          </div>
          </div>
        )}
      </div>
      <footer className="wf-ov-foot">
        {rest.map((o) => (
          <button key={o.action + o.label} type="button" className={optionClass(o, false)}
            disabled={busy || (o.requiresNote && !note.trim() && !(replanOnly && bad.length && !missing)) || (o.action === "review" && (changed || !!note.trim()))}
            onClick={() => send(o)}>{o.label}</button>
        ))}
        <span className="spacer" />
        {needsNote && (
          <label className="input wf-note-global"><input value={note} onChange={(e) => setNote(e.target.value)} aria-label={t("补充说明")} placeholder={layersMode ? t("填写意见会重新设计") : t("补充说明")} /></label>
        )}
        {cols && bad.length > 0 && !replanOnly && <span className="wf-tallytext" role="status">{missing ? t("写下修改意见后就能重做") : t("其余 {n} 项不会重做", { n: request.items.length - bad.length })}</span>}
        {cols && bad.length > 0 && revise ? (
          <button type="button" className="btn btn-primary has-icon" disabled={busy || missing} onClick={() => send(revise)}>
            <RotateCcw className="i" />{t("{label}（{n}）", { label: revise.label, n: bad.length })}
          </button>
        ) : (audio || layersMode) && revise && (changed || note.trim()) && (!audio || !pick) ? (
          <button type="button" className="btn btn-primary has-icon" disabled={busy || invalidEdits || (audio && !note.trim())} onClick={() => send(revise)}>
            <RotateCcw className="i" />{layersMode ? (note.trim() ? t("重新设计，可能重新生图") : t("更新预览")) : revise.label}
          </button>
        ) : approve && !(replanOnly && bad.length > 0) && (
          <button type="button" className="btn btn-primary has-icon" disabled={busy || outOfBounds || (audio && !pick) || (approve.requiresNote && !note.trim())} title={audio && !pick ? t("先选一个听着最好的") : undefined} onClick={() => send(approve)}>
            <Check className="i" />{request.data?.referenceFit === "contain" && fields.some(f => f.id in values && values[f.id] !== f.value) ? t("更新预演") : approve.label}
          </button>
        )}
        {!audio && !layersMode && (!cols || bad.length === 0) && !approve && revise && (
          <button type="button" className="btn btn-primary" disabled={busy} onClick={() => send(revise)}>{revise.label}</button>
        )}
      </footer>
      {zoom && (
        <Modal label={zoom === "reference" ? t("参考图") : zoom.label} onClose={() => setZoom(null)} wide>
          <div className={"lb-grid" + (zoom === "reference" || !reference ? " one" : "")}>
            {zoom !== "reference" && reference && <figure><DaemonImage src={reference} alt={t("参考图")} /><figcaption>{t("参考图")}</figcaption></figure>}
            <figure><DaemonImage src={zoom === "reference" ? reference : zoom.imageUrl} alt={zoom === "reference" ? t("参考图") : zoom.label} />{zoom !== "reference" && str(zoom.meta?.size) && <figcaption>{String(zoom.meta!.size)}</figcaption>}</figure>
          </div>
        </Modal>
      )}
    </section>
  );
}

function Card({ it, s, onPatch, onZoom, audio, runId, picked, onPick }: { it: InterruptItem; s: ItemState; onPatch: (p: Partial<ItemState>) => void; onZoom: () => void; audio: boolean; runId: string; picked: boolean; onPick: () => void }) {
  const t = useT();
  const choices = backendChoices(it);
  const warnings = Array.isArray(it.meta?.warnings) ? (it.meta!.warnings as unknown[]).filter((w): w is string => typeof w === "string") : [];
  const audit = str(it.meta?.audit) ?? warnings[0];
  const warn = it.status === "warning" || it.status === "error" || warnings.length > 0;
  const audioPath = str(it.meta?.audioPath);
  const audioUrl = useDaemonImage(audio ? str(it.meta?.audioUrl) ?? (audioPath ? `/workflow/runs/${encodeURIComponent(runId)}/files/${audioPath.replace(/^\/+/, "")}` : undefined) : undefined);
  const scores = audio ? audioScores(it.meta?.scores) : [];
  const cur = s.backend ?? currentBackend(it) ?? "";
  const curLabel = choices.find((c) => c.id === cur)?.label ?? (cur || t("自动"));
  return (
    <article className={"wf-card" + (s.ok ? "" : " is-revise")} data-item={it.id}>
      <div className="wf-card-head">
        <span className="wf-card-name" title={it.id}>{it.label}</span>
        {str(it.meta?.qty) && <span className="tag">{String(it.meta!.qty)}</span>}
      </div>
      {str(it.meta?.size) && <div className="wf-size num">{String(it.meta!.size)}</div>}
      {it.imageUrl ? (
        <button type="button" className="wf-sheet" aria-label={t("放大 {name}", { name: it.label })} onClick={onZoom}>
          <DaemonImage src={it.imageUrl} alt={it.label} /><span className="wf-zoom"><ZoomIn className="i sm" /></span>
        </button>
      ) : !audio && <div className="wf-sheet is-empty"><span>{t("没有预览图")}</span></div>}
      {audioUrl && <audio className="wf-audio" controls src={audioUrl} aria-label={it.label} />}
      {audit && <div className={"wf-audit " + (warn ? "warn" : "ok")}>{warn ? <TriangleAlert className="i" /> : <CircleCheck className="i" />}<span>{audit}</span></div>}
      {choices.length > 0 && (
        <label className="input select wf-backend">
          <span className="sel-val">{curLabel}</span>
          {str(it.meta?.recommended) === cur && <span className="wf-rec">{t("AI 选的")}</span>}
          <ChevronDown className="i chev" aria-hidden="true" />
          <select aria-label={t("{name} 的做法", { name: it.label })} value={cur} onChange={(e) => onPatch({ backend: e.target.value })}>
            {!currentBackend(it) && <option value="">{t("自动")}</option>}
            {choices.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
          </select>
        </label>
      )}
      {audio && scores.length > 0 && (
        <ul className="wf-scores" aria-label={t("{name} 的评分", { name: it.label })}>
          {scores.map(([k, v]) => <li key={k}><span>{k === "usable" ? t("听感评分") : t("检查问题")}</span><span className="num">{k === "usable" ? t("{n} / 10", { n: v }) : v}</span></li>)}
        </ul>
      )}
      {audio ? (
        <button type="button" className={"btn has-icon wf-pick " + (picked ? "btn-primary" : "btn-secondary")} aria-pressed={picked} onClick={onPick}><Check className="i" />{picked ? t("已选这个") : t("选这个")}</button>
      ) : (
      <div className="seg wf-verdict" role="radiogroup" aria-label={t("{name} 审核结果", { name: it.label })}>
        <button type="button" role="radio" aria-checked={s.ok} className={"ok" + (s.ok ? " is-active" : "")} onClick={() => onPatch({ ok: true })}><Check className="i" />{t("合格")}</button>
        <button type="button" role="radio" aria-checked={!s.ok} className={"no" + (s.ok ? "" : " is-active")} onClick={() => onPatch({ ok: false })}><RotateCcw className="i" />{t("打回重做")}</button>
      </div>
      )}
      {!audio && !s.ok && (
        <label className="input textarea wf-note">
          <textarea rows={2} value={s.note} autoFocus aria-label={t("{name} 的修改意见", { name: it.label })} placeholder={t("说明哪里要改")} onChange={(e) => onPatch({ note: e.target.value })} />
        </label>
      )}
    </article>
  );
}

/** Keeps what is typed, so "-" and "0." can be continued; the form gets the number, or "" while there is none. */
function NumberText({ label, value, onChange }: { label: string; value: unknown; onChange: (v: unknown) => void }) {
  const [text, setText] = useState(String(value ?? ""));
  return (
    <input className="v" inputMode="decimal" aria-label={label} value={text} onChange={(e) => {
      const next = e.target.value.replace(/[^\d.-]/g, "");
      setText(next);
      onChange(next === "" || !Number.isFinite(Number(next)) ? "" : Number(next));
    }} />
  );
}

function FieldRow({ f, value, onChange }: { f: FormField; value: unknown; onChange: (v: unknown) => void }) {
  const t = useT();
  const opts = f.options ?? [];
  return (
    <div className="prop"><span className="k">{f.label}</span>
      <span className="v">
        {f.type === "segment" ? (
          <span className="seg" role="radiogroup" aria-label={f.label}>
            {opts.map((o) => <button key={o.id} type="button" role="radio" aria-checked={value === o.id} className={value === o.id ? "is-active" : undefined} onClick={() => onChange(o.id)}>{o.label}</button>)}
          </span>
        ) : f.type === "select" ? (
          <label className="input select fill"><span className="sel-val">{opts.find((o) => o.id === value)?.label ?? String(value ?? "")}</span><ChevronDown className="i chev" aria-hidden="true" />
            <select aria-label={f.label} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)}>{opts.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}</select></label>
        ) : f.type === "number" && (f.min != null || f.max != null) ? (
          <label className="nf fill">
            <input type="number" className="v" aria-label={f.label} min={f.min} max={f.max} step={f.step ?? "any"}
              value={String(value ?? "")} onChange={e => onChange(e.currentTarget.value === "" ? "" : e.currentTarget.valueAsNumber)}/>
            <span className="u">{f.min}–{f.max} {f.unit}</span>
          </label>
        ) : f.type === "number" ? (
          <label className="nf fill"><NumberText label={f.label} value={value} onChange={onChange} />{f.unit && <span className="u">{f.unit}</span>}</label>
        ) : (
          <label className="input fill"><input aria-label={f.label} value={String(value ?? "")} placeholder={t("填写")} onChange={(e) => onChange(e.target.value)} /></label>
        )}
      </span>
    </div>
  );
}

/** manual_action: something only the person can do (a login, a code). It does not cover the stage. */
export function ManualActionBar({ request, more, busy, onSend }: { request: InterruptRequest; more: number; busy: boolean; onSend: Send }) {
  const t = useT();
  const provider = request.data?.provider;
  const url = str(request.data?.url);
  const open = () => {
    if (provider === "tripo" || provider === "meshy") void openProvider(provider);
    else if (url) void openExternalUrl(url);
  };
  const approve = request.options.find((o) => o.action === "approve");
  return (
    <GateBar title={request.title} sub={<>{request.summary}{more > 0 && <> {t("还有 {n} 项在等你。", { n: more })}</>}</>}>
      {request.options.filter((o) => o !== approve).map((o) => (
        <button key={o.action + o.label} type="button" className={optionClass(o, false)} disabled={busy} onClick={() => onSend({ action: o.action })}>{o.label}</button>
      ))}
      {(provider || url) && <button type="button" className="btn btn-secondary has-icon" onClick={open}><LogIn className="i" />{t("打开登录页")}</button>}
      {approve && <button type="button" className="btn btn-primary has-icon" disabled={busy} onClick={() => onSend({ action: "approve" })}><Check className="i" />{approve.label}</button>}
    </GateBar>
  );
}

/** The two numbers of an sfx variant a person can read: the listening judge's 1-10 score and the failed checks. */
function audioScores(raw: unknown): Array<["usable" | "failureCount", number]> {
  if (!raw || typeof raw !== "object") return [];
  const s = raw as Record<string, unknown>;
  const out: Array<["usable" | "failureCount", number]> = [];
  if (typeof s.usable === "number") out.push(["usable", Math.round(s.usable * 10) / 10]);
  if (typeof s.failureCount === "number") out.push(["failureCount", s.failureCount]);
  return out;
}

function paramLabel(key: string, t: (s: string) => string): string {
  switch (key) {
    case "size": return t("大小");
    case "opacity": return t("不透明度");
    case "spin": return t("旋转");
    case "speed": return t("速度");
    case "count": return t("数量");
    case "start": return t("起始帧");
    case "end": return t("结束帧");
    case "heading": return t("方向");
    case "reach": return t("延伸距离");
    case "height": return t("高度");
    case "width": return t("宽度");
    case "travel": return t("推进时长");
    case "uplift": return t("翻起幅度");
    case "heat": return t("余热时长");
    default: return key;
  }
}

const layerAdvanced = new Set(["start", "end", "heading", "reach", "height", "width", "travel", "uplift", "heat"]);
const layerRatio = new Set(["travel", "uplift", "heat"]);
const layerInteger = new Set(["count", "start", "end"]);

function rangeFor(item: InterruptItem, key: string) {
  const pair = (item.meta?.ranges as Record<string, unknown> | undefined)?.[key];
  if (Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite)) return pair as [number, number];
  return undefined;
}

function invalidLayerEdit(item: InterruptItem, row?: Record<string, number>) {
  if (!row) return false;
  const start = row.start ?? item.editableFields?.start;
  const end = row.end ?? item.editableFields?.end;
  if (typeof start === "number" && typeof end === "number" && end < start + 2) return true;
  return Object.entries(row).some(([key, value]) => {
    const bounds = rangeFor(item, key);
    return !Number.isFinite(value) || (layerInteger.has(key) && !Number.isInteger(value)) ||
      (!!bounds && (value < bounds[0] || value > bounds[1]));
  });
}

/** The final frame shown to an artist is inclusive. Stored intervals are [start, end). */
function LayersBody({ request, edits, onEdit, color, onColor, onZoom }: {
  request: InterruptRequest;
  edits: Record<string, Record<string, number>>;
  onEdit: (it: InterruptItem, key: string, v: number) => void;
  color: string | null;
  onColor: (c: string | null) => void;
  onZoom: (it: InterruptItem) => void;
}) {
  const t = useT();
  const views = request.items.filter((i) => i.imageUrl && !i.editableFields);
  const [view, setView] = useState(views[0]?.id);
  const sheet = views.find((it) => it.id === view) ?? views[0];
  const layers = request.items.filter((i) => i.editableFields);
  const base = str(request.data?.color) ?? "#ffffff";

  function field(layer: InterruptItem, k: string) {
    const bounds = rangeFor(layer, k);
    const ratio = layerRatio.has(k);
    const factor = ratio ? 100 : 1;
    const offset = k === "end" ? 1 : 0;
    const display = (v: number) => (v - offset) * factor;
    const label = paramLabel(k, t);
    const value = layer.editableFields?.[k] as number;
    const dirty = k in (edits[layer.id] ?? {});
    return (
      <label key={k} className={"wf-layer-param" + (dirty ? " is-changed" : "")}>
        <span className="k">{label}{ratio ? " %" : k === "heading" ? " °" : ""}</span>
        <input type="number" step={layerInteger.has(k) ? 1 : "any"} aria-label={`${layer.label} ${label}`}
          min={bounds && display(bounds[0])} max={bounds && display(bounds[1])} required
          title={bounds ? `${display(bounds[0])} – ${display(bounds[1])}` : undefined}
          defaultValue={Number(display(value).toFixed(6))}
          onChange={(e) => onEdit(layer, k, e.target.valueAsNumber / factor + offset)} />
      </label>
    );
  }

  return (
    <div className="wf-layers">
      {sheet?.imageUrl && (
        <figure className="wf-layers-sheet">
          <button type="button" className="wf-form-reference" onClick={() => onZoom(sheet)}>
            <DaemonImage key={sheet.id} src={sheet.imageUrl} alt={sheet.label} />
          </button>
          {views.length > 1 ? (
            <div role="group" aria-label={t("预览视角")} className="wf-form-views">
              {views.map((v) => <button key={v.id} type="button" className="btn btn-ghost"
                aria-pressed={v.id === sheet.id} onClick={() => setView(v.id)}>{v.label}</button>)}
            </div>
          ) : <figcaption>{sheet.label}</figcaption>}
        </figure>
      )}
      <div className="wf-fields">
        <div className="prop"><span className="k">{t("整体颜色")}</span>
          <span className="v"><input type="color" className="wf-color" aria-label={t("整体颜色")} value={color ?? base}
            onChange={(e) => onColor(e.target.value === base.toLowerCase() ? null : e.target.value)} /></span></div>
        {layers.map((l) => {
          const keys = Object.keys(l.editableFields ?? {}).filter((key) => typeof l.editableFields?.[key] === "number");
          const advanced = keys.filter((key) => layerAdvanced.has(key));
          return (
            <fieldset key={l.id} className="wf-layer" data-item={l.id}>
              <legend>{l.label}{l.meta?.locked === true && (" · " + t("已锁定"))}</legend>
              {keys.filter((key) => !layerAdvanced.has(key)).map((key) => field(l, key))}
              {advanced.length > 0 && <details className="wf-layer-more">
                <summary>{t("时序与形状")}</summary>
                <div>{advanced.map((key) => field(l, key))}</div>
              </details>}
              {invalidLayerEdit(l, edits[l.id]) && <span className="wf-layer-error" role="alert">
                {t("请检查数值范围，每层至少保留两帧")}
              </span>}
            </fieldset>
          );
        })}
      </div>
    </div>
  );
}
