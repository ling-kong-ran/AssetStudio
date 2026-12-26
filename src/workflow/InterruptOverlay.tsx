import { useEffect, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type Ref, type RefObject } from "react";
import { ChevronDown, Check, Circle, ExternalLink, LogIn, Maximize2, Minimize2, RotateCcw, TriangleAlert, CircleCheck, X, ZoomIn } from "lucide-react";
import { useT } from "../i18n";
import { openExternalUrl, openProvider, SITES } from "../coreApi";
import { FieldControl, type Change } from "./AskedFields";
import OutlineReview from "../model/OutlineReview";
import ModelInspection from "../model/ModelInspection";
import AudioReview from "./AudioReview";
import { FILE_ENDINGS, handedIn, isOpen, questionField, wrongWith, type AskedField, type QuestionField } from "./fields";
import ItemPictures from "./ItemPictures";
import { ValueShown } from "./Shown";
import { GateBar, QuestionText, notesOf, optionClass } from "./StageApprovalBar";
import { DaemonImage, LargePicture, Layer, Modal, runFileUrl } from "./ui";
import { messageOf } from "../useProduction";
import type { DecisionAction, InterruptItem, InterruptOption, InterruptRequest, OutputFile, ResumeDecision } from "./types";

type Send = (decision: Omit<ResumeDecision, "interruptId">) => void;
/** What the person has set on the items and fields of an open review so far, as this answer sends it. */
export type Verdicts = (action: DecisionAction) => Pick<ResumeDecision, "itemDecisions" | "formValues">;
interface ItemState { ok: boolean; note: string; backend?: string }
interface BackendChoice { id: string; label: string }
/** What a question of a workflow package asks for (core_daemon/workflow/kinds/person.py): to agree, to pick one entry, or to
 *  accept or send back single ones. Beside it `data` has `whole`, values to look at together. */
type Ask = "confirm" | "pick" | "accept";

const str = (v: unknown): string | undefined => (typeof v === "string" && v ? v : undefined);
const backendChoices = (item: InterruptItem): BackendChoice[] => {
  const raw = item.meta?.backendOptions;
  return Array.isArray(raw) ? raw.filter((o): o is BackendChoice => !!o && typeof o.id === "string" && typeof o.label === "string") : [];
};
const warningsOf = (item: InterruptItem) => Array.isArray(item.meta?.warnings) ? (item.meta!.warnings as unknown[]).filter((w): w is string => typeof w === "string") : [];
/** What was found on an entry, in a line on its card. */
const saidOf = (item: InterruptItem) => str(item.meta?.audit) ?? warningsOf(item)[0];
const currentBackend = (item: InterruptItem) => str(item.editableFields?.backend);
const reviewPriority = (item: InterruptItem) => item.status === "error" ? 0 : item.status === "warning" ? 1 : 2;

/** Less than this, and what stands around the picture of a card leaves nothing of it: the name and the buttons share a line then. */
const LOW = 210;
/** How wide a part of the foot is by itself; a hint is as wide as its text, also where it is cut. */
function ownWidth(one: HTMLElement): number {
  if (!one.matches(".wf-tallytext")) return one.offsetWidth;
  const text = document.createRange();
  text.selectNodeContents(one);
  return text.getBoundingClientRect().width;
}
/** The place a question has: how high a card may be to be seen as a whole, and whether the foot is too narrow for all that stands in it. */
function usePlace(panel: RefObject<HTMLElement | null>, large: boolean) {
  const [place, setPlace] = useState({ room: 0, tight: false });
  const measure = useRef(() => {});
  measure.current = () => {
    const [head, body, foot] = Array.from(panel.current!.children) as HTMLElement[], inner = getComputedStyle(body), row = getComputedStyle(foot);
    const cards = body.querySelector<HTMLElement>(".wf-cards"), above = cards ? cards.offsetTop - (body.firstElementChild as HTMLElement).offsetTop : 0;
    const room = Math.max(0, Math.floor(parseFloat(getComputedStyle(panel.current!).maxHeight) - head.offsetHeight - foot.offsetHeight - parseFloat(inner.paddingTop) - parseFloat(inner.paddingBottom) - above));
    const line = Array.from(foot.children).filter((one): one is HTMLElement => one instanceof HTMLElement && !one.matches(".spacer, [data-write]"));
    const gap = parseFloat(row.columnGap), field = foot.querySelector("[data-write]") ? parseFloat(row.getPropertyValue("--wf-note-least")) + gap : 0;
    const needed = line.reduce((sum, one) => sum + ownWidth(one) + gap, field) + parseFloat(row.paddingLeft) + parseFloat(row.paddingRight);
    const tight = needed > foot.clientWidth;
    setPlace((now) => (now.room === room && now.tight === tight ? now : { room, tight }));
  };
  useLayoutEffect(() => measure.current());
  // Given up in the same moment as the panel: put off, the observer would still report the panel's going, with nothing there to measure.
  useLayoutEffect(() => {
    const again = () => measure.current(), watch = new ResizeObserver(again);
    for (const one of [panel.current!.parentElement!, ...Array.from(panel.current!.children)]) watch.observe(one);
    window.addEventListener("resize", again);
    return () => { watch.disconnect(); window.removeEventListener("resize", again); };
  }, [panel, large]);
  return { ...place, low: place.room < LOW };
}

export default function InterruptOverlay({ request: raw, given, more, ends, busy, error, box, verdicts, onSend, onCollapse }: {
  request: InterruptRequest;
  /** The answer that could not be used, when that is why the question is open again: it is there to be corrected. */
  given?: Omit<ResumeDecision, "interruptId"> | null;
  more: number;
  /** Going on from here exports the result of a paid run, which ends it: said before the person does it. */
  ends?: boolean;
  busy: boolean;
  error?: string;
  /** The workshop's box while it answers this question. In the large window, which covers it, its text is written here. */
  box: { text: string; write: (text: string) => void } | null;
  verdicts: Ref<Verdicts>;
  onSend: Send;
  onCollapse: () => void;
}) {
  const t = useT();
  // The daemon names pictures by their path in the run's folder; the page fetches them through the run's file route.
  const request = useMemo<InterruptRequest>(() => ({
    ...raw,
    items: raw.items.map((it) => ({
      ...it,
      ...(it.imageUrl ? { imageUrl: runFileUrl(raw.runId, it.imageUrl) } : {}),
      ...(it.referenceUrl ? { referenceUrl: runFileUrl(raw.runId, it.referenceUrl) } : {}),
    })),
    data: raw.data && typeof raw.data.referenceUrl === "string"
      ? { ...raw.data, referenceUrl: runFileUrl(raw.runId, raw.data.referenceUrl) }
      : raw.data,
  }), [raw]);
  const form = request.kind === "form_confirm";
  const audio = request.kind === "audio_review";
  const outline = request.domain === "model_3d" && !!request.data?.outline;
  const lods = request.domain === "model_3d" && request.nodeId === "lod" ? request.data?.lods as Record<string, unknown> | undefined : undefined;
  const ask = request.data?.ask as Ask | undefined;
  const whole = Array.isArray(request.data?.whole) ? (request.data!.whole as unknown[]) : [];
  const [items, setItems] = useState<Record<string, ItemState>>(() => Object.fromEntries(
    Object.entries(given?.itemDecisions ?? {}).map(([id, d]) => {
      const it = raw.items.find((one) => one.id === id);
      return [id, { ok: d.accept, note: d.note ?? "", backend: d.backend ?? (it && currentBackend(it)) }];
    })));
  const [values, setValues] = useState<Record<string, unknown>>(() => ({ ...given?.formValues }));
  const editedOutline = outline && (!!values.placement || (Array.isArray(values.strokes) && !!values.strokes.length));
  const [picked, setPicked] = useState<string | null>(() => Object.entries(given?.itemDecisions ?? {}).find(([, d]) => d.pick)?.[0] ?? null);
  const [zoom, setZoom] = useState<InterruptItem | "reference" | null>(null);
  const [large, setLarge] = useState(false);
  const note = box?.text.trim() ?? "";
  const root = useRef<HTMLElement>(null);
  const place = usePlace(root, large);
  const fields = useMemo(() => (Array.isArray(request.data?.fields) ? (request.data!.fields as QuestionField[]).map(questionField) : []), [request.data]);
  const [alternate, setAlternate] = useState(false);
  const altPath = str(request.data?.alternateUrl);
  const reference = alternate && altPath ? runFileUrl(raw.runId, altPath) : str(request.data?.referenceUrl);
  const referenceLabel = str(request.data?.referenceLabel) ?? t("参考图");
  const beside = reference ?? (zoom && zoom !== "reference" ? zoom.referenceUrl : undefined); // what an enlarged item is held against

  useEffect(() => {
    // Who is in the middle of writing goes on writing: what is typed next would be lost here.
    const at = document.activeElement;
    if (!large && at?.matches("input[type=text], textarea") && (at as HTMLInputElement).value) return;
    root.current?.focus();
  }, [large]);
  useEffect(() => {
    if (zoom || large) return;
    const key = (e: KeyboardEvent) => { if (e.key === "Escape" && root.current?.contains(document.activeElement)) { e.stopPropagation(); onCollapse(); } };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [zoom, large, onCollapse]);

  // A take the measurements found nothing on is kept until the person says otherwise.
  const state = (it: InterruptItem): ItemState => items[it.id] ?? { ok: !audio || it.status === "pending", note: "", backend: currentBackend(it) };
  const patch = (it: InterruptItem, p: Partial<ItemState>) => setItems((cur) => ({ ...cur, [it.id]: { ...state(it), ...p } }));
  const bad = audio || ask === "pick" || ask === "confirm" ? [] : request.items.filter((it) => !state(it).ok);
  const missing = !note && bad.some((it) => !state(it).note.trim());

  const decisions = () => Object.fromEntries(request.items.map((it) => {
    const s = state(it);
    const d: { accept: boolean; note?: string; backend?: string } = { accept: s.ok };
    if (!audio && !s.ok && s.note.trim()) d.note = s.note.trim();
    if (s.backend && s.backend !== currentBackend(it)) d.backend = s.backend;
    return [it.id, d];
  }));
  const said: Verdicts = (action) => ({
    ...(ask === "pick" ? (action === "approve" ? { itemDecisions: { [picked!]: { accept: true, pick: true } } } : {})
      : request.items.length > 0 && ask !== "confirm" ? { itemDecisions: decisions() } : {}),
    ...(fields.length > 0 ? { formValues: Object.fromEntries(fields.map((f) => [f.id, handedIn(f, value(f))])) }
      : (audio && Object.keys(values).length > 0) || (outline && action === "review") ? { formValues: values } : {}),
  });
  useImperativeHandle(verdicts, () => said);
  // Only a round of changes can follow words. With any other answer they stay in the box.
  const send = (o: InterruptOption) => onSend({ action: o.action, ...said(o.action), ...(note && !o.refusesNote && (o.action === "revise" || o.action === "replan" || o.requiresNote) ? { note } : {}) });

  const value = (f: AskedField) => (f.id in values ? values[f.id] : f.value);
  const put = (f: AskedField): Change => (next) => setValues((now) => ({ ...now, [f.id]: typeof next === "function" ? next(f.id in now ? now[f.id] : f.value) : next }));
  const open = fields.filter((f) => isOpen(f, value(f))).length, wrong = fields.some((f) => wrongWith(f, value(f)));
  const rows = fields.map((f) => <FieldRow key={f.id} f={f} value={value(f)} said={f.id in values ? wrongWith(f, value(f)) : ""} disabled={busy} onChange={put(f)} />);
  // A picture beside the list opens as the entries do.
  const zoomFile = (file: OutputFile) => setZoom({ id: file.name, label: file.name, status: "pending", imageUrl: runFileUrl(raw.runId, file.src) });
  const gallery = !form;
  const approve = request.options.find((o) => o.action === "approve");
  const revise = request.options.find((o) => o.action === "revise");
  const replanOnly = !revise && request.options.some((o) => o.action === "replan");
  const kept = request.items.filter((it) => state(it).ok).length;
  const cols = gallery && !audio && request.items.length > 0;
  // Changes are asked for in the box or by sending items back; where words are of no use, or the box is covered, by a button of their own.
  const button = !!approve && !!revise && (revise.refusesNote || (large && !!box)) && !(cols && bad.length > 0);
  const rest = request.options.filter((o) => o !== approve && (audio || o !== revise || button));
  // Said on the takes themselves; an interval without words or a refusal says nothing to go by.
  const heard = audio && (!!values.redesign || Object.values((values.listening ?? {}) as Record<string, { note: string; reject: boolean }>).some((one) => one.reject || !!one.note.trim()));
  const wordless = (o: InterruptOption) => !note && (o.requiresNote || (o === revise && !o.refusesNote)) && !(heard && o === revise) && !(replanOnly && bad.length > 0 && !missing);
  // What is still to be done before the answer can be sent. It stands in the foot as long as there is place, and always on the button.
  const before = ask && open > 0 ? t("还有 {n} 项要填", { n: open }) : ask === "pick" && !picked ? t("先选一个") : "";
  const rework = missing ? t("写下修改意见后就能重做") : t("其余 {n} 项不会重做", { n: request.items.length - bad.length });
  const pictured = request.items.some((it) => it.imageUrl), noted = request.items.some(saidOf), sized = request.items.some((it) => str(it.meta?.size));
  const alone = form && (!ask || (!request.items.length && !whole.length)); // nothing but what is to be filled in
  const together = whole.map((one, n) => <div key={n}><ValueShown runId={request.runId} value={one} onZoom={zoomFile} /></div>);

  const panel = (
    <section ref={root} tabIndex={-1} className={"wf-overlay" + (alone ? " is-form" : "") + (large ? " is-large" : "") + (place.low ? " is-low" : "")} role="dialog" aria-modal={large || undefined} aria-label={request.title}
      style={{ "--wf-room": place.room + "px" } as CSSProperties}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          <h2 className="wf-ov-title"><i className="wf-tally" />{request.title}</h2>
          <div className="wf-ov-sub">{error && <span className="wf-problem" role="alert">{error}</span>}<QuestionText request={request} more={more} />{ends && <span className="wf-ends" role="note">{t("导出后这次制作就结束，不能再重做")}</span>}</div>
        </div>
        {gallery && reference && !ask && (
          <button type="button" className="wf-concept" aria-label={t("放大 {name}", { name: referenceLabel })} title={t("放大 {name}", { name: referenceLabel })} onClick={() => setZoom("reference")}>
            <DaemonImage src={reference} alt={referenceLabel} />
          </button>
        )}
        {large ? <button type="button" className="ibtn" aria-label={t("关闭大窗口")} title={t("关闭大窗口")} onClick={() => setLarge(false)}><X className="i" /></button> : <span className="wf-ov-acts">
          {!alone && <button type="button" className="ibtn" aria-label={t("在大窗口里看")} title={t("在大窗口里看")} onClick={() => setLarge(true)}><Maximize2 className="i" /></button>}
          <button type="button" className="ibtn" aria-label={t("收起，先看视口")} title={t("收起，先看视口")} onClick={onCollapse}><Minimize2 className="i" /></button>
        </span>}
      </header>
      <div className="wf-ov-body">
        {outline ? <OutlineReview request={request} values={values} onChange={setValues} /> : ask ? (
          <div className="wf-cards-wrap">
            {whole.length > 0 && !pictured && <div className="wf-whole" role="group" aria-label={t("整体")}>{together}</div>}
            {request.items.length > 0 && (
              <div className="wf-cards is-asked">
                {whole.length > 0 && pictured && <div className={"wf-card wf-whole" + (whole.length > 1 ? " is-more" : "")} role="group" aria-label={t("整体")}><div className="wf-card-head"><span className="wf-card-name">{t("整体")}</span></div><div className="wf-whole-in">{together}</div></div>}
                <div className="wf-row" role={ask === "pick" ? "radiogroup" : undefined} aria-label={ask === "pick" ? request.title : undefined}>
                  {request.items.map((it) => <Card key={it.id} it={it} s={state(it)} onPatch={(p) => patch(it, p)} onZoom={() => setZoom(it)} noted={noted} sized={sized} pictures={pictured}
                    answer={ask === "accept" && revise ? undefined : ask !== "pick" ? null : { picked: picked === it.id, onPick: () => setPicked(it.id) }} />)}
                </div>
              </div>
            )}
            {rows.length > 0 && <div className="wf-fields wf-asked-fields">{rows}</div>}
          </div>
        ) : form ? (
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
              {lods && <ModelInspection target={lods} runId={request.runId} />}
              {rows}
              {request.items.length > 0 && (
                <div className="prop top"><span className="k">{str(request.data?.itemsLabel) ?? t("包含")}</span>
                  <ul className="wf-split">
                    {request.items.map((it) => <li key={it.id}><span>{it.label}</span>{str(it.meta?.tag) && <span className="meta">{String(it.meta!.tag)}</span>}</li>)}
                  </ul>
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="wf-cards-wrap">
            {rows.length > 0 && <div className="wf-fields wf-gallery-fields">{rows}</div>}
          {!audio && notesOf(request).map((one) => <p key={one} className="wf-audit">{one}</p>)}
          {audio ? <AudioReview request={request} values={values} onValues={setValues} kept={(it) => state(it).ok} onKeep={(it, ok) => patch(it, { ok })} onZoom={setZoom} /> : <div className="wf-cards is-asked">
            {(request.domain === "model_3d" && gallery
              ? [...request.items].sort((a, b) => reviewPriority(a) - reviewPriority(b))
              : request.items).map((it) => (
              <Card key={it.id} it={it} s={state(it)} onPatch={(p) => patch(it, p)} onZoom={() => setZoom(it)} noted={noted} sized={sized} />
            ))}
          </div>}
          </div>
        )}
      </div>
      <footer className={"wf-ov-foot" + (place.tight ? " is-tight" : "")}>
        {rest.map((o) => (
          <button key={o.action + o.label} type="button" className={optionClass(o, false)}
            disabled={busy || wordless(o) || (audio && !!values.redesign && o !== revise && o.action !== "abort") || (o.action === "review" && (!!note || (outline && !editedOutline)))}
            title={wordless(o) ? (large ? t("写下修改意见后就能重做") : t("在下方输入框写下要怎么改")) : undefined}
            onClick={() => send(o)}>{o.label}</button>
        ))}
        <span className="spacer" />
        {large && box && (
          <label className={"input wf-note-global" + (place.tight ? " is-below" : "")} data-write><input value={box.text} onChange={(e) => box.write(e.target.value)} aria-label={t("写下这个结果要怎么改…")}
            placeholder={audio ? t("想怎么改，例如：开头更硬，尾巴短一些") : ask === "pick" ? t("都不用的话，说明想要什么（可不写）") : t("写下这个结果要怎么改…")} /></label>
        )}
        {before && <span className="wf-tallytext" role="status">{before}</span>}
        {cols && bad.length > 0 && !replanOnly && <span className="wf-tallytext" role="status">{rework}</span>}
        {cols && bad.length > 0 && revise ? (
          <button type="button" className="btn btn-primary has-icon" disabled={busy || missing} title={rework} onClick={() => send(revise)}>
            <RotateCcw className="i" />{t("{label}（{n}）", { label: revise.label, n: bad.length })}
          </button>
        ) : approve && !(replanOnly && bad.length > 0) && (
          <button type="button" className={"btn has-icon " + (note && !approve.requiresNote ? "btn-secondary" : "btn-primary")} disabled={busy || wrong || (ask === "pick" && !picked) || (audio && (!kept || !!note || !!values.redesign)) || editedOutline || (approve.requiresNote && !note)} title={!audio ? before || undefined : note ? t("写了修改意见：按意见修改，或清空后再入库") : kept ? undefined : t("至少留下一条")} onClick={() => send(approve)}>
            <Check className="i" />{request.data?.referenceFit === "contain" && fields.some(f => f.id in values && values[f.id] !== f.value) ? t("更新预演") : audio ? t("{label}（{n}）", { label: approve.label, n: kept }) : approve.label}
          </button>
        )}
        {!audio && (!cols || bad.length === 0) && !approve && revise && (
          <button type="button" className="btn btn-primary" disabled={busy} onClick={() => send(revise)}>{revise.label}</button>
        )}
      </footer>
    </section>
  );
  return (
    <>
      {large ? <Layer onClose={() => { if (!zoom) setLarge(false); }}>{panel}</Layer> : <div className="wf-room">{panel}</div>}
      {zoom && (
        <Modal label={zoom === "reference" ? referenceLabel : zoom.label} onClose={() => setZoom(null)} wide>
          <div className={"lb-grid" + (zoom === "reference" || !beside ? " one" : "")}>
            {beside && <LargePicture src={beside} label={referenceLabel}><figcaption>{referenceLabel}</figcaption></LargePicture>}
            {zoom !== "reference" && (audio ? <LargePicture src={zoom.imageUrl} label={zoom.label} /> : <ItemPictures item={zoom} runId={request.runId} />)}
          </div>
        </Modal>
      )}
    </>
  );
}

/** One entry of a question. `answer` is there where it is not accepted or sent back: null when it is only to be seen, else
 *  whether it is the one that was picked. Without `pictures` none of the entries has one, and nothing says so. `noted`: something was found on one of them, so
 *  all keep a line for it; `sized`: one of them has a size, likewise. The picture is made as small as it must be for the button to be seen with it; nothing of it is cut away. */
function Card({ it, s, onPatch, onZoom, noted, sized, pictures = true, answer }: {
  it: InterruptItem; s: ItemState; onPatch: (p: Partial<ItemState>) => void; onZoom: () => void; noted: boolean; sized: boolean; pictures?: boolean; answer?: { picked: boolean; onPick: () => void } | null;
}) {
  const t = useT();
  // What is to be changed is written right after sending it back, not when the card is drawn again. As little as possible of the picture goes out of sight.
  const justSent = useRef(false);
  const write = (field: HTMLTextAreaElement | null) => {
    if (!field || !justSent.current) return;
    justSent.current = false;
    field.focus({ preventScroll: true });
    field.scrollIntoView({ block: "nearest" });
  };
  const choices = backendChoices(it);
  const warnings = warningsOf(it);
  const audit = saidOf(it);
  const warn = it.status === "warning" || it.status === "error" || warnings.length > 0;
  const good = it.status === "error" && !it.imageUrl ? t("跳过") : t("合格"); // without a result there is nothing to call good, only to go on without it
  const cur = s.backend ?? currentBackend(it) ?? "";
  const curLabel = choices.find((c) => c.id === cur)?.label ?? (cur || t("自动"));
  return (
    <article className={"wf-card" + (answer?.picked ? " is-kept" : answer !== undefined || s.ok ? "" : " is-revise")} data-item={it.id}>
      <div className="wf-card-main">
        <div className="wf-card-head">
          <span className="wf-card-name" title={it.label}>{it.label}</span>
          {it.meta?.formType === "organic" ? <span className="tag">{t("有机形状")}</span> : it.meta?.formType === "hard_surface" && <span className="tag">{t("硬表面")}</span>}
          {str(it.meta?.qty) && <span className="tag">{String(it.meta!.qty)}</span>}
        </div>
        {str(it.meta?.size) ? <div className="wf-size num">{String(it.meta!.size)}</div> : sized && <div className="wf-size num" aria-hidden="true">{"\u00a0"}</div>}
        {it.imageUrl ? (
          <button type="button" className={"wf-sheet" + (it.referenceUrl ? " is-pair" : "")} aria-label={t("放大 {name}", { name: it.label })} onClick={onZoom}>
            {it.referenceUrl && <DaemonImage src={it.referenceUrl} alt={t("参考图")} />}
            <DaemonImage src={it.imageUrl} alt={it.label} /><span className="wf-zoom"><ZoomIn className="i sm" /></span>
          </button>
        ) : pictures && <div className="wf-sheet is-empty"><span>{t("没有预览图")}</span></div>}
        {audit ? <div className={"wf-audit " + (warn ? "warn" : "ok")} title={audit}>{warn ? <TriangleAlert className="i" /> : <CircleCheck className="i" />}<span>{audit}</span></div> : noted && <div className="wf-audit" aria-hidden="true" />}
        {choices.length > 0 && (
          <label className="input select wf-backend">
            <span className="sel-val">{curLabel}</span>
            {str(it.meta?.recommended) === cur && <span className="wf-rec">{t("推荐")}</span>}
            <ChevronDown className="i chev" aria-hidden="true" />
            <select aria-label={t("{name} 的做法", { name: it.label })} value={cur} onChange={(e) => onPatch({ backend: e.target.value })}>
              {!currentBackend(it) && <option value="">{t("自动")}</option>}
              {choices.map((c) => <option key={c.id} value={c.id}>{c.label}</option>)}
            </select>
          </label>
        )}
        {answer && (
          <button type="button" role="radio" aria-checked={answer.picked} aria-label={t("选「{name}」", { name: it.label })} title={t("选「{name}」", { name: it.label })} className={"btn has-icon wf-pick " + (answer.picked ? "btn-primary" : "btn-secondary")} onClick={answer.onPick}>
            {answer.picked ? <Check className="i" /> : <Circle className="i" />}<span className="wf-word">{answer.picked ? t("已选") : t("选这个")}</span><span className="wf-its-name" aria-hidden="true">{it.label}</span></button>
        )}
        {answer === undefined && <div className="seg wf-verdict" role="radiogroup" aria-label={t("{name} 审核结果", { name: it.label })}>
          <button type="button" role="radio" aria-checked={s.ok} aria-label={good} title={good} className={"ok" + (s.ok ? " is-active" : "")} onClick={() => onPatch({ ok: true })}><Check className="i" /><span className="wf-word">{good}</span></button>
          <button type="button" role="radio" aria-checked={!s.ok} aria-label={t("打回重做")} title={t("打回重做")} className={"no" + (s.ok ? "" : " is-active")} onClick={() => { justSent.current = true; onPatch({ ok: false }); }}><RotateCcw className="i" /><span className="wf-word">{t("打回重做")}</span></button>
        </div>}
      </div>
      {answer === undefined && !s.ok && (
        <label className="input textarea wf-note">
          <textarea rows={2} value={s.note} ref={write} aria-label={t("{name} 的修改意见", { name: it.label })} placeholder={t("说明哪里要改")} onChange={(e) => onPatch({ note: e.target.value })} />
        </label>
      )}
    </article>
  );
}

function FieldRow({ f, value, said, disabled, onChange }: { f: AskedField; value: unknown; said: string; disabled: boolean; onChange: Change }) {
  const t = useT();
  const tall = f.many || f.long || f.type in FILE_ENDINGS;
  return (
    <div className={"prop" + (tall ? " top" : "") + (said ? " is-refused" : "")} data-field={f.id}><span className="k">{f.label}{f.optional && <small className="wf-field-opt">{t("可不填")}</small>}</span>
      <span className="v"><FieldControl field={f} value={value} disabled={disabled} onChange={onChange} /></span>
      {said && <span className="ff-said" role="alert">{said}</span>}
    </div>
  );
}

/** manual_action: something only the person can do (a login, a code). It does not cover the stage. */
export function ManualActionBar({ request, more, busy, onSend }: { request: InterruptRequest; more: number; busy: boolean; onSend: Send }) {
  const t = useT();
  const site = SITES.find((s) => s.id === request.data?.provider);
  const url = str(request.data?.url);
  const [failed, setFailed] = useState("");
  const open = (opened: Promise<unknown>) => { setFailed(""); opened.catch((err) => setFailed(messageOf(err))); };
  const approve = request.options.find((o) => o.action === "approve");
  return (
    <GateBar title={request.title} sub={<><QuestionText request={request} more={more} />{failed && <span role="alert">{"\n" + failed}</span>}</>}>
      {request.options.filter((o) => o !== approve).map((o) => (
        <button key={o.action + o.label} type="button" className={optionClass(o, false)} disabled={busy} onClick={() => onSend({ action: o.action })}>{o.label}</button>
      ))}
      {site ? <button type="button" className="btn btn-secondary has-icon" onClick={() => open(openProvider(site.id))}><ExternalLink className="i" />{t("打开 {name}", { name: site.label })}</button>
        : url && <button type="button" className="btn btn-secondary has-icon" onClick={() => open(openExternalUrl(url))}><LogIn className="i" />{t("打开登录页")}</button>}
      {approve && <button type="button" className="btn btn-primary has-icon" disabled={busy} onClick={() => onSend({ action: "approve" })}><Check className="i" />{approve.label}</button>}
    </GateBar>
  );
}
