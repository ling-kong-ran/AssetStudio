import { useContext, useState, type ReactNode } from "react";
import { Check, Clapperboard, RotateCcw } from "lucide-react";
import VideoReview from "./VideoReview";
import { ReviewClockContext } from "./reviewClock";
import ImageCompare from "../shell/ImageCompare";
import type { FrameNote } from "./review";
import FinishChanges, { type FinishChange } from "../model/FinishChanges";
import ModelInspection from "../model/ModelInspection";
import { ModelReviewDetails } from "./ModelReviewDetails";
import { useT } from "../i18n";
import type { InterruptItem, InterruptOption, InterruptRequest, ResumeDecision, Screening } from "./types";
import { DaemonImage, LargePicture, Modal, runFileUrl } from "./ui";

export function GateBar({ title, sub, children, mark, tone }: { title: ReactNode; sub?: ReactNode; children?: ReactNode; mark?: ReactNode; tone?: "bad" }) {
  return (
    <div className={"wf-bar" + (tone === "bad" ? " is-bad" : "")} role="group" aria-label={typeof title === "string" ? title : undefined}>
      <div className="wf-bar-main">
        <div className="wf-bar-title">{mark ?? <i className="wf-tally" />}{title}</div>
        {sub && <div className="wf-bar-sub">{sub}</div>}
      </div>
      {children && <div className="wf-bar-acts">{children}</div>}
    </div>
  );
}

/** What stands under the title of a question: why the last answer did not settle it, what is asked, how much else waits. */
export function QuestionText({ request, more, text }: { request: InterruptRequest; more: ReactNode; text?: string }) {
  return <>
    {request.problem && <span className="wf-problem" role="alert">{request.problem}</span>}
    {text ?? request.summary}{more}
  </>;
}

/** What the person has to know before the answer, as what else changed beside the marked part. */
export function notesOf(request: InterruptRequest): string[] {
  return Array.isArray(request.data?.notes) ? [...new Set(request.data.notes as string[])] : [];
}

export function optionClass(o: InterruptOption, primary: boolean): string {
  if (o.style === "danger") return "btn btn-danger";
  return "btn " + (primary ? "btn-primary" : o.style === "primary" || o.style === "secondary" ? "btn-secondary" : "btn-quiet");
}

export function ReviewFindings({ entries }: { entries: string[] }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const label = t("检查结果") + " · " + entries.length;
  return <>
    <button type="button" className="wf-findings-link" aria-haspopup="dialog" onClick={() => setOpen(true)}>{label}</button>
    {open && <Modal label={label} onClose={() => setOpen(false)}>
      <ol className="wf-findings" tabIndex={0}>{entries.map(entry => <li key={entry}>{entry}</li>)}</ol>
    </Modal>}
  </>;
}

/**
 * Review of what the viewport shows (viewport_review). What the workshop's box says about it, and for a model the parts
 * picked and places circled, make the revise option the main action. Pictures of the checks can be opened from here.
 */
export default function StageApprovalBar({ request, more, parts, snips, note, ready, busy, onSend, onClear, onTouchUp, error, frameNotes, onFrameNotes }: {
  request: InterruptRequest;
  error: string;
  frameNotes: FrameNote[];
  onFrameNotes: (notes: FrameNote[]) => void;
  more: ReactNode;
  parts: string[];
  snips: string[];
  /** What the workshop's box says about the result, and whether that and the picks are enough for a revision. */
  note: string;
  ready: boolean;
  busy: boolean;
  onSend: (decision: Omit<ResumeDecision, "interruptId">) => void;
  onClear: () => void;
  /** Opens the hand touch-up of the model under review. */
  onTouchUp?: () => void;
}) {
  const t = useT();
  const revise = request.options.find((o) => o.action === "revise");
  const changes = !!revise && (parts.length > 0 || snips.length > 0);
  const approve = request.options.find((o) => o.action === "approve");
  const others = request.options.filter((o) => o !== revise && o !== approve);
  const [zoom, setZoom] = useState<InterruptItem | null>(null);
  const [watch, setWatch] = useState<{frame: number; item?: string} | null>(null);
  const live = useContext(ReviewClockContext);
  const clock = live?.interruptId === request.interruptId ? live : null;
  const timed = frameNotes.length > 0;
  const film = !!request.data?.clip;
  const component = request.domain === "vfx" && request.nodeId === "component_confirm";
  const part = component ? String(request.data?.componentId || "") : "";
  const change = () => onSend({ action: "revise", ...(note ? { note } : {}), ...(parts.length ? { selectedParts: parts } : {}), ...(snips.length ? { viewportSnips: snips } : {}) });
  const pictures = request.items.filter((i) => i.imageUrl);
  const issues = Array.isArray(request.data?.issues) ? (request.data.issues as { what: string }[]).map((i) => i.what) : [];
  const verdict = request.data?.assessment as Screening["assessment"] | undefined;
  const assessment = film && verdict?.note ? verdict : undefined;
  const said = [...new Set([...issues, ...notesOf(request)])].filter(text => text !== assessment?.note);
  const graded = request.domain === "model_3d" && !!request.data?.reviewDetails && !changes;
  const findings = graded && said.length > 0;
  const finishes = Array.isArray(request.data?.finishes) ? (request.data.finishes as FinishChange[]) : [];
  const repair = request.domain === "model_3d" && request.data?.meshRepair as Record<string, string> | undefined;
  const placement = request.domain === "model_3d" && request.data?.placementFit as
    { members: string[]; before: number; after: number } | undefined;
  const text = changes
    ? (parts.length > 0 ? t("只返工选中的 {n} 个部件，其余沿用。", { n: parts.length }) : t("圈到了空白处，请再点选一个部件。"))
    : request.summary;
  const bar = (
    <GateBar title={changes ? revise.label : component ? [t("特效组件"), part, t("整片待复核")].filter(Boolean).join(" · ") : request.title}
      sub={component ? <><QuestionText request={request} more={more} text={t("批注与确认只作用于当前组件")} />
        <details className="wf-compare-note"><summary>{t("查看详情")}</summary>{text}</details></>
        : graded
          ? <><QuestionText request={request} more={more} text="" />
            <div className="wf-review-summary">
              <ModelReviewDetails value={request.data?.reviewDetails} parts={request.data?.partViews} runId={request.runId} />
              {findings && <ReviewFindings key={request.interruptId} entries={said} />}
            </div></>
          : <QuestionText request={request} more={more} text={text} />}>
      {film && <button type="button" className="btn btn-secondary has-icon" onClick={() => setWatch({frame: clock?.pauseAt() ?? 0})}>
        <Clapperboard className="i" />{timed ? t("审片 · {n} 条批注", { n: frameNotes.length }) : t("审片与修改")}
      </button>}
      {request.domain === "model_3d" && request.data && Array.isArray(request.data.versions) &&
        <ModelInspection target={request.data} runId={request.runId}
          onRestore={!busy && !changes && !timed ? (version, componentId) => onSend({ action: "revise", formValues: { restore: { version, componentId } } }) : undefined} />}
      {revise && placement && !changes && <button type="button" className="btn btn-secondary"
        disabled={busy || timed || !!note} title={placement.members.join(" · ")}
        onClick={() => onSend({ action: "revise", formValues: { applyPlacements: true } })}>
        {t("只校正摆放与比例并复查")} · IoU {(placement.before * 100).toFixed(1)}% → {(placement.after * 100).toFixed(1)}%
      </button>}
      {revise && repair && !changes && <button type="button" className="btn btn-secondary"
        disabled={busy || timed || !!note} title={Object.keys(repair).join(" · ")}
        onClick={() => onSend({ action: "revise", formValues: { repairMesh: repair } })}>
        {t("仅修复网格并复查")} · {Object.keys(repair).length}
      </button>}
      {others.map((o) => (
        <button key={o.action + o.label} type="button" className={optionClass(o, false)} disabled={busy || timed || (o.action === "review" && !!note)}
          onClick={() => onSend({ action: o.action })}>{o.label}</button>
      ))}
      {onTouchUp && !changes && <button type="button" className="btn btn-secondary" disabled={busy || timed} onClick={onTouchUp}>{t("手工微调")}</button>}
      {changes && <button type="button" className="btn btn-quiet" onClick={onClear}>{t("取消返工")}</button>}
      {revise && (
        <button type="button" className={"btn has-icon " + (changes || note || timed ? "btn-primary" : "btn-secondary")} disabled={busy || !ready}
          title={ready ? undefined : t("在下方输入框写下要怎么改")}
          onClick={change}>
          <RotateCcw className="i" />{revise.label}
        </button>
      )}
      {!changes && approve && (
        <button type="button" className={"btn has-icon " + (note || timed ? "btn-secondary" : "btn-primary")} disabled={busy || timed} onClick={() => onSend({ action: "approve" })}>
          <Check className="i" />{component ? t("确认此组件") : approve.label}
        </button>
      )}
    </GateBar>
  );
  if (!pictures.length && (!said.length || findings) && !finishes.length && !film) return bar;
  return (
    <>
      {bar}
      {watch !== null && film && <VideoReview request={request} component={component ? part : undefined} canTrial={!!part}
        start={watch} focus={clock?.focused?.()} onClose={frame => { clock?.follow(frame); setWatch(null); }}
        editor={{ notes: frameNotes, setNotes: onFrameNotes, error, busy, onRevise: change, canRevise: !!revise && ready, note }} />}
      <div className="wf-evidence">
        {pictures.length > 0 && <div className="wf-shots">{pictures.map((it) => (
          <button key={it.id} type="button" title={it.label} onClick={() => {
            if (typeof it.meta?.frame === "number" && film && it.referenceUrl) {
              clock?.pauseAt(it.meta.frame);
              setWatch({frame: it.meta.frame, item: it.id});
            } else setZoom(it);
          }} aria-label={t("放大 {name}", { name: it.label })}>
            <DaemonImage src={runFileUrl(request.runId, it.referenceUrl || it.imageUrl!)} alt="" />
            <span>{it.label}</span>
          </button>
        ))}</div>}
        {assessment && <div className="wf-review-note">
          {component && <b>{t("仅复核此组件")} · </b>}
          {assessment.start != null && assessment.end != null && <button type="button" className="btn btn-quiet"
            onClick={() => {
              const frame = Math.round(assessment.start! * (request.data!.clip as Screening["data"]["clip"]).fps);
              clock?.pauseAt(frame);
              setWatch({frame});
            }}>{t("跳到复核片段")} · {assessment.start}–{assessment.end} s</button>}
          {assessment.correction ? <details key={request.interruptId}>
            <summary>{t("建议修改：{change}", { change: assessment.correction })}</summary>
            <p>{assessment.note}</p>
          </details> : component ? <details><summary>{t("查看详情")}</summary><p>{assessment.note}</p></details>
            : <p>{assessment.note}</p>}
        </div>}
        {!findings && said.length > 0 && <ul>{said.map((what) => <li key={what}>{what}</li>)}</ul>}
        {finishes.length > 0 && <FinishChanges key={request.interruptId} finishes={finishes}
          shapeRepairs={request.data?.shapeRepairs as FinishChange["parts"] | undefined}
          disabled={busy || timed || !!note || !!parts.length || !!snips.length}
          onTake={(palettePatch, painted, local, shapeRepairs) => onSend(shapeRepairs
            ? { action: "revise", formValues: { palettePatch, shapeRepairs } }
            : { action: "revise", formValues: { palettePatch, ...(local ? { finishScope: "local" } : {}) }, selectedParts: painted })} />}
      </div>
      {zoom && (
        <Modal label={zoom.label} onClose={() => setZoom(null)} wide>
          <div className="lb-grid one">{zoom.referenceUrl
            ? <ImageCompare alignable left={runFileUrl(request.runId, zoom.referenceUrl)!} right={runFileUrl(request.runId, zoom.imageUrl)!} a={t("参考图")} b={zoom.label} />
            : <LargePicture src={runFileUrl(request.runId, zoom.imageUrl!)} label={zoom.label} />}</div>
        </Modal>
      )}
    </>
  );
}
