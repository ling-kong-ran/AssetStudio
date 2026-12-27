import { useState, type ReactNode } from "react";
import { Check, RotateCcw } from "lucide-react";
import FinishChanges, { type FinishChange } from "../model/FinishChanges";
import ModelInspection from "../model/ModelInspection";
import { useT } from "../i18n";
import type { InterruptItem, InterruptOption, InterruptRequest, ResumeDecision } from "./types";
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
export function QuestionText({ request, more, text }: { request: InterruptRequest; more: number; text?: string }) {
  const t = useT();
  return <>
    {request.problem && <span className="wf-problem" role="alert">{request.problem}</span>}
    {text ?? request.summary}{more > 0 && <> {t("还有 {n} 项在等你。", { n: more })}</>}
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

/**
 * Review of what the viewport shows (viewport_review). What the workshop's box says about it, and for a model the parts
 * picked and places circled, make the revise option the main action. Pictures of the checks can be opened from here.
 */
export default function StageApprovalBar({ request, more, parts, snips, note, ready, busy, onSend, onClear, onTouchUp }: {
  request: InterruptRequest;
  more: number;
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
  const pictures = request.items.filter((i) => i.imageUrl);
  const issues = Array.isArray(request.data?.issues) ? (request.data.issues as { what: string }[]).map((i) => i.what) : [];
  const said = [...issues, ...notesOf(request)];
  const finishes = Array.isArray(request.data?.finishes) ? (request.data.finishes as FinishChange[]) : [];
  const text = changes
    ? (parts.length > 0 ? t("只返工选中的 {n} 个部件，其余沿用。", { n: parts.length }) : t("圈到了空白处，请再点选一个部件。"))
    : request.summary;
  const bar = (
    <GateBar title={changes ? revise.label : request.title}
      sub={<QuestionText request={request} more={more} text={text} />}>
      {request.domain === "model_3d" && request.data && Array.isArray(request.data.versions) &&
        <ModelInspection target={request.data} runId={request.runId}
          onRestore={!busy && !changes ? (version, componentId) => onSend({ action: "revise", formValues: { restore: { version, componentId } } }) : undefined} />}
      {others.map((o) => (
        <button key={o.action + o.label} type="button" className={optionClass(o, false)} disabled={busy || (o.action === "review" && !!note)}
          onClick={() => onSend({ action: o.action })}>{o.label}</button>
      ))}
      {onTouchUp && !changes && <button type="button" className="btn btn-secondary" disabled={busy} onClick={onTouchUp}>{t("手工微调")}</button>}
      {changes && <button type="button" className="btn btn-quiet" onClick={onClear}>{t("取消返工")}</button>}
      {revise && (
        <button type="button" className={"btn has-icon " + (changes || note ? "btn-primary" : "btn-secondary")} disabled={busy || !ready}
          title={ready ? undefined : t("在下方输入框写下要怎么改")}
          onClick={() => onSend({ action: "revise", ...(note ? { note } : {}), ...(parts.length ? { selectedParts: parts } : {}), ...(snips.length ? { viewportSnips: snips } : {}) })}>
          <RotateCcw className="i" />{revise.label}
        </button>
      )}
      {!changes && approve && (
        <button type="button" className={"btn has-icon " + (note ? "btn-secondary" : "btn-primary")} disabled={busy} onClick={() => onSend({ action: "approve" })}>
          <Check className="i" />{approve.label}
        </button>
      )}
    </GateBar>
  );
  if (!pictures.length && !said.length && !finishes.length) return bar;
  return (
    <>
      {bar}
      <div className="wf-evidence">
        {pictures.length > 0 && <div className="wf-shots">{pictures.map((it) => (
          <button key={it.id} type="button" title={it.label} onClick={() => setZoom(it)} aria-label={t("放大 {name}", { name: it.label })}>
            <DaemonImage src={runFileUrl(request.runId, it.imageUrl!)} alt="" />
            <span>{it.label}</span>
          </button>
        ))}</div>}
        {said.length > 0 && <ul>{said.map((what) => <li key={what}>{what}</li>)}</ul>}
        {finishes.length > 0 && <FinishChanges finishes={finishes} disabled={busy} onTake={(palettePatch, painted) => onSend({
          action: "revise", formValues: { palettePatch }, selectedParts: [...new Set([...parts, ...painted])],
          ...(note ? { note } : {}), ...(snips.length ? { viewportSnips: snips } : {}),
        })} />}
      </div>
      {zoom && (
        <Modal label={zoom.label} onClose={() => setZoom(null)} wide>
          <div className="lb-grid one"><LargePicture src={runFileUrl(request.runId, zoom.imageUrl!)} label={zoom.label} /></div>
        </Modal>
      )}
    </>
  );
}
