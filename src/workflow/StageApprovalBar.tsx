import type { ReactNode } from "react";
import { Check, RotateCcw } from "lucide-react";
import { useT } from "../i18n";
import type { InterruptOption, InterruptRequest, ResumeDecision } from "./types";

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

export function optionClass(o: InterruptOption, primary: boolean): string {
  if (o.style === "danger") return "btn btn-danger";
  return "btn " + (primary ? "btn-primary" : o.style === "primary" || o.style === "secondary" ? "btn-secondary" : "btn-quiet");
}

/**
 * Review of the model in the viewport (viewport_review). The parts picked and the circled snips live in the
 * workshop; with any of them and a note the main action becomes the revise option.
 */
export default function StageApprovalBar({ request, more, parts, snips, note, busy, onSend, onClear, onTouchUp }: {
  request: InterruptRequest;
  more: number;
  parts: string[];
  snips: string[];
  note: string;
  busy: boolean;
  onSend: (decision: Omit<ResumeDecision, "interruptId">) => void;
  onClear: () => void;
  /** Opens the hand touch-up of the model under review. */
  onTouchUp?: () => void;
}) {
  const t = useT();
  const changes = parts.length > 0 || snips.length > 0;
  const revise = request.options.find((o) => o.action === "revise");
  const approve = request.options.find((o) => o.action === "approve");
  const others = request.options.filter((o) => o !== revise && o !== approve);
  const noteMissing = !note.trim();
  const sub = changes
    ? (parts.length > 0 ? t("只返工选中的 {n} 个部件，其余沿用。", { n: parts.length }) : t("圈到了空白处，请再点选一个部件。"))
    : request.summary;
  return (
    <GateBar title={changes ? (revise?.label ?? t("按批注返工")) : request.title}
      sub={<>{sub}{more > 0 && <> {t("还有 {n} 项在等你。", { n: more })}</>}</>}>
      {others.map((o) => (
        <button key={o.action + o.label} type="button" className={optionClass(o, false)} disabled={busy}
          onClick={() => onSend({ action: o.action })}>{o.label}</button>
      ))}
      {onTouchUp && !changes && <button type="button" className="btn btn-secondary" disabled={busy} onClick={onTouchUp}>{t("手工微调")}</button>}
      {changes && <button type="button" className="btn btn-quiet" onClick={onClear}>{t("取消返工")}</button>}
      {changes && revise && (
        <button type="button" className="btn btn-primary has-icon" disabled={busy || noteMissing || parts.length === 0}
          title={parts.length === 0 ? t("先点选要改的部件") : noteMissing ? t("在下方输入框写下要怎么改") : undefined}
          onClick={() => onSend({ action: "revise", note: note.trim(), selectedParts: parts, viewportSnips: snips })}>
          <RotateCcw className="i" />{revise.label}
        </button>
      )}
      {!changes && approve && (
        <button type="button" className="btn btn-primary has-icon" disabled={busy} onClick={() => onSend({ action: "approve" })}>
          <Check className="i" />{approve.label}
        </button>
      )}
    </GateBar>
  );
}
