import { useState } from "react";
import { CircleAlert, CircleCheck, CircleDashed, Pause, Play, RotateCcw, Square } from "lucide-react";
import { useT } from "../i18n";
import { clock, useNow } from "./ui";
import GoBack, { hearsAnything } from "./GoBack";
import { Popover } from "./Popover";
import { ExportedNote } from "./RunControls";
import type { WorkflowChild, WorkflowNode } from "./types";
import type { WorkflowController } from "./useWorkflow";

export type PartState = "done" | "fail" | "stop" | "hold" | "wait" | "run";

export function partState({ status, stopping }: Pick<WorkflowChild, "status" | "stopping">): PartState {
  if (stopping) return "run";
  return ({ completed: "done", failed: "fail", cancelled: "stop", interrupted: "stop", waiting_human: "hold", queued: "wait", waiting_children: "run", running: "run" } as const)[status];
}

/** How far a part is, in words. */
export function usePartSays(): (part: WorkflowChild) => string {
  const t = useT();
  return (part) => {
    if (part.stopping) return t("正在停止…");
    switch (partState(part)) {
      case "done": return t("完成");
      case "fail": return part.error ?? t("没成功");
      case "stop": return part.status === "interrupted" ? t("已中断") : t("已停止");
      case "hold": return t("等你确认");
      case "wait": return t("排队中");
      default: return part.currentLabel ?? t("进行中");
    }
  };
}

export function PartClock({ part, now }: { part: WorkflowChild; now: number }) {
  const t = useT();
  const active = part.status === "running" && part.activeStepAt != null;
  const seconds = active ? Math.max(0, now - part.activeStepAt!) : part.status === "completed" ? part.stepSeconds : null;
  if (seconds == null) return null;
  const time = seconds > 0 && seconds < 1 ? "< 0:01" : clock(seconds);
  return <span className="wf-part-clock num">{active ? t("本步 {time}", { time }) : <>{t("实际运行")} {time}</>}</span>;
}

export function PartMark({ part }: { part: WorkflowChild }) {
  switch (partState(part)) {
    case "done": return <CircleCheck className="i st" aria-hidden="true" />;
    case "fail": return <CircleAlert className="i st" aria-hidden="true" />;
    case "stop": return <Pause className="i st" aria-hidden="true" />;
    case "hold": return <i className="wf-tally" aria-hidden="true" />;
    case "wait": return <CircleDashed className="i st" aria-hidden="true" />;
    default: return <span className="spinner sm is-spinning" aria-hidden="true" />;
  }
}

/**
 * Stop, go on and do again for one part of a run; the other parts keep what they have. The daemon says what it would
 * accept now. With `within` doing it again starts at the first of these steps, without it the person picks the step.
 */
export default function PartActions({ wf, part, within }: { wf: WorkflowController; part: WorkflowChild; within?: string[] }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const name = part.title;
  const again = part.steps.filter((s) => !wf.exported && s.canRedo && (!within || within.includes(s.id)));
  // A step that hears what should be different is asked about it first.
  const [saying, setSaying] = useState<string | null>(null);
  const step = (id: string) => wf.run?.nodes.find((n) => n.id === id);
  const hears = (id: string) => !!step(id)?.hears.includes("note");
  const close = () => { setAnchor(null); setSaying(null); };
  const redo = (id: string) => { if (hears(id)) setSaying(id); else { close(); void wf.rollback(id, part.id); } };
  const one = within ? again[0]?.id : undefined, asks = !!one && hears(one);
  const said = saying ? step(saying) : undefined;
  if (part.stopping) return null;
  if (["queued", "running", "waiting_human", "waiting_children"].includes(part.status)) {
    const label = t("停止「{name}」", { name });
    return <span className="wf-acts"><button type="button" className="ibtn" aria-label={label} title={label} disabled={wf.busy} onClick={() => void wf.cancel(part.id)}><Square className="i xs" /></button></span>;
  }
  const goOn = part.status === "failed" ? t("重试「{name}」", { name }) : t("接着做「{name}」", { name });
  const label = t("重做「{name}」", { name });
  return (
    <span className="wf-acts">
      {part.recoverable && <button type="button" className="ibtn" aria-label={goOn} title={goOn} disabled={wf.busy} onClick={() => void wf.recover(part.id)}><Play className="i" /></button>}
      {again.length > 0 && (
        <button type="button" className="ibtn" data-redo={part.id} aria-label={label} title={label} disabled={wf.busy} aria-haspopup={one && !asks ? undefined : "dialog"} aria-expanded={one && !asks ? undefined : !!anchor}
          onClick={(e) => { if (one) redo(one); if (!one || asks) { if (anchor) close(); else setAnchor(e.currentTarget.getBoundingClientRect()); } }}><RotateCcw className="i" /></button>
      )}
      {anchor && (
        <Popover keep={`[data-redo="${CSS.escape(part.id)}"]`} anchor={anchor} onClose={close} label={label}>
          <div className="wf-pop-head"><span className="trunc">{label}</span></div>
          {said ? <GoBack wf={wf} node={said} part={part.id} onSent={close} /> : <>
            <p>{t("选从哪一步开始。其他部分保留，后面用到它的步骤会重跑。")}</p>
            <ol className="wf-from">
              {again.map((s) => <li key={s.id}><button type="button" className="btn btn-secondary" disabled={wf.busy} onClick={() => redo(s.id)}>{s.label}</button></li>)}
            </ol>
          </>}
        </Popover>
      )}
    </span>
  );
}

/** The parts of a run that go through one of `steps`, each with how far it is and what can be done with it. */
export function PartList({ wf, steps }: { wf: WorkflowController; steps: string[] }) {
  const t = useT();
  const says = usePartSays();
  const rows = partsWith(wf, steps);
  const now = useNow(rows.some(p => p.status === "running" && p.activeStepAt != null));
  return (
    <ul className="wf-parts" aria-label={t("各部分")}>
      {rows.map((part) => (
        <li key={part.id} className={"is-" + partState(part)}>
          <PartMark part={part} />
          <span className="trunc" title={part.title}>{part.title}</span>
          <span className="wf-part-detail">
            <span className="trunc wf-lmsg" title={says(part)}>{says(part)}</span>
            <PartClock part={part} now={now} />
          </span>
          <PartActions wf={wf} part={part} within={steps} />
        </li>
      ))}
    </ul>
  );
}

export function partsWith(wf: WorkflowController, steps: string[]): WorkflowChild[] {
  return (wf.run?.children ?? []).filter((c) => c.steps.some((s) => steps.includes(s.id)));
}

/** What can be done with one step of the followed run: go on where it failed, do it again, or its parts one by one. */
export function StepActions({ wf, node }: { wf: WorkflowController; node: WorkflowNode }) {
  const t = useT();
  const [anchor, setAnchor] = useState<DOMRect | null>(null);
  const run = wf.run!;
  if (wf.exported && (node.status === "done" || node.progress)) return <ExportedNote />;
  if (node.progress) {
    if (!partsWith(wf, [node.id]).length) return null;
    return (
      <div className="wf-do">
        <button type="button" className="btn btn-secondary has-icon" data-parts aria-haspopup="dialog" aria-expanded={!!anchor}
          onClick={(e) => setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect())}><RotateCcw className="i" />{t("逐个重做")}</button>
        {anchor && (
          <Popover keep="[data-parts]" anchor={anchor} onClose={() => setAnchor(null)} label={node.label}>
            <div className="wf-pop-head">{node.label}</div>
            <p>{t("只重做其中一个时，其他部分保留，后面用到它的步骤会重跑。")}</p>
            <PartList wf={wf} steps={[node.id]} />
          </Popover>
        )}
      </div>
    );
  }
  if (node.status === "failed" && run.recoverable) {
    return <div className="wf-do"><button type="button" className="btn btn-secondary has-icon" disabled={wf.busy} onClick={() => void wf.recover()}><Play className="i" />{t("重试")}</button></div>;
  }
  if (node.status !== "done" || !run.fits || run.ended) return null;
  return (
    <div className="wf-do">
      <button type="button" className="btn btn-secondary has-icon" disabled={wf.busy || !node.canRedo}
        title={node.canRedo ? t("这一步和后面的步骤会重跑，前面的结果保留。") : t("正在运行时不能回退，先停止或等它停下来。")}
        data-back={hearsAnything(node) || undefined} aria-haspopup={hearsAnything(node) ? "dialog" : undefined} aria-expanded={hearsAnything(node) ? !!anchor : undefined}
        onClick={(e) => { if (hearsAnything(node)) setAnchor(anchor ? null : e.currentTarget.getBoundingClientRect()); else void wf.rollback(node.id); }}><RotateCcw className="i" />{t("从这一步重新运行")}</button>
      {anchor && (
        <Popover keep="[data-back]" anchor={anchor} onClose={() => setAnchor(null)} label={t("从这一步重新运行")}>
          <div className="wf-pop-head"><span className="trunc">{node.label}</span></div>
          <GoBack wf={wf} node={node} disabled={!node.canRedo} onSent={() => setAnchor(null)} />
        </Popover>
      )}
    </div>
  );
}

/** Stops the whole run. */
export function StopButton({ wf }: { wf: WorkflowController }) {
  const t = useT();
  const status = wf.run?.status;
  if (!status || !["queued", "running", "waiting_children", "waiting_human"].includes(status)) return null;
  const all = status === "waiting_human" || status === "waiting_children" && !!wf.run?.interrupts.length;
  return <button type="button" className="btn btn-quiet has-icon" disabled={wf.busy} onClick={() => void wf.cancel()}><Square className="i xs" />{all ? t("停止整个任务") : t("停止")}</button>;
}
