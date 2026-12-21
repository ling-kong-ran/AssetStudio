import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Check, CircleAlert, CircleDashed, LayoutGrid, Pause, RotateCcw, SlidersHorizontal, Workflow, X } from "lucide-react";
import { useT } from "../i18n";
import { clock, ModePicker, modeLabel } from "./ui";
import { StageOutputs } from "./NodeOutputs";
import type { WorkflowController } from "./useWorkflow";
import type { WorkflowDefinition, WorkflowNode, WorkflowRunDetail, WorkflowStage } from "./types";

export type StepState = "skipped" | "done" | "run" | "wait" | "fail" | "todo";

export interface StepInfo {
  stage: WorkflowStage;
  nodes: WorkflowNode[];
  state: StepState;
  done: number;
  seconds: number;
  /** "待确认" / "等你操作" / "已中断" decided by the run, not by the stage alone. */
  hold: "confirm" | "action" | "interrupted" | null;
}

export function stepInfos(run: WorkflowRunDetail): StepInfo[] {
  return run.stages.map((stage) => {
    const members = run.nodes.filter((n) => n.stage === stage.id);
    const nodes = members.filter((n) => n.status !== "skipped");
    const done = nodes.filter((n) => n.status === "done").length;
    const seconds = stage.seconds ?? nodes.reduce((a, n) => a + (n.seconds ?? 0), 0);
    const pending = run.interrupts.filter((i) => nodes.some((n) => n.id === i.nodeId));
    const has = (s: WorkflowNode["status"]) => nodes.some((n) => n.status === s);
    const here = nodes.some((n) => n.id === run.currentNode);
    let state: StepState = "todo";
    let hold: StepInfo["hold"] = null;
    if (pending.length > 0) {
      state = "wait";
      hold = pending.some((i) => i.kind !== "manual_action") ? "confirm" : "action";
    } else if (has("failed") || (here && run.status === "failed") ||
      (run.passed === false && nodes.some(n => n.id === run.digest?.unmetNode))) state = "fail";
    else if (run.status === "interrupted" && here) { state = "wait"; hold = "interrupted"; }
    else if (has("waiting")) { state = "wait"; hold = "confirm"; }
    else if (has("running")) state = "run";
    else if (members.length && !nodes.length) state = "skipped";
    else if (nodes.length > 0 && done === nodes.length) state = "done";
    else if (done > 0) state = "run";
    else if (members.length && !nodes.length) state = "skipped";
    return { stage, nodes, state, done, seconds, hold };
  });
}

export default function WorkflowStepper({ wf, graphOpen, onToggleGraph, onOpenStage }: {
  wf: WorkflowController;
  graphOpen: boolean;
  onToggleGraph: () => void;
  onOpenStage: () => void;
}) {
  const t = useT();
  const run = wf.run!;
  const infos = stepInfos(run);
  const [pop, setPop] = useState<{ kind: "stage" | "gates"; id: string; anchor: DOMRect } | null>(null);
  const [outputs, setOutputs] = useState<StepInfo | null>(null);
  const hands = run.policy.mode === "auto";
  const finished = run.status === "completed" || run.status === "failed" || run.status === "cancelled";
  const running = run.status === "running" || run.status === "queued";

  const toggle = (kind: "stage" | "gates", id: string, el: HTMLElement) =>
    setPop((cur) => (cur && cur.kind === kind && cur.id === id ? null : { kind, id, anchor: el.getBoundingClientRect() }));

  return (
    <div className="wf-stepper">
      <ol className="wf-steps" aria-label={t("工作流进度")}>
        {infos.map((s, i) => {
          const reached = s.state !== "todo";
          const mark = s.state === "done" ? <Check className="i" /> : s.state === "run" ? (run.status === "cancelled" ? <Pause className="i" /> : <span className="spinner sm is-spinning" aria-hidden="true" />)
            : s.state === "wait" ? <i className="wf-tally" /> : s.state === "fail" ? <CircleAlert className="i" /> : <CircleDashed className="i" />;
          const say = s.state === "done" ? <span className="num">{clock(s.seconds)}</span>
            : s.state === "run" ? <span className="num">{s.done}/{s.nodes.length}</span>
              : s.state === "wait" ? (s.hold === "interrupted" ? t("已中断") : s.hold === "action" ? t("等你操作") : t("待确认"))
                : s.state === "fail" ? t("没通过") : s.state === "skipped" ? t("已跳过") : null;
          const open = pop?.kind === "stage" && pop.id === s.stage.id;
          const card = s.state !== "wait";
          const inner = (
            <>
              <span className="wf-mark">{mark}</span>
              <span className="wf-lbl">{s.stage.label}</span>
              {say && <span className="wf-say">{say}</span>}
            </>
          );
          const cls = `wf-step is-${s.state}${open ? " is-open" : ""}`;
          return (
            <li key={s.stage.id} className={reached ? "is-reached" : undefined}>
              {s.state === "todo" || s.state === "skipped" ? (
                <span className={cls} data-step={s.stage.id}>{inner}</span>
              ) : (
                <button type="button" className={cls} data-step={s.stage.id} data-state={s.state}
                  aria-haspopup={card ? "dialog" : undefined}
                  aria-expanded={card ? open : undefined}
                  aria-label={t("第 {n} 步 {name}", { n: i + 1, name: s.stage.label })}
                  title={card ? t("查看这一步的产出，或从这里重跑") : undefined}
                  onClick={(e) => { if (card) toggle("stage", s.stage.id, e.currentTarget); else { setPop(null); onOpenStage(); } }}>
                  {inner}
                </button>
              )}
            </li>
          );
        })}
      </ol>
      {wf.offline && <span className="wf-offline" role="status"><span className="spinner sm is-spinning" aria-hidden="true" />{t("正在重新连接…")}</span>}
      <label className="check-row wf-hands" title={t("AI 自己审核和返工，中途不停")}>
        <span>{t("无人托管")}</span>
        <input type="checkbox" aria-label={t("无人托管")} checked={hands} onChange={(e) => void wf.setMode(e.target.checked ? "auto" : "key")} />
        <span className="sw" aria-hidden="true" />
      </label>
      <button type="button" className={"ibtn cmp wf-policy" + (pop?.kind === "gates" ? " is-on" : "")} aria-haspopup="dialog"
        aria-label={t("在哪些步骤停（{mode}）", { mode: modeLabel(run.policy.mode, t) })}
        title={t("在哪些步骤停（{mode}）", { mode: modeLabel(run.policy.mode, t) })}
        onClick={(e) => toggle("gates", "gates", e.currentTarget)}>
        <SlidersHorizontal className="i" />
      </button>
      <button type="button" className={"ibtn cmp" + (graphOpen ? " is-on" : "")} aria-pressed={graphOpen}
        aria-label={t("流程图")} title={t("流程图")} onClick={() => { setPop(null); onToggleGraph(); }}>
        <Workflow className="i" />
      </button>
      {finished && (
        <button type="button" className="ibtn cmp" aria-label={t("关闭进度条")} title={t("关闭进度条")} onClick={wf.dismiss}>
          <X className="i" />
        </button>
      )}
      {pop && createPortal(
        <Popover anchor={pop.anchor} onClose={() => setPop(null)} wide={pop.kind === "gates"}
          label={pop.kind === "gates" ? t("在哪些步骤停") : (infos.find((s) => s.stage.id === pop.id)?.stage.label ?? "")}>
          {pop.kind === "gates"
            ? <GatesBody wf={wf} definition={wf.definition} onGraph={() => { setPop(null); if (!graphOpen) onToggleGraph(); }} />
            : <StageBody info={infos.find((s) => s.stage.id === pop.id)!} disabled={running || wf.busy}
                onOutputs={() => { setOutputs(infos.find((s) => s.stage.id === pop.id) ?? null); setPop(null); }}
                onRerun={() => {
                  const info = infos.find((s) => s.stage.id === pop.id);
                  setPop(null);
                  const target = info?.stage.rerunNodeId === undefined ? info?.nodes[0]?.id : info.stage.rerunNodeId;
                  if (target) void wf.rollback(target);
                }} />}
        </Popover>,
        document.body,
      )}
      {outputs && (
        <StageOutputs runId={run.id} nodes={outputs.nodes.map((n) => n.id)} title={t("{name}的产出", { name: outputs.stage.label })}
          stamp={outputs.nodes.map((n) => `${n.status}${n.times}${n.progress?.done ?? ""}`).join("|")} onClose={() => setOutputs(null)} />
      )}
    </div>
  );
}

function Popover({ anchor, onClose, children, label, wide }: { anchor: DOMRect; onClose: () => void; children: React.ReactNode; label: string; wide?: boolean }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: anchor.left, top: anchor.bottom + 6 });
  useLayoutEffect(() => {
    const w = ref.current?.offsetWidth ?? 288;
    const left = wide ? anchor.right - w : anchor.left;
    setPos({ left: Math.max(8, Math.min(left, window.innerWidth - w - 8)), top: anchor.bottom + 6 });
  }, [anchor, wide]);
  useEffect(() => {
    ref.current?.querySelector<HTMLElement>("button, select, input")?.focus();
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    const down = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node) && !(e.target as HTMLElement).closest?.("[data-step], .wf-policy")) onClose(); };
    window.addEventListener("keydown", key, true);
    document.addEventListener("mousedown", down);
    return () => { window.removeEventListener("keydown", key, true); document.removeEventListener("mousedown", down); };
  }, [onClose]);
  return <div className="dr"><div ref={ref} className="wf-pop" role="dialog" aria-label={label} style={pos}>{children}</div></div>;
}

function StageBody({ info, onRerun, onOutputs, disabled }: { info: StepInfo; onRerun: () => void; onOutputs: () => void; disabled: boolean }) {
  const t = useT();
  const done = info.state === "done" && info.stage.rerunNodeId !== null;
  return (
    <>
      <div className="wf-pop-head">{info.stage.label}<span className="spacer" /><span className="num dim">{clock(info.seconds)}</span></div>
      <p>{t("{done}/{total} 个步骤已完成", { done: info.done, total: info.nodes.length })}</p>
      <button type="button" className="btn btn-primary has-icon" onClick={onOutputs}><LayoutGrid className="i" />{t("查看产出")}</button>
      {done && <button type="button" className="btn btn-secondary has-icon" disabled={disabled} onClick={onRerun}><RotateCcw className="i" />{t("从这一步重新运行")}</button>}
      {done && <div className="wf-fine">{disabled ? t("正在运行时不能回退，先停止或等它停下来。") : t("后面的结果会留在历史里，可以随时切回来。")}</div>}
    </>
  );
}

function GatesBody({ wf, definition, onGraph }: { wf: WorkflowController; definition: WorkflowDefinition | null; onGraph: () => void }) {
  const t = useT();
  const run = wf.run!;
  const ids = definition ? Array.from(new Set([...definition.keyStops, ...definition.everyStops])) : [];
  const nodes = ids.map((id) => run.nodes.find((n) => n.id === id)).filter((n): n is WorkflowNode => !!n && n.canReview !== false);
  const hands = run.policy.mode === "auto";
  return (
    <>
      <div className="wf-pop-head">{t("在哪里停")}</div>
      <ModePicker label={t("审批方式")} value={run.policy.mode} onChange={(v) => void wf.setMode(v as "auto")} />
      <div className="wf-gates">
        {nodes.map((n) => (
          <label key={n.id} className="check-row wf-gate">
            <span className="t">{n.label}<small>{definition?.keyStops.includes(n.id) ? t("关键处确认也会停") : t("每步确认才会停")}</small></span>
            <input type="checkbox" aria-label={n.label} checked={n.stops} onChange={(e) => void wf.setNodeStop(n.id, e.target.checked)} />
            <span className="sw" aria-hidden="true" />
          </label>
        ))}
        <div className="wf-gate"><span className="t">{t("需要你亲自操作（如登录）")}{hands && <small>{t("托管时换一种方式，不等你")}</small>}</span><span className="tag">{hands ? t("自动绕过") : t("会停")}</span></div>
        <div className="wf-gate">
          <span className="t">{t("花费到上限")}
            <small className="num">Token {run.spent.tokens ?? 0} / {run.policy.spendCap.tokens ?? t("不限")}</small>
          </span>
          <span className="tag">{t("始终会停")}</span>
        </div>
      </div>
      <div className="wf-pop-links">
        <button type="button" className="btn btn-quiet has-icon" onClick={onGraph}><Workflow className="i" />{t("设置每个节点")}</button>
        <button type="button" className="btn btn-quiet has-icon" onClick={() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "approvals" } }))}><SlidersHorizontal className="i" />{t("默认方式与通知")}</button>
      </div>
    </>
  );
}
