import { useState } from "react";
import { Check, CircleAlert, CircleDashed, Hand, LayoutGrid, Pause, Play, RotateCcw, SlidersHorizontal, Workflow, X } from "lucide-react";
import { useT } from "../i18n";
import { Popover } from "./Popover";
import { RunClock } from "./RunClock";
import { FilmHistory } from "./FilmHistory";
import { clock, ModePicker, modeLabel } from "./ui";
import GoBack, { hearsAnything } from "./GoBack";
import { StageOutputs } from "./NodeOutputs";
import { PartList, partsWith } from "./PartActions";
import { ExportedNote, UseChip } from "./RunControls";
import { whoOf } from "./WorkflowChart";
import type { WorkflowFlow } from "./flow";
import { goesOn, type WorkflowController } from "./useWorkflow";
import type { WorkflowNode, WorkflowStage } from "./types";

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

export function stepInfos({ stages, nodes: all, run }: WorkflowFlow): StepInfo[] {
  return stages.map((stage) => {
    const members = all.filter((n) => n.stage === stage.id);
    const nodes = members.filter((n) => n.status !== "skipped");
    const done = nodes.filter((n) => n.status === "done").length;
    const seconds = stage.seconds ?? nodes.reduce((a, n) => a + (n.seconds ?? 0), 0);
    if (!run) return { stage, nodes, state: "todo", done, seconds, hold: null };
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
    else if (has("running") && (run.status === "running" || run.status === "queued" || run.status === "waiting_children")) state = "run";
    else if (members.length && !nodes.length) state = "skipped";
    else if (nodes.length > 0 && done === nodes.length) state = "done";
    else if (done > 0 && here && (run.status === "running" || run.status === "queued" || run.status === "waiting_children")) state = "run";
    return { stage, nodes, state, done, seconds, hold };
  });
}

/**
 * The row under a stage's heading, the same in every workshop. While a run is followed it says how far each stage is;
 * otherwise it shows, quietly, the stages of the workflow the workshop would start (`name`) and where that would stop.
 */
export default function WorkflowStepper({ flow, approvals, onPlanGraph, wf, name, error, graphOpen, onToggleGraph, onOpenStage }: {
  flow: WorkflowFlow;
  approvals: WorkflowFlow | null;
  onPlanGraph: () => void;
  wf: WorkflowController;
  name?: string;
  /** What is set here could not be saved. */
  error?: string;
  graphOpen: boolean;
  onToggleGraph: () => void;
  onOpenStage: () => void;
}) {
  const t = useT();
  const { run } = flow;
  const infos = stepInfos(flow);
  const [pop, setPop] = useState<{ kind: "stage" | "gates"; id: string; anchor: DOMRect } | null>(null);
  const [outputs, setOutputs] = useState<StepInfo | null>(null);
  const hands = approvals?.policy.mode === "auto";
  const finished = run?.status === "completed" || run?.status === "failed" || run?.status === "cancelled";
  const running = run?.status === "running" || run?.status === "queued";
  const picked = infos.find((s) => s.stage.id === pop?.id);
  const where = approvals && t("在哪些步骤停（{mode}）", {mode: modeLabel(approvals.policy.mode, t)});

  const toggle = (kind: "stage" | "gates", id: string, el: HTMLElement) =>
    setPop((cur) => (cur && cur.kind === kind && cur.id === id ? null : { kind, id, anchor: el.getBoundingClientRect() }));

  return (
    <div className={"wf-stepper" + (run ? "" : " is-plan")}>
      {name && <span className="wf-name trunc" title={t("下次开始时用的工作流：{name}", { name })}>{name}</span>}
      <ol className="wf-steps" aria-label={run ? t("工作流进度") : t("工作流步骤")}>
        {infos.map((s, i) => {
          const reached = s.state !== "todo";
          const mark = s.state === "done" ? <Check className="i" /> : s.state === "run" ? (run?.status === "cancelled" ? <Pause className="i" /> : <span className="spinner sm is-spinning" aria-hidden="true" />)
            : s.state === "wait" ? <i className="wf-tally" /> : s.state === "fail" ? <CircleAlert className="i" /> : run ? <CircleDashed className="i" /> : <span className="num">{i + 1}</span>;
          const word = s.state === "wait" ? (s.hold === "interrupted" ? t("已中断") : s.hold === "action" ? t("等你操作") : t("待确认"))
            : s.state === "fail" ? t("没通过") : s.state === "skipped" ? t("已跳过") : "";
          const say = s.state === "done" ? (s.stage.reused ? t("已复用") : <span className="num">{clock(s.seconds)}</span>)
            : s.state === "run" ? <span className="num">{s.done}/{s.nodes.length}</span>
              : word || (s.nodes.some((n) => n.stops) ? <Hand className="i xs wf-hand" aria-label={t("会停下等你确认")} /> : null);
          const open = pop?.kind === "stage" && pop.id === s.stage.id;
          const card = s.state !== "wait";
          const inner = (
            <>
              <span className="wf-mark" title={word || undefined}>{mark}</span>
              <span className="wf-said" title={[s.stage.label, word].filter(Boolean).join(" · ")}><span className="wf-lbl">{s.stage.label}</span>{say && <span className="wf-say">{say}</span>}</span>
            </>
          );
          const cls = `wf-step is-${s.state}${open ? " is-open" : ""}`;
          return (
            <li key={s.stage.id} className={reached ? "is-reached" : undefined}>
              {s.state === "skipped" ? (
                <span className={cls} data-step={s.stage.id}>{inner}</span>
              ) : (
                <button type="button" className={cls} data-step={s.stage.id} data-state={s.state}
                  aria-haspopup={card ? "dialog" : undefined}
                  aria-expanded={card ? open : undefined}
                  aria-label={t("第 {n} 步 {name}", { n: i + 1, name: s.stage.label })}
                  title={s.state === "todo" ? t("看这一步要做什么") : card ? t("查看这一步的产出，或从这里重跑") : undefined}
                  onClick={(e) => { if (card) toggle("stage", s.stage.id, e.currentTarget); else { setPop(null); onOpenStage(); } }}>
                  {inner}
                </button>
              )}
            </li>
          );
        })}
      </ol>
      {error && <span className="tag bad" role="alert" title={error}>{t("没有保存")}</span>}
      {wf.offline && <span className="wf-offline" role="status"><span className="spinner sm is-spinning" aria-hidden="true" />{t("正在重新连接…")}</span>}
      <UseChip wf={wf} />
      {run?.hasScreenings && <FilmHistory key={run.id} id={run.id} />}
      {run && <RunClock id={run.id} parts={run.children} />}
      {approvals && where && <>
        <label className="check-row wf-hands" title={approvals.run ? t("AI 自己审核和返工，中途不停") : t("AI 自己审核和返工，中途不停。以后用它开始的都这样")}>
          <span>{finished && <small>{t("下次运行")}</small>}{t("无人托管")}</span>
          <input type="checkbox" aria-label={t("无人托管")} aria-description={finished ? t("下次运行") : undefined} checked={hands} onChange={(e) => void approvals.setMode(e.target.checked ? "auto" : "key")} />
          <span className="sw" aria-hidden="true" />
        </label>
        <button type="button" className={"ibtn cmp wf-policy" + (pop?.kind === "gates" ? " is-on" : "")} aria-haspopup="dialog"
          aria-label={where} title={where}
          onClick={(e) => toggle("gates", "gates", e.currentTarget)}>
          <SlidersHorizontal className="i" />
        </button>
      </>}
      <button type="button" className={"ibtn cmp" + (graphOpen ? " is-on" : "")} aria-pressed={graphOpen}
        aria-label={t("流程图")} title={t("流程图")} onClick={() => { setPop(null); onToggleGraph(); }}>
        <Workflow className="i" />
      </button>
      {finished && (
        <button type="button" className="ibtn cmp" aria-label={t("关闭进度条")} title={t("关闭进度条")} onClick={wf.dismiss}>
          <X className="i" />
        </button>
      )}
      {pop && (
        <Popover keep="[data-step], .wf-policy" anchor={pop.anchor} onClose={() => setPop(null)} wide={pop.kind === "gates"}
          label={pop.kind === "gates" ? t("在哪些步骤停") : (picked?.stage.label ?? "")}>
          {pop.kind === "gates"
            ? approvals && <GatesBody wf={wf} flow={approvals} history={finished ? run : null} onGraph={() => { setPop(null); if (finished) onPlanGraph(); else if (!graphOpen) onToggleGraph(); }} />
            : picked?.state === "todo" ? <AheadBody info={picked} />
            : picked && <StageBody wf={wf} info={picked} disabled={running || wf.busy}
                onOutputs={() => { setOutputs(picked); setPop(null); }}
                onSent={() => setPop(null)} />}
        </Popover>
      )}
      {run && outputs && (
        <StageOutputs runId={run.id} nodes={outputs.nodes.map((n) => n.id)} title={t("{name}的产出", { name: outputs.stage.label })}
          stamp={outputs.nodes.map((n) => `${n.status}${n.times}${n.progress?.done ?? ""}`).join("|")} done={outputs.state === "done"} onClose={() => setOutputs(null)} />
      )}
    </div>
  );
}

/** What a stage is going to do. */
function AheadBody({ info }: { info: StepInfo }) {
  const t = useT();
  return (
    <>
      <div className="wf-pop-head">{info.stage.label}</div>
      <ol className="wf-ahead">
        {info.nodes.map((n) => {
          const who = whoOf(n.by, t);
          return (
            <li key={n.id}>
              <who.Icon className="i xs" aria-label={who.label} />
              <span>{n.label}<small>{n.saves}</small></span>
              {n.stops && <Hand className="i xs wf-hand" aria-label={t("会停下等你确认")} />}
            </li>
          );
        })}
      </ol>
    </>
  );
}

function StageBody({ wf, info, onSent, onOutputs, disabled }: { wf: WorkflowController; info: StepInfo; onSent: () => void; onOutputs: () => void; disabled: boolean }) {
  const t = useT();
  const [saying, setSaying] = useState(false);
  const target = info.stage.rerunNodeId === undefined ? info.nodes[0]?.id : info.stage.rerunNodeId;
  const node = info.nodes.find((n) => n.id === target);
  const done = info.state === "done" && info.stage.rerunNodeId !== null && !wf.run?.ended && !wf.exported;
  const steps = info.nodes.map((n) => n.id);
  const parts = partsWith(wf, steps).length > 0;
  return (
    <>
      <div className="wf-pop-head">{info.stage.label}<span className="spacer" /><span className="num dim">
        {info.stage.reused && info.state === "done" ? t("已复用") : clock(info.seconds)}
      </span></div>
      {info.stage.previousSeconds !== undefined && <p className="wf-fine">
        {t("重做前累计耗时")} <span className="num">{clock(info.stage.previousSeconds)}</span>
      </p>}
      <p>{t("{done}/{total} 个步骤已完成", { done: info.done, total: info.nodes.length })}</p>
      <button type="button" className="btn btn-primary has-icon" onClick={onOutputs}><LayoutGrid className="i" />{t("查看产出")}</button>
      {info.state === "fail" && wf.run?.recoverable && <button type="button" className="btn btn-secondary has-icon" disabled={wf.busy} onClick={() => void wf.recover()}><Play className="i" />{t("重试")}</button>}
      {done && saying && node ? <GoBack wf={wf} node={node} disabled={disabled} onSent={onSent} />
        : done && <button type="button" className="btn btn-secondary has-icon" disabled={disabled} onClick={() => { if (hearsAnything(node)) setSaying(true); else { onSent(); if (target) void wf.rollback(target); } }}><RotateCcw className="i" />{t("从这一步重新运行")}</button>}
      {done && !(saying && node) && <div className="wf-fine">{disabled ? t("正在运行时不能回退，先停止或等它停下来。") : t("这一步和后面的步骤会重跑，前面的结果保留。")}</div>}
      {parts && <PartList wf={wf} steps={steps} />}
      {wf.exported ? (info.state === "done" || parts) && <ExportedNote /> : parts && <div className="wf-fine">{t("只重做其中一个时，其他部分保留，后面用到它的步骤会重跑。")}</div>}
    </>
  );
}

function GatesBody({ wf, flow, history, onGraph }: { wf: WorkflowController; flow: WorkflowFlow; history: WorkflowFlow["run"]; onGraph: () => void }) {
  const t = useT();
  const { run, definition, policy } = flow;
  // The approval picker can show defaults for the next run after a failure.
  // The image route always belongs to the task the person is following.
  const current = wf.run;
  const ids = definition ? Array.from(new Set([...definition.keyStops, ...definition.everyStops])) : [];
  const nodes = ids.map((id) => flow.nodes.find((n) => n.id === id)).filter((n): n is WorkflowNode => !!n && n.canReview !== false);
  const hands = policy.mode === "auto", cap = policy.spendCap.tokens ?? t("不限");
  return (
    <>
      <div className="wf-pop-head">{t("在哪里停")}</div>
      {!run && <p>{t("以后用这个工作流开始的都按这里停。")}</p>}
      <ModePicker label={t("审批方式")} value={policy.mode} onChange={(v) => void flow.setMode(v as "auto")} />
      <div className="wf-gates">
        {current && !current.ended && !current.stopping && (goesOn(current) || current.recoverable) &&
          <label className="check-row wf-gate wf-images">
            <span className="t">{t("仅本任务用 Agent 生图")}
              <small>{t("开启后，新图由本任务的 Agent 生成。关闭后跟随全局设置，已有图片保留。")}</small>
            </span>
            <input type="checkbox" aria-label={t("仅本任务用 Agent 生图")} disabled={wf.busy}
              checked={current.policy.imageSource === "agent"}
              onChange={e => void wf.setImageSource(e.target.checked ? "agent" : "global")} />
            <span className="sw" aria-hidden="true" />
          </label>}
        {nodes.map((n) => (
          <label key={n.id} className="check-row wf-gate">
            <span className="t">{n.label}<small>{definition?.keyStops.includes(n.id) ? t("关键处确认也会停") : t("每步确认才会停")}</small></span>
            <input type="checkbox" aria-label={n.label} checked={n.stops} onChange={(e) => void flow.setNodeStop(n.id, e.target.checked)} />
            <span className="sw" aria-hidden="true" />
          </label>
        ))}
        <div className="wf-gate"><span className="t">{t("需要你亲自操作（如登录）")}{hands && <small>{t("托管时换一种方式，不等你")}</small>}</span><span className="tag">{hands ? t("自动绕过") : t("会停")}</span></div>
        <div className="wf-gate">
          <span className="t">{t("花费到上限")}
            <small className="num">{history && t("下次运行") + " · "}Token {run ? `${run.spent.tokens ?? 0} / ${cap}` : cap}</small>
            {history && <small className="num">{t("运行记录")} · Token {history.spent.tokens ?? 0} / {history.policy.spendCap.tokens ?? t("不限")}</small>}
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
