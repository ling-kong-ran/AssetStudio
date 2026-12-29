import { useEffect, useMemo, useState, type ReactNode } from "react";
import { Check, ChevronRight, CircleAlert, CircleDashed, Hand, X } from "lucide-react";
import { useT } from "../i18n";
import { kindOf, offersOf, useWorkflowChoice, useWorkflows, type WorkflowOffer } from "./definitions";
import { usePlan, type WorkflowFlow } from "./flow";
import { OutputStrip } from "./NodeOutputs";
import { NodeAgent } from "./NodeAgent";
import { PaidFacts } from "./PaidFacts";
import { StepActions, StopButton } from "./PartActions";
import type { WorkflowDomain, WorkflowNode } from "./types";
import { clock, ModePicker } from "./ui";
import { isActiveStatus, type WorkflowController } from "./useWorkflow";
import { StepFacts, WorkflowChart, whoOf } from "./WorkflowChart";

/**
 * The flow chart over a stage, the same in every workshop: the followed run with how far each step is, or, with nothing
 * running, a workflow as it would run. The workshop's other workflows are a click away in both.
 */
export default function WorkflowGraph({ domain, wf, live, next, marked, viewing, onView, onClose }: {
  domain: WorkflowDomain;
  wf: WorkflowController;
  /** The followed run. */
  live: WorkflowFlow | null;
  /** The workflow the workshop starts next. */
  next: string | null;
  /** The item on the stage would go along with a run started now. */
  marked: boolean;
  /** The one picked to look at; null shows the run, or else `next`. */
  viewing: string | null;
  onView: (id: string | null) => void;
  onClose: () => void;
}) {
  const t = useT();
  const { all, paid, error, paidError, skipped } = useWorkflows();
  const offers = useMemo(() => offersOf(all ?? [], paid ?? [], domain), [all, paid, domain]);
  const run = live?.run ?? null;
  const shown = viewing ?? run?.workflow ?? next;
  const offer = offers.find((o) => o.id === shown) ?? null;
  const viewingRun = run && shown === run.workflow && (!viewing || isActiveStatus(run.status));
  const plan = usePlan(viewingRun ? null : offer, kindOf(offer?.paid, marked));
  const flow = viewingRun ? live : plan.flow;

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      // Pressed in a panel or menu over the chart, Escape is for that one, even when it is gone by now.
      if (e.key !== "Escape" || (e.target instanceof Element && e.target.closest('[role="dialog"], [role="menu"]'))) return;
      e.stopPropagation();
      onClose();
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [onClose]);

  const label = offer?.label ?? run?.workflowLabel ?? shown ?? t("流程图");
  const about = offer?.summary ?? "";
  const problem = error ? t("工作流没有读到：{message}", { message: error }) : plan.error;
  return (
    <section className={"wf-overlay wf-graph" + (flow?.run ? "" : " is-plan")} aria-label={t("流程图")}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          {offers.length > 1 ? (
            <nav className="wf-flows" aria-label={t("这个工坊的工作流")}>
              {offers.map((o) => (
                <button key={o.id} type="button" className={"wf-flowtab" + (o.id === shown ? " is-active" : "")} aria-current={o.id === shown || undefined}
                  title={o.summary || undefined} onClick={() => onView(o.id === run?.workflow ? null : o.id)}>
                  {o.id === run?.workflow && isActiveStatus(run.status) && <i className="wf-tally" role="img" aria-label={t("进行中")} />}
                  <span className="trunc" title={o.label}>{o.label}</span>
                </button>
              ))}
            </nav>
          ) : <h2 className="wf-ov-title">{label}</h2>}
          <div className="wf-ov-sub">{flow?.run ? (offer ? "" : label + " · ") + t("每个节点做完就保存结果。点一个节点，查看它保存什么、中断后从哪里接着做。") : about}</div>
          {paidError && <div className="wf-ov-sub" role="alert">{t("账号里的工作流没有读到：{message}", { message: paidError })}</div>}
          {skipped > 0 && <div className="wf-ov-sub" role="status">{t("账号里有 {n} 个工作流的信息不完整，没有列出", { n: skipped })}</div>}
        </div>
        {offer && !flow?.run && <UseIt offer={offer} />}
        {flow?.run && <StopButton wf={wf} />}
        {flow && <ModePicker label={t("审批方式")} width={132} value={flow.policy.mode} onChange={(v) => void flow.setMode(v as "auto")} />}
        <button type="button" className="ibtn" aria-label={t("关闭流程图")} title={t("关闭流程图")} onClick={onClose}><X className="i" /></button>
      </header>
      {flow ? <Steps key={flow.run?.id ?? shown} wf={wf} flow={flow} error={flow.run ? "" : plan.error} head={offer?.paid && !flow.run && <PaidFacts paid={offer.paid} />} />
        : <div className="wf-ov-body">
          {offer?.paid && <PaidFacts paid={offer.paid} />}
          {problem ? <p className="wf-raw-msg" role="alert">{problem}</p>
            : <p className="wf-fine" role="status">{shown ? t("正在读取…") : t("选一个工作流，看它的步骤")}</p>}
        </div>}
    </section>
  );
}

/** Makes the workflow looked at the one its workshop starts, where there is another to choose. */
function UseIt({ offer }: { offer: WorkflowOffer }) {
  const t = useT();
  const { offered, chosen, choose, error } = useWorkflowChoice(offer.domain);
  if (error) return <span className="tag bad" role="alert" title={error}>{t("没有保存")}</span>;
  if (offered.length < 2) return null;
  return chosen === offer.id ? <span className="tag">{t("当前使用")}</span>
    : <button type="button" className="btn btn-secondary" onClick={() => choose(offer.id)}>{t("用这个工作流")}</button>;
}

function Steps({ wf, flow, error, head }: { wf: WorkflowController; flow: WorkflowFlow; error: string; head: ReactNode }) {
  const t = useT();
  const { run, definition, nodes } = flow;
  const unmet = run?.passed === false ? run.digest?.unmetNode : undefined;
  const first = nodes.find((n) => n.id === unmet) ??
    nodes.find((n) => ["waiting", "failed", "running"].includes(n.status)) ??
    [...nodes].reverse().find((n) => n.status === "done") ?? (run ? nodes[nodes.length - 1] : nodes[0]);
  const [picked, setPicked] = useState<string | null>(null);
  const pick = nodes.find((n) => n.id === (picked ?? first?.id)) ?? first;
  const who = pick ? whoOf(pick.by, t) : null;

  // Before a run a step shows who does it; in a run, how far it is, and who does it at its end.
  const mark = (n: WorkflowNode) => {
    if (!run) { const { Icon } = whoOf(n.by, t); return <Icon className="i" />; }
    return n.id === unmet ? <CircleAlert className="i" /> : n.status === "done" ? <Check className="i" /> : n.status === "running" ? <span className="spinner sm is-spinning" aria-hidden="true" />
      : n.status === "waiting" ? <i className="wf-tally" /> : n.status === "failed" ? <CircleAlert className="i" /> : <CircleDashed className="i" />;
  };
  const cls = (n: WorkflowNode) => !run ? "" : n.id === unmet ? "is-fail" : ({ skipped: "is-todo is-skipped", done: "is-done", running: "is-run", waiting: "is-wait", failed: "is-fail", pending: "is-todo" }[n.status]);
  const statusText = (n: WorkflowNode) => !run ? (n.stops ? t("做完停下等你确认") : t("做完自动继续"))
    : n.id === unmet ? t("未达标") : ({ skipped: t("已跳过"), done: t("已完成"), running: t("进行中"), waiting: t("等你确认"), failed: t("没通过"), pending: t("还没开始") }[n.status]);

  return (
    <>
      <WorkflowChart head={head} stages={flow.stages} steps={nodes} links={definition?.nodes} picked={pick?.id} onPick={setPicked}
        trace={run?.loops?.length ? (
          <details className="wf-loops">
            <summary>
              <ChevronRight className="i xs" aria-hidden="true" />{t("已走过的回路")}
              <span>{run.loops[0].fromLabel} → {run.loops[0].toLabel} × {run.loops[0].count}</span>
            </summary>
            <ul>{run.loops.map((edge) => (
              <li key={JSON.stringify([edge.graph, edge.from, edge.to])}>
                <span>{edge.fromLabel} → {edge.toLabel}</span>
                <b className="num">{t("跑过 {n} 次", { n: edge.count })}</b>
              </li>
            ))}</ul>
          </details>
        ) : null}
        stamp={(run?.id ?? "") + nodes.map((n) => n.id + n.status + (n.progress ? n.progress.done + "/" + n.progress.total : "")).join("|")}
        went={(from, to) => to.status !== "pending" && to.status !== "skipped" && from.status === "done"}
        look={(n) => {
          const w = whoOf(n.by, t);
          return {
            className: cls(n), mark: mark(n),
            title: t("{node}（{notes}）", { node: n.label, notes: [w.label, n.status === "skipped" ? t("已跳过") : "", n.progress?.total ? `${n.progress.done}/${n.progress.total}` : "", n.stops ? t("做完等你确认") : ""].filter(Boolean).join(t("、")) }),
            tail: <>
              {n.progress && n.progress.total > 0 && <span className="num">{n.progress.done}/{n.progress.total}</span>}
              {n.stops && <Hand className="i wf-hand" />}
              {run && <w.Icon className="i wf-whoi" />}
            </>,
          };
        }} />
      {pick && who && (
        <footer key={pick.id} className="wf-ginfo" aria-label={pick.label}>
          <div>
            <div className="wf-ginfo-t">{pick.label}
              <span className="wf-who"><who.Icon className="i xs" />{who.label}{pick.progress?.total
                ? ` · ${pick.progress.unit === "component" ? t("部件") + " " : ""}${pick.progress.done}/${pick.progress.total}` : ""}</span>
            </div>
            <p>{statusText(pick)}{pick.seconds != null && pick.status === "done" ? " · " + clock(pick.seconds) : ""}{pick.times > 1 ? " · " + t("跑过 {n} 次", { n: pick.times }) : ""}</p>
            {pick.exports && (run ? run.paid && !run.ended && !wf.exported : !!head) && <p role="note">{t("导出后这次制作就结束，不能再重做")}</p>}
            {run && <StepActions key={pick.id} wf={wf} node={pick} />}
          </div>
          <StepFacts saves={pick.saves} redo={pick.redo} uses={definition?.nodes.find((n) => n.id === pick.id)?.skills}
            onSkill={() => window.dispatchEvent(new CustomEvent("studio-open-settings", { detail: { pane: "agent_skills" } }))} />
          {pick.canReview !== false && <div className="wf-ginfo-stop">
            <span className="k">{run ? t("做完后") : t("以后做完")}</span>
            <div className="seg" role="radiogroup" aria-label={t("{name}做完后", { name: pick.label })}>
              <button type="button" role="radio" aria-checked={!pick.stops} className={pick.stops ? undefined : "is-active"} onClick={() => void flow.setNodeStop(pick.id, false)}>{t("自动继续")}</button>
              <button type="button" role="radio" aria-checked={pick.stops} className={pick.stops ? "is-active" : undefined} onClick={() => void flow.setNodeStop(pick.id, true)}><Hand className="i xs" />{t("等你确认")}</button>
            </div>
            {error && <span className="tag bad" role="alert" title={error}>{t("没有保存")}</span>}
          </div>}
          {pick.by === "ai" && definition && !run?.paid && !head &&
            <NodeAgent key={definition.id + ":" + pick.id} workflow={definition.id} node={pick.id} run={run} />}
          {run && pick.status !== "pending" && pick.status !== "skipped" && <OutputStrip key={pick.id} runId={run.id} nodeId={pick.id} label={pick.label} stamp={`${pick.status}${pick.times}${pick.progress?.done ?? ""}`} done={pick.status === "done"} />}
        </footer>
      )}
    </>
  );
}
