import { Fragment, useEffect, useId, useState } from "react";
import { RefreshCw, Timer } from "lucide-react";
import { useT } from "../i18n";
import { Select } from "../shell/Plate";
import { workflowApi } from "./api";
import { Popover } from "./Popover";
import { clock } from "./ui";
import type { RunTiming, TimedOperation, WorkflowChild, WorkflowEvent, WorkflowRunDetail } from "./types";

/** The current attempt, never time from earlier nodes, siblings or human approval. */
export function StepClock({ run, events, now }: {
  run: WorkflowRunDetail; events: WorkflowEvent[]; now: number;
}) {
  const t = useT();
  if (run.status !== "running" || !run.currentNode) return null;
  const node = run.nodes.find(n => n.id === run.currentNode);
  if (node?.startedAt == null) return null;
  let start = node.startedAt, recent: number | undefined;
  for (const event of events) {
    if (event.runId !== run.id || event.nodeId !== node.id || event.ts < start) continue;
    if (event.kind === "node_start") { start = event.ts; recent = undefined; }
    if (event.kind === "log" || event.kind === "tool" || event.kind === "node_start" || event.kind === "activity")
      recent = Math.max(recent ?? start, event.ts);
  }
  return <span className="wf-step-clock num">
    {t("本步 {time}", {time: clock(Math.max(0, now - start))})}
    {recent != null && <> · {t("上次活动 {time} 前", {time: clock(Math.max(0, now - recent))})}</>}
  </span>;
}

function Breakdown({ data }: { data: RunTiming }) {
  const t = useT();
  const { seconds, activities, peakWorkers, peakSessions } = data;
  const labels: Record<TimedOperation, string> = {
    agent: t("Agent 会话"), channel: t("渠道请求"), tool: t("工具调用"), blender: "Blender",
    render: t("渲染与读回"), renderQueue: t("等待渲染"), retry: t("重试执行"), backoff: t("等待重试"),
  };
  const interval = (s: number) => s > 0 && s < 1 ? "< 0:01" : clock(s);
  const hasChannel = data.steps?.some(row => row.channel > 0);
  return <>
    <dl className="wf-times">
      <dt>{t("总耗时")}</dt><dd className="num">{interval(data.elapsed)}</dd>
      <dt>{t("实际运行")}</dt><dd className="num">{interval(seconds.running)}</dd>
      <dt>{t("排队")}</dt><dd className="num">{interval(seconds.queued)}</dd>
      <dt>{t("等你确认")}</dt><dd className="num">{interval(seconds.waiting_human)}</dd>
      <dt>{t("中断及其他等待")}</dt><dd className="num">{interval(seconds.other)}</dd>
    </dl>
    <dl className="wf-times">
      <dt>{t("任务同时运行 · 最多 {n} 个", { n: String(peakWorkers) })}</dt><dd className="num">{interval(seconds.parallel)}</dd>
      {peakSessions > 0 && <>
        <dt>{t("同时请求模型 · 最多 {n} 个", { n: String(peakSessions) })}</dt><dd className="num">{interval(seconds.parallelSessions)}</dd>
      </>}
      {(Object.keys(labels) as TimedOperation[]).map((key) => {
        const row = activities[key];
        return row && <Fragment key={key}>
          <dt>{labels[key]} <small className="dim">× {row.count}</small>
            {row.failed > 0 && <small className="bad"> {t("失败 {n} 次", { n: String(row.failed) })}</small>}</dt>
          <dd className="num">{interval(row.seconds)}</dd>
        </Fragment>;
      })}
      {data.sessionsAlone !== null && <>
        <dt>{t("扣除工具与渲染后的会话")}</dt><dd className="num">{interval(data.sessionsAlone)}</dd>
      </>}
    </dl>
    <p className="wf-fine">{t("运行和等待按实际经过时间统计。下方只列已结束且有计时记录的操作，同类重叠只算一次，不同项可能重叠。会话包含传输时间。")}</p>
    {!!data.steps?.length && <details className="wf-call-counts">
      <summary>{t("工作流步骤")}</summary>
      <table>
        <thead><tr><th>{t("工作流步骤")}</th><th>{t("已完成")}</th><th>{labels.agent}</th>
          {hasChannel && <th>{labels.channel}</th>}</tr></thead>
        <tbody>{data.steps.map(row => <tr key={JSON.stringify([row.workflow, row.graph, row.node])}>
          <th scope="row" title={row.node}>{row.label}</th>
          <td>{row.done}</td><td>{row.agent}</td>{hasChannel && <td>{row.channel}</td>}
        </tr>)}</tbody>
      </table>
    </details>}
    {data.unmatched > 0 && <p className="wf-fine">{t("有 {n} 条记录缺少起止时间，未计入操作明细。", { n: String(data.unmatched) })}</p>}
  </>;
}

function Clocks({ id, parts }: { id: string; parts: WorkflowChild[] }) {
  const t = useT();
  const [selected, select] = useState(id);
  const [total, showTotal] = useState(false);
  const [stamp, update] = useState(0);
  const [record, set] = useState<{id: string; value: RunTiming | string} | null>(null);
  const result = record?.id === selected ? record.value : null;
  const options = [
    {value: id, label: t("整个工作流")},
    ...parts.map((part, index) => ({value: part.id,
      label: [String(index + 1), part.componentId || part.title, part.currentLabel || part.graph].filter(Boolean).join(" · ")})),
  ];
  const known = options.some(option => option.value === selected);
  useEffect(() => {
    let alive = true;
    set(null);
    workflowApi.timing(selected).then((r) => { if (alive) set({id: selected, value: r}); })
      .catch((e) => { if (alive) set({id: selected, value: e instanceof Error ? e.message : String(e)}); });
    return () => { alive = false; };
  }, [selected, stamp]);
  return <>
    <div className="wf-pop-head">{t("耗时明细")}<span className="spacer" />
      <button type="button" className="ibtn" aria-label={t("刷新")} title={t("刷新")} disabled={result === null} onClick={() => update(stamp + 1)}>
        <RefreshCw className="i" />
      </button>
    </div>
    {(parts.length > 0 || !known) && <Select label={t("耗时范围")} value={selected} onChange={value => {select(value); showTotal(false);}}
      options={known ? options : [...options, {value: selected, label: t("原任务 · {id}", {id: selected})}]} />}
    {selected !== id && <p className="wf-fine">{t("包含所选任务与它的子任务。")}</p>}
    {result && typeof result !== "string" && result.sinceRollback &&
      <div className="wf-period">
        <button type="button" aria-pressed={!total} onClick={() => showTotal(false)}>{t("本次重做")}</button>
        <button type="button" aria-pressed={total} onClick={() => showTotal(true)}>{t("累计耗时")}</button>
      </div>}
    {result === null ? <span role="status" className="spinner sm is-spinning" />
      : typeof result === "string" ? <span role="alert" className="bad">{result}</span>
        : <Breakdown data={total ? result : result.sinceRollback ?? result} />}
  </>;
}

/** Running takes precedence when one job needs a person and another is still working, as in timing.report. */
export function clockState(run: Pick<WorkflowRunDetail, "status" | "children" | "interrupts">) {
  if (run.status !== "waiting_children") return run.status;
  if (run.children.some(c => c.status === "running")) return "running";
  if (run.children.some(c => c.status === "queued")) return "queued";
  if (run.interrupts.length || run.children.some(c => c.status === "waiting_human")) return "waiting_human";
  return run.status;
}

/** Read once at each state change. Ticks advance only the active counter, without polling the daemon. */
export function RunClock({ id, elapsed, parts, state }: {
  id: string; elapsed?: number; parts: WorkflowChild[]; state?: WorkflowRunDetail["status"];
}) {
  const t = useT();
  const key = useId();
  const [sample, setSample] = useState<{id: string; state: typeof state; data?: RunTiming; error?: string}>();
  useEffect(() => {
    if (!state) return;
    let alive = true;
    workflowApi.timing(id).then(data => {
      if (alive) setSample({id, state, data});
    }).catch(error => {
      if (alive) setSample({id, state, error: error instanceof Error ? error.message : String(error)});
    });
    return () => { alive = false; };
  }, [id, state]);
  const result = sample?.id === id && sample.state === state ? sample : undefined;
  const whole = result?.data;
  const timing = whole?.sinceRollback ?? whole;
  const extra = whole && elapsed !== undefined ? Math.max(0, elapsed - whole.elapsed) : 0;
  const time = (name: "running" | "waiting_human" | "queued") =>
    clock((timing?.seconds[name] ?? 0) + (state === name ? extra : 0));
  const [anchor, open] = useState<DOMRect | null>(null);
  return <>
    <button type="button" className={elapsed === undefined ? "ibtn cmp" : "wf-clock"} data-wf-clock={key}
      aria-expanded={!!anchor} aria-haspopup="dialog" title={result?.error || t("耗时明细")} aria-label={elapsed === undefined ? t("耗时明细") : t("查看运行耗时")}
      onClick={(e) => open(anchor ? null : e.currentTarget.getBoundingClientRect())}>
      <Timer className="i" />{elapsed !== undefined && <span className="num" data-clock>
        {timing?.seconds ? <>
          {whole?.sinceRollback ? t("本次重做") : t("实际运行")} {time("running")}
          {state === "queued" ? <> · {t("排队")} {time("queued")}</>
            : (state === "waiting_human" || timing.seconds.waiting_human > 0) && <> · {t("等你确认")} {time("waiting_human")}</>}
        </> : <>{t("总耗时")} {clock(elapsed)}{result?.error && <span className="bad"> !</span>}</>}
      </span>}
    </button>
    {anchor && <Popover anchor={anchor} label={t("耗时明细")} onClose={() => open(null)} keep={'[data-wf-clock="' + key + '"]'} wide>
      <Clocks key={id} id={id} parts={parts} />
    </Popover>}
  </>;
}
