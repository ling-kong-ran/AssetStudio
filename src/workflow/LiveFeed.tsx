import { useEffect, useRef, useState } from "react";
import { ChevronDown, ChevronUp, LayoutGrid } from "lucide-react";
import { useT } from "../i18n";
import PartActions, { PartMark, partState, StopButton, usePartSays } from "./PartActions";
import { clock } from "./ui";
import { clockState, RunClock, StepClock } from "./RunClock";
import type { WorkflowController } from "./useWorkflow";
import type { WorkflowEvent, WorkflowNode, WorkflowRunDetail } from "./types";

export function eventLine(e: WorkflowEvent, nodes: WorkflowNode[], t: (s: string, p?: Record<string, string>) => string): { text: string; bad: boolean } | null {
  const label = nodes.find((n) => n.id === e.nodeId)?.label ?? "";
  const msg = [e.payload.message, e.payload.text, e.payload.msg].find((v): v is string => typeof v === "string" && v.length > 0);
  switch (e.kind) {
    case "node_start": return label ? { text: t("开始：{step}", { step: label }), bad: false } : null;
    case "node_done": return label ? { text: t("完成：{step}", { step: label }), bad: false } : null;
    case "node_error": return { text: msg ? t("{step}没通过：{why}", { step: label, why: msg }) : t("{step}没通过", { step: label }), bad: true };
    case "interrupt": return { text: t("停下来等你确认"), bad: false };
    case "interrupt_resolved": return { text: t("已确认，继续"), bad: false };
    case "rollback": return { text: t("已回到这一步重新运行"), bad: false };
    case "doubt": return { text: String(e.payload.what), bad: false };
    case "log": case "tool": return msg ? { text: msg, bad: false } : null;
    default: return null;
  }
}

function useNow(active: boolean) {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!active) return;
    const id = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(id);
  }, [active]);
  return now;
}

export default function LiveFeed({ wf, onShowProgress }: { wf: WorkflowController; onShowProgress?: () => void }) {
  const t = useT();
  const run = wf.run as WorkflowRunDetail;
  const [open, setOpen] = useState(false);
  const state = clockState(run);
  const running = state === "running" || state === "queued";
  const live = running || state === "waiting_human" || state === "waiting_children";
  const now = useNow(live);
  const node = run.nodes.find((n) => n.id === run.currentNode);
  const label = node?.label ?? run.currentLabel ?? "";
  const lines = wf.events.map((e) => ({ e, l: eventLine(e, run.nodes, t) })).filter((x) => x.l);
  const last = lines[lines.length - 1]?.l?.text ?? "";
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => { if (open && body.current) body.current.scrollTop = body.current.scrollHeight; }, [open, lines.length]);
  const elapsed = Math.max(0, (live ? now : run.updatedAt) - run.createdAt);
  const says = usePartSays();
  const selection = run.selection;
  const channels = [selection?.answers, selection?.reviews].filter((v, i, a) => v && a.findIndex((c) => c?.identity === v.identity) === i);
  const deliveries = wf.events.flatMap((event) => {
    const media = event.payload.media as { via: string; confirmed?: string; types: string[]; identity: string; files: string[] } | undefined;
    return media?.identity && Array.isArray(media.types) && Array.isArray(media.files) ? [{ seq: event.seq, ...media }] : [];
  });
  return (
    <div className="wf-feed" aria-label={t("运行进度")}>
      <div className="wf-feed-head">
        {running ? <span className="spinner sm is-spinning" aria-hidden="true" /> : state === "waiting_human" && <i className="wf-tally" />}
        <span className="wf-node">{label || t("运行记录")}</span>
        {node?.progress && node.progress.total > 0 && <span className="num dim">{node.progress.done}/{node.progress.total}</span>}
        <RunClock id={run.id} parts={run.children} elapsed={elapsed} state={state} />
        <StepClock run={run} events={wf.events} now={now} />
        <span className="trunc wf-last" role="status" aria-live="polite">{open ? "" : last}</span>
        {onShowProgress && <button type="button" className="ibtn" aria-label={t("看生成进度")} title={t("看生成进度")} onClick={onShowProgress}><LayoutGrid className="i" /></button>}
        <StopButton wf={wf} />
        <button type="button" className="ibtn" aria-expanded={open} aria-label={open ? t("收起日志") : t("展开日志")} title={open ? t("收起日志") : t("展开日志")} onClick={() => setOpen((v) => !v)}>
          {open ? <ChevronDown className="i" /> : <ChevronUp className="i" />}
        </button>
      </div>
      {open && (
        <div className="wf-feed-body">
          {selection?.cli && <div>
            {t("请求模型")} · {selection.cli} / {selection.model || "?"} · {selection.transport} · {t("可传输")} {selection.formats?.join(", ")}
          </div>}
          {channels.map((channel) => channel && <div key={channel.identity}>
            {t("请求模型")} · {channel.id} / {channel.model} · {channel.transport} · {t("可传输")} {channel.formats.join(", ")}
          </div>)}
          {deliveries.length ? deliveries.map((d) => (
            <div key={d.seq} title={["SHA-256", d.identity, ...d.files].join("\n")}>
              {t("本轮已送达")} · {d.via} · {d.types.join(", ")} · {t("会话确认模型")} {d.confirmed || "?"}
            </div>
          )) : selection && <div>{t("本轮已送达")} · ?</div>}
          <div className="wf-lanes">
            {run.children.length === 0 && <div className="wf-lane" style={{ display: "block" }}>{label || t("准备中")}</div>}
            {run.children.map((c) => (
              <div key={c.id} className={"wf-lane is-" + partState(c)}>
                <PartMark part={c} />
                <span className="wf-lname trunc" title={c.title}>{c.title}</span>
                <span className="wf-lmsg trunc" title={says(c)}>{says(c)}</span>
                <PartActions wf={wf} part={c} />
              </div>
            ))}
          </div>
          <div className="wf-log" role="log" ref={body}>
            {lines.map(({ e, l }) => <div key={e.seq} className={l!.bad ? "bad" : ""}><span className="num">{clock(e.ts - run.createdAt)}</span><span>{l!.text}</span></div>)}
          </div>
        </div>
      )}
    </div>
  );
}
