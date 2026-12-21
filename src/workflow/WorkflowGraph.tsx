import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Check, CircleAlert, CircleDashed, Coins, Cpu, Hand, Sparkles, X } from "lucide-react";
import { useT } from "../i18n";
import { clock, ModePicker } from "./ui";
import { OutputStrip } from "./NodeOutputs";
import type { WorkflowController } from "./useWorkflow";
import type { WorkflowNode } from "./types";

interface Box { l: number; r: number; t: number; b: number; x: number; y: number }

function whoOf(by: WorkflowNode["by"], t: (s: string) => string) {
  if (by === "ai") return { Icon: Sparkles, label: t("AI") };
  if (by === "paid") return { Icon: Coins, label: t("付费服务") };
  if (by === "person") return { Icon: Hand, label: t("你") };
  return { Icon: Cpu, label: t("程序") };
}

export default function WorkflowGraph({ wf, onClose }: { wf: WorkflowController; onClose: () => void }) {
  const t = useT();
  const run = wf.run!;
  const def = wf.definition;
  const unmet = run.passed === false ? run.digest?.unmetNode : undefined;
  const first = run.nodes.find(n => n.id === unmet) ??
    run.nodes.find((n) => ["waiting", "failed", "running"].includes(n.status)) ??
    [...run.nodes].reverse().find(n => n.status === "done") ?? run.nodes[run.nodes.length - 1];
  const [picked, setPicked] = useState<string | null>(null);
  const pick = run.nodes.find((n) => n.id === (picked ?? first?.id)) ?? first;
  const canvas = useRef<HTMLDivElement>(null);
  const [paths, setPaths] = useState<Array<{ d: string; kind: "e" | "on" | "b"; label?: { x: number; y: number; text: string } }>>([]);
  const returns = useMemo(() => {
    const out: Array<[string, string]> = [];
    for (const n of def?.nodes ?? []) for (const to of n.returnsTo) out.push([n.id, to]);
    return out;
  }, [def]);

  const layoutKey = run.nodes.map((n) => n.id + n.status + (n.progress ? n.progress.done + "/" + n.progress.total : "")).join("|");
  useLayoutEffect(() => {
    const c = canvas.current;
    if (!c) return;
    const draw = () => {
      const b = c.getBoundingClientRect();
      const box = (id: string): Box | null => {
        const el = c.querySelector(`[data-node="${CSS.escape(id)}"]`);
        if (!el) return null;
        const q = el.getBoundingClientRect();
        return { l: q.left - b.left, r: q.right - b.left, t: q.top - b.top, b: q.bottom - b.top, x: (q.left + q.right) / 2 - b.left, y: (q.top + q.bottom) / 2 - b.top };
      };
      const out: typeof paths = [];
      const forward = new Map(def?.nodes.map((n) => [n.id, n.nextNodes]));
      for (const [i, p] of run.nodes.entries()) {
        const next = run.nodes[i + 1];
        for (const id of forward.get(p.id) ?? (next ? [next.id] : [])) {
          const n = run.nodes.find((item) => item.id === id);
          const A = box(p.id), B = box(id);
          if (!n || !A || !B) continue;
          const kind = n.status !== "pending" && n.status !== "skipped" && p.status === "done" ? "on" : "e";
          if (p.stage === n.stage) {
            const x = A.l - 10;
            out.push({ d: next === n ? 'M' + A.x + ' ' + A.b + 'V' + B.t
              : 'M' + A.l + ' ' + A.y + 'H' + x + 'V' + B.y + 'H' + B.l, kind });
            continue;
          }
          if (B.l - A.r > A.r - A.l) {
            out.push({ d: 'M' + A.r + ' ' + A.y + 'h10V-5H' + (B.l - 10) + 'V' + B.y + 'H' + B.l, kind });
            continue;
          }
          const m = (A.r + B.l) / 2, k = Math.min(6, Math.abs(A.y - B.y) / 2), up = B.y < A.y ? -1 : 1;
          out.push({ d: `M${A.r} ${A.y}H${m - k}Q${m} ${A.y} ${m} ${A.y + up * k}V${B.y - up * k}Q${m} ${B.y} ${m + k} ${B.y}H${B.l}`, kind });
        }
      }
      returns.forEach(([from, to], j) => {
        const f = box(from), tt = box(to);
        if (!f || !tt) return;
        const same = run.nodes.find((n) => n.id === from)?.stage === run.nodes.find((n) => n.id === to)?.stage;
        if (same) {
          const x = f.r + 8 + (j % 2) * 4;
          out.push({ d: `M${f.r} ${f.y}H${x - 4}Q${x} ${f.y} ${x} ${f.y - 4}V${tt.y + 4}Q${x} ${tt.y} ${x - 4} ${tt.y}H${tt.r}`, kind: "b" });
        } else {
          const x = f.l - 8, y = tt.y - 6;
          out.push({ d: `M${f.l} ${f.y}H${x + 4}Q${x} ${f.y} ${x} ${f.y - 4}V${y + 4}Q${x} ${y} ${x - 4} ${y}H${tt.r}`, kind: "b" });
        }
      });
      setPaths(out);
    };
    draw();
    const ro = new ResizeObserver(draw);
    ro.observe(c);
    return () => ro.disconnect();
  }, [def, layoutKey, returns, run.nodes, run.stages]);

  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  }, [onClose]);

  // Keep the running step in view even in the short workshop layout.
  // Scroll just the chart, never the page, and respect explicit selections.
  useLayoutEffect(() => {
    const pane = canvas.current?.parentElement;
    const selected = canvas.current?.querySelector<HTMLElement>(".is-picked");
    if (!pane || !selected) return;
    const reveal = () => {
      const view = pane.getBoundingClientRect(), node = selected.getBoundingClientRect();
      const shift = (start: number, stop: number) => Math.min(0, start - 5) + Math.max(0, stop + 5);
      pane.scrollBy(shift(node.left - view.left, node.right - view.right),
        shift(node.top - view.top, node.bottom - view.bottom));
    };
    reveal();
    const resize = new ResizeObserver(reveal);
    resize.observe(pane);
    return () => resize.disconnect();
  }, [pick?.id, run.id]);

  const mark = (n: WorkflowNode) =>
    n.id === unmet ? <CircleAlert className="i" /> : n.status === "done" ? <Check className="i" /> : n.status === "running" ? <span className="spinner sm is-spinning" aria-hidden="true" />
      : n.status === "waiting" ? <i className="wf-tally" /> : n.status === "failed" ? <CircleAlert className="i" /> : <CircleDashed className="i" />;
  const cls = (n: WorkflowNode) => n.id === unmet ? "is-fail" : ({ skipped: "is-todo is-skipped", done: "is-done", running: "is-run", waiting: "is-wait", failed: "is-fail", pending: "is-todo" }[n.status]);
  const statusText = (n: WorkflowNode) => n.id === unmet ? t("未达标") : ({ skipped: t("已跳过"), done: t("已完成"), running: t("进行中"), waiting: t("等你确认"), failed: t("没通过"), pending: t("还没开始") }[n.status]);
  const who = pick ? whoOf(pick.by, t) : null;

  return (
    <section className="wf-overlay wf-graph" aria-label={t("流程图")}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          <h2 className="wf-ov-title">{t("流程图")}</h2>
          <div className="wf-ov-sub">{t("每个节点做完就保存结果。点一个节点，查看它保存什么、中断后从哪里接着做。")}</div>
        </div>
        <ModePicker label={t("审批方式")} width={170} value={run.policy.mode} onChange={(v) => void wf.setMode(v as "auto")} />
        <button type="button" className="ibtn" aria-label={t("关闭流程图")} title={t("关闭流程图")} onClick={onClose}><X className="i" /></button>
      </header>
      <div className="wf-gscroll">
        <div className="wf-gcanvas" ref={canvas} style={{ gridTemplateColumns: `repeat(${Math.max(1, run.stages.length)}, minmax(var(--wf-node-min, 148px), 1fr))` }}>
          <svg className="wf-gedges" aria-hidden="true">
            {paths.map((p, i) => <path key={i} className={p.kind === "b" ? "b" : "e" + (p.kind === "on" ? " on" : "")} d={p.d} />)}
          </svg>
          {run.stages.map((s) => (
            <div key={s.id} className="wf-gcol">
              <div className="wf-gstage">{s.label}</div>
              {run.nodes.filter((n) => n.stage === s.id).map((n) => {
                const w = whoOf(n.by, t);
                return (
                  <button key={n.id} type="button" className={`wf-gnode ${cls(n)}${pick?.id === n.id ? " is-picked" : ""}`}
                    data-node={n.id} aria-pressed={pick?.id === n.id} onClick={() => setPicked(n.id)}
                    title={t("{node}（{notes}）", { node: n.label, notes: [w.label, n.status === "skipped" ? t("已跳过") : "", n.progress?.total ? `${n.progress.done}/${n.progress.total}` : "", n.stops ? t("做完等你确认") : ""].filter(Boolean).join(t("、")) })}>
                    <span className="wf-mark">{mark(n)}</span>
                    <span className="trunc">{n.label}</span>
                    {n.progress && n.progress.total > 0 && <span className="num">{n.progress.done}/{n.progress.total}</span>}
                    <span className="spacer" />
                    {n.stops && <Hand className="i wf-hand" />}
                    <w.Icon className="i wf-whoi" />
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      </div>
      {pick && who && (
        <footer className="wf-ginfo" aria-label={pick.label}>
          <div>
            <div className="wf-ginfo-t">{pick.label}
              <span className="wf-who"><who.Icon className="i xs" />{who.label}{pick.progress?.total ? ` · ${pick.progress.done}/${pick.progress.total}` : ""}</span>
            </div>
            <p>{statusText(pick)}{pick.seconds != null && pick.status === "done" ? " · " + clock(pick.seconds) : ""}{pick.times > 1 ? " · " + t("跑过 {n} 次", { n: pick.times }) : ""}</p>
          </div>
          <dl><dt>{t("保存")}</dt><dd>{pick.saves}</dd><dt>{t("中断后")}</dt><dd>{pick.redo}</dd></dl>
          {pick.canReview !== false && <div className="wf-ginfo-stop">
            <span className="k">{t("做完后")}</span>
            <div className="seg" role="radiogroup" aria-label={t("{name}做完后", { name: pick.label })}>
              <button type="button" role="radio" aria-checked={!pick.stops} className={pick.stops ? undefined : "is-active"} onClick={() => void wf.setNodeStop(pick.id, false)}>{t("自动继续")}</button>
              <button type="button" role="radio" aria-checked={pick.stops} className={pick.stops ? "is-active" : undefined} onClick={() => void wf.setNodeStop(pick.id, true)}><Hand className="i xs" />{t("等你确认")}</button>
            </div>
          </div>}
          {pick.status !== "pending" && pick.status !== "skipped" && <OutputStrip key={pick.id} runId={run.id} nodeId={pick.id} label={pick.label} stamp={`${pick.status}${pick.times}${pick.progress?.done ?? ""}`} />}
        </footer>
      )}
    </section>
  );
}
