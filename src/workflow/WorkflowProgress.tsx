import { useEffect, useState, type CSSProperties } from "react";
import { CircleAlert, CircleCheck, Minimize2 } from "lucide-react";
import { useT } from "../i18n";
import { clock, runFileUrl, useDaemonImage } from "./ui";
import { eventLine } from "./LiveFeed";
import type { WorkflowController } from "./useWorkflow";
import type { WorkflowChild, WorkflowRunDetail } from "./types";

type Hint = NonNullable<WorkflowChild["hint"]>;

/** Where to place the whole picture so that `box` (0..1, x0 y0 x1 y1) covers a square frame, centred. */
function coverBox(box: number[], aspect: number): CSSProperties {
  const [x0, y0, x1, y1] = box;
  const bw = Math.max(0.01, x1 - x0), bh = Math.max(0.01, y1 - y0);
  // Size of the crop in units of the picture's height: wider than tall fills the frame's height, else its width.
  const wide = bw * aspect >= bh;
  const h = wide ? 100 / bh : 100 / (bw * aspect);
  const w = h * aspect;
  const left = -x0 * w + (100 - bw * w) / 2;
  const top = -y0 * h + (100 - bh * h) / 2;
  return { position: "absolute", width: `${w}%`, height: `${h}%`, left: `${left}%`, top: `${top}%`, maxWidth: "none", objectFit: "fill" };
}

function HintPicture({ runId, hint }: { runId: string; hint: Hint }) {
  const url = useDaemonImage(runFileUrl(runId, hint.src));
  const [aspect, setAspect] = useState(0);
  if (!url) return null;
  const style = hint.box && aspect > 0 ? coverBox(hint.box, aspect) : undefined;
  return (
    <img className="wf-hint" src={url} alt="" aria-hidden="true" style={hint.box ? { ...style, visibility: style ? undefined : "hidden" } : undefined}
      onLoad={(e) => setAspect(e.currentTarget.naturalWidth / Math.max(1, e.currentTarget.naturalHeight))} />
  );
}

function Picture({ runId, src, alt }: { runId: string; src: string; alt: string }) {
  const url = useDaemonImage(runFileUrl(runId, src));
  return url ? <img className="wf-made" src={url} alt={alt} /> : null;
}

const stateOf = (s: WorkflowChild["status"]) =>
  s === "completed" ? "done" : s === "failed" || s === "cancelled" ? "fail" : s === "waiting_human" ? "hold" : s === "queued" ? "wait" : "run";

function PartCard({ run, c }: { run: WorkflowRunDetail; c: WorkflowChild }) {
  const t = useT();
  const st = c.outputFailed ? "fail" : stateOf(c.status);
  const say = st === "done" ? t("完成") : st === "fail" ? (c.error ?? t("没成功")) : st === "hold" ? t("等你确认") : st === "wait" ? t("排队中") : (c.currentLabel ?? t("进行中"));
  return (
    <li className={"wf-card wf-pcard is-" + st} aria-label={`${c.title} · ${say}`}>
      <div className={"wf-sheet wf-gen" + (c.preview ? " has-made" : "")}>
        {c.hint && <HintPicture runId={run.id} hint={c.hint} />}
        {c.preview && <Picture runId={run.id} src={c.preview} alt={c.title} />}
        <span className="wf-gen-say">
          {st === "run" && <span className="spinner sm is-spinning" aria-hidden="true" />}
          {st === "done" && <CircleCheck className="i" aria-hidden="true" />}
          {st === "fail" && <CircleAlert className="i" aria-hidden="true" />}
          {st === "hold" && <i className="wf-tally" aria-hidden="true" />}
          <span className="trunc">{say}</span>
        </span>
      </div>
      <div className="wf-card-head"><span className="wf-card-name" title={c.title}>{c.title}</span></div>
    </li>
  );
}

function useNow() {
  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(id);
  }, []);
  return now;
}

/**
 * What a running workflow is making, laid over the stage: one card per part of the current step (a four-view sheet
 * being drawn, a part being built), each shimmering over its crop of the concept until its picture arrives; a step
 * without parts shows the picture the run started from, scanned. Without either only the header remains.
 */
export default function WorkflowProgress({ wf, onCollapse }: { wf: WorkflowController; onCollapse: () => void }) {
  const t = useT();
  const run = wf.run as WorkflowRunDetail;
  const now = useNow();
  const node = run.nodes.find((n) => n.id === run.currentNode);
  const label = node?.label ?? run.currentLabel ?? t("准备中");
  // Parts of the step under way: the graph of the newest child that is still going, else of the newest child.
  const going = run.children.filter((c) => c.status === "running" || c.status === "queued" || c.status === "waiting_human");
  const graph = (going[going.length - 1] ?? run.children[run.children.length - 1])?.graph;
  const parts = run.status === "waiting_children" && graph ? run.children.filter((c) => c.graph === graph) : [];
  const done = parts.filter((c) => c.status === "completed" && !c.outputFailed).length;
  const running = parts.filter((c) => c.status === "running").length;
  const parallel = parts.length && graph === "module" && run.workerCapacity
    ? t("运行中 {active}，并发上限 {limit}", { active: String(running), limit: String(run.workerCapacity) })
    : "";
  const lines = wf.events.map((e) => eventLine(e, run.nodes, t)).filter((l): l is { text: string; bad: boolean } => !!l);
  const last = lines[lines.length - 1]?.text ?? "";
  const lead = parts.find((c) => c.status === "running")?.currentLabel ?? label;
  const sub = parts.length > 0
    ? t("{done}/{total} 个已完成", { done: String(done), total: String(parts.length) })
    : node?.progress && node.progress.total > 0 ? `${node.progress.done}/${node.progress.total}` : last;

  return (
    <section className="wf-overlay wf-progress" role="region" aria-label={t("运行进度")}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          <h2 className="wf-ov-title"><span className="spinner sm is-spinning" aria-hidden="true" />{parts.length > 0 ? lead : label}</h2>
          <div className="wf-ov-sub">
            <span className="num" data-clock>{clock(Math.max(0, now - run.createdAt))}</span>
            {sub && <> · {sub}</>}{parallel && <> · {parallel}</>}
          </div>
        </div>
        <button type="button" className="ibtn" aria-label={t("收起，先看视口")} title={t("收起，先看视口")} onClick={onCollapse}><Minimize2 className="i" /></button>
      </header>
      {(parts.length > 0 || run.inputPicture) && (
        <div className="wf-ov-body">
          {parts.length > 0 ? (
            <ul className="wf-cards wf-pcards">{parts.map((c) => <PartCard key={c.id} run={run} c={c} />)}</ul>
          ) : (
            <div className="wf-scan">
              <div className="wf-sheet wf-gen is-run">
                <Picture runId={run.id} src={run.inputPicture!} alt={t("参考图")} />
                <i className="wf-beam" aria-hidden="true" />
                <span className="wf-gen-say"><span className="spinner sm is-spinning" aria-hidden="true" /><span className="trunc">{label}</span></span>
              </div>
              {last && <p className="wf-scan-last trunc" aria-live="polite">{last}</p>}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
