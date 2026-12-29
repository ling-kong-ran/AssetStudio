import { useEffect, useState, type CSSProperties } from "react";
import { ChevronLeft, ChevronRight, CircleAlert, CircleCheck, Clock3, Minimize2, Pin, PinOff } from "lucide-react";
import ImageCompare from "../shell/ImageCompare";
import { Select } from "../shell/Plate";
import { useT } from "../i18n";
import { clockState, RunClock, StepClock } from "./RunClock";
import { DaemonImage, runFileUrl, useDaemonImage, useSeen } from "./ui";
import { eventLine } from "./LiveFeed";
import PartActions, { PartMark, partState, usePartSays } from "./PartActions";
import type { WorkflowController } from "./useWorkflow";
import type { ProgressPicture, WorkflowChild, WorkflowRunDetail, WorkPlan } from "./types";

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

type Item = WorkPlan["items"][number];

function TaskCard({ task, part, ready, wf, run }: {
  task: Item; part?: WorkflowChild; ready: Set<string>; wf: WorkflowController; run: WorkflowRunDetail;
}) {
  const t = useT(), say = usePartSays();
  const pending = task.after.filter(key => !ready.has(key));
  const state = task.state === "rejected" ? "fail" : task.state === "accepted" ? "done" : part ? partState(part) : "wait";
  const status = task.state === "rejected" ? t("未通过") : task.state === "accepted" ? t("完成")
    : part ? say(part) : task.state === "dispatched" ? t("准备中") : t("尚未开始");
  return (
    <li className={"wf-card wf-pcard wf-task is-" + state} aria-label={`${task.key} · ${status}`}>
      <div className="wf-task-name"><b>{task.key}</b>{part && <PartActions wf={wf} part={part} />}</div>
      <div className="wf-task-status">
        {state === "fail" ? <CircleAlert className="i" /> : state === "done" ? <CircleCheck className="i" />
          : part ? <PartMark part={part} /> : <Clock3 className="i" />}
        {status}
      </div>
      {task.after.length > 0 && <div className="wf-task-after">
        <span>{pending.length > 0 && !part ? t("正在等待") : t("前置任务")}</span>
        {(pending.length > 0 && !part ? pending : task.after).map(key => <code key={key}>{key}</code>)}
      </div>}
      {part && (part.preview || part.hint) && <div className={"wf-sheet wf-gen" + (part.preview ? " has-made" : "")}>
        {part.hint && <HintPicture runId={run.id} hint={part.hint} />}
        {part.preview && <Picture runId={run.id} src={part.preview} alt={part.title} />}
      </div>}
      {part && part.title !== task.key && <details>
        <summary>{t("任务说明")}</summary>
        <div>{part.title}</div>
      </details>}
    </li>
  );
}

function Schedule({ plan, childrenById, run, wf }: {
  plan: WorkPlan; childrenById: Map<string, WorkflowChild>; run: WorkflowRunDetail; wf: WorkflowController;
}) {
  const ready = new Set(plan.items.filter(row => row.state === "accepted").map(row => row.key));
  const owner = childrenById.get(plan.parentId);
  const showPlan = plan.items.some(row => row.after.length > 0 || !row.runId || row.state === "rejected");
  return (
    <>
      {owner && <div className="wf-task-parent">{owner.title}</div>}
      <ul className="wf-cards wf-pcards">{plan.items.map(task => {
        const part = task.runId ? childrenById.get(task.runId) : undefined;
        return !showPlan && part && (part.preview || part.hint || part.title === task.key)
          ? <PartCard key={task.key} wf={wf} run={run} c={part} />
          : <TaskCard key={task.key} task={task} part={part} wf={wf} run={run} ready={ready} />;
      })}</ul>
    </>
  );
}

function PartCard({ wf, run, c }: { wf: WorkflowController; run: WorkflowRunDetail; c: WorkflowChild }) {
  const say = usePartSays()(c);
  return (
    <li className={"wf-card wf-pcard is-" + partState(c)} aria-label={`${c.title} · ${say}`}>
      <div className={"wf-sheet wf-gen" + (c.preview ? " has-made" : "")}>
        {c.hint && <HintPicture runId={run.id} hint={c.hint} />}
        {c.preview && <Picture runId={run.id} src={c.preview} alt={c.title} />}
        <span className="wf-gen-say">
          <PartMark part={c} />
          <span className="trunc" title={say}>{say}</span>
        </span>
      </div>
      <div className="wf-card-head"><span className="wf-card-name" title={c.title}>{c.title}</span><PartActions wf={wf} part={c} /></div>
    </li>
  );
}

function Thumbnail({ runId, item, current, pinned, choose }: {
  runId: string; item: ProgressPicture; current: boolean; pinned: boolean; choose: () => void;
}) {
  const [ref, seen] = useSeen<HTMLButtonElement>(true);
  useEffect(() => {
    if (current) ref.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [current, ref]);
  return (
    <button type="button" ref={ref} aria-pressed={current} onClick={choose} title={item.label} aria-label={item.label}>
      {pinned && <Pin className="i" aria-hidden="true" />}
      {seen && <DaemonImage src={runFileUrl(runId, item.src)} alt="" />}
    </button>
  );
}

function ByTask({ run, pictures }: { run: WorkflowRunDetail; pictures: ProgressPicture[] }) {
  const t = useT();
  const [scope, choose] = useState("");
  const owners = new Set(pictures.map(p => p.runId));
  const choices = [
    {value: "", label: t("整个工作流")},
    ...(owners.has(run.id) ? [{value: run.id, label: t("主任务")}] : []),
    ...run.children.flatMap((part, i) => owners.has(part.id)
      ? [{value: part.id, label: `${i + 1} · ${part.componentId || part.title}`}] : []),
  ];
  const items = scope ? pictures.filter(p => p.runId === scope) : pictures;
  return <>
    {choices.length > 2 && <div className="wf-made-filter">
      <Select value={scope} options={choices} label={t("图片来源")} onChange={choose} />
    </div>}
    {items.length
      ? <ProgressGallery key={scope} runId={run.id} pictures={items} />
      : <p role="alert">{t("图像读取失败")}</p>}
  </>;
}

/** By default show each new result. Inspecting a previous one pins it until the person follows again. */
function ProgressGallery({ runId, pictures }: { runId: string; pictures: ProgressPicture[] }) {
  const t = useT();
  const [focus, setFocus] = useState<number | null>(null);
  const [pin, setPin] = useState<number | null>(null);
  const index = focus === null ? pictures.length - 1 : pictures.findIndex(p => p.seq === focus);
  const item = pictures[index];
  const at = pin === null ? -1 : pictures.findIndex(p => p.seq === pin);
  const left = pictures[at];
  const pinText = left ? t("取消对照") : t("设为对照");
  if (!item) return <p role="alert">{t("图像读取失败")}</p>;
  return (
    <section className="wf-made" aria-label={t("制作过程")}>
      <div className="wf-made-view">{left && at !== index
        ? <ImageCompare alignable left={runFileUrl(runId, left.src)!} right={runFileUrl(runId, item.src)!}
            a={`#${at + 1} · ${left.label}`} b={`#${index + 1} · ${item.label}`} />
        : <DaemonImage src={runFileUrl(runId, item.src)} alt={item.label} />}</div>
      <div className="wf-made-caption">
        <button type="button" className="ibtn" aria-label={t("上一张")} title={t("上一张")}
          disabled={index === 0} onClick={() => setFocus(pictures[index - 1].seq)}><ChevronLeft className="i" /></button>
        <span className="num">{index + 1} / {pictures.length}</span>
        <button type="button" className="ibtn" aria-label={t("下一张")} title={t("下一张")}
          disabled={index + 1 === pictures.length} onClick={() => setFocus(pictures[index + 1].seq)}><ChevronRight className="i" /></button>
        <span className="trunc" title={item.label} aria-live="polite">{item.label}</span>
        {pictures.length > 1 && <button type="button" className="btn btn-quiet has-icon" aria-label={pinText}
          title={pinText} aria-pressed={!!left} onClick={() => setPin(left ? null : item.seq)}>
          {left ? <PinOff className="i" /> : <Pin className="i" />}<span>{pinText}</span>
        </button>}
        <button type="button" className="btn btn-quiet" aria-pressed={focus === null}
          onClick={() => setFocus(focus === null ? item.seq : null)}>{t("跟随最新")}</button>
      </div>
      {pictures.length > 1 && <div className="wf-made-rail">
        {pictures.map(p => <Thumbnail key={p.seq} runId={runId} item={p} current={p.seq === item.seq} pinned={p.seq === pin} choose={() => setFocus(p.seq)} />)}
      </div>}
    </section>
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
 * without parts shows the published work in progress, then the input if no work is available yet.
 */
export default function WorkflowProgress({ wf, onCollapse }: { wf: WorkflowController; onCollapse: () => void }) {
  const t = useT();
  const run = wf.run as WorkflowRunDetail;
  const state = clockState(run);
  const now = useNow();
  const node = run.nodes.find((n) => n.id === run.currentNode);
  const label = node?.label ?? run.currentLabel ?? t("准备中");
  // Explicit wait links also cover sibling jobs from different workflows. A finished task from
  // a previous wait with the same key must not be counted against the current schedule.
  const plans = run.status === "waiting_children" ? run.workPlans : undefined;
  const listed = plans?.flatMap(plan => plan.items) ?? [];
  const childrenById = new Map(run.children.map(c => [c.id, c]));
  const parts = plans ? listed.flatMap(task => {
    const child = task.runId && childrenById.get(task.runId);
    return child ? [child] : [];
  }) : run.status === "waiting_children" ? run.children : [];
  const total = plans ? listed.length : parts.length;
  const done = plans ? listed.filter(task => task.state === "accepted" ||
    (task.state === "dispatched" && task.runId && childrenById.get(task.runId)?.status === "completed")).length
    : parts.filter(c => c.status === "completed").length;
  const running = parts.filter((c) => c.status === "running").length;
  const pictures = run.progressPictures ?? [];
  const [galleryFor, setGallery] = useState<string | null>(null);
  const gallery = (total === 0 || galleryFor === run.id) && pictures.length > 0;
  const parallel = total > 1 && run.workerCapacity
    ? t("运行中 {active}，并发上限 {limit}", { active: String(running), limit: String(run.workerCapacity) })
    : "";
  const lines = wf.events.map((e) => eventLine(e, run.nodes, t)).filter((l): l is { text: string; bad: boolean } => !!l);
  const last = lines[lines.length - 1]?.text ?? "";
  const activeLabels = new Set(parts.filter(c => c.status === "running").map(c => c.currentLabel));
  const lead = activeLabels.size === 1 ? [...activeLabels][0] ?? label : label;
  const sub = total > 0
    ? t("{done}/{total} 个已完成", { done: String(done), total: String(total) })
    : node?.progress && node.progress.total > 0 ? `${node.progress.done}/${node.progress.total}` : last;

  return (
    <section className={`wf-overlay wf-progress${gallery ? " with-pictures" : ""}`} role="region" aria-label={t("运行进度")}>
      <header className="wf-ov-head">
        <div className="wf-ov-titles">
          <h2 className="wf-ov-title">{state === "waiting_human" ? <i className="wf-tally" /> :
            <span className="spinner sm is-spinning" aria-hidden="true" />}{lead}</h2>
          <div className="wf-ov-sub">
            <RunClock id={run.id} parts={run.children} state={state} elapsed={Math.max(0, now - run.createdAt)} />
            <StepClock run={run} events={wf.events} now={now} />
            {sub && <> · {sub}</>}{parallel && <> · {parallel}</>}
          </div>
        </div>
        <button type="button" className="ibtn" aria-label={t("收起，先看视口")} title={t("收起，先看视口")} onClick={onCollapse}><Minimize2 className="i" /></button>
      </header>
      {total > 0 && pictures.length > 0 && <button type="button"
        className={"btn btn-secondary wf-toggle-pictures" + (gallery ? " is-expanded" : "")}
        onClick={() => setGallery(gallery ? null : run.id)}
        aria-label={gallery ? t("返回任务列表") : t("制作过程")}>
        {gallery ? <><ChevronLeft className="i" />{t("返回任务列表")}</> : <>
          <DaemonImage src={runFileUrl(run.id, pictures[pictures.length - 1].src)} alt="" />
          <span>{t("制作过程")} · {pictures.length}</span><ChevronRight className="i" />
        </>}
      </button>}
      {gallery ? <ByTask key={run.id} run={run} pictures={pictures} /> : (total > 0 || run.inputPicture) && (
        <div className="wf-ov-body">
          {plans && total > 0 ? plans.map((plan, index) => (
            <Schedule key={`${plan.parentId}:${index}`} plan={plan} childrenById={childrenById} wf={wf} run={run} />
          )) : parts.length > 0 ? (
            <ul className="wf-cards wf-pcards">{parts.map((c) => <PartCard key={c.id} wf={wf} run={run} c={c} />)}</ul>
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
