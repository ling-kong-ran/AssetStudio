import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { useT } from "../i18n";
import { Select } from "../shell/Plate";
import { projectDraftKey } from "../projects";
import { reviewDraftKey } from "./useBoxDraft";
import { kindOf, useWorkflowChoice } from "./definitions";
import DeliveryCard from "./DeliveryCard";
import DoubtList from "./DoubtList";
import { exportsNext, runFlow, usePlan } from "./flow";
import InterruptOverlay, { ManualActionBar } from "./InterruptOverlay";
import LiveFeed from "./LiveFeed";
import ModelQuality from "./ModelQuality";
import { ModelReviewDetails } from "./ModelReviewDetails";
import { VersionReview } from "./VersionReview";
import { onWorkflowChartRequest } from "./open";
import RecoverBar from "./RecoverBar";
import { aboutOf, frameNotesOf, readFrameDraft, reviewOf, verdictsOf, writeFrameDraft, type About, type FrameNote, type Review } from "./review";
import StageApprovalBar, { GateBar, ReviewFindings } from "./StageApprovalBar";
import WorkflowGraph from "./WorkflowGraph";
import WorkflowProgress from "./WorkflowProgress";
import WorkflowStepper from "./WorkflowStepper";
import { isActiveStatus, useWorkflow, type WorkflowController } from "./useWorkflow";
import type { Doubt, InterruptOption, InterruptRequest, ResumeDecision, WorkflowDomain, WorkflowRunDetail } from "./types";

/** In place of a run's id: the chart is open while there is no run. It stays open for the run that begins next. */
const PLAN = "plan";

export interface SurfaceOptions {
  domain: WorkflowDomain;
  /** The workshop's box would change the item on the stage now, instead of making something new. */
  marked: boolean;
  /** Parts picked in the viewport and circled snips (data URLs), for viewport_review. */
  parts?: string[];
  snips?: string[];
  /** The text in the workshop's box. While a result waits it is what the person says about it. */
  note?: string;
  /** Writes it from the large window of a question, which covers the box. */
  onNote?: (text: string) => void;
  partLabel?: (id: string) => string;
  /** Library id in the editable viewport. A comparison or preset is not an editable review target. */
  viewedAsset?: string | null;
  /** Archived approval of the displayed model, including projects made before it was put in the run summary. */
  approvedRun?: string;
  materialReview?: { workflow: string; title: string; input: { reviewRunId: string; sourceAssetId: string; cli?: string } };
  /** Load this asset in the viewer. */
  onAsset?: (assetId: string, run: WorkflowRunDetail) => void;
  /** The review the run waits for in the viewport, null when there is none (any more). Called on every change. */
  onReview?: (request: InterruptRequest | null) => void;
  /** The run came to its end while it was followed here. Called once. */
  onFinished?: (run: WorkflowRunDetail) => void;
  onDoubt?: (d: Doubt) => void;
  onClearPicks?: () => void;
  /** An answer was taken that carried this text of the box. */
  onAnswered?: (note: string, key: string) => void;
  /** An answer that was taken could not be used after all: its words go back into the box and its picks onto the stage. */
  onReturned?: (decision: Omit<ResumeDecision, "interruptId">) => void;
  /** Hand touch-up of the model in a run (from the review bar or from a doubt). */
  onTouchUp?: (target: { /** Absent when the run never assembled parts: the library model itself is edited. */ runId?: string; assetId: string; tool?: "part" | "texture" | "joint"; part?: string }) => void;
}

/** The result a run waits with, where words can answer it. */
export interface Answering {
  title: string;
  task?: string;
  /** What is written in the box goes to this result. The person can put it aside to ask for something else. */
  on: boolean;
  set: (on: boolean) => void;
  /** The parts picked and places circled on the stage go along. */
  takesPicks: boolean;
  /** What the text is said about when the result has several items. */
  about: About | null;
  busy: boolean;
  /** Whether this text says enough to be sent. */
  ready: (note: string) => boolean;
  /** Answers with what the box holds now. False when it was not taken; the text stays then. */
  send: (note: string) => Promise<boolean>;
}

/** The option of a request that words stand for: what is asked for another round. */
function said(request: InterruptRequest): InterruptOption | undefined {
  const heard = request.options.filter((o) => !o.refusesNote);
  return heard.find((o) => o.action === "revise") ?? heard.find((o) => o.requiresNote) ?? heard.find((o) => o.action === "replan");
}

export interface WorkflowSurface {
  wf: WorkflowController;
  stepper: ReactNode;
  overlay: ReactNode;
  top: ReactNode;
  topState: "" | "gate" | "failed";
  /** The followed run is going or waiting. Other runs can proceed independently. */
  active: boolean;
  /** Null while nothing waits that words can answer. */
  answering: Answering | null;
}

export function useWorkflowSurface(opts: SurfaceOptions): WorkflowSurface {
  // Only the options a workshop set replace the defaults: WorkflowLayer passes `onAsset: undefined` when the workshop
  // gave none, and a plain spread would let that undefined wipe out the no-op and crash the page on a finished run.
  const given = Object.fromEntries(Object.entries(opts).filter(([, value]) => value !== undefined)) as Partial<SurfaceOptions>;
  const o = { parts: [], snips: [], note: "", onNote: () => {}, partLabel: (id: string) => id, onAsset: () => {}, onReview: () => {}, onFinished: () => {}, onDoubt: () => {}, onClearPicks: () => {}, onAnswered: () => {}, onReturned: () => {}, ...given, domain: opts.domain, marked: opts.marked };
  const t = useT();
  const wf = useWorkflow(o.domain);
  const { run } = wf;
  const { offered, chosen } = useWorkflowChoice(o.domain);
  const next = offered.find((w) => w.id === chosen) ?? null;
  // A finished run keeps its history visible. Approval switches now belong to the next run.
  const finished = !!run && !isActiveStatus(run.status);
  const plan = usePlan(wf.idle || finished ? next : null, kindOf(next?.paid, o.marked));
  const [viewing, setViewing] = useState<string | null>(null);
  const [collapsed, setCollapsed] = useState<string | null>(null);
  const [diagram, setDiagram] = useState<string | null>(() => {
    try { return sessionStorage.getItem("asset-studio.diagram." + opts.domain); }
    catch { return null; }
  });
  const graph = run ? diagram === run.id || diagram === PLAN : wf.idle && diagram === PLAN;
  // A run that begins or is picked is what there is to see.
  useEffect(() => { setViewing(null); }, [run?.id]);
  function setGraph(open: boolean, view: string | null = null) {
    const key = "asset-studio.diagram." + opts.domain;
    const id = open ? run?.id ?? PLAN : null;
    setViewing(view);
    setDiagram(id);
    try {
      if (id) sessionStorage.setItem(key, id);
      else sessionStorage.removeItem(key);
    } catch { /* storage is optional */ }
  }
  const openChart = useRef(setGraph);
  openChart.current = setGraph;
  useEffect(() => onWorkflowChartRequest(opts.domain, ({ workflow }) => openChart.current(true, workflow)), [opts.domain]);
  const loaded = useRef("");
  const optsRef = useRef(o);
  optsRef.current = o;

  // What a run asks that cannot go on here cannot be answered either.
  const pending = run && !run.unfit ? [...run.interrupts].sort((a, b) => a.createdAt - b.createdAt) : [];
  const turnKey = projectDraftKey("asset-studio.answering." + JSON.stringify([o.domain, run?.id]));
  // Remember the selection while running jobs add more questions, also when this tab reloads.
  type Turn = { asked: string; aside: boolean };
  const [turns, setTurns] = useState<Record<string, Turn>>({});
  const saved = useMemo<Turn | null>(() => {
    try { return JSON.parse(sessionStorage.getItem(turnKey) ?? "null"); } catch { return null; }
  }, [turnKey]);
  const turn = turns[turnKey] ?? saved ?? { asked: "", aside: false };
  const setTurn = (next: Turn) => setTurns(now => ({ ...now, [turnKey]: next }));
  const lastRun = useRef<string | null>(null);
  const switching = !!lastRun.current && !!run && lastRun.current !== run.id;
  useEffect(() => { if (run) lastRun.current = run.id; }, [run?.id]);
  const selected: InterruptRequest | undefined = pending.find(r => r.interruptId === turn.asked) ?? pending[0];
  // Once the result was exported nothing is sent back any more.
  const partId = selected?.domain === "vfx" && selected.nodeId === "component_confirm"
    ? run?.children.find(c => c.id === selected.runId)?.componentId : undefined;
  const first = useMemo(() => {
    if (!selected) return;
    const question = partId ? {...selected, data: {...selected.data, componentId: partId}} : selected;
    return wf.exported ? {...question, options: question.options.filter(one => one.action !== "revise" && one.action !== "replan")} : question;
  }, [selected, partId, wf.exported]);

  // The model that is ready for review, or the finished one, goes into the viewer once.
  useEffect(() => {
    if (!run) return;
    const id = first?.kind === "viewport_review" ? first.assetId : run.status === "completed" ? run.assetId : null;
    if (!id) return;
    const key = `${run.id}:${id}:${first?.interruptId ?? "done"}`;
    if (loaded.current === key) return;
    loaded.current = key;
    optsRef.current.onAsset(id, run);
  }, [run, first]);
  const onStage = first?.kind === "viewport_review" ? first : null;
  const away = onStage?.assetId && opts.viewedAsset !== undefined && opts.viewedAsset !== onStage.assetId
    ? onStage.assetId : null;
  useEffect(() => {
    optsRef.current.onReview(onStage);
  }, [onStage?.interruptId]);
  const active = useRef("");
  useEffect(() => {
    if (!run) return;
    if (run.status !== "completed") active.current = run.id;
    else if (active.current === run.id) {
      active.current = "";
      optsRef.current.onFinished(run);
    }
  }, [run]);

  const answer = first && said(first);
  // What the last answer said, until the run has gone on with it: the same question comes back when the answer cannot be used.
  // `words` stood in the box for it, whether they went along or not.
  const answered = useRef<{ request: InterruptRequest; decision: Omit<ResumeDecision, "interruptId">; words: string } | null>(null);
  // A question that comes while something else is being written does not take these words: sending would answer it with them.
  if (first && turn.asked !== first.interruptId) {
    const words = o.note.trim();
    setTurn({ asked: first.interruptId, aside: !switching && !!words && words !== answered.current?.words });
  }
  useEffect(() => {
    try { if (turn.asked) sessionStorage.setItem(turnKey, JSON.stringify(turn)); } catch { /* private mode */ }
  }, [turn, turnKey]);
  const answers = !!first && !!answer && turn.asked === first.interruptId && !turn.aside;
  // The words belong to the result only while the box answers it.
  const note = answers ? o.note.trim() : "";
  const sending = useRef(false);
  const again = first?.problem && answered.current && answered.current.request.interruptId !== first.interruptId
    && answered.current.request.runId === first.runId && answered.current.request.nodeId === first.nodeId ? answered.current.decision : null;
  // What is set on a question stays while it is out of sight, and is there again when the person comes back to it.
  const [reviews, setReviews] = useState<Record<string, Review>>({});
  const clip = first?.data?.clip as { version: number; src: string } | undefined;
  const reviewKey = first && projectDraftKey(JSON.stringify([o.domain, first.runId, first.interruptId, clip?.version, clip?.src]));
  const draftKey = clip && reviewKey ? "asset-studio.film." + reviewKey : null;
  const [storageError, setStorageError] = useState("");
  const initial = useMemo(() => {
    if (!draftKey || !first) return null;
    try { return readFrameDraft(draftKey, first); }
    catch { return { notes: [], skipped: 1 }; }
  }, [draftKey]);
  useEffect(() => {
    if (initial?.skipped) setStorageError(t("有 {n} 条本地审片批注无法恢复，请核对这一版的帧号和修改对象。", { n: initial.skipped }));
  }, [initial]);
  const review = first && (reviews[reviewKey!] ?? reviewOf(first,
    again ?? (initial?.notes.length ? { action: "revise", formValues: { frameNotes: initial.notes } } : null)));
  const notes = first && review ? frameNotesOf(first, review) : [];
  const change = (next: (now: Review) => Review) => setReviews((all) => ({ ...all, [reviewKey!]: next(all[reviewKey!] ?? review!) }));
  const saveNotes = (rows: FrameNote[]) => {
    if (!draftKey) return;
    try { writeFrameDraft(draftKey, rows); setStorageError(""); }
    catch { setStorageError(rows.length ? t("未能在本机保存审片批注，离开页面前请先提交。") : t("本机旧批注未能清除，重新打开时请核对。")); }
  };
  const issue = [wf.error, storageError].filter(Boolean).join(" ");
  const send = async (decision: Omit<ResumeDecision, "interruptId">): Promise<boolean> => {
    if (!run || !first || away || sending.current) return false;
    const target = reviewDraftKey(o.domain, run.id, first.interruptId);
    sending.current = true;
    change((now) => now); // as it is shown: what an earlier answer had set is not known after the next line
    answered.current = { request: first, decision, words: note };
    try {
      const timed = decision.action === "revise" && notes.length ? { formValues: { ...decision.formValues, frameNotes: notes } } : {};
      answered.current.decision = { ...decision, ...timed };
      if (!(await wf.resume({ ...decision, ...timed, interruptId: first.interruptId }))) return false;
      saveNotes([]);
      if (decision.note) optsRef.current.onAnswered(decision.note, target);
      if (lastRun.current === run.id && (decision.selectedParts?.length || decision.viewportSnips?.length)) optsRef.current.onClearPicks();
      return true;
    } finally {
      sending.current = false;
    }
  };
  const onSend = (decision: Omit<ResumeDecision, "interruptId">) => void send(decision);
  useEffect(() => { if (again) optsRef.current.onReturned(again); }, [first?.interruptId]);
  const takesPicks = !away && first?.kind === "viewport_review" && first.assetId !== null;
  const parts = takesPicks ? o.parts : [], snips = takesPicks ? o.snips : [];
  // A circled place says what is meant; a picked part does not.
  const ready = (text: string) => !away && (notes.length > 0 ? notes.every(row => !!row.note.trim()) : !!text.trim() || (snips.length > 0 && !answer?.requiresNote));

  // Records of a run are built into its model again; a run that started from a finished model edits the one of the library.
  const touchRun = run?.touchUp ? run.id : undefined;

  let overlay: ReactNode = null;
  let bar: ReactNode = null;
  const extra: ReactNode[] = [];
  let topState: WorkflowSurface["topState"] = "";
  const showsOverlay = first && (first.kind === "gallery_review" || first.kind === "form_confirm" || first.kind === "audio_review");

  // While the run makes things and asks nothing, what it is making is shown over the stage (until put away).
  const making = !!run && !run.unfit && (run.status === "running" || run.status === "queued" || run.status === "waiting_children");
  const progressKey = run ? `progress:${run.id}` : "";
  const more = first && pending.length > 1 && <span className="wf-questions">
    <Select label={t("切换待审事项")} value={first.interruptId} disabled={wf.busy}
      options={pending.map((question, index) => {
        const child = run?.children.find(row => row.id === question.runId);
        const effect = question.data?.effect as { name?: string } | undefined;
        const label = [effect?.name || child?.componentId || child?.currentLabel, question.title].filter(Boolean).join(" · ");
        return {value: question.interruptId, label: `${index + 1}/${pending.length} · ${label}`};
      })}
      onChange={asked => {
        if (asked === first.interruptId || sending.current) return;
        if (parts.length || snips.length) o.onClearPicks();
        setCollapsed(null);
        setTurn({asked, aside: false});
      }} />
  </span>;

  const live = runFlow(wf);
  if (graph) {
    overlay = <WorkflowGraph domain={o.domain} wf={wf} live={live} next={next?.id ?? null} marked={o.marked} viewing={viewing} onView={setViewing} onClose={() => setGraph(false)} />;
  }
  if (run) {
    if (!graph && showsOverlay && collapsed !== first.interruptId) {
      overlay = <InterruptOverlay key={first.interruptId} request={first} review={review!} onReview={change} more={more} ends={run.paid && !wf.exported && first.runId === run.id && exportsNext(live!, first.nodeId)} busy={wf.busy} error={wf.error}
        box={answers ? { text: o.note, write: o.onNote } : null} onSend={onSend} onCollapse={() => setCollapsed(first.interruptId)} />;
    } else if (!graph && !first && making && collapsed !== progressKey) {
      overlay = <WorkflowProgress wf={wf} onCollapse={() => setCollapsed(progressKey)} />;
    }
    if (first) {
      topState = "gate";
      if (away) {
        bar = <GateBar title={first.title} sub={<>{t("当前预览与待审模型不同，切回后可继续答复。")}{more}</>}>
          <button type="button" className="btn btn-secondary" disabled={wf.busy} onClick={() => {
            if (o.parts.length || o.snips.length) o.onClearPicks();
            o.onAsset(away, run);
          }}>{t("切回待审模型")}</button>
        </GateBar>;
      } else if (first.kind === "viewport_review") {
        bar = <StageApprovalBar key={first.interruptId} request={first} more={more} parts={parts} snips={snips} note={note} ready={ready(note)} busy={wf.busy} onSend={onSend} onClear={o.onClearPicks}
          error={issue} frameNotes={notes} onFrameNotes={(frameNotes) => {
            saveNotes(frameNotes);
            change(now => ({ ...now, values: { ...now.values, frameNotes } }));
          }}
          onTouchUp={o.onTouchUp && touchRun && first.assetId ? () => o.onTouchUp!({ runId: touchRun, assetId: first.assetId! }) : undefined} />;
      } else if (first.kind === "manual_action") {
        bar = <ManualActionBar request={first} more={more} busy={wf.busy} onSend={onSend} />;
      } else if (collapsed === first.interruptId && !graph) {
        bar = (
          <GateBar title={first.title} sub={<>{t("流程停在这里，没有时间限制。")}{more}</>}>
            <button type="button" className="btn btn-primary" onClick={() => setCollapsed(null)}>{t("打开确认")}</button>
          </GateBar>
        );
      }
    } else if (run.status === "interrupted" || run.status === "failed" || run.status === "cancelled" || (run.unfit && run.status !== "completed")) {
      bar = <RecoverBar wf={wf} />;
      topState = run.status === "failed" ? "failed" : "gate";
    } else if (run.status === "completed" && run.domain === "model_3d" && run.digest?.masterReview
               && run.assetId && opts.viewedAsset !== undefined && opts.viewedAsset !== run.assetId) {
      // The library may be showing a derivative. Neither the score nor a confirmation transfers to that version.
      const masterId = run.assetId;
      const compare = opts.materialReview;
      bar = <GateBar title={t("工作流") + " · " + t("高模母版")}>
        {compare && compare.input.reviewRunId === run.id && compare.input.sourceAssetId === opts.viewedAsset &&
          <button type="button" className="btn btn-primary" disabled={wf.busy}
            title={t("同机位交换顺序复核两次，保留已确认版本。")}
            onClick={() => void wf.start(compare.workflow, compare.input, compare.title)}>{t("复核当前版本")}</button>}
        <button type="button" className="btn btn-secondary" onClick={() => o.onAsset(masterId, run)}>
          {t("预览") + " · " + t("高模母版")}
        </button>
      </GateBar>;
    } else if (run.status === "completed") {
      const target = run.digest?.qualityTarget as Record<string, unknown> | undefined;
      const confirmed = !!run.userApproved || (opts.approvedRun === run.id && !!run.assetId && run.assetId === opts.viewedAsset);
      if (run.domain === "model_3d" && run.digest?.visualReview) {
        extra.push(<GateBar key="version-review" title={t("版本对照")}
          sub={<VersionReview key={run.id} value={run.digest.visualReview} runId={run.id}
            viewedAsset={opts.viewedAsset} preview={id => o.onAsset(id, run)} />} />);
      } else if (run.domain === "model_3d" && target && typeof target.met === "boolean") {
        extra.push(<ModelQuality key="quality" confirmed={confirmed} target={target} runId={run.id} review={run.digest?.reviewDetails} />);
      } else if (run.domain === "model_3d" && run.digest?.masterReview && run.digest.reviewDetails) {
        const title = run.userApproved ? t("高模母版") + " · " + t("已人工定版") : t("高模母版");
        const master = run.digest.masterReview as { parts?: unknown };
        extra.push(<GateBar key="master" title={title} sub={<ModelReviewDetails value={run.digest.reviewDetails} parts={master.parts} runId={run.id} />} />);
      }
      if (run.passed === false) {
        const reasons = Array.isArray(run.digest?.reasons) ? (run.digest!.reasons as unknown[]).filter((x): x is string => typeof x === "string") : [];
        extra.push(
          <GateBar key="unmet" tone="bad" mark={<i className="dot bad" />}
            title={confirmed ? t("整机复核") + " · " + t("未达标") : t("未达标")}
            sub={reasons.length > 0 ? (run.domain === "model_3d" && run.digest?.masterReview
              ? <ReviewFindings key={run.id} entries={[...new Set(reasons)]} /> : reasons.join(t("；")))
              : (run.error ?? t("结果已保存，可以预览，但没有自动发布到引擎工程。"))} />,
        );
      }
      run.deliveries.forEach((one, n) => extra.push(<DeliveryCard key={"delivery:" + n} run={run} delivery={one} />));
      const notices = Array.isArray(run.digest?.notices) ? (run.digest!.notices as unknown[]).filter((x): x is string => typeof x === "string") : [];
      if (notices.length > 0) extra.push(<GateBar key="notices" mark={<i className="dot" />} title={t("制作说明")} sub={notices.join(t("；"))} />);
      if (run.doubts.length > 0) extra.push(<DoubtList key="doubts" doubts={run.doubts} label={o.partLabel} onOpen={opts.onDoubt}
          onTouchUp={o.onTouchUp && run.assetId ? (d) => o.onTouchUp!({ runId: touchRun, assetId: run.assetId!, tool: d.tool === "joint" ? "joint" : d.tool === "part" ? "part" : "texture", part: d.componentId ?? undefined }) : undefined} />);
    }
  }

  const going = run && (isActiveStatus(run.status) || run.status === "failed");
  // What was asked for and refused. A question over the stage shows it itself.
  const refused = issue && !(showsOverlay && !graph && collapsed !== first.interruptId) ? (
    <div className="banner error" role="alert">
      <div className="fill"><div className="b">{issue}</div></div>
      <button type="button" className="ibtn" aria-label={t("关闭提示")} title={t("关闭提示")} onClick={() => { wf.clearError(); setStorageError(""); }}><X className="i sm" /></button>
    </div>
  ) : null;
  const top = refused || (run && (going || bar || extra.length > 0)) ? (
    <div className="wf-top">
      {refused}
      {going && !graph ? <LiveFeed wf={wf} onShowProgress={making && !first && collapsed === progressKey ? () => setCollapsed(null) : undefined} /> : null}
      {bar}
      {extra}
    </div>
  ) : null;

  const flow = live ?? (wf.idle ? plan.flow : null);
  return {
    wf: answers ? { ...wf, selectedQuestion: first.interruptId } : wf,
    stepper: flow ? <WorkflowStepper key={flow.run?.id ?? next?.id} flow={flow} wf={wf}
      approvals={finished ? plan.flow : flow} onPlanGraph={() => setGraph(true, next?.id ?? null)}
      name={!flow.run && offered.length > 1 ? next?.label : undefined} error={flow.run && !finished ? undefined : plan.error}
      graphOpen={graph} onToggleGraph={() => setGraph(!graph)} onOpenStage={() => { setGraph(false); setCollapsed(null); }} /> : wf.loading && !run ? (
      <div className="wf-stepper dim" role="status">
        <span className="spinner sm is-spinning" aria-hidden="true" />
        {wf.offline ? t("正在重新连接…") : t("读取中…")}
      </div>
    ) : null,
    overlay,
    top,
    topState,
    active: !!run && isActiveStatus(run.status),
    answering: first && answer ? {
      title: first.title, task: run?.requestText || run?.title, on: answers, takesPicks, about: aboutOf(first, review!), busy: wf.busy, ready,
      set: (on) => {
        if (sending.current) return;
        if (showsOverlay) setCollapsed(on ? null : first.interruptId);
        setTurn({ asked: first.interruptId, aside: !on });
      },
      send: (text) => send({
        ...(showsOverlay ? verdictsOf(first, review!, answer.action) : {}), action: answer.action, ...(text.trim() ? { note: text.trim() } : {}),
        ...(parts.length ? { selectedParts: parts } : {}), ...(snips.length ? { viewportSnips: snips } : {}),
      }),
    } : null,
  };
}
