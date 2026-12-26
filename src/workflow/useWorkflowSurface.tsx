import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { X } from "lucide-react";
import { useT } from "../i18n";
import { useWorkflowChoice } from "./definitions";
import DeliveryCard from "./DeliveryCard";
import DoubtList from "./DoubtList";
import { exportsNext, runFlow, usePlan } from "./flow";
import InterruptOverlay, { ManualActionBar } from "./InterruptOverlay";
import LiveFeed from "./LiveFeed";
import ModelQuality from "./ModelQuality";
import { onWorkflowChartRequest } from "./open";
import RecoverBar from "./RecoverBar";
import StageApprovalBar, { GateBar } from "./StageApprovalBar";
import WorkflowGraph from "./WorkflowGraph";
import WorkflowProgress from "./WorkflowProgress";
import WorkflowStepper from "./WorkflowStepper";
import { isActiveStatus, useWorkflow, type WorkflowController } from "./useWorkflow";
import type { Doubt, InterruptRequest, ResumeDecision, WorkflowDomain, WorkflowRunDetail, WorkflowStarts } from "./types";

/** In place of a run's id: the chart is open while there is no run. It stays open for the run that begins next. */
const PLAN = "plan";

export interface SurfaceOptions {
  domain: WorkflowDomain;
  /** What the workshop's box would start now: something new, or a change of the item attached to it. */
  starts: WorkflowStarts;
  /** Parts picked in the viewport and circled snips (data URLs), for viewport_review. */
  parts?: string[];
  snips?: string[];
  /** The text in the workshop's prompt box: it is the note of a revision. */
  note?: string;
  partLabel?: (id: string) => string;
  /** Load this asset in the viewer. */
  onAsset?: (assetId: string, run: WorkflowRunDetail) => void;
  /** The review the run waits for in the viewport, null when there is none (any more). Called on every change. */
  onReview?: (request: InterruptRequest | null) => void;
  /** The run came to its end while it was followed here. Called once. */
  onFinished?: (run: WorkflowRunDetail) => void;
  onDoubt?: (d: Doubt) => void;
  onClearSelection?: () => void;
  /** Puts a note back into the workshop's prompt box: the answer it was part of could not be used. */
  onNote?: (note: string) => void;
  /** Hand touch-up of the model in a run (from the review bar or from a doubt). */
  onTouchUp?: (target: { /** Absent when the run never assembled parts: the library model itself is edited. */ runId?: string; assetId: string; tool?: "part" | "texture" | "joint"; part?: string }) => void;
}

export interface WorkflowSurface {
  wf: WorkflowController;
  stepper: ReactNode;
  overlay: ReactNode;
  top: ReactNode;
  topState: "" | "gate" | "failed";
  /** A run is going or waiting: a new one should not be started on top of it. */
  active: boolean;
  /** The prompt box answers a pending viewport review. Returns true when it took the text. */
  interceptSubmit: () => boolean;
}

export function useWorkflowSurface(opts: SurfaceOptions): WorkflowSurface {
  // Only the options a workshop set replace the defaults: WorkflowLayer passes `onAsset: undefined` when the workshop
  // gave none, and a plain spread would let that undefined wipe out the no-op and crash the page on a finished run.
  const given = Object.fromEntries(Object.entries(opts).filter(([, value]) => value !== undefined)) as Partial<SurfaceOptions>;
  const o = { parts: [], snips: [], note: "", partLabel: (id: string) => id, onAsset: () => {}, onReview: () => {}, onFinished: () => {}, onDoubt: () => {}, onClearSelection: () => {}, onNote: () => {}, ...given, domain: opts.domain, starts: opts.starts };
  const t = useT();
  const wf = useWorkflow(o.domain);
  const { run } = wf;
  const { offered, chosen } = useWorkflowChoice(o.domain, o.starts);
  const next = offered.find((w) => w.id === chosen) ?? null;
  const plan = usePlan(wf.idle ? next : null);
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

  const pending = run ? [...run.interrupts].sort((a, b) => a.createdAt - b.createdAt) : [];
  const oldest: InterruptRequest | undefined = pending[0];
  // Once the result was exported nothing is sent back any more.
  const first = useMemo(() => (oldest && wf.exported ? { ...oldest, options: oldest.options.filter((one) => one.action !== "revise" && one.action !== "replan") } : oldest), [oldest, wf.exported]);
  const more = Math.max(0, pending.length - 1);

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
  const review = first?.kind === "viewport_review" ? first : null;
  useEffect(() => {
    optsRef.current.onReview(review);
  }, [review?.interruptId]);
  const active = useRef("");
  useEffect(() => {
    if (!run) return;
    if (run.status !== "completed") active.current = run.id;
    else if (active.current === run.id) {
      active.current = "";
      optsRef.current.onFinished(run);
    }
  }, [run]);


  // What was answered, until the run has gone on with it: the same question comes back when the answer cannot be used.
  const answered = useRef<{ request: InterruptRequest; decision: Omit<ResumeDecision, "interruptId"> } | null>(null);
  const again = first?.problem && answered.current && answered.current.request.interruptId !== first.interruptId
    && answered.current.request.runId === first.runId && answered.current.request.nodeId === first.nodeId ? answered.current.decision : null;
  const send = async (decision: Omit<ResumeDecision, "interruptId">) => {
    if (!first) return false;
    answered.current = { request: first, decision };
    return wf.resume({ ...decision, interruptId: first.interruptId });
  };
  const clearAfter = async (decision: Omit<ResumeDecision, "interruptId">) => {
    if (await send(decision) && decision.action === "revise") optsRef.current.onClearSelection();
  };
  useEffect(() => {
    if (first?.kind === "viewport_review" && again?.note && !optsRef.current.note.trim()) optsRef.current.onNote(again.note);
  }, [first?.interruptId]);

  // Records of a run are built into its model again; a run that started from a finished model edits the one of the library.
  const touchRun = run?.touchUp ? run.id : undefined;

  let overlay: ReactNode = null;
  let bar: ReactNode = null;
  const extra: ReactNode[] = [];
  let topState: WorkflowSurface["topState"] = "";
  const showsOverlay = first && (first.kind === "gallery_review" || first.kind === "form_confirm" || first.kind === "audio_review");

  // While the run makes things and asks nothing, what it is making is shown over the stage (until put away).
  const making = !!run && (run.status === "running" || run.status === "queued" || run.status === "waiting_children");
  const progressKey = run ? `progress:${run.id}` : "";

  const live = runFlow(wf);
  if (graph) {
    overlay = <WorkflowGraph domain={o.domain} wf={wf} live={live} next={next?.id ?? null} viewing={viewing} onView={setViewing} onClose={() => setGraph(false)} />;
  }
  if (run) {
    if (!graph && showsOverlay && collapsed !== first.interruptId) {
      overlay = <InterruptOverlay key={first.interruptId} request={first} given={again} more={more} ends={run.paid && !wf.exported && first.runId === run.id && exportsNext(live!, first.nodeId)} busy={wf.busy} error={wf.error} onSend={(d) => void send(d)} onCollapse={() => setCollapsed(first.interruptId)} />;
    } else if (!graph && !first && making && collapsed !== progressKey) {
      overlay = <WorkflowProgress wf={wf} onCollapse={() => setCollapsed(progressKey)} />;
    }
    if (first) {
      topState = "gate";
      if (first.kind === "viewport_review") {
        bar = <StageApprovalBar request={first} more={more} parts={o.parts} snips={o.snips} note={o.note} busy={wf.busy} onSend={(d) => void clearAfter(d)} onClear={o.onClearSelection}
          onTouchUp={o.onTouchUp && touchRun && first.assetId ? () => o.onTouchUp!({ runId: touchRun, assetId: first.assetId! }) : undefined} />;
      } else if (first.kind === "manual_action") {
        bar = <ManualActionBar request={first} more={more} busy={wf.busy} onSend={(d) => void send(d)} />;
      } else if (collapsed === first.interruptId && !graph) {
        bar = (
          <GateBar title={first.title} sub={t("流程停在这里，没有时间限制。")}>
            <button type="button" className="btn btn-primary" onClick={() => setCollapsed(null)}>{t("打开确认")}</button>
          </GateBar>
        );
      }
    } else if (run.status === "interrupted" || run.status === "failed" || run.status === "cancelled") {
      bar = <RecoverBar wf={wf} />;
      topState = run.status === "failed" ? "failed" : "gate";
    } else if (run.status === "completed") {
      const target = run.digest?.qualityTarget as Record<string, unknown> | undefined;
      if (run.domain === "model_3d" && target && typeof target.met === "boolean") {
        extra.push(<ModelQuality key="quality" target={target} runId={run.id} />);
      }
      if (run.passed === false) {
        const reasons = Array.isArray(run.digest?.reasons) ? (run.digest!.reasons as unknown[]).filter((x): x is string => typeof x === "string") : [];
        extra.push(
          <GateBar key="unmet" tone="bad" mark={<i className="dot bad" />} title={t("未达标")}
            sub={reasons.length > 0 ? reasons.join(t("；")) : (run.error ?? t("结果已保存，可以预览，但没有自动发布到引擎工程。"))} />,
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
  const refused = wf.error && !(showsOverlay && !graph && collapsed !== first.interruptId) ? (
    <div className="banner error" role="alert">
      <div className="fill"><div className="b">{wf.error}</div></div>
      <button type="button" className="ibtn" aria-label={t("关闭提示")} title={t("关闭提示")} onClick={wf.clearError}><X className="i sm" /></button>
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
    wf,
    stepper: flow ? <WorkflowStepper key={flow.run ? "run" : next?.id} flow={flow} wf={wf} name={flow.run ? undefined : next?.label} error={flow.run ? undefined : plan.error}
      graphOpen={graph} onToggleGraph={() => setGraph(!graph)} onOpenStage={() => { setGraph(false); setCollapsed(null); }} /> : null,
    overlay,
    top,
    topState,
    active: !!run && isActiveStatus(run.status),
    interceptSubmit: () => {
      if (first?.kind !== "viewport_review" || !first.options.some((x) => x.action === "revise")) return false;
      if (!o.note.trim() || o.parts.length === 0) return false;
      void clearAfter({ action: "revise", note: o.note.trim(), selectedParts: o.parts, viewportSnips: o.snips });
      return true;
    },
  };
}
