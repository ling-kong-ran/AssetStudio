import { projectDraftKey } from "../projects";
import { STUDIO_RUN_EVENT } from "./start";
import { useDefinition } from "./definitions";
import { useCallback, useEffect, useRef, useState } from "react";
import { errorCode } from "../coreApi";
import { t } from "../i18n";
import { messageOf } from "../useProduction";
import { workflowApi, presenceIsOurs, type StartInput } from "./api";
import { onWorkflowOpenRequest } from "./open";
import { useRunUse, type UseOfRun } from "./useRunUse";
import type {
  PolicyMode,
  ResumeDecision,
  RunStatus,
  SaidBack,
  WorkflowDefinition,
  WorkflowDomain,
  WorkflowEvent,
  WorkflowPolicy,
  WorkflowRunDetail,
  WorkflowRunSummary,
} from "./types";

const ACTIVE: readonly RunStatus[] = ["queued", "running", "waiting_human", "waiting_children", "interrupted"];
export const isActiveStatus = (s: RunStatus | undefined | null) => !!s && ACTIVE.includes(s);
/** Whether a run goes on or can: one that this version of the app cannot carry out keeps the status it was left with. */
export const goesOn = (run: Pick<WorkflowRunSummary, "status" | "fits">) => isActiveStatus(run.status) && run.fits;

const LONG_POLL_S = 20;
const MIN_REFETCH_GAP_MS = 500;
const RECENT_MS = 6 * 3600 * 1000;
const FEED_KEEP = 150;
const DISMISSED_KEY = "asset-studio.workflow.dismissed";

const BACKOFF_MS = [1000, 2000, 4000, 8000];
const backoff = (fails: number) => BACKOFF_MS[Math.min(fails, BACKOFF_MS.length - 1)];

function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) return resolve();
    const timer = setTimeout(done, ms);
    function done() {
      clearTimeout(timer);
      signal.removeEventListener("abort", done);
      resolve();
    }
    signal.addEventListener("abort", done);
  });
}

function readDismissed(): string[] {
  try {
    const raw = JSON.parse(sessionStorage.getItem(DISMISSED_KEY) || "[]");
    return Array.isArray(raw) ? raw.filter((x): x is string => typeof x === "string") : [];
  } catch { return []; }
}
function writeDismissed(ids: string[]) {
  try { sessionStorage.setItem(DISMISSED_KEY, JSON.stringify(ids.slice(-50))); } catch { /* private mode */ }
}

/** The run to show on opening a workshop: the newest one that goes on, else a recent other one that was not dismissed. */
export function pickRun(runs: WorkflowRunSummary[], now = Date.now() / 1000): WorkflowRunSummary | null {
  const dismissed = new Set(readDismissed());
  const sorted = [...runs].sort((a, b) => b.updatedAt - a.updatedAt);
  const live = sorted.find(goesOn);
  if (live) return live;
  return sorted.find((r) => !dismissed.has(r.id) && now - r.updatedAt < RECENT_MS / 1000) ?? null;
}

// ---------- presence: one heartbeat for the whole page, only where no desktop shell reports it ----------
let presenceUsers = 0;
let presenceTimer: ReturnType<typeof setInterval> | null = null;
let presenceStop: (() => void) | null = null;

function focusedNow() {
  return document.visibilityState === "visible" && document.hasFocus();
}
function startPresence(): () => void {
  if (!presenceIsOurs()) return () => {};
  if (presenceUsers++ === 0) {
    const beat = () => { void workflowApi.presence(focusedNow()).catch(() => {}); };
    beat();
    presenceTimer = setInterval(beat, 2000);
    window.addEventListener("focus", beat);
    window.addEventListener("blur", beat);
    document.addEventListener("visibilitychange", beat);
    presenceStop = () => {
      window.removeEventListener("focus", beat);
      window.removeEventListener("blur", beat);
      document.removeEventListener("visibilitychange", beat);
    };
  }
  return () => {
    if (--presenceUsers === 0) {
      if (presenceTimer) clearInterval(presenceTimer);
      presenceTimer = null;
      presenceStop?.();
      presenceStop = null;
    }
  };
}

export interface WorkflowController extends UseOfRun {
  /** The question selected by this workshop. Its box draft stays separate from sibling questions. */
  selectedQuestion?: string;
  run: WorkflowRunDetail | null;
  /** The workflow of the followed run; null while there is none, or when this app does not have it. */
  definition: WorkflowDefinition | null;
  /** The newest events of the followed run, each exactly once and in order. */
  events: WorkflowEvent[];
  loading: boolean;
  /** There is no run to show: none is followed and none is being read. */
  idle: boolean;
  /** The run that was last begun in this workshop, null when none was. */
  began: string | null;
  /** The daemon does not answer (restarting); the hook keeps trying. */
  offline: boolean;
  busy: boolean;
  error: string;
  clearError: () => void;
  start: (workflow: string, input: StartInput, title?: string) => Promise<boolean>;
  /** Start over: the same workflow with the same input, as a new run. */
  restart: () => Promise<boolean>;
  /** The same of a paid workflow, for the price the person has seen. Throws when it is refused. */
  restartPaid: (expectedCredits: number) => Promise<void>;
  resume: (decision: ResumeDecision) => Promise<boolean>;
  setMode: (mode: Exclude<PolicyMode, "custom">) => Promise<void>;
  setImageSource: (source: NonNullable<WorkflowPolicy["imageSource"]>) => Promise<void>;
  setNodeStop: (nodeId: string, stop: boolean) => Promise<void>;
  /** Go on, go back to a step, stop: the whole run, or with `part` one part of it. The other parts keep what they have. */
  recover: (part?: string) => Promise<void>;
  /** `said`: what should be different this time, for a step that hears it. */
  rollback: (nodeId: string, part?: string, said?: SaidBack) => Promise<void>;
  cancel: (part?: string) => Promise<void>;
  dismiss: () => void;
  follow: (runId: string) => void;
}

export function useWorkflow(domain: WorkflowDomain): WorkflowController {
  const [followId, setFollowId] = useState<string | null>(null);
  /** Counts the changes of the project: a list that was asked for in the one before says nothing about this one. */
  const [moved, setMoved] = useState(0);
  const [run, setRun] = useState<WorkflowRunDetail | null>(null);
  const [events, setEvents] = useState<WorkflowEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [offline, setOffline] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const gen = useRef(0);
  const runRef = useRef<WorkflowRunDetail | null>(null);
  runRef.current = run;
  const refetch = useRef<() => void>(() => {});
  const mounted = useRef(true);
  const began = useRef<string | null>(null);

  useEffect(() => {
    mounted.current = true;
    const stopPresence = startPresence();
    return () => { mounted.current = false; gen.current += 1; stopPresence(); };
  }, []);

  // A paid workflow is not in the app's own list: its steps are opened for the run that uses it.
  const { definition, error: unopened } = useDefinition(run?.workflow ?? null, !!run?.fits && run.workflowLabel !== null, run?.workflowVersion ?? null);
  useEffect(() => { if (unopened) setError(unopened); }, [unopened]);

  // Never allow a response to the previous task while the selected one is being loaded.
  const follow = useCallback((runId: string) => {
    if (runId === runRef.current?.id) return;
    setRun(null);
    setEvents([]);
    setLoading(true);
    setError("");
    setFollowId(runId);
  }, []);
  useEffect(() => onWorkflowOpenRequest(domain, ({ runId }) => follow(runId)), [domain, follow]);

  // A run belongs to a project, and this workshop may stay open while the project changes.
  useEffect(() => {
    const leave = () => { setMoved((n) => n + 1); setFollowId(null); setRun(null); setEvents([]); setError(""); setLoading(true); };
    window.addEventListener("studio-project-changed", leave);
    return () => window.removeEventListener("studio-project-changed", leave);
  }, []);

  // Without a followed run: take the one to show when the workshop opens. After that only the run that was followed here before is
  // taken again; one that is started elsewhere waits in the task list and does not interrupt who works here.
  useEffect(() => {
    if (followId) return;
    const ctl = new AbortController();
    let first = true;
    (async () => {
      while (!ctl.signal.aborted) {
        try {
          // A reload must not jump to whichever run updated last. Resolve the
          // saved id against this project's list, never across projects.
          let preferred: string | null = null;
          try { preferred = sessionStorage.getItem(projectDraftKey("asset-studio.run." + domain)); } catch { /* optional */ }
          const runs = await workflowApi.runs(domain, preferred ? 150 : 12);
          const found = runs.find(r => r.id === preferred && goesOn(r)) ?? (first ? pickRun(runs) : null);
          if (ctl.signal.aborted) return;
          first = false; // only a look that was answered counts: the daemon may still be starting
          setOffline(false);
          if (found) { setFollowId(found.id); return; }
        } catch { if (!ctl.signal.aborted) setOffline(true); }
        if (!ctl.signal.aborted) setLoading(false);
        await sleep(5000, ctl.signal);
      }
    })();
    return () => ctl.abort();
  }, [domain, followId, moved]);

  useEffect(() => {
    if (!run || run.domain !== domain) return;
    try {
      const key = projectDraftKey("asset-studio.run." + domain);
      if (isActiveStatus(run.status)) sessionStorage.setItem(key, run.id);
      else if (sessionStorage.getItem(key) === run.id) sessionStorage.removeItem(key);
    } catch { /* private mode */ }
  }, [domain, run?.id, run?.domain, run?.status]);

  // Follow one run: detail first, then events by long poll; the detail is re-read, at most twice a second, when events arrive.
  useEffect(() => {
    if (!followId) return;
    const id = followId;
    const myGen = ++gen.current;
    const ctl = new AbortController();
    const alive = () => myGen === gen.current && !ctl.signal.aborted;
    let lastSeq = 0;
    let lastFetchAt = 0;
    let inflight = false;
    let again = false;
    let detailFails = 0;
    let timer: ReturnType<typeof setTimeout> | null = null;
    setEvents([]);

    const fetchDetail = async () => {
      if (inflight) { again = true; return; }
      inflight = true;
      try {
        const d = await workflowApi.run(id);
        detailFails = 0;
        if (alive()) {
          if (d.id !== id || d.domain !== domain) throw new Error("Workflow identity mismatch");
          lastFetchAt = Date.now();
          setRun((prev) => prev?.id === id && prev.updatedAt > d.updatedAt ? prev : d);
          setOffline(false);
        }
      } catch (err) {
        if (alive() && (err as { status?: number }).status === 404) { setRun(null); setFollowId(null); }
        // This may have been the last event for a long time: read again until the page shows it.
        else if (alive()) {
          setOffline(true);
          if (!timer) timer = setTimeout(() => { timer = null; void fetchDetail(); }, backoff(detailFails++));
        }
      } finally {
        inflight = false;
        if (again && alive()) { again = false; schedule(); }
      }
    };
    const schedule = () => {
      if (timer || !alive()) return;
      const wait = Math.max(0, MIN_REFETCH_GAP_MS - (Date.now() - lastFetchAt));
      timer = setTimeout(() => { timer = null; void fetchDetail(); }, wait);
    };
    refetch.current = schedule;

    (async () => {
      let fails = 0;
      for (;;) {
        try {
          const d = await workflowApi.run(id);
          if (!alive()) return;
          if (d.id !== id || d.domain !== domain) throw new Error("Workflow identity mismatch");
          lastFetchAt = Date.now();
          setRun(d);
          setLoading(false);
          setOffline(false);
          lastSeq = d.lastSeq;
          break;
        } catch (err) {
          if (!alive()) return;
          if ((err as { status?: number }).status === 404) { setRun(null); setLoading(false); setFollowId(null); return; }
          setOffline(true);
          await sleep(backoff(fails++), ctl.signal);
        }
      }
      let wasOffline = false;
      fails = 0;
      while (alive()) {
        const began = Date.now();
        try {
          const page = await workflowApi.events(id, lastSeq, LONG_POLL_S, ctl.signal);
          if (!alive()) return;
          fails = 0;
          setOffline(false);
          const fresh = page.events.filter((e) => e.seq > lastSeq).sort((a, b) => a.seq - b.seq);
          if (fresh.length > 0) {
            lastSeq = fresh[fresh.length - 1].seq;
            setEvents((prev) => [...prev, ...fresh].slice(-FEED_KEEP));
          }
          if (fresh.length > 0 || wasOffline) schedule();
          wasOffline = false;
          if (fresh.length === 0 && Date.now() - began < 300) await sleep(300, ctl.signal);
        } catch {
          if (!alive()) return;
          setOffline(true);
          wasOffline = true;
          await sleep(backoff(fails++), ctl.signal);
        }
      }
    })();

    return () => {
      ctl.abort();
      if (timer) clearTimeout(timer);
      if (myGen === gen.current) gen.current += 1;
      refetch.current = () => {};
    };
  }, [followId]);

  const readUse = useRef(() => {});
  const attempt = useCallback(async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true);
    setError("");
    try {
      return await work();
    } catch (err) {
      if (mounted.current) setError(messageOf(err));
      refetch.current();
      if (errorCode(err) === "WORKFLOW_EXPORTED") readUse.current();
      return undefined;
    } finally {
      if (mounted.current) setBusy(false);
    }
  }, []);

  const adopt = useCallback((next: WorkflowRunDetail | undefined) => {
    if (next && mounted.current && next.id === runRef.current?.id && next.updatedAt >= runRef.current.updatedAt) setRun(next);
    refetch.current();
  }, []);

  const show = useCallback((created: WorkflowRunDetail) => {
    if (!mounted.current) return;
    began.current = created.id;
    setEvents([]);
    setRun(created);
    setLoading(false);
    setFollowId(created.id);
  }, []);
  const begin = useCallback(async (work: () => Promise<WorkflowRunDetail>) => {
    const created = await attempt(work);
    if (created) show(created);
    return !!created && mounted.current;
  }, [attempt, show]);

  const start = useCallback((workflow: string, input: StartInput, title?: string) =>
    begin(() => workflowApi.start(workflow, input, title ? { title } : {})), [begin]);

  const restart = useCallback(async () => {
    const current = runRef.current;
    return !!current && begin(() => workflowApi.again(current.id));
  }, [begin]);
  const restartPaid = useCallback(async (expectedCredits: number) => {
    const current = runRef.current;
    if (current) show(await workflowApi.again(current.id, expectedCredits));
  }, [show]);

  const resume = useCallback(async (decision: ResumeDecision) => {
    const current = runRef.current;
    if (!current) return false;
    const req = current.interrupts.find((i) => i.interruptId === decision.interruptId);
    if (!req) {
      setError(t("待确认事项已变更，请重新核对。"));
      refetch.current();
      return false;
    }
    const target = req.runId;
    const next = await attempt(async () => {
      try {
        return await workflowApi.resume(target, decision);
      } catch (err) {
        // answered from another place in the meantime: the detail we re-read shows the truth
        if (errorCode(err) === "WORKFLOW_INTERRUPT_RESOLVED") return undefined;
        throw err;
      }
    });
    adopt(next);
    return next !== undefined;
  }, [attempt, adopt]);

  const putPolicy = useCallback(async (policy: WorkflowPolicy, nodeStops?: Record<string, boolean>) => {
    const current = runRef.current;
    if (!current) return;
    setRun({ ...current, mode: policy.mode, policy, nodes: nodeStops ? current.nodes.map((n) => ({ ...n, stops: nodeStops[n.id] ?? n.stops })) : current.nodes });
    adopt(await attempt(() => workflowApi.setPolicy(current.id, policy)));
  }, [attempt, adopt]);

  const setMode = useCallback(async (mode: Exclude<PolicyMode, "custom">) => {
    const current = runRef.current;
    if (current) await putPolicy({ ...current.policy, mode });
  }, [putPolicy]);

  // Wait for the saved route before offering a retry or showing it as selected.
  const setImageSource = useCallback(async (imageSource: NonNullable<WorkflowPolicy["imageSource"]>) => {
    const current = runRef.current;
    if (current) adopt(await attempt(async () => {
      const saved = await workflowApi.setPolicy(current.id, { ...current.policy, imageSource });
      if (saved.policy.imageSource !== imageSource) throw new Error(t("没有保存"));
      return saved;
    }));
  }, [adopt, attempt]);

  const setNodeStop = useCallback(async (nodeId: string, stop: boolean) => {
    const current = runRef.current;
    if (!current) return;
    const stops = Object.fromEntries(current.nodes.map((n) => [n.id, n.stops]));
    stops[nodeId] = stop;
    await putPolicy({ ...current.policy, mode: "custom", stops }, stops);
  }, [putPolicy]);

  // The answer about a part is not the run on the page: `adopt` reads that one again.
  const change = useCallback(async (part: string | undefined, call: (id: string) => Promise<WorkflowRunDetail>) => {
    const current = runRef.current;
    if (current) adopt(await attempt(() => call(part ?? current.id)));
  }, [attempt, adopt]);
  const recover = useCallback((part?: string) => change(part, workflowApi.recover), [change]);
  const cancel = useCallback((part?: string) => change(part, workflowApi.cancel), [change]);
  const rollback = useCallback((nodeId: string, part?: string, said?: SaidBack) => change(part, (id) => workflowApi.rollback(id, { nodeId, ...(said ? { said } : {}) })), [change]);
  const use = useRunUse(run, useCallback(() => refetch.current(), []));
  readUse.current = use.readUse;

  const dismiss = useCallback(() => {
    const current = runRef.current;
    if (!current) return;
    writeDismissed([...readDismissed(), current.id]);
    setRun(null);
    setEvents([]);
    setFollowId(null);
  }, [domain]);

  useEffect(() => {
    const on = (e: Event) => {
      const d = (e as CustomEvent<{ runId: string; domain: string }>).detail;
      if (d?.domain !== domain) return;
      began.current = d.runId;
      follow(d.runId);
    };
    window.addEventListener(STUDIO_RUN_EVENT, on);
    return () => window.removeEventListener(STUDIO_RUN_EVENT, on);
  }, [domain, follow]);

  return {
    run, definition, events, loading, idle: !run && !followId && !loading, began: began.current, offline, busy, error,
    clearError: () => setError(""),
    ...use, start, restart, restartPaid, resume, setMode, setImageSource, setNodeStop, recover, rollback, cancel, dismiss, follow,
  };
}
