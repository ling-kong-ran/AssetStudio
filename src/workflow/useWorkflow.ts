import { STUDIO_RUN_EVENT } from "./start";
import { loadDefinitions } from "./definitions";
import { batchIds, nextInBatch, stopFollowingBatch } from "./batch";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { messageOf } from "../useProduction";
import { workflowApi, presenceIsOurs, type StartInput } from "./api";
import { consumePendingOpen, onWorkflowOpenRequest } from "./open";
import type {
  PolicyMode,
  ResumeDecision,
  RunStatus,
  WorkflowDefinition,
  WorkflowDomain,
  WorkflowEvent,
  WorkflowPolicy,
  WorkflowRunDetail,
  WorkflowRunSummary,
} from "./types";

const ACTIVE: readonly RunStatus[] = ["queued", "running", "waiting_human", "waiting_children", "interrupted"];
export const isActiveStatus = (s: RunStatus | undefined | null) => !!s && ACTIVE.includes(s);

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

/** The run to show on opening a workshop: the newest active one, else a recent finished one that was not dismissed. */
export function pickRun(runs: WorkflowRunSummary[], now = Date.now() / 1000): WorkflowRunSummary | null {
  const dismissed = new Set(readDismissed());
  const sorted = [...runs].sort((a, b) => b.updatedAt - a.updatedAt);
  const live = sorted.find((r) => isActiveStatus(r.status));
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

export interface WorkflowController {
  run: WorkflowRunDetail | null;
  /** The workflow of the followed run; null while there is none, or when this app does not have it. */
  definition: WorkflowDefinition | null;
  /** The newest events of the followed run, each exactly once and in order. */
  events: WorkflowEvent[];
  loading: boolean;
  /** The daemon does not answer (restarting); the hook keeps trying. */
  offline: boolean;
  busy: boolean;
  error: string;
  clearError: () => void;
  start: (workflow: string, input: StartInput, title?: string) => Promise<boolean>;
  /** Start over: the same workflow with the same input, as a new run. */
  restart: () => Promise<boolean>;
  resume: (decision: ResumeDecision) => Promise<boolean>;
  setMode: (mode: Exclude<PolicyMode, "custom">) => Promise<void>;
  setNodeStop: (nodeId: string, stop: boolean) => Promise<void>;
  recover: () => Promise<void>;
  rollback: (nodeId: string) => Promise<void>;
  cancel: () => Promise<void>;
  dismiss: () => void;
  follow: (runId: string) => void;
}

export function useWorkflow(domain: WorkflowDomain): WorkflowController {
  const [followId, setFollowId] = useState<string | null>(null);
  const [run, setRun] = useState<WorkflowRunDetail | null>(null);
  const [events, setEvents] = useState<WorkflowEvent[]>([]);
  const [definitions, setDefinitions] = useState<WorkflowDefinition[]>([]);
  const [loading, setLoading] = useState(true);
  const [offline, setOffline] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  const gen = useRef(0);
  const runRef = useRef<WorkflowRunDetail | null>(null);
  runRef.current = run;
  const refetch = useRef<() => void>(() => {});
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    const stopPresence = startPresence();
    return () => { mounted.current = false; gen.current += 1; stopPresence(); };
  }, []);

  useEffect(() => {
    let alive = true;
    void loadDefinitions()
      .then((all) => { if (alive) setDefinitions(all); })
      .catch((err) => { if (alive) setError(messageOf(err)); });
    return () => { alive = false; };
  }, []);
  const [opened, setOpened] = useState<WorkflowDefinition | null>(null);
  // A paid workflow is not in the app's own list: its steps are opened for the run that uses it.
  const unlisted = definitions.length > 0 && run?.fits && run.workflowLabel !== null && !definitions.some((d) => d.id === run.workflow)
    ? run.workflow : null;
  const unlistedVersion = unlisted ? run?.workflowVersion : null;
  useEffect(() => {
    if (!unlisted) return;
    let alive = true;
    void workflowApi.definition(unlisted)
      .then((d) => { if (alive) setOpened(d); })
      .catch((err) => { if (alive) setError(messageOf(err)); });
    return () => { alive = false; };
  }, [unlisted, unlistedVersion]);
  const definition = useMemo(() => [...definitions, ...(opened ? [opened] : [])].find((d) => d.id === run?.workflow) ?? null, [definitions, opened, run?.workflow]);

  // A run opened from a notification, before or after this workshop was mounted.
  useEffect(() => {
    const pending = consumePendingOpen(domain);
    const pin = (id: string) => {
      stopFollowingBatch(domain);
      setFollowId(id);
    };
    if (pending) pin(pending.runId);
    return onWorkflowOpenRequest((detail) => { if (detail.domain === domain) pin(detail.runId); });
  }, [domain]);

  // Without a followed run: look for one now and again while the workshop is open (it may be started elsewhere).
  useEffect(() => {
    if (followId) return;
    const ctl = new AbortController();
    let first = true;
    (async () => {
      while (!ctl.signal.aborted) {
        try {
          // A reload must not jump to whichever sibling updated last. Resolve
          // the saved id against this project's list, never across projects.
          let preferred: string | null = null;
          try { preferred = sessionStorage.getItem("asset-studio.run." + domain); } catch { /* optional */ }
          const group = batchIds(domain);
          const runs = await workflowApi.runs(domain, preferred || group.length ? 150 : 12);
          const found = runs.find(r => r.id === preferred && isActiveStatus(r.status))
            ?? nextInBatch(group, runs) ?? pickRun(runs);
          if (ctl.signal.aborted) return;
          setOffline(false);
          if (found) { setFollowId(found.id); return; }
        } catch { if (!ctl.signal.aborted) setOffline(true); }
        if (first) { first = false; if (!ctl.signal.aborted) setLoading(false); }
        await sleep(5000, ctl.signal);
      }
    })();
    return () => ctl.abort();
  }, [domain, followId]);

  useEffect(() => {
    if (!run || run.domain !== domain) return;
    try {
      const key = "asset-studio.run." + domain;
      if (isActiveStatus(run.status)) sessionStorage.setItem(key, run.id);
      else if (sessionStorage.getItem(key) === run.id) sessionStorage.removeItem(key);
    } catch { /* private mode */ }
  }, [domain, run?.id, run?.domain, run?.status]);

  const status = run?.status;
  const shownId = run?.id;
  useEffect(() => {
    if (!shownId || shownId !== followId || isActiveStatus(status) || busy || !batchIds(domain).includes(shownId)) return;
    const ctl = new AbortController();
    // Leave a brief completion beat. If the user opens any result or a
    // different batch meanwhile, the new selection always wins.
    void (async () => {
      await sleep(1050, ctl.signal);
      while (!ctl.signal.aborted) {
        try {
          const runs = await workflowApi.runs(domain, 150);
          const ids = batchIds(domain);
          if (ctl.signal.aborted || !ids.includes(shownId) || runRef.current?.id !== shownId) return;
          const next = nextInBatch(ids, runs, shownId);
          if (!next) {
            stopFollowingBatch(domain);
          } else {
            setRun(null);
            setFollowId(next.id);
          }
          return;
        } catch {
          if (!ctl.signal.aborted) setOffline(true);
          await sleep(5000, ctl.signal);
        }
      }
    })();
    return () => ctl.abort();
  }, [domain, followId, shownId, status, busy]);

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
        if (alive()) { lastFetchAt = Date.now(); setRun(d); setOffline(false); }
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

  const attempt = useCallback(async <T,>(work: () => Promise<T>): Promise<T | undefined> => {
    setBusy(true);
    setError("");
    try {
      return await work();
    } catch (err) {
      if (mounted.current) setError(messageOf(err));
      refetch.current();
      return undefined;
    } finally {
      if (mounted.current) setBusy(false);
    }
  }, []);

  const adopt = useCallback((next: WorkflowRunDetail | undefined) => {
    if (next && mounted.current && next.id === runRef.current?.id) setRun(next);
    refetch.current();
  }, []);

  const start = useCallback(async (workflow: string, input: StartInput, title?: string) => {
    const created = await attempt(() => workflowApi.start(workflow, input, title ? { title } : {}));
    if (!created || !mounted.current) return false;
    setEvents([]);
    stopFollowingBatch(domain);
    setRun(created);
    setLoading(false);
    setFollowId(created.id);
    return true;
  }, [attempt, domain]);

  const restart = useCallback(async () => {
    const current = runRef.current;
    return !!current && start(current.workflow, current.input as StartInput, current.title);
  }, [start]);

  const resume = useCallback(async (decision: ResumeDecision) => {
    const current = runRef.current;
    if (!current) return false;
    const req = current.interrupts.find((i) => i.interruptId === decision.interruptId);
    const target = req?.runId ?? current.id;
    const next = await attempt(async () => {
      try {
        return await workflowApi.resume(target, decision);
      } catch (err) {
        // answered from another place in the meantime: the detail we re-read shows the truth
        if ((err as { status?: number }).status === 409) return undefined;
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

  const setNodeStop = useCallback(async (nodeId: string, stop: boolean) => {
    const current = runRef.current;
    if (!current) return;
    const stops = Object.fromEntries(current.nodes.map((n) => [n.id, n.stops]));
    stops[nodeId] = stop;
    await putPolicy({ ...current.policy, mode: "custom", stops }, stops);
  }, [putPolicy]);

  const simple = useCallback((call: (id: string) => Promise<WorkflowRunDetail>) => async () => {
    const current = runRef.current;
    if (current) adopt(await attempt(() => call(current.id)));
  }, [attempt, adopt]);

  const recover = useMemo(() => simple(workflowApi.recover), [simple]);
  const cancel = useMemo(() => simple(workflowApi.cancel), [simple]);
  const rollback = useCallback(async (nodeId: string) => {
    const current = runRef.current;
    if (current) adopt(await attempt(() => workflowApi.rollback(current.id, { nodeId })));
  }, [attempt, adopt]);

  const dismiss = useCallback(() => {
    const current = runRef.current;
    if (!current) return;
    stopFollowingBatch(domain);
    writeDismissed([...readDismissed(), current.id]);
    setRun(null);
    setEvents([]);
    setFollowId(null);
  }, [domain]);

  const follow = useCallback((runId: string) => {
    stopFollowingBatch(domain);
    if (runId !== runRef.current?.id) { setRun(null); setFollowId(runId); }
  }, [domain]);

  useEffect(() => {
    const on = (e: Event) => {
      const d = (e as CustomEvent<{ runId: string; domain: string }>).detail;
      if (d?.domain === domain) follow(d.runId);
    };
    window.addEventListener(STUDIO_RUN_EVENT, on);
    return () => window.removeEventListener(STUDIO_RUN_EVENT, on);
  }, [domain, follow]);

  return {
    run, definition, events, loading, offline, busy, error,
    clearError: () => setError(""),
    start, restart, resume, setMode, setNodeStop, recover, rollback, cancel, dismiss, follow,
  };
}
