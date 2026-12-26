import { useCallback, useEffect, useRef, useState } from "react";
import { messageOf } from "../useProduction";
import { workflowApi } from "./api";
import type { RunUse, WorkflowRunDetail } from "./types";

/** The balance as it was heard of last: when a run changes it, everything that shows it reads it again. */
let balance: number | null = null;
function hear(use: RunUse) {
  if (use.state === "unpaid" || use.credits === balance) return;
  balance = use.credits;
  window.dispatchEvent(new CustomEvent("studio-presets-changed"));
}

export interface UseOfRun {
  /** What the followed run has cost and whether that can come back. Null of a free one, and while it is not known. */
  use: RunUse | null;
  /** Its result was exported, which ends the making: nothing of it is done again. */
  exported: boolean;
  useError: string;
  readUse: () => void;
  /** Ends the run for good; its credits come back. Throws when they do not, and then the run is as it was. */
  refund: () => Promise<void>;
}

/** The use a paid run is. Read when the run is opened, when its first step, one that our server works out or one
 *  that lets the result out begins or ends, when the daemon says that it was exported, and when the run is over; never by the clock. `reread` reads the run again. */
export function useRunUse(run: WorkflowRunDetail | null, reread: () => void): UseOfRun {
  const id = run?.paid ? run.id : null;
  const [known, setKnown] = useState<{ id: string | null; use: RunUse | null; error: string }>({ id: null, use: null, error: "" });
  const asked = useRef(0);
  const latest = useRef(reread);
  latest.current = reread;

  const settle = useCallback((run: string, use: RunUse) => {
    asked.current += 1; // an answer still on its way is older
    setKnown({ id: run, use, error: "" });
    hear(use);
    if (use.state === "refunded") latest.current();
  }, []);
  const readUse = useCallback(() => {
    if (!id) return;
    const mine = ++asked.current;
    void workflowApi.use(id).then(
      (use) => { if (mine === asked.current) settle(id, use); },
      (err) => { if (mine === asked.current) setKnown((now) => ({ id, use: now.id === id ? now.use : null, error: messageOf(err) })); });
  }, [id, settle]);
  const moments = run && id ? [run.nodes.some((n) => n.status !== "pending"), ...run.nodes.filter((n) => n.exports || run.refundUntil.includes(n.id)).map((n) => n.status),
    run.status === "completed" || run.status === "failed" || run.status === "cancelled", run.ended, run.closed].join() : "";
  useEffect(readUse, [readUse, moments]);
  useEffect(() => () => { asked.current += 1; }, []);

  const refund = useCallback(async () => {
    if (!id) return;
    try { settle(id, await workflowApi.end(id)); }
    catch (err) { readUse(); throw err; }
  }, [id, settle, readUse]);

  const mine = known.id === id && id !== null;
  return { use: mine ? known.use : null, exported: !!run?.paid && (run.closed || (mine && !!known.use && known.use.state !== "unpaid" && known.use.exportedAt !== null)), useError: mine ? known.error : "", readUse, refund };
}
