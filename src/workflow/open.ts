import type { WorkflowDomain } from "./types";

/**
 * Something asked of the workshop of `domain` from elsewhere in the app. That workshop may not be mounted yet, so what is
 * asked also waits for it.
 */
function requests<T extends { domain: WorkflowDomain }>() {
  let waiting: T | null = null;
  const workshops = new Set<{ domain: WorkflowDomain; take: (detail: T) => void }>();
  return {
    ask(detail: T): void {
      const here = [...workshops].filter((w) => w.domain === detail.domain);
      waiting = here.length ? null : detail;
      for (const w of here) w.take(detail);
    },
    /** Take what is asked of `domain`: what waits already, and what comes until the returned function is called. */
    listen(domain: WorkflowDomain, take: (detail: T) => void): () => void {
      const own = { domain, take };
      workshops.add(own);
      if (waiting?.domain === domain) {
        const detail = waiting;
        waiting = null;
        take(detail);
      }
      return () => { workshops.delete(own); };
    },
  };
}

export interface WorkflowOpenDetail {
  runId: string;
  domain: WorkflowDomain;
  nodeId?: string;
  interruptId?: string;
}

const runs = requests<WorkflowOpenDetail>();
/** Ask a workshop to show a run (a clicked notification, a link, a line of the task list). */
export const requestWorkflowOpen = runs.ask;
export const onWorkflowOpenRequest = runs.listen;

const charts = requests<{ domain: WorkflowDomain; workflow?: string }>();
/** Ask a workshop for its flow chart, on one of its workflows when `workflow` names it. */
export const requestWorkflowChart = charts.ask;
export const onWorkflowChartRequest = charts.listen;

type OpenListener = (fn: (detail: WorkflowOpenDetail) => void) => () => void;

/** The desktop shell reports a clicked system notification here; undefined in a browser. */
export function nativeWorkflowOpen(): OpenListener | undefined {
  const native = (window as Window & { assetStudio?: { onWorkflowOpen?: OpenListener } }).assetStudio;
  return native?.onWorkflowOpen?.bind(native);
}
