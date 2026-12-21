import type { WorkflowDomain } from "./types";

export interface WorkflowOpenDetail {
  runId: string;
  domain: WorkflowDomain;
  nodeId?: string;
  interruptId?: string;
}

const EVENT = "studio-workflow-open";
let pending: WorkflowOpenDetail | null = null;

/**
 * Ask the workshop of `domain` to show a run (a clicked notification, a link). The workshop may not be mounted yet,
 * so the request also waits for the next workshop that asks.
 */
export function requestWorkflowOpen(detail: WorkflowOpenDetail): void {
  pending = detail;
  window.dispatchEvent(new CustomEvent<WorkflowOpenDetail>(EVENT, { detail }));
}

export function consumePendingOpen(domain: WorkflowDomain): WorkflowOpenDetail | null {
  if (pending?.domain !== domain) return null;
  const found = pending;
  pending = null;
  return found;
}

export function onWorkflowOpenRequest(fn: (detail: WorkflowOpenDetail) => void): () => void {
  const handler = (e: Event) => {
    const detail = (e as CustomEvent<WorkflowOpenDetail>).detail;
    if (!detail) return;
    if (pending?.runId === detail.runId) pending = null;
    fn(detail);
  };
  window.addEventListener(EVENT, handler);
  return () => window.removeEventListener(EVENT, handler);
}

type OpenListener = (fn: (detail: WorkflowOpenDetail) => void) => () => void;

/** The desktop shell reports a clicked system notification here; undefined in a browser. */
export function nativeWorkflowOpen(): OpenListener | undefined {
  const native = (window as Window & { assetStudio?: { onWorkflowOpen?: OpenListener } }).assetStudio;
  return native?.onWorkflowOpen?.bind(native);
}
