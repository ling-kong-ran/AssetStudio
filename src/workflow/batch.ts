import type { WorkflowDomain, WorkflowRunSummary } from "./types";

// Only runs submitted together by this tab are followed as a batch. The
// daemon's project-scoped list remains the authority for visibility and state.
const key = (domain: WorkflowDomain) => "asset-studio.workflow.batch." + domain;

export function batchIds(domain: WorkflowDomain): string[] {
  try {
    const value: unknown = JSON.parse(sessionStorage.getItem(key(domain)) ?? "[]");
    if (Array.isArray(value) && value.length <= 150 && value.every(id => typeof id === "string")) return value;
  } catch { /* optional in private windows */ }
  return [];
}

export function stopFollowingBatch(domain: WorkflowDomain) {
  try { sessionStorage.removeItem(key(domain)); } catch { /* private mode */ }
}

export function rememberSubmission(domain: WorkflowDomain, id: string, first: string | null) {
  const ids = first ? batchIds(domain) : [];
  // Opening a result while the remaining requests are still being submitted
  // pins that result. Subsequent responses must not silently resume tracking.
  if (first && first !== ids[0]) return;
  try { sessionStorage.setItem(key(domain), JSON.stringify([...ids, id])); } catch { /* private mode */ }
}

type Summary = Pick<WorkflowRunSummary, "id" | "status">;
export function nextInBatch<T extends Summary>(ids: readonly string[], runs: readonly T[], exclude?: string): T | undefined {
  const byId = new Map(runs.map(run => [run.id, run]));
  // Keep submission order inside each group. Surface a required decision
  // before following runnable tasks. Never wait on a failed sibling.
  for (const state of ["waiting_human", "interrupted", "running", "waiting_children", "queued"]) {
    for (const id of ids) {
      const run = byId.get(id);
      if (id !== exclude && run?.status === state) return run;
    }
  }
}

export function sameBatch(domain: WorkflowDomain, left: string | null, right: string) {
  if (!left) return false;
  const ids = batchIds(domain);
  return ids.includes(left) && ids.includes(right);
}
