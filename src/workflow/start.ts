import { workflowApi, type StartInput } from "./api";
import type { WorkflowPolicy } from "./types";

export const STUDIO_RUN_EVENT = "assetstudio:workflow-started";

/**
 * A studio's make button starts a run here. The workflow surface of that studio follows it through the event, so the
 * studio does not have to hold the run itself. Throws the daemon's message when the input is refused. A `policy` stands
 * for this run in place of the approval settings.
 */
export async function startStudioRun(workflow: string, input: StartInput, title?: string, follow = true, policy?: Partial<WorkflowPolicy>) {
  const run = await workflowApi.start(workflow, input, { ...(title ? { title } : {}), ...(policy ? { policy } : {}) });
  if (follow) window.dispatchEvent(new CustomEvent(STUDIO_RUN_EVENT, { detail: { runId: run.id, domain: run.domain } }));
  return run;
}
