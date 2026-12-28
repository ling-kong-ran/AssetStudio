import { apiBytes, apiJson, nativeStudio, post, type ProviderSessionStatus } from "../coreApi";
import { t } from "../i18n";
import type {
  ChannelSettings,
  ModelSite,
  PaidWorkflows,
  NodeOutput,
  ResumeDecision,
  RunScreenings,
  RunTiming,
  RunUse,
  SaidBack,
  WorkflowDefaults,
  WorkflowDefinition,
  WorkflowDomain,
  WorkflowEvent,
  WorkflowPolicy,
  WorkflowRunDetail,
  WorkflowRunSummary,
} from "./types";

// A start may follow a click before its defaults request has completed. Wait for the same
// workflow's outstanding saves, including saves queued by another view of its plan.
const saving = new Map<string, Promise<void>>();
export function savePlanChange(workflow: string, update: () => Promise<void>) {
  const pending = (saving.get(workflow) ?? Promise.resolve()).then(update, update).finally(() => {
    if (saving.get(workflow) === pending) saving.delete(workflow);
  });
  saving.set(workflow, pending);
  return pending;
}

// Run ids contain ":" (child runs are "<parent>:<graph>:<key>"), so every id goes through this.
const seg = encodeURIComponent;
const put = (body: unknown): RequestInit => ({ method: "PUT", body: JSON.stringify(body) });
const del: RequestInit = { method: "DELETE" };

/** What a run is started with. Each workshop's workflow names the fields it takes and refuses others. */
export interface StartInput {
  prompt?: string;
  /** Model workshop only. */
  imageBase64?: string | null;
  attachments?: unknown[];
  budget?: unknown;
  platform?: string;
  [key: string]: unknown;
}

export interface EventsPage { events: WorkflowEvent[]; lastSeq: number }

export interface ChannelsSave {
  desktop?: { enabled: boolean; delaySeconds: number };
  /** An absent secret keeps the stored one, an empty string clears it. */
  webhook?: { enabled: boolean; url: string; secret?: string; includePaths: boolean };
}

export type TestableChannel = "desktop_os" | "webhook";

export const workflowApi = {
  definitions: () => apiJson<{ definitions: WorkflowDefinition[] }>("/workflow/definitions").then((r) => r.definitions),
  /** One workflow by its id. Of a paid one it is what its public part says. */
  definition: (id: string) => apiJson<{ definition: WorkflowDefinition }>("/workflow/definitions/" + seg(id)).then((r) => r.definition),
  paid: (refresh = false) => apiJson<PaidWorkflows>("/production/presets?family=workflow" + (refresh ? "&refresh=true" : "")),
  defaults: () => apiJson<{ defaults: WorkflowDefaults }>("/workflow/defaults").then((r) => r.defaults),
  saveDefaults: (body: Partial<WorkflowDefaults>) =>
    apiJson<{ defaults: WorkflowDefaults }>("/workflow/defaults", put(body)).then((r) => r.defaults),
  channels: () => apiJson<{ channels: ChannelSettings }>("/workflow/channels").then((r) => r.channels),
  saveChannels: (body: ChannelsSave) =>
    apiJson<{ channels: ChannelSettings }>("/workflow/channels", put(body)).then((r) => r.channels),
  modelSites: () => apiJson<{ providers: ModelSite[] }>("/workflow/providers").then((r) => r.providers),
  /** Asks the desktop app to look at the website's page; free, nothing is clicked there. */
  checkModelSite: (id: ModelSite["id"]) =>
    apiJson<{ providers: ModelSite[] }>("/workflow/providers/" + seg(id) + "/check", post({})).then((r) => r.providers),
  testChannel: (channel: TestableChannel) =>
    apiJson<{ ok?: boolean }>("/workflow/channels/" + seg(channel) + "/test", post({})),

  runs: (domain: WorkflowDomain, limit = 12) =>
    apiJson<{ runs: WorkflowRunSummary[] }>("/workflow/runs?domain=" + seg(domain) + "&limit=" + limit).then((r) => r.runs),
  /** Runs of every workshop in the open project, newest first. */
  allRuns: (limit = 40) =>
    apiJson<{ runs: WorkflowRunSummary[] }>("/workflow/runs?limit=" + limit).then((r) => r.runs),
  timing: (id: string) => apiJson<RunTiming>("/workflow/runs/" + seg(id) + "/timing"),
  screenings: (id: string) => apiJson<RunScreenings>("/workflow/runs/" + seg(id) + "/screenings"),
  run: (id: string) => apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id)).then((r) => r.run),
  /** What the given steps produced, over the run and its parts. */
  outputs: (id: string, nodes: string[]) =>
    apiJson<{ outputs: Record<string, NodeOutput> }>("/workflow/runs/" + seg(id) + "/outputs?nodes=" + nodes.map(encodeURIComponent).join(",")).then((r) => r.outputs),
  start: async (workflow: string, input: StartInput, extra: { title?: string; policy?: Partial<WorkflowPolicy> } = {}) => {
    while (saving.has(workflow)) await saving.get(workflow);
    return (await apiJson<{ run: WorkflowRunDetail }>("/workflow/runs", post({ workflow, input, ...extra }))).run;
  },
  /** A new run of what a run was started with. Of a paid workflow it is a new use, for the price the person agreed to. */
  again: (id: string, expectedCredits?: number) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/again", post(expectedCredits === undefined ? {} : { input: { expectedCredits } })).then((r) => r.run),
  /** What a paid run has cost, and whether the credits can still come back. */
  use: (id: string) => apiJson<RunUse>("/workflow/packages/runs/" + seg(id) + "/use"),
  /** Ends a paid run for good and brings its credits back. Refused once our server has worked out a step. */
  end: (id: string) => apiJson<RunUse>("/workflow/packages/runs/" + seg(id) + "/end", post({})),
  resume: (id: string, decision: ResumeDecision) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/resume", post(decision)).then((r) => r.run),
  setPolicy: (id: string, policy: WorkflowPolicy) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/policy", put(policy)).then((r) => r.run),
  recover: (id: string) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/recover", post({})).then((r) => r.run),
  /** `said`: what should be different this time. A workflow whose steps do not read that refuses it. */
  rollback: (id: string, target: { nodeId?: string; checkpointId?: string; said?: SaidBack }) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/rollback", post(target)).then((r) => r.run),
  cancel: (id: string) =>
    apiJson<{ run: WorkflowRunDetail }>("/workflow/runs/" + seg(id) + "/cancel", post({})).then((r) => r.run),
  remove: (id: string) => apiJson<{ ok: boolean }>("/workflow/runs/" + seg(id), del),

  /** One long poll: answers as soon as there is an event after `after`, or empty after `wait` seconds. */
  events: (id: string, after: number, wait: number, signal?: AbortSignal) =>
    apiJson<EventsPage>(
      "/workflow/runs/" + seg(id) + "/events?after=" + after + "&wait=" + wait,
      { headers: { Accept: "application/json" }, signal },
    ),

  presence: (focused: boolean) => apiJson<{ ok?: boolean }>("/workflow/presence", post({ focused })),
};

/** The daemon hands out image paths relative to its API; the authorised request loads them. */
export function loadWorkflowFile(path: string, signal?: AbortSignal): Promise<ArrayBuffer> {
  return apiBytes(path, {signal});
}

/** Forgets the sign-in at a website on this computer, and lets the workflows find out. Only the desktop app has one to forget. */
export async function clearSiteLogin(site: ModelSite["id"]): Promise<ProviderSessionStatus> {
  const clear = nativeStudio()?.clearProviderSession;
  if (!clear) throw new Error(t("只在桌面版可用"));
  const status = await clear(site);
  await workflowApi.checkModelSite(site);
  return status;
}

/** In the desktop shell the main process reports the window focus; a browser tab has to do it itself. */
export function presenceIsOurs(): boolean {
  return !nativeStudio();
}
