// Shapes of the /workflow API. The daemon side is core_daemon/workflow/types.py and api.py.
import type { ProviderId } from "../coreApi";
import type { PresetEntry } from "../presets";

export type WorkflowDomain = "model_3d" | "vfx" | "motion" | "sfx" | "ui" | "scene";
/** What a run does: make something new, change what is marked, or deliver what exists. */
export type RunKind = "new" | "change" | "deliver";
export type RunStatus =
  | "queued" | "running" | "waiting_human" | "waiting_children" | "interrupted" | "completed" | "failed" | "cancelled";
/** A model website. The workflow uses the ones the user is signed in to; `loggedIn` is null when nobody looked yet. */
export interface ModelSite { id: ProviderId; label: string; desktopOnline: boolean; loggedIn: boolean | null; resting: boolean }

export type InterruptKind = "form_confirm" | "gallery_review" | "viewport_review" | "audio_review" | "manual_action";
export type PolicyMode = "auto" | "key" | "every" | "custom";
export type DecisionAction = "approve" | "revise" | "replan" | "fallback" | "review" | "retain" | "abort";
export type NodeStatus = "skipped" | "pending" | "running" | "waiting" | "done" | "failed";

export interface InterruptOption {
  action: DecisionAction;
  label: string;
  style?: "primary" | "secondary" | "danger";
  requiresNote?: boolean;
  /** The step cannot follow words with this answer and refuses them. */
  refusesNote?: boolean;
}

export interface InterruptItem {
  id: string;
  label: string;
  /** Path on the daemon, loaded with the app's authorised request. */
  imageUrl?: string;
  /** The part of a reference that this item was made after: shown beside it. */
  referenceUrl?: string;
  status?: "pending" | "warning" | "error";
  meta?: Record<string, unknown>;
  editableFields?: Record<string, unknown>;
}

export interface InterruptRequest {
  interruptId: string;
  runId: string;
  domain: WorkflowDomain;
  nodeId: string;
  kind: InterruptKind;
  title: string;
  summary: string;
  /** Why the last answer could not be used, when the question is open again because of it. */
  problem?: string;
  items: InterruptItem[];
  assetId: string | null;
  options: InterruptOption[];
  createdAt: number;
  expiresAt: number | null;
  personOnly?: boolean;
  data?: Record<string, unknown>;
}

export interface ResumeDecision {
  interruptId: string;
  action: DecisionAction;
  note?: string;
  itemDecisions?: Record<string, { accept: boolean; note?: string; backend?: string; /** The one that is chosen, where one is to be picked. */ pick?: boolean }>;
  selectedParts?: string[];
  /** Data URLs; the daemon stores them in the run's folder and hands paths to the graph. */
  viewportSnips?: string[];
  formValues?: Record<string, unknown>;
}

export interface WorkflowPolicy {
  mode: PolicyMode;
  imageSource?: "global" | "agent";
  stops: Record<string, boolean>;
  spendCap: { tokens?: number };
}

export interface Doubt {
  componentId?: string | null;
  anchor?: Record<string, unknown> | null;
  what: string;
  tried: number;
  tool: string;
  nodeId: string;
}

export interface WorkflowStage {
  id: string; label: string; rerunNodeId?: string | null; seconds?: number;
  previousSeconds?: number; reused?: boolean;
}

/** What is said on the way back to a step: what is to change, and which entries of its result are meant. */
export type Heard = "note" | "items";
export interface SaidBack { note?: string; items?: { key: string; note?: string }[] }

export interface WorkflowNode {
  id: string;
  label: string;
  stage: string;
  by: "ai" | "program" | "paid" | "person";
  /** The kinds of run the step is part of; empty: only in a run that gets there. */
  when: RunKind[];
  saves: string;
  redo: string;
  /** Whether the run stops after this node under its current policy. */
  stops: boolean;
  canReview?: boolean;
  status: NodeStatus;
  startedAt: number | null;
  seconds: number | null;
  /** How often the node has run, over all components. */
  times: number;
  /** Component nodes: how many components are through, out of how many. */
  progress: { done: number; total: number; unit?: "component" } | null;
  /** What it takes from a person who sends the run back to it. */
  hears: Heard[];
  /** It lets something of the result out, itself or in a run it starts; that ends the making of a paid run. */
  exports: boolean;
  /** The entries of its last result that can be named on the way back to it. */
  entries: Array<{ key: string; title: string }>;
  /** The run can go back to it now. Of a step of the parts, each part says so itself. */
  canRedo?: boolean;
}

/** A step of one part. */
export interface PartStep { id: string; label: string; status: NodeStatus; canRedo: boolean }

export interface RunChannel {
  id: string; model: string; transport: string; formats: string[]; identity: string;
}

export interface WorkflowRunSummary {
  selection?: {
    cli?: string; model?: string; transport?: string; formats?: string[];
    nodeAgents?: Record<string, NodeAgentOptions>;
    answers: RunChannel | null; reviews: RunChannel | null;
  } | null;
  workers?: { active: number; limit: number; pending: number; availableGiB: number | null; lowMemory: boolean | null };
  id: string;
  domain: WorkflowDomain;
  /** Which workflow of the workshop made it, and in which version. */
  workflow: string;
  workflowVersion: number;
  /** null when this app does not have the workflow. */
  workflowLabel: string | null;
  /** This app has the workflow in the run's version: the run can go on here. */
  fits: boolean;
  title: string;
  /** The full request for display in the local task list, when a saved title ends partway through it. */
  requestText?: string;
  status: RunStatus;
  currentNode: string | null;
  currentLabel: string | null;
  assetId: string | null;
  error: string | null;
  createdAt: number;
  updatedAt: number;
  mode: PolicyMode;
  /** It is one use of a paid workflow (`RunUse`). */
  paid: boolean;
  /** Ended for good, which is more than stopped: nothing of it goes on any more. */
  ended: boolean;
  recoverable: boolean;
  /** A new run can be started from this one's input. Files or the item to change may still turn out to be gone. */
  restartable: boolean;
  pending: number;
  /** null until the run is done; false = below the acceptance bar ("未达标"). */
  passed: boolean | null;
  /** Explicit approval of this exact deliverable, independent of the automatic checks. */
  userApproved?: boolean;
}

/** A parent announces each wait independently. A later item need not have started a run yet. */
export interface WorkPlan {
  parentId: string;
  items: Array<{
    key: string;
    after: string[];
    state: "accepted" | "rejected" | "dispatched" | "waiting";
    runId: string | null;
  }>;
}

export interface WorkflowChild {
  id: string;
  graph: string;
  componentId: string | null;
  title: string;
  status: RunStatus;
  currentNode: string | null;
  currentLabel: string | null;
  error: string | null;
  updatedAt: number;
  /** Active duration of this child's completed steps on the selected branch. */
  stepSeconds?: number | null;
  /** Start of the current step attempt, excluding time waiting for another worker or a person. */
  activeStepAt?: number | null;
  /** It was stopped, and its step has not ended yet. */
  stopping: boolean;
  /** It stopped or failed, and can go on by itself now. */
  recoverable: boolean;
  steps: PartStep[];
  /** Picture the child made (a part's four-view sheet), as a path in the run's folder. */
  preview?: string | null;
  /** Until then: the part's crop of the concept, as its own file or the concept plus a crop box (0..1, x0 y0 x1 y1). */
  hint?: { src: string; box: number[] | null } | null;
}

export interface ProgressPicture {
  seq: number;
  runId: string;
  src: string;
  label: string;
}

export interface ReviewClip { src: string; count: number; fps: number; version: number }

export interface Screening {
  subject: string;
  assessment: { decision?: string; start?: number; end?: number; note?: string; correction?: string };
  comparison: string;
  items: InterruptItem[];
  data: { clip: ReviewClip; previousClip: ReviewClip | null; frames: number[]; frameNotes: import("./review").FrameNote[];
    frameTargets?: {id: string; label: string}[] };
}

export interface RunScreenings {
  groups: Array<{ id: string; node: string; title: string; component: string | null; current: number | null; versions: Screening[]; canTrial?: boolean }>;
  warnings: string[];
}

export interface WorkflowRunDetail extends WorkflowRunSummary {
  loops?: Array<{ graph: string; from: string; to: string; fromLabel: string; toLabel: string; count: number }>;
  hasScreenings?: boolean;
  progressPictures?: ProgressPicture[];
  /** Why this run cannot go on in this app, null when it can. */
  unfit: string | null;
  /** It was stopped, and a step of it or of a part has not ended yet. */
  stopping: boolean;
  /** It has a model that hand touch-ups can be built into. */
  touchUp: boolean;
  /** What it has handed over as files: the ones of the folder, and the archive of them all. */
  deliveries: Delivery[];
  /** The making is over, as after the export of a paid run: what was done is not done again, what is left is still carried out. */
  closed: boolean;
  /** Of a paid run: ended before one of these steps starts, its credits come back. */
  refundUntil: string[];
  input: Record<string, unknown>;
  /** The picture the run started from (concept, reference), as a path in the run's folder. */
  inputPicture?: string | null;
  stages: WorkflowStage[];
  nodes: WorkflowNode[];
  children: WorkflowChild[];
  workPlans?: WorkPlan[];
  /** Shared workflow worker pool, independent of the legacy component builder. */
  workerCapacity?: number;
  interrupts: InterruptRequest[];
  history: Array<{ checkpointId: string; nodeId: string; at: number }>;
  doubts: Doubt[];
  spent: Record<string, number>;
  policy: WorkflowPolicy;
  digest: Record<string, unknown> | null;
  /** Highest event number so far: start reading events after it. */
  lastSeq: number;
}

export interface WorkflowEvent {
  seq: number;
  runId: string;
  rootRunId: string;
  nodeId: string | null;
  kind:
    | "run_status" | "node_start" | "node_done" | "node_error" | "log" | "tool" | "interrupt" | "interrupt_resolved"
    | "child" | "policy" | "rollback" | "doubt" | "spend" | "activity";
  payload: Record<string, unknown>;
  ts: number;
}

export type TimedOperation = "agent" | "channel" | "tool" | "renderQueue" | "render" | "blender" | "retry" | "backoff";
export interface RunTiming {
  sinceRollback?: Omit<RunTiming, "sinceRollback">;
  elapsed: number;
  peakWorkers: number;
  peakSessions: number;
  seconds: Record<"running" | "queued" | "waiting_human" | "other" | "parallel" | "parallelSessions", number>;
  sessionsAlone: number | null;
  activities: Partial<Record<TimedOperation, { seconds: number; count: number; failed: number }>>;
  steps?: Array<{ workflow: string; graph: string; node: string; label: string; done: number; agent: number; channel: number }>;
  unmatched: number;
}

export interface WorkflowDefinition {
  id: string;
  version: number;
  domain: WorkflowDomain;
  label: string;
  summary: string;
  stages: WorkflowStage[];
  nodes: Array<Pick<WorkflowNode, "id" | "label" | "stage" | "by" | "when" | "saves" | "redo" | "hears" | "exports"> & {
    /** Whether the step has something to look at, so a run can stop after it. */
    canReview: boolean;
    returnsTo: string[]; nextNodes?: string[];
    /** The skills the step gives its agent or model: "skill", "skill/chapter" or "skill/chapter#section". */
    skills: string[];
  }>;
  keyStops: string[];
  everyStops: string[];
}

/** A text for a person in several languages. */
export type Said = Record<string, string>;

/** A field of the start form as a package declares it (core_daemon/workflow/package/forms.py). */
export interface DeclaredField {
  /** With "null" beside it the field may be left empty. */
  type: string | string[];
  format?: string;
  enum?: Array<string | number>;
  items?: DeclaredField;
  minLength?: number; maxLength?: number;
  minimum?: number; maximum?: number;
  minItems?: number; maxItems?: number;
  label: Said;
  /** What the choices are called. Numbers speak for themselves. */
  names?: Record<string, Said>;
  /** Where the page puts it: the large text box, the pictures beside it, or the line over the box, which holds what is
   *  marked in the workshop. */
  box?: "text" | "pictures" | "mark";
  /** What it has when it is left out. Without one it has to be filled in. */
  default?: unknown;
}

/** The public part of a paid workflow (core_daemon/workflow/package/front.py), as far as the page uses it. */
export interface PackageFront {
  /** The field that is the text box of the workshop. */
  promptField: string | null;
  /** The computers it has programs for; empty when it runs on every one. */
  platforms: string[];
  /** What its scripts may use beside the plain language. */
  modules: string[];
  input: Record<string, DeclaredField>;
  graphs: Record<string, { steps: Array<{ id: string; label: Said; when?: RunKind[] }> }>;
  cloud: {
    /** Ended before one of these starts, a run costs nothing. */
    first: string[];
    /** `values`: for each value that is sent where it comes from, "input.<field>" or the id of a step. */
    steps: Record<string, { sends: Said; values: Record<string, string[]> }>;
  };
  /** What has to be set up, by the choices of the form: groups of which any one will do. */
  needs: Array<{ when: Record<string, unknown>; needs: string[][] }>;
}

/** A paid workflow as the catalogue describes it: enough to offer it, nothing of how it works. One start is one use. */
export interface PaidWorkflow extends PresetEntry {
  domain: WorkflowDomain;
  version: number;
  versionId: string;
  description: string;
  price: number;
  /** "per_use" when it can be started, else what is missing: an account, or a running subscription. */
  access: "per_use" | "plan" | "login";
  front: PackageFront;
}

/** One use of a paid workflow, as our server has it. Only the state is there while nothing was paid. */
export type RunUse = { state: "unpaid" } | {
  state: "paid" | "computing" | "used" | "refunded";
  price: number;
  /** The balance of the account. */
  credits: number;
  /** When it ends by itself if nothing happens, in seconds; null when it is over. */
  closesAt: number | null;
  /** When the result was first exported, in seconds: from then on no step is done again, and nothing comes back by itself. Null before. */
  exportedAt: number | null;
};

/** Empty where this app has no paid workflows. `skipped`: how many the catalogue has that this app cannot read. */
export interface PaidWorkflows { presets: PaidWorkflow[]; skipped: number }

export interface NodeAgentOptions { model?: string; effort?: string }

export interface WorkflowDefaults {
  mode: Exclude<PolicyMode, "custom">;
  spendCap: WorkflowPolicy["spendCap"];
  /** Per workflow id; null or absent follows `mode`. */
  workflows: Record<string, PolicyMode | null>;
  /** The steps to stop at of each workflow set to "custom". */
  stops: Record<string, Record<string, boolean>>;
  /** Workflow, node and CLI. A null leaf clears only this CLI on this node. */
  nodeAgents?: Record<string, Record<string, Record<string, NodeAgentOptions | null>>>;
}

export interface ChannelSettings {
  desktop: { enabled: boolean; delaySeconds: number; available: boolean };
  webhook: { enabled: boolean; url: string; secretMasked: string | null; includePaths: boolean };
}

export type EditTool = "part" | "texture" | "joint" | "shape" | "bend";

export interface EditStrokePoint {
  /** Position on the colour map in glTF convention (v runs down the image). */
  uv: [number, number];
  pos: [number, number, number];
  normal: [number, number, number];
  uvPerMetre: number;
}

export interface EditStroke {
  tool: "brush" | "eraser" | "clone";
  color: [number, number, number];
  /** Metres on the surface. */
  size: number;
  hardness: number;
  opacity: number;
  cloneOffsetUv?: [number, number];
  points: EditStrokePoint[];
}

export interface EditParams {
  translate?: [number, number, number];
  rotate?: [number, number, number, number];
  scale?: [number, number, number];
  mirrorCopy?: boolean;
  type?: string;
  axis?: [number, number, number];
  origin?: [number, number, number];
  range?: [number, number];
  parent?: string | null;
  mode?: "inflate" | "deflate" | "smooth" | "thicken" | "thin" | "edge";
  /** Shape: -1..1. Bend: 0..1. */
  amount?: number;
  edge?: string;
  style?: "sharp" | "bevel" | "round";
  fix?: string;
  mirror?: boolean;
}

/** One hand edit. The model is never changed: the shown result is the original plus the enabled records, in order. */
export interface EditOp {
  id: string;
  tool: EditTool;
  by: "user" | "agent";
  enabled: boolean;
  label: string;
  target: { part?: string; material?: string; slot?: string; region?: { center: [number, number, number]; radius: number }; joint?: string };
  params: EditParams;
  strokes: EditStroke[];
  layerPath: string | null;
  status: "ok" | "reconfirm";
}

export interface EditsState {
  edits: EditOp[];
  rerunFrom: string | null;
  /** Some records are already baked into the run's model, so removing them is a change too. */
  applied?: boolean;
  /** The model without those records is served by the run; the records are drawn on top of it. */
  baseModel?: boolean;
}

export interface SoftEdge {
  id: string;
  part: string;
  center: [number, number, number];
  points: Array<[number, number, number]>;
  recommended: "sharp" | "bevel" | "round";
}

export interface BendJoint {
  joint: string;
  flagged: boolean;
  worst: number;
  worstAngle: number;
  limit: number;
}

export interface BendFix {
  id: string;
  label: string;
  stretch: number;
  recommended: boolean;
  previewDataUrl: string;
}

export interface OutputFile { src: string | null; name: string; kind: "picture" | "model" | "sound" | "video" | "table" | "file"; key: string }

/** The files a step has handed over. `archive` is a path the run's file route serves, null when it is gone. */
export interface Delivery { name: string; archive: string | null; files: Array<Omit<OutputFile, "key">> }

/** What a step wrote the last time it finished, for the run or one of its parts. */
export interface NodeOutputItem {
  runId: string;
  evaluation?: {
    round: number;
    passed: boolean;
    technical: number;
    revision?: string;
    axes: Array<{name: string; score: number; max?: number; evidence: string}>;
  };
  title: string;
  status: RunStatus;
  componentId: string | null;
  at: number;
  /** How often the step finished on this run (reworks count). */
  times: number;
  /** The files the output points at; `src` is a path in the run's folder (null: kept elsewhere, never of a picture). */
  files: OutputFile[];
  /** The state keys the step changed, cut down for reading. */
  values: Record<string, unknown>;
}

export interface NodeOutput { nodeId: string; label: string; items: NodeOutputItem[] }
