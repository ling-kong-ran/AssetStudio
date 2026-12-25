// Shapes of the /workflow API. The daemon side is core_daemon/workflow/types.py and api.py.
import type { ProviderId } from "../coreApi";
import type { PresetEntry } from "../presets";

export type WorkflowDomain = "model_3d" | "vfx" | "motion" | "sfx" | "ui" | "scene";
/** How a workflow is started: from the workshop's text box for something new ("prompt") or to change the item attached
 *  to it ("edit"), from a form of its own for something new ("form"), or by a button on something that already exists
 *  ("action"). */
export type WorkflowStarts = "prompt" | "edit" | "form" | "action";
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
}

export interface InterruptItem {
  id: string;
  label: string;
  /** Path on the daemon, loaded with the app's authorised request. */
  imageUrl?: string;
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
  itemDecisions?: Record<string, { accept: boolean; note?: string; backend?: string }>;
  selectedParts?: string[];
  /** Data URLs; the daemon stores them in the run's folder and hands paths to the graph. */
  viewportSnips?: string[];
  formValues?: Record<string, unknown>;
}

export interface WorkflowPolicy {
  mode: PolicyMode;
  stops: Record<string, boolean>;
  maxRework: number;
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

export interface WorkflowStage { id: string; label: string; rerunNodeId?: string | null; seconds?: number }

export interface WorkflowNode {
  id: string;
  label: string;
  stage: string;
  by: "ai" | "program" | "paid" | "person";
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
  progress: { done: number; total: number } | null;
  /** The run can go back to it now. Of a step of the parts, each part says so itself. */
  canRedo?: boolean;
}

/** A step of one part. */
export interface PartStep { id: string; label: string; status: NodeStatus; canRedo: boolean }

export interface WorkflowRunSummary {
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
  status: RunStatus;
  currentNode: string | null;
  currentLabel: string | null;
  assetId: string | null;
  error: string | null;
  createdAt: number;
  updatedAt: number;
  mode: PolicyMode;
  recoverable: boolean;
  /** A new run can be started from this one's input. Files or the item to change may still turn out to be gone. */
  restartable: boolean;
  pending: number;
  /** null until the run is done; false = below the acceptance bar ("未达标"). */
  passed: boolean | null;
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

export interface WorkflowRunDetail extends WorkflowRunSummary {
  /** It was stopped, and a step of it or of a part has not ended yet. */
  stopping: boolean;
  input: Record<string, unknown>;
  /** The picture the run started from (concept, reference), as a path in the run's folder. */
  inputPicture?: string | null;
  stages: WorkflowStage[];
  nodes: WorkflowNode[];
  children: WorkflowChild[];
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
    | "child" | "policy" | "rollback" | "doubt" | "spend";
  payload: Record<string, unknown>;
  ts: number;
}

export interface WorkflowDefinition {
  id: string;
  version: number;
  domain: WorkflowDomain;
  label: string;
  summary: string;
  starts: WorkflowStarts;
  /** The one its workshop uses until the person picks another; at most one per workshop and way of starting. */
  default: boolean;
  stages: WorkflowStage[];
  nodes: Array<Pick<WorkflowNode, "id" | "label" | "stage" | "by" | "saves" | "redo"> & {
    /** Whether the step has something to look at, so a run can stop after it. */
    canReview: boolean;
    returnsTo: string[]; nextNodes?: string[];
    /** The skills the step gives its agent or model: "skill", "skill/chapter" or "skill/chapter#section". */
    skills: string[];
  }>;
  keyStops: string[];
  everyStops: string[];
}

/** A paid workflow as the catalogue describes it: enough to offer it, nothing of how it works. */
export interface PaidWorkflow extends Omit<PresetEntry, "access"> {
  domain: WorkflowDomain;
  starts: WorkflowStarts;
  version: number;
  description: string;
  access: NonNullable<PresetEntry["access"]> | "login";
  /** Whether this app has the steps it is made of, in the version it was made for. */
  fits: "ok" | "client_outdated" | "pack_outdated";
}

/** Empty where this app has no paid workflows. `skipped`: how many the catalogue has that this app cannot read. */
export interface PaidWorkflows { presets: PaidWorkflow[]; skipped: number }

export interface WorkflowDefaults {
  mode: Exclude<PolicyMode, "custom">;
  maxRework: number;
  spendCap: WorkflowPolicy["spendCap"];
  /** Per workflow id; null or absent follows `mode`. */
  workflows: Record<string, PolicyMode | null>;
  /** The steps to stop at of each workflow set to "custom". */
  stops: Record<string, Record<string, boolean>>;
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
