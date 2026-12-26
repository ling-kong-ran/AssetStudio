import { apiBytes, apiJson } from "../../coreApi";
import type { BendFix, BendJoint, EditOp, EditsState, SoftEdge } from "../types";

const enc = encodeURIComponent;

/** Where a touch-up session keeps its records: a workflow run (re-applied after upstream rework) or a library model. */
export type TouchUpTarget = { kind: "run"; runId: string; assetId: string } | { kind: "asset"; assetId: string };

const base = (t: TouchUpTarget) => (t.kind === "run" ? `/workflow/runs/${enc(t.runId)}/edits` : `/assets/${enc(t.assetId)}/edits`);

export interface ApplyResult {
  assetId?: string | null;
  applied?: string[];
  reconfirm?: string[];
  notes?: string[];
}

export const editsApi = {
  load: (t: TouchUpTarget) => apiJson<EditsState>(base(t)),
  save: (t: TouchUpTarget, edits: EditOp[]) =>
    apiJson<EditsState>(base(t), { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ edits }) }),
  apply: (t: TouchUpTarget) => apiJson<ApplyResult>(base(t) + "/apply", { method: "POST" }),
  layer: (dataUrl: string) =>
    apiJson<{ layerPath: string }>("/workflow/edits/layer", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dataUrl }) }),
  /** `picture`: what the person has in view, a PNG data URL. */
  agent: (t: TouchUpTarget, text: string, selection: string[], picture: string) =>
    apiJson<{ ops: EditOp[] }>(base(t) + "/agent", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text, selection, picture }),
    }),
  edges: (t: TouchUpTarget, part: string) => apiJson<{ edges: SoftEdge[] }>(`${base(t)}/inspect/edges?part=${enc(part)}`).then((r) => r.edges),
  bend: (t: TouchUpTarget) => apiJson<{ joints: BendJoint[] }>(`${base(t)}/inspect/bend`).then((r) => r.joints),
  bendFixes: (t: TouchUpTarget, joint: string) =>
    apiJson<{ fixes: BendFix[] }>(`${base(t)}/inspect/bend/fixes`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ joint }) }).then((r) => r.fixes),
  /** The model the records are drawn on: never one that already has them baked in. */
  model: (t: TouchUpTarget, state: EditsState) => apiBytes(state.baseModel ? `${base(t)}/model` : `/assets/${enc(t.assetId)}/file`),
  file: (path: string) => apiBytes(path),
  /** The route that serves a layer `layer()` saved; `layerPath` is a file on the daemon's disk, not a URL. */
  layerUrl: (layerPath: string) => {
    const parts = layerPath.split(/[\\/]/);
    return `/workflow/edits/layers/${enc(parts[parts.length - 2] ?? "")}/${enc(parts[parts.length - 1] ?? "")}`;
  },
};
