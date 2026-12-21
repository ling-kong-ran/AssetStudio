import { t } from "../../i18n";
import type { EditOp, EditStroke } from "../types";
import { paramsOf, stateOf, type PartState } from "./geometry";
import { uid } from "./history";
import type { LayerStep } from "./viewer";

export const live = (op: EditOp) => op.enabled && op.status === "ok";

/** Part transforms of the enabled records, by part name. */
export function partStates(ops: EditOp[]): Map<string, PartState> {
  const out = new Map<string, PartState>();
  for (const op of ops) if (op.tool === "part" && live(op) && op.target.part) out.set(op.target.part, stateOf(op.params));
  return out;
}

/** What a layer must show for these records: a signature to compare, and the steps to redraw it from scratch. */
export function layerPlan(ops: EditOp[], images: Map<string, CanvasImageSource>): Map<string, { sig: string; steps: LayerStep[] }> {
  const out = new Map<string, { sig: string; steps: LayerStep[] }>();
  for (const op of ops) {
    if (op.tool !== "texture" || !live(op) || !op.target.material) continue;
    const slot = out.get(op.target.material) ?? { sig: "", steps: [] };
    const img = images.get(op.id);
    slot.sig += `${op.id}:${op.layerPath ?? ""}${img ? "+" : ""}:${op.strokes.length}|`;
    if (op.layerPath && img) slot.steps.push({ image: img });
    for (const stroke of op.strokes) slot.steps.push({ stroke });
    out.set(op.target.material, slot);
  }
  return out;
}

export const blank = (tool: EditOp["tool"], label: string, target: EditOp["target"], params: EditOp["params"] = {}): EditOp => ({
  id: uid(), tool, by: "user", enabled: true, label, target, params, strokes: [], layerPath: null, status: "ok",
});

export function withPart(ops: EditOp[], part: string, state: PartState, label: string): EditOp[] {
  const params = paramsOf(state);
  const at = ops.findIndex((o) => o.tool === "part" && o.target.part === part);
  if (Object.keys(params).length === 0) return at < 0 ? ops : ops.filter((_, i) => i !== at);
  if (at < 0) return [...ops, blank("part", label, { part }, params)];
  return ops.map((o, i) => (i === at ? { ...o, enabled: true, status: "ok" as const, params } : o));
}

export function withStroke(ops: EditOp[], material: string, stroke: EditStroke): EditOp[] {
  // Records stack in order: a stroke joins the top one only, or it would land under a later layer.
  const at = ops.map((o) => o.tool === "texture" && o.target.material === material).lastIndexOf(true);
  const top = ops[at];
  if (!top || top.layerPath || top.by !== "user" || !live(top)) return [...ops, { ...blank("texture", t("手绘 · {name}", { name: material }), { material, slot: "baseColor" }), strokes: [stroke] }];
  return ops.map((o, i) => (i === at ? { ...o, strokes: [...o.strokes, stroke] } : o));
}

export function withLayer(ops: EditOp[], material: string, layerPath: string): EditOp[] {
  return [...ops, { ...blank("texture", t("外部修改 · {name}", { name: material }), { material, slot: "baseColor" }), layerPath }];
}

export function withJoint(ops: EditOp[], part: string, params: EditOp["params"], label: string): EditOp[] {
  const at = ops.findIndex((o) => o.tool === "joint" && o.target.part === part);
  if (at < 0) return [...ops, blank("joint", label, { part }, params)];
  return ops.map((o, i) => (i === at ? { ...o, enabled: true, status: "ok" as const, params } : o));
}

export function withShape(ops: EditOp[], part: string, target: EditOp["target"], params: EditOp["params"], label: string): EditOp[] {
  // An edge is changed once; a region is a new mark every time.
  const at = params.mode === "edge" ? ops.findIndex((o) => o.tool === "shape" && o.target.part === part && o.params.mode === "edge" && o.params.edge === params.edge) : -1;
  if (at < 0) return [...ops, blank("shape", label, target, params)];
  return ops.map((o, i) => (i === at ? { ...o, enabled: true, status: "ok" as const, params } : o));
}

export function withBend(ops: EditOp[], joint: string, params: EditOp["params"], label: string): EditOp[] {
  const at = ops.findIndex((o) => o.tool === "bend" && o.target.joint === joint);
  if (at < 0) return [...ops, blank("bend", label, { joint }, params)];
  return ops.map((o, i) => (i === at ? { ...o, enabled: true, status: "ok" as const, params } : o));
}

export const same = (a: EditOp[], b: EditOp[]) => JSON.stringify(a) === JSON.stringify(b);
