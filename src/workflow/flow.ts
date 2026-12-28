import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { messageOf } from "../useProduction";
import { savePlanChange, workflowApi } from "./api";
import { AGAIN_MS, useDefinition, type WorkflowOffer } from "./definitions";
import type { WorkflowController } from "./useWorkflow";
import type { PolicyMode, RunKind, WorkflowDefaults, WorkflowDefinition, WorkflowNode, WorkflowPolicy, WorkflowRunDetail, WorkflowStage } from "./types";

/**
 * What the step bar and the flow chart show, in every workshop: a run, or a workflow as it would run next. Both have the
 * same steps, the same way of saying where to stop and the same controls; only a run has got somewhere.
 */
export interface WorkflowFlow {
  /** Null while it does not run. */
  run: WorkflowRunDetail | null;
  /** Null when this app does not have the workflow a run was made with. */
  definition: WorkflowDefinition | null;
  stages: WorkflowStage[];
  nodes: WorkflowNode[];
  policy: WorkflowPolicy;
  setMode: (mode: Exclude<PolicyMode, "custom">) => Promise<void>;
  setNodeStop: (nodeId: string, stop: boolean) => Promise<void>;
}

/** The followed run of a workshop. */
export function runFlow(wf: WorkflowController): WorkflowFlow | null {
  const { run, definition, setMode, setNodeStop } = wf;
  return run && { run, definition, stages: run.stages, nodes: run.nodes, policy: run.policy, setMode, setNodeStop };
}

/** All steps of a workflow before a run of it, stopping where `policy` says. */
function planNodes(def: WorkflowDefinition, policy: Pick<WorkflowPolicy, "mode" | "stops">): WorkflowNode[] {
  const asked = policy.mode === "key" ? def.keyStops : policy.mode === "every" ? def.everyStops : [];
  return def.nodes.map((n) => ({
    ...n, status: "pending", startedAt: null, seconds: null, times: 0, progress: null, entries: [],
    stops: n.canReview && (policy.mode === "custom" ? policy.stops[n.id] === true : asked.includes(n.id)),
  }));
}

/** Whether a run goes on from a step to letting its result out without asking the person once more. */
export function exportsNext({ definition, nodes }: WorkflowFlow, nodeId: string): boolean {
  const ways = new Map(definition?.nodes.map((n) => [n.id, n.nextNodes ?? []]));
  const seen = new Set<string>();
  const from = (id: string): boolean => (ways.get(id) ?? []).some((next) => {
    if (seen.has(next)) return false;
    seen.add(next);
    const node = nodes.find((n) => n.id === next);
    return !!node && (node.exports || (!node.stops && from(next)));
  });
  return from(nodeId);
}

const DEFAULTS_EVENT = "assetstudio:workflow-defaults";

/** Saves how workflows started from now on are approved; every place that shows it follows. */
export async function saveDefaults(change: Partial<WorkflowDefaults>): Promise<WorkflowDefaults> {
  const saved = await workflowApi.saveDefaults(change);
  window.dispatchEvent(new CustomEvent<WorkflowDefaults>(DEFAULTS_EVENT, { detail: saved }));
  return saved;
}

/** A workflow of the workshop as a run of this kind would go next, or null while it is not there. What is set here
 *  holds for every run of it started from now on. */
export function usePlan(offer: WorkflowOffer | null, kind: RunKind): { flow: WorkflowFlow | null; error: string } {
  const id = offer?.id ?? null;
  const { definition, error: unopened } = useDefinition(id);
  const [defaults, setDefaults] = useState<WorkflowDefaults | null>(null);
  const [error, setError] = useState("");
  const latest = useRef(defaults);
  useEffect(() => {
    if (!id) return;
    let alive = true, updated = false;
    const take = (d: WorkflowDefaults) => { latest.current = d; setDefaults(d); };
    let timer: ReturnType<typeof setTimeout> | undefined;
    const read = () => void workflowApi.defaults().then((d) => { if (alive && !updated) { take(d); setError(""); } })
      .catch((err) => { if (alive && !updated) { setError(messageOf(err)); timer = setTimeout(read, AGAIN_MS); } });
    read();
    const follow = (e: Event) => {
      updated = true;
      take((e as CustomEvent<WorkflowDefaults>).detail);
    };
    window.addEventListener(DEFAULTS_EVENT, follow);
    return () => { alive = false; clearTimeout(timer); window.removeEventListener(DEFAULTS_EVENT, follow); };
  }, [id]);

  // One after the other, each from what the one before left: two quick clicks both count.
  const save = useCallback((workflow: string, change: (now: WorkflowDefaults) => Partial<WorkflowDefaults>) =>
    savePlanChange(workflow, async () => {
      latest.current = await saveDefaults(change(latest.current!));
      setError("");
    }).catch(err => setError(messageOf(err))), []);

  const flow = useMemo((): WorkflowFlow | null => {
    if (!definition || !defaults) return null;
    const own = definition.id;
    const policyOf = (d: WorkflowDefaults): WorkflowPolicy => ({
      mode: d.workflows[own] ?? d.mode, stops: d.stops[own] ?? {}, spendCap: d.spendCap,
    });
    const policy = policyOf(defaults);
    const nodes = planNodes(definition, policy).filter((n) => n.when.includes(kind));
    return {
      run: null, definition, stages: definition.stages.filter((s) => nodes.some((n) => n.stage === s.id)), nodes, policy,
      setMode: (mode) => save(own, () => ({ workflows: { [own]: mode } })),
      setNodeStop: (nodeId, stop) => save(own, (now) => ({
        workflows: { [own]: "custom" },
        stops: { [own]: { ...Object.fromEntries(planNodes(definition, policyOf(now)).map((n) => [n.id, n.stops])), [nodeId]: stop } },
      })),
    };
  }, [definition, defaults, kind, save]);
  return { flow, error: unopened || error };
}
