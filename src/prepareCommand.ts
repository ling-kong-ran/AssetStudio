import { editDesign, type WorkspaceCommand } from "./commandBus";
import { apiJson, post } from "./coreApi";
import { rememberTextures } from "./draftTextures";
import type { SceneItem } from "./types";
import type { VfxGraph } from "./vfx";
import { withPresetDesigns } from "./vfxPresets";

export type VfxProblem = { path: string; message: string };

/** What is wrong with a design, place by place. Empty when it can be compiled. */
export async function checkDesign(graph: VfxGraph): Promise<VfxProblem[]> {
  return (await apiJson<{ problems: VfxProblem[] }>("/production/vfx/check", post({ graph }))).problems;
}

/** Everything that is wrong with a design, in one message; null when nothing is. */
async function designProblems(graph: VfxGraph): Promise<string | null> {
  const problems = await checkDesign(graph);
  return problems.length ? problems.map((p) => `${p.path}: ${p.message}`).join("\n") : null;
}

/**
 * What a command that arrives from an agent needs before the workspace runs it: the design of a preset it names, a
 * check of the design it changes (only the workspace knows the design it applies to), and its pictures stored for the
 * draft. Throws with the reason when it cannot run.
 */
export async function prepareCommand(raw: Record<string, unknown>, items: readonly SceneItem[]): Promise<Record<string, unknown>> {
  const command = await withPresetDesigns(raw);
  if (command.type === "vfx.layer.set" || command.type === "vfx.texture") {
    const item = items.find((entry) => entry.id === command.id);
    if (!item) return command;
    const { graph } = editDesign(item, command as Extract<WorkspaceCommand, { type: "vfx.layer.set" | "vfx.texture" }>);
    const problems = await designProblems(graph);
    if (problems) throw new Error(problems);
    await rememberTextures(graph);
    return command;
  }
  const patch = command.patch as { vfx?: VfxGraph } | undefined;
  for (const graph of [command.graph, command.vfx, patch?.vfx])
    if (graph && typeof graph === "object") await rememberTextures(graph as VfxGraph);
  return command;
}
