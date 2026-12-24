import { AudioWaveform, Box, Clapperboard, Footprints, PenTool, Sparkles, type LucideIcon } from "lucide-react";
import { t } from "../i18n";
import type { WorkflowDomain, WorkflowStarts } from "./types";

/** Every workshop that has workflows, in the order lists show them. */
export const WORKSHOPS: ReadonlyArray<readonly [WorkflowDomain, LucideIcon]> = [
  ["model_3d", Box], ["motion", Footprints], ["vfx", Sparkles], ["sfx", AudioWaveform], ["scene", Clapperboard], ["ui", PenTool],
];

export function workshopName(id: WorkflowDomain): string {
  switch (id) {
    case "model_3d": return t("3D 模型");
    case "motion": return t("动作");
    case "vfx": return t("特效");
    case "sfx": return t("音效");
    case "scene": return t("导演台");
    case "ui": return t("UI 矢量");
  }
}

/** What a workflow begins from. */
export function startsLabel(starts: WorkflowStarts): string {
  switch (starts) {
    case "prompt":
    case "form": return t("新做");
    case "edit": return t("修改");
    case "action": return t("处理当前内容");
  }
}
