import { AudioWaveform, Box, Clapperboard, Footprints, PenTool, Sparkles, type LucideIcon } from "lucide-react";
import { t } from "../i18n";
import type { WorkflowDomain } from "./types";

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

/** What a request without a mark does there. The scene workshop has no items: it always changes the scene that is open. */
export function unmarked(id: WorkflowDomain): { label: string; changes: boolean } {
  switch (id) {
    case "model_3d": return { label: t("新建模型"), changes: false };
    case "motion": return { label: t("新建动作"), changes: false };
    case "vfx": return { label: t("新建特效"), changes: false };
    case "sfx": return { label: t("新建音效"), changes: false };
    case "ui": return { label: t("新建界面"), changes: false };
    case "scene": return { label: t("修改当前场景"), changes: true };
  }
}
