import { t } from "../i18n";
import type { SceneAudioCue } from "../types";

/**
 * A planned sound with no audio yet: auto-foley and AI frame edits still work out when a sound of which class
 * is needed; where no source produced one that passes the gate, the cue stays on the sound track as an empty
 * marker so the timing work is not lost (core_daemon/sfx_engine.py plan_auto_foley).
 */
export type FoleyCue = SceneAudioCue;

let serial = 0;

export function cuesFrom(raw: unknown): FoleyCue[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((c): c is Record<string, unknown> => !!c && typeof c === "object" && (c as { filled?: unknown }).filled === false)
    .map((c) => ({
      id: `cue-${Date.now().toString(36)}-${serial++}`,
      startFrame: typeof c.startFrame === "number" ? c.startFrame : 0,
      soundClass: String(c.soundClass ?? ""),
      material: typeof c.material === "string" ? c.material : undefined,
      weight: typeof c.weight === "string" ? c.weight : undefined,
      name: String(c.name ?? c.soundClass ?? ""),
      reason: String(c.reason ?? ""),
      unfilledReason: String(c.unfilledReason ?? "no_source"),
      linkedTargetName: typeof c.linkedTargetName === "string" ? c.linkedTargetName : undefined,
    }));
}

export function filledCueKeys(raw: unknown): Array<{ startFrame: number; soundClass?: string; material?: string }> {
  if (!Array.isArray(raw)) return [];
  return raw
    .filter((c): c is Record<string, unknown> => !!c && typeof c === "object" && (c as { filled?: unknown }).filled === true)
    .map((c) => ({
      startFrame: typeof c.startFrame === "number" ? c.startFrame : 0,
      soundClass: typeof c.soundClass === "string" ? c.soundClass : undefined,
      material: typeof c.material === "string" ? c.material : undefined,
    }));
}

/** Why a cue has no sound, in words. */
export function unfilledLabel(reason: string): string {
  switch (reason) {
    case "gate_failed": return t("生成的声音没有通过技术检查");
    case "no_sources": return t("音源库里没有这一类的素材");
    case "no_source": return t("还没有可用的音源，音效库将由服务器下发");
    default: return t("生成失败");
  }
}

/** Keep one cue per frame and class; a new plan replaces the cues it covers. */
export function mergeCues(prev: FoleyCue[], next: FoleyCue[]): FoleyCue[] {
  const key = (c: FoleyCue) => `${c.startFrame}|${c.soundClass}|${c.material ?? ""}`;
  const seen = new Set(next.map(key));
  return [...prev.filter((c) => !seen.has(key(c))), ...next].sort((a, b) => a.startFrame - b.startFrame);
}
