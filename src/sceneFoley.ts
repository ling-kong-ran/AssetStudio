import { apiJson } from "./coreApi";
import { FPS, LAST_FRAME } from "./sceneLimits";
import type { SceneActor } from "./types";

interface ClipAnalysis {
  duration: number;
  fps: number;
  contacts: Array<{ startFrame: number; endFrame: number; effector: string }>;
}

/** Map clip-local sole contacts onto the scene timeline, accounting for loops and speed. */
export async function foleyActor(actor: SceneActor, clipName = "") {
  const remaining = LAST_FRAME + 1 - actor.startFrame;
  const track = { ...actor, clipName, durationFrames: remaining };
  if (!clipName || !actor.visible || !actor.assetId) return track;
  const gait = /walk|jog|run|sprint|stride|步|走|跑|巡逻/i.test(clipName + " " + actor.name);
  if (!gait && actor.loop) return track;
  let analysis: ClipAnalysis;
  try {
    analysis = await apiJson<ClipAnalysis>(
      "/production/motion/analyze/" + encodeURIComponent(actor.assetId) + "?clipIndex=" + actor.clipIndex,
    );
  } catch {
    return track; // Older clips without a humanoid rig use cadence estimation.
  }
  if (!(analysis.duration > 0 && analysis.fps > 0 && actor.speed > 0)) return track;
  const period = Math.max(1, (analysis.duration * FPS) / actor.speed);
  if (!actor.loop) track.durationFrames = Math.min(remaining, Math.ceil(period));
  if (!gait) return track;
  const contacts = new Set<number>();
  for (const hit of analysis.contacts ?? []) {
    if (!hit.effector.endsWith("_foot")) continue;
    // Ignore a stance already planted on the first sample. A loop can span frame zero.
    if (hit.startFrame === 0 && analysis.contacts.some((other) => other.effector === hit.effector
      && other.endFrame >= Math.round(analysis.duration * analysis.fps) - 1)) continue;
    const offset = (hit.startFrame * FPS) / (analysis.fps * actor.speed);
    for (let t = offset; Math.round(t) < track.durationFrames; t += period) {
      contacts.add(actor.startFrame + Math.round(t));
      if (!actor.loop) break;
    }
  }
  return contacts.size ? { ...track, contactFrames: Array.from(contacts).sort((a, b) => a - b) } : track;
}
