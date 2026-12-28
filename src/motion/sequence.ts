import type { SequenceEntry } from "./model";

type SourceClip = { name: string } & ({ duration: number } | { error: string });
export type ClipDirectory = { fps: number; clips: SourceClip[] };
export type ClipInfo = ClipDirectory | { error: string };
export type Piece = Pick<SequenceEntry, "assetId" | "speed" | "blendFrames"> & { clipIndex: number };

/** The same sample grid as motion_edit.sequence_motions. The first and last sample are both included. */
export function sequencePlan(items: SequenceEntry[], sources: Map<string, ClipInfo>) {
  let frames: number | null = 0;
  let fps: number | undefined;
  const clips: Piece[] = [];
  const rows = items.map((item, index) => {
    const { assetId, speed, blendFrames } = item;
    const source = sources.get(assetId);
    const info = source && "clips" in source ? source : undefined;
    const selected = item.clipIndex ?? (info?.clips.length === 1 ? 0 : undefined);
    const clip = selected !== undefined && Number.isSafeInteger(selected) ? info?.clips[selected] : undefined;
    const missing = Boolean(info && selected !== undefined && !clip);
    const invalidSpeed = !Number.isFinite(speed) || speed <= 0;
    const invalidBlend = !Number.isSafeInteger(blendFrames) || blendFrames < 0;
    let count: number | undefined;
    if (info && clip && "duration" in clip && !invalidSpeed) {
      fps = info.fps;
      count = clip.duration > 0 ? Math.max(1, Math.round(clip.duration / speed * info.fps)) + 1 : 1;
    }
    const overflow = count !== undefined && !Number.isSafeInteger(count);
    const overlap = index && frames !== null && count !== undefined ? Math.min(frames, count) : null;
    const tooLong = overlap !== null && blendFrames > overlap;
    if (frames !== null && count !== undefined && selected !== undefined && !invalidBlend && !overflow && !tooLong) {
      clips.push({ assetId, clipIndex: selected, speed, blendFrames });
      frames += count - (index ? blendFrames : 0);
    } else frames = null;
    return { item, source, selected, names: info?.clips.map((c) => c.name), count, overlap, tooLong, missing, invalidSpeed, invalidBlend, overflow,
      error: clip && "error" in clip ? clip.error : null };
  });
  return { rows, clips: clips.length === items.length ? clips : null, frames: frames as number | null, fps };
}
