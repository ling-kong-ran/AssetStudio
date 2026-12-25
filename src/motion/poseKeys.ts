/**
 * Pose keys of a motion, and the rule by which they change it: a key is a correction on top of the motion. Between two keys
 * of a joint the correction of the first runs into that of the second, the shorter way round; where no other key follows, it
 * fades out over the reach of the key. The first and the last frame of a loop are the same moment.
 * `core_daemon/motion_keys.py` bakes by the same rule; both are held to `tests/motion-keys.json`.
 */
export type Quat = [number, number, number, number];
export type Vec3 = [number, number, number];
export type Ease = "linear" | "smooth" | "step";

/** The body a motion is shown on. */
export interface StageBody {
  modelId?: string | null;
  mannequin?: "female" | "male" | null;
}

/** The pose of one joint at one frame, in the space of its parent bone on `body` (null: on the clip's own skeleton). */
export interface PoseKey {
  frame: number;
  bone: string;
  rotation: Quat | null;
  translation: Vec3 | null;
  ease: Ease;
  /** Frames over which it fades out before and after it where no other key of the joint follows; null: to the end of the clip. */
  reach: [number | null, number | null] | null;
  body: StageBody | null;
}

export interface Mark {
  frame: number;
  ease: Ease;
  before?: number | null;
  after?: number | null;
}

/** Frames a new key fades out over on each side. */
export const REACH = 10;

export const sameBody = (a: StageBody | null, b: StageBody | null) =>
  (a?.modelId ?? null) === (b?.modelId ?? null) && (a?.mannequin ?? null) === (b?.mannequin ?? null);

export const markOf = (key: PoseKey): Mark => ({ frame: key.frame, ease: key.ease, before: key.reach?.[0], after: key.reach?.[1] });

const eased = (u: number, ease: Ease) => (ease === "smooth" ? u * u * (3 - 2 * u) : u);

const fade = (distance: number, room: number, ease: Ease) =>
  distance === 0 ? 1 : distance < room ? eased(1 - distance / room, ease) : 0;

/** Whether the correction of one mark runs into that of the next, and does not fade out before it. Over the seam of a loop it
 * does so only where both reach that far. */
function runTogether(marks: readonly Mark[], left: number, right: number, last: number): boolean {
  if (left < right) return true;
  const at = marks[left].frame, to = marks[right].frame;
  return Math.min(marks[left].after ?? (last - at || last), marks[right].before ?? (to || last)) >= to + last - at;
}

/**
 * [index of the mark, weight] of what acts at `frame`: at most the key before it and the one after it. `marks` are in the
 * order of their frames, one per frame; `last` is the last frame of the clip. Between two keys the ease of the first one
 * counts; "step" holds its key. In a clip that loops, a reach given in frames runs over the seam, and a key on the first or
 * the last frame lies on both.
 */
export function influence(marks: readonly Mark[], last: number, loop: boolean, frame: number): Array<[number, number]> {
  if (!marks.length) return [];
  const line: Array<[number, number]> = marks.map((mark, index) => [mark.frame, index]);
  const first = marks[0], final = marks[marks.length - 1];
  if (loop && (final.after != null || final.frame === last) && final.frame - last < first.frame) line.unshift([final.frame - last, marks.length - 1]);
  if (loop && (first.before != null || first.frame === 0) && first.frame + last > final.frame) line.push([first.frame + last, 0]);
  const next = line.findIndex(([at]) => at > frame);
  const right = next < 0 ? undefined : line[next];
  const left = next < 0 ? line[line.length - 1] : line[next - 1];
  const neighbours = first.frame <= frame && frame < final.frame;
  // The most a key can reach: to the next one, or in a loop from the last one over the seam to the first.
  const gap = neighbours ? right![0] - left![0] : loop ? first.frame + last - final.frame : Infinity;
  const found: Array<[number, number]> = [];
  if (left) {
    const [at, index] = left, mark = marks[index];
    const room = neighbours ? gap : Math.min(mark.after ?? last - at, gap);
    if (mark.ease !== "step") found.push([index, fade(frame - at, room, mark.ease)]);
    else if (neighbours || mark.after == null || frame === at || frame - at < room) return [[index, 1]];
  }
  if (right) {
    const [at, index] = right, mark = marks[index];
    const ease = left && runTogether(marks, left[1], index, last) ? marks[left[1]].ease : mark.ease;
    const room = neighbours ? gap : Math.min(mark.before ?? at, gap);
    if (ease !== "step") found.push([index, fade(at - frame, room, ease)]);
  }
  return found.filter(([, weight]) => weight > 0);
}

export function product(a: Quat, b: Quat): Quat {
  const [ax, ay, az, aw] = a, [bx, by, bz, bw] = b;
  return [
    aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz,
  ];
}

const unit = (q: Quat): Quat => {
  const length = Math.hypot(...q);
  return q.map((v) => v / length) as Quat;
};

/** What a key changes at its own frame: the turn from the motion there to the pose, as axis times angle, or the step. */
export function correction(motion: readonly number[], pose: readonly number[]): Vec3 {
  if (motion.length === 3) return [pose[0] - motion[0], pose[1] - motion[1], pose[2] - motion[2]];
  const [x, y, z, w] = unit(motion as Quat);
  let turn = product([-x, -y, -z, w], unit(pose as Quat));
  if (turn[3] < 0) turn = turn.map((v) => -v) as Quat;
  const length = Math.hypot(turn[0], turn[1], turn[2]);
  const scale = length < 1e-9 ? 2 : (2 * Math.atan2(length, turn[3])) / length;
  return [turn[0] * scale, turn[1] * scale, turn[2] * scale];
}

/** The same rotation as `turn`, from the side that is nearer to `other`. */
function nearest(turn: Vec3, other: Vec3): Vec3 {
  const angle = Math.hypot(...turn);
  if (angle < 1e-9) return turn;
  const round = turn.map((v) => v * (1 - (2 * Math.PI) / angle)) as Vec3;
  const away = (one: Vec3) => Math.hypot(...one.map((v, i) => v - other[i]));
  return away(round) < away(turn) ? round : turn;
}

/** The motion of a joint at a frame with what its keys change there. */
export function corrected(motion: readonly number[], corrections: readonly Vec3[], marks: readonly Mark[], last: number, loop: boolean, frame: number): number[] {
  const acting = influence(marks, last, loop, frame), turns = acting.map(([index]) => corrections[index]);
  if (motion.length === 4 && acting.length === 2 && runTogether(marks, acting[0][0], acting[1][0], last)) turns[1] = nearest(turns[1], turns[0]);
  const sum: Vec3 = [0, 0, 0];
  acting.forEach(([, weight], n) => { for (let i = 0; i < 3; i++) sum[i] += weight * turns[n][i]; });
  if (motion.length === 3) return motion.map((v, i) => v + sum[i]);
  const angle = Math.hypot(...sum);
  const scale = angle < 1e-9 ? 0.5 : Math.sin(angle / 2) / angle;
  return product(motion as Quat, [sum[0] * scale, sum[1] * scale, sum[2] * scale, Math.cos(angle / 2)]);
}

export type KeyPath = "rotation" | "translation";

/** The keys of one joint for its turn or its place, ready to be laid on the motion. */
export interface KeyedTrack {
  bone: string;
  path: KeyPath;
  marks: Mark[];
  corrections: Vec3[];
}

/** The motion without the keys: the turn or the place of a joint at a frame, null where the body has no such joint. */
export type MotionAt = (bone: string, path: KeyPath, frame: number) => readonly number[] | null;

export function keyedTracks(keys: readonly PoseKey[], motionAt: MotionAt): KeyedTrack[] {
  const tracks = new Map<string, KeyedTrack>();
  for (const key of [...keys].sort((a, b) => a.frame - b.frame)) {
    for (const path of ["rotation", "translation"] as const) {
      const pose = key[path], motion = pose && motionAt(key.bone, path, key.frame);
      if (!pose || !motion) continue;
      const track = tracks.get(`${key.bone} ${path}`) ?? { bone: key.bone, path, marks: [], corrections: [] };
      tracks.set(`${key.bone} ${path}`, track);
      track.marks.push(markOf(key));
      track.corrections.push(correction(motion, pose));
    }
  }
  return [...tracks.values()];
}

/** How the motion the keys lie on runs. */
export interface ClipSpan {
  fps: number;
  lastFrame: number;
  loop: boolean;
}

export const keyedPose = (track: KeyedTrack, motion: readonly number[], span: ClipSpan, frame: number) =>
  corrected(motion, track.corrections, track.marks, span.lastFrame, span.loop, frame);

/** The frame that stands for a moment: a loop ends where it begins. */
export const momentOf = (frame: number, span: Pick<ClipSpan, "lastFrame" | "loop">) => (span.loop && frame === span.lastFrame ? 0 : frame);
