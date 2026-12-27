import { t } from "../i18n";
import type { Framing, Pose, Scene, SceneItem, Shot, Subject } from "../types";
import type { SceneProblem } from "./format";

export type Span = { from: number; to: number };

/** First and last frame of every shot. */
export function spansOf(shots: readonly Shot[], frames: number): Span[] {
  return shots.map((shot, i) => ({ from: shot.from, to: (shots[i + 1]?.from ?? frames) - 1 }));
}

/** Which shot a frame belongs to. */
export function shotAt(shots: readonly Shot[], frame: number): number {
  let at = 0;
  shots.forEach((shot, i) => shot.from <= frame && (at = i));
  return at;
}

/** A blend cannot be longer than its shot, and the first shot has nothing to come from. */
export function fitted(shots: Shot[], frames: number): Shot[] {
  const spans = spansOf(shots, frames);
  return shots.map((shot, i) => {
    if (!shot.blend) return shot;
    const { blend, ...rest } = shot, most = spans[i].to - spans[i].from + 1;
    return i ? { ...rest, blend: Math.min(blend, most) } : rest;
  });
}

const samePlace = (pose?: Pose) => !!pose && Math.hypot(...pose.position.map((v, i) => v - pose.target[i])) < 1e-4;
/** What is wrong with shots that each fit the format: how they follow each other (`_shots` in scene_design/schema.py). */
export function wrongShots(shots: readonly Shot[], frames: number): SceneProblem[] {
  const spans = spansOf(shots, frames);
  return shots.flatMap((shot, i) => {
    const kind = shot.frame ? "frame" : "pose", other = shot.frame ? "pose" : "frame", to = shot.move?.to;
    const found: [boolean, string, string][] = [
      [i === 0 && shot.from !== 0, ".from", t("第一个镜头从 0 开始")],
      [i > 0 && shot.from <= shots[i - 1].from, ".from", t("镜头按开始的帧排列，不能同时开始")],
      [shot.from >= frames, ".from", t("场景只有 {n} 帧", { n: frames })],
      [!shot.frame === !shot.pose, "", t("{a} 和 {b} 写其中一个", { a: "frame", b: "pose" })],
      [!!shot.blend && (i === 0 || shot.blend > spans[i].to - spans[i].from + 1), ".blend", i ? t("过渡比镜头还长") : t("第一个镜头之前没有镜头")],
      [!!to?.[other], `.move.to.${other}`, t("这个镜头用的是 {kind}", { kind })],
      [!!to && !to.lens && !to[kind], ".move.to", t("写明什么会变")],
      [samePlace(shot.pose), ".pose.target", t("不能和机位是同一点")],
      [samePlace(shot.pose && { ...shot.pose, ...to?.pose }), ".move.to.pose.target", t("不能和机位是同一点")],
    ];
    return found.flatMap(([wrong, at, message]) => (wrong ? [{ path: `shots[${i}]${at}`, message }] : []));
  });
}

/** The shots that were of nothing but these. Without them they are of everything. */
export const shotsOnlyOf = (shots: readonly Shot[], gone: ReadonlySet<string>) =>
  shots.filter(({ frame }) => frame?.subjects?.every((one) => gone.has(idOf(one))));

/** The shot of this frame ends here and a second one goes on from what it had come to, standing still. Null where a shot
 * begins already. */
export function cutAt(shots: readonly Shot[], frames: number, frame: number, id: string, name: string): Shot[] | null {
  const i = shotAt(shots, frame), shot = shots[i];
  if (frame <= shot.from || frame >= frames) return null;
  const { lens, frame: framing, pose, move } = structuredClone(shot), to = move?.to ?? {};
  const second: Shot = {
    id, name, from: frame, lens: { ...lens, ...to.lens },
    ...(framing ? { frame: { ...framing, ...to.frame } } : {}), ...(pose ? { pose: { ...pose, ...to.pose } } : {}),
  };
  return fitted([...shots.slice(0, i + 1), second, ...shots.slice(i + 1)], frames);
}

/** The shot takes the time from this frame on up to the next shot. */
export function insertAt(shots: readonly Shot[], frames: number, shot: Shot): Shot[] | null {
  const i = shotAt(shots, shot.from);
  if (shot.from >= frames || shots[i].from === shot.from) return null;
  return fitted([...shots.slice(0, i + 1), shot, ...shots.slice(i + 1)], frames);
}

/** Its time goes to the shot before it, that of the first one to the second. The last one left stays. */
export function removeShot(shots: readonly Shot[], frames: number, id: string): Shot[] {
  if (shots.length < 2) return [...shots];
  const left = shots.filter((shot) => shot.id !== id);
  return fitted([{ ...left[0], from: 0 }, ...left.slice(1)], frames);
}

/** Moves the beginning of a shot, never past its neighbours. The first one begins at 0. */
export function startShot(shots: readonly Shot[], frames: number, id: string, from: number): Shot[] {
  const i = shots.findIndex((shot) => shot.id === id);
  if (i < 1) return [...shots];
  const lo = shots[i - 1].from + 1, hi = (shots[i + 1]?.from ?? frames) - 1;
  const next = Math.min(hi, Math.max(lo, Math.round(from)));
  return fitted(shots.map((shot, k) => (k === i ? { ...shot, from: next } : shot)), frames);
}

/** The shot with the other kind of framing. Of its move stays what both kinds have. */
export function reframed({ frame: _frame, pose: _pose, move, ...shot }: Shot, kind: Pick<Shot, "frame"> | Pick<Shot, "pose">): Shot {
  const lens = move?.to.lens;
  return { ...shot, ...kind, ...(lens ? { move: { ease: move!.ease, to: { lens } } } : {}) };
}

const idOf = (subject: Subject) => (typeof subject === "string" ? subject : subject.actor);
function framedWithout<T extends Partial<Framing>>(framing: T, gone: ReadonlySet<string>): T {
  if (!framing.subjects?.some((one) => gone.has(idOf(one)))) return framing;
  const { subjects, ...rest } = framing, left = subjects!.filter((one) => !gone.has(idOf(one)));
  return (left.length ? { ...rest, subjects: left } : rest) as T;
}

/** A scene without some of its actors and effects, and without them in everything that named them. */
export function sceneWithout<S extends Pick<Scene, "actors" | "items" | "audioClips" | "shots">>(scene: S, gone: ReadonlySet<string>): S {
  if (!gone.size) return scene;
  const loose = (item: SceneItem): SceneItem => {
    const next = { ...item };
    if (item.socketBinding && gone.has(item.socketBinding.actorId)) delete next.socketBinding;
    if (item.triggerEvent && gone.has(item.triggerEvent.actorId)) delete next.triggerEvent;
    const kept = <T extends { actorId: string }>(rows: T[] | undefined) => rows?.filter((row) => !gone.has(row.actorId));
    next.pointBindings = kept(item.pointBindings);
    next.bodyBindings = kept(item.bodyBindings);
    if (!next.pointBindings?.length) delete next.pointBindings;
    if (!next.bodyBindings?.length) delete next.bodyBindings;
    return next;
  };
  return {
    ...scene,
    actors: scene.actors.filter((row) => !gone.has(row.id)),
    items: scene.items.filter((row) => !gone.has(row.id)).map(loose),
    audioClips: scene.audioClips.filter(({ by }) => !by || !gone.has(by.row)),
    shots: scene.shots.map((shot) => {
      const next = { ...shot };
      if (shot.frame) next.frame = framedWithout(shot.frame, gone);
      if (shot.move?.to.frame) {
        const { frame, ...to } = shot.move.to, left = framedWithout(frame, gone);
        next.move = { ...shot.move, to: Object.keys(left).length ? { ...to, frame: left } : to };
        if (!Object.keys(next.move.to).length) delete next.move;
      }
      return next;
    }),
  };
}
