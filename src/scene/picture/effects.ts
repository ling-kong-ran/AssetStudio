import type { SceneItem, Vec3 } from "../../types";
import { wayOf, type Way } from "../../vfx/effect";
import type { Body } from "../../vfx/skin";
import { WHOLE, type ActorBody, type ActorRow } from "./actors";

/** What of an effect of a scene decides where and when it is seen. */
export type EffectRow = Pick<SceneItem, "id" | "x" | "y" | "z" | "rotation" | "scale" | "startFrame" | "intensity" | "visible" | "socketBinding" | "pointBindings" | "bodyBindings">;

/** Effects have 30 frames a second of their own whatever the rate of the scene. */
export const effectFrame = (row: Pick<EffectRow, "startFrame">, frame: number, fps: number) => ((frame - row.startFrame) * 30) / fps;

/** Why an effect cannot be put where its row says, or which of its points or bodies. `loading`: the actor is not there yet, and says itself what it waits for. */
export type Unplaced = ({ reason: "actor" | "loading" } | { reason: "bone"; bone: string }) & { point?: string; body?: string };
type Found<T> = { is: T; not?: undefined } | { is?: undefined; not: Unplaced };

/**
 * Where the effects of a scene are that actors hold, whose outside points they move or on whose surface they lie. `actorOf` gives the actors as they
 * are now. Asking for a place poses the actors at other moments; the caller poses them again afterwards.
 */
export function createEffectPlaces(actorOf: (id: string) => { row: ActorRow; body: ActorBody | null } | null) {
  const ways = new Map<string, { key: string; body: ActorBody; way: Way }>();
  const lent = new Map<string, { key: string; actor: ActorBody; frame: number; body: Body }>();
  const reach = (id: string, bone: string): Found<{ row: ActorRow; body: ActorBody }> => {
    const actor = actorOf(id);
    if (!actor) return { not: { reason: "actor" } };
    if (!actor.body) return { not: { reason: "loading" } };
    return actor.body.has(bone) ? { is: { row: actor.row, body: actor.body } } : { not: { reason: "bone", bone } };
  };
  /** Everything that decides where an actor is at a frame of an effect. */
  const moves = (row: EffectRow, { x, y, z, rotation, scale, pivot, clipIndex, speed, loop, startFrame }: ActorRow, fps: number) =>
    [row.startFrame, fps, x, y, z, rotation, scale, pivot, clipIndex, speed, loop, startFrame];
  return {
    /** The place of an effect at a frame of the scene, or of a point `aside` of what holds it. */
    placeOf(row: EffectRow, frame: number, fps: number, aside: Vec3 = [row.x, row.y, row.z]): Found<Vec3> {
      const held = row.socketBinding;
      if (!held) return { is: aside };
      const { is, not } = reach(held.actorId, held.boneName);
      if (not) return { not };
      // One that lets go stays where it was when it began.
      return { is: is.body.placeAt(is.row, held.boneName, aside, held.mode === "follow" ? frame : Math.min(frame, row.startFrame), fps)! };
    },
    /** The ways of its outside points that actors move, known a little beyond this frame. */
    pointsOf(row: EffectRow, frame: number, fps: number): Found<Record<string, Way>> {
      const outside: Record<string, Way> = {};
      for (const { point, actorId, boneName, offset = [0, 0, 0] as Vec3 } of row.pointBindings ?? []) {
        const { is, not } = reach(actorId, boneName);
        if (not) return { not: { ...not, point } };
        const { row: actor, body } = is;
        const key = JSON.stringify([boneName, offset, ...moves(row, actor, fps)]);
        const id = `${row.id} ${point}`;
        let known = ways.get(id);
        if (known?.key !== key || known.body !== body) {
          known = { key, body, way: wayOf((n) => body.placeAt(actor, boneName, offset, row.startFrame + (n * fps) / 30, fps)!) };
          ways.set(id, known);
        }
        known.way(Math.floor(effectFrame(row, frame, fps)) + 2);
        outside[point] = known.way;
      }
      return { is: outside };
    },
    /** The actors that its layers lie on or leave. `frame` is the one of the scene that the actors are seen at; an effect that is `replayed`
     * by itself has them standing there all the time. */
    bodiesOf(row: EffectRow, frame: number, fps: number, replayed = false): Found<Record<string, Body>> {
      const bodies: Record<string, Body> = {};
      for (const { body: name, actorId } of row.bodyBindings ?? []) {
        const { is, not } = reach(actorId, WHOLE);
        if (not) return { not: { ...not, body: name } };
        const { row: actor, body } = is, key = JSON.stringify([replayed && frame, ...moves(row, actor, fps)]), id = `${row.id} ${name}`;
        let known = lent.get(id);
        if (known?.key !== key || known.actor !== body) {
          const now = { key, actor: body, frame };
          known = Object.assign(now, { body: body.lent(actor, (n) => (replayed ? now.frame : row.startFrame + (n * fps) / 30), () => now.frame, fps) });
          lent.set(id, known);
        }
        known.frame = frame;
        bodies[name] = known.body;
      }
      return { is: bodies };
    },
    /** Forgets the ways and bodies of effects that are gone. */
    keep(ids: ReadonlySet<string>) {
      for (const known of [ways, lent]) for (const id of known.keys()) if (!ids.has(id.slice(0, id.lastIndexOf(" ")))) known.delete(id);
    },
  };
}
