import type { SceneItem, Vec3 } from "../../types";
import { wayOf, type Way } from "../../vfx/effect";
import type { ActorBody, ActorRow } from "./actors";

/** What of an effect of a scene decides where and when it is seen. */
export type EffectRow = Pick<SceneItem, "id" | "x" | "y" | "z" | "rotation" | "scale" | "startFrame" | "intensity" | "visible" | "socketBinding" | "pointBindings">;

/** Effects have 30 frames a second of their own whatever the rate of the scene. */
export const effectFrame = (row: Pick<EffectRow, "startFrame">, frame: number, fps: number) => ((frame - row.startFrame) * 30) / fps;

/** Why an effect cannot be put where its row says, or which of its points. `loading`: the actor is not there yet, and says itself what it waits for. */
export type Unplaced = ({ reason: "actor" | "loading" } | { reason: "bone"; bone: string }) & { point?: string };
type Found<T> = { is: T; not?: undefined } | { is?: undefined; not: Unplaced };

/**
 * Where the effects of a scene are that actors hold or whose outside points they move. `actorOf` gives the actors as they
 * are now. Asking for a place poses the actors at other moments; the caller poses them again afterwards.
 */
export function createEffectPlaces(actorOf: (id: string) => { row: ActorRow; body: ActorBody | null } | null) {
  const ways = new Map<string, { key: string; body: ActorBody; way: Way }>();
  const reach = (id: string, bone: string): Found<{ row: ActorRow; body: ActorBody }> => {
    const actor = actorOf(id);
    if (!actor) return { not: { reason: "actor" } };
    if (!actor.body) return { not: { reason: "loading" } };
    return actor.body.has(bone) ? { is: { row: actor.row, body: actor.body } } : { not: { reason: "bone", bone } };
  };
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
        const { row: actor, body } = is, { x, y, z, rotation, scale, pivot, clipIndex, speed, loop, startFrame } = actor;
        const key = JSON.stringify([boneName, offset, row.startFrame, fps, x, y, z, rotation, scale, pivot, clipIndex, speed, loop, startFrame]);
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
    /** Forgets the ways of effects that are gone. */
    keep(ids: ReadonlySet<string>) {
      for (const id of ways.keys()) if (!ids.has(id.slice(0, id.lastIndexOf(" ")))) ways.delete(id);
    },
  };
}
export type EffectPlaces = ReturnType<typeof createEffectPlaces>;
