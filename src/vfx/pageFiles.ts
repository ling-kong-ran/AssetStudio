import type { ActorRow } from "../scene/picture/actors";
import type { EffectRow } from "../scene/picture/effects";
import type { GasSource } from "./gas";

// What the pages share that core_daemon/vfx/stage.py opens. They have no network: files come from the daemon.
export const bytes = async (path: string) => {
  const reply = await fetch(path);
  if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
  return reply.arrayBuffer();
};
export const gas: GasSource = async (name) => ({
  entry: await (await fetch("/gas/" + name + ".json")).json(),
  png: new Blob([await bytes("/gas/" + name + ".png")], { type: "image/png" }),
});

/** The actors and effects of a picture, each with the address of its file. */
export interface Things {
  actors: (ActorRow & { file: string })[];
  effects: (EffectRow & { file: string })[];
}
/** Puts them on a stage, the actors first: effects are held by them. */
export async function fill(stage: { addActor(bytes: ArrayBuffer, row: ActorRow): Promise<unknown>; addEffect(bytes: ArrayBuffer, row: EffectRow): Promise<unknown> }, { actors, effects }: Things) {
  for (const actor of actors) await stage.addActor(await bytes(actor.file), actor);
  for (const effect of effects) await stage.addEffect(await bytes(effect.file), effect);
}

/** A page with nothing but a canvas. */
export function freshCanvas() {
  document.body.replaceChildren();
  document.body.style.margin = "0";
  const canvas = document.body.appendChild(document.createElement("canvas"));
  canvas.style.display = "block";
  return canvas;
}
