import { NoCardError } from "../vfxSim/gpu";
import { recordGas, type GasJob } from "../vfxSim/recording";
export { noCard } from "../vfxSim/recording";
import type { GasSource } from "./gas";
import { createEffectStage, type ActorPlacement, type EffectPlacement, type Hold, type OutsidePoint, type StageOptions } from "./stage";

// The page the daemon opens to take pictures of effects and scenes. It has no network: files come from the daemon.
const bytes = async (path: string) => {
  const reply = await fetch(path);
  if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
  return reply.arrayBuffer();
};
const gas: GasSource = async (name) => ({
  entry: await (await fetch("/gas/" + name + ".json")).json(),
  png: new Blob([await bytes("/gas/" + name + ".png")], { type: "image/png" }),
});

export async function open(input: {
  stage: StageOptions;
  effects: (EffectPlacement & { file: string; hold: Hold | null; points: OutsidePoint[] })[];
  actors: (ActorPlacement & { file: string })[];
}) {
  const canvas = document.createElement("canvas");
  document.body.append(canvas);
  const stage = createEffectStage(canvas, gas, input.stage);
  for (const actor of input.actors) await stage.addActor(await bytes(actor.file), actor);
  for (const effect of input.effects) await stage.addEffect(await bytes(effect.file), effect, effect.hold ?? undefined, effect.points);
  return {
    async capture(shot: {
      frame: number;
      width: number;
      height: number;
      eye: [number, number, number];
      target: [number, number, number];
      figures: [number, number][];
      daylight: number;
      only: string | null;
      without: string | null;
      counting: boolean;
    }) {
      stage.look(shot.eye, shot.target);
      stage.place(shot.figures);
      stage.light(shot.counting ? null : shot.daylight);
      stage.setSize(shot.width, shot.height);
      stage.render(shot.frame, shot);
      const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/png"));
      if (!blob) throw new Error("The browser returned no picture");
      return new Promise<string>((done, fail) => {
        const reader = new FileReader();
        reader.onload = () => done(String(reader.result).split(",")[1]);
        reader.onerror = () => fail(reader.error);
        reader.readAsDataURL(blob);
      });
    },
    dispose: () => stage.dispose(),
  };
}

/**
 * Simulates one gas on the graphics card; each picture goes to the daemon as soon as it is there. `noCard` says why there
 * is nothing to compute on, every other failure is thrown.
 */
export async function simulate(job: GasJob) {
  try {
    await recordGas(job, async (frame, voxels) => {
      const reply = await fetch("/picture/" + frame, { method: "POST", body: voxels });
      if (!reply.ok) throw new Error(`/picture/${frame}: ${reply.status}`);
    });
    return { noCard: "" };
  } catch (error) {
    if (error instanceof NoCardError) return { noCard: error.message };
    throw error;
  }
}
