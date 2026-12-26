import { NoCardError } from "../vfxSim/gpu";
import { recordGas, type GasJob } from "../vfxSim/recording";
export { noCard } from "../vfxSim/recording";
import { bytes, fill, freshCanvas, gas, type Things } from "./pageFiles";
import { createEffectStage, type StageOptions } from "./stage";

// The page the daemon opens to take pictures of effects and to simulate gas.
async function encoded(canvas: HTMLCanvasElement): Promise<string> {
  const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/png"));
  if (!blob) throw new Error("The browser returned no picture");
  return new Promise<string>((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(String(reader.result).split(",")[1]);
    reader.onerror = () => fail(reader.error);
    reader.readAsDataURL(blob);
  });
}

/** Pictures of effects on a neutral stage. */
export async function open(input: { stage: StageOptions } & Things) {
  const canvas = freshCanvas(), stage = createEffectStage(canvas, gas, input.stage);
  await fill(stage, input);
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
      return encoded(canvas);
    },
    change: async (id: string, file: string) => stage.changeEffect(id, await bytes(file)),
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
