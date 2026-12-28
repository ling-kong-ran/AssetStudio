import * as THREE from "three";
import { NoCardError } from "../vfxSim/gpu";
import { recordGas, type GasJob } from "../vfxSim/recording";
export { noCard } from "../vfxSim/recording";
import { bytes, fill, freshCanvas, gas, type Things } from "./pageFiles";
import { createEffectStage, NEUTRAL, type StageOptions } from "./stage";
import type { Inspection } from "./output";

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
      daylight: number | null;
      only: string | null;
      without: string | null;
      counting: boolean;
      coverage: boolean;
      inspection: Inspection;
      ruled: boolean;
    }) {
      stage.look(shot.eye, shot.target);
      stage.light(shot.counting ? null : (shot.daylight ?? NEUTRAL));
      stage.rule(shot.ruled);
      stage.setSize(shot.width, shot.height);
      const gl = stage.renderer.getContext();
      if (gl.drawingBufferWidth !== shot.width || gl.drawingBufferHeight !== shot.height)
        throw new Error(`Requested ${shot.width} × ${shot.height}, got ${gl.drawingBufferWidth} × ${gl.drawingBufferHeight}`);
      stage.render(shot.frame, shot);
      if (gl.isContextLost()) throw new Error("WebGL context lost during capture");
      return encoded(canvas);
    },
    async profile({ frames, size }: { frames: number[]; size: [number, number] }) {
      const renderer = stage.renderer;
      const gl = renderer.getContext() as WebGL2RenderingContext;
      const timer = gl.getExtension("EXT_disjoint_timer_query_webgl2");
      stage.setSize(...size);
      // One warm pass per sampled frame compiles every material used during measurement.
      const start = performance.now();
      for (const frame of frames) stage.render(frame);
      gl.finish();
      const warmMs = performance.now() - start;
      const samples = [];
      const autoReset = renderer.info.autoReset;
      renderer.info.autoReset = false;
      try {
        for (const frame of frames) {
          renderer.info.reset();
          const query = timer && gl.createQuery();
          try {
            if (query) gl.beginQuery(timer.TIME_ELAPSED_EXT, query);
            const before = performance.now();
            stage.render(frame);
            const submitMs = performance.now() - before;
            if (query) gl.endQuery(timer.TIME_ELAPSED_EXT);
            const calls = renderer.info.render.calls;
            let gpuMs = null;
            if (query) {
              gl.finish();
              await new Promise<void>(done => requestAnimationFrame(() => done()));
              if (gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE) && !gl.getParameter(timer.GPU_DISJOINT_EXT))
                gpuMs = Number(gl.getQueryParameter(query, gl.QUERY_RESULT)) / 1e6;
            }
            if (gl.isContextLost()) throw new Error("WebGL context lost");
            samples.push({ frame, calls, submitMs, gpuMs });
          } finally {
            if (query) gl.deleteQuery(query);
          }
        }
      } finally {
        renderer.info.autoReset = autoReset;
      }
      return { samples, warmMs, textures: renderer.info.memory.textures, gpuBytes: null, transparentCoverage: null };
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
    await recordGas(job, async (frame, picture) => {
      const reply = await fetch("/picture/" + frame, { method: "POST", body: picture });
      if (!reply.ok) throw new Error(`/picture/${frame}: ${reply.status}`);
    });
    return { noCard: "" };
  } catch (error) {
    if (error instanceof NoCardError) return { noCard: error.message };
    throw error;
  }
}
