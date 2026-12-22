import * as THREE from "three";
import { previewLength, type VfxGraph } from "./vfx";
import { daemonGas } from "./vfx/gas";
import { createEffectStage } from "./vfx/stage";
import { compiledEffect } from "./vfxCompiled";

// Pictures of the user's own effects for the library tiles, drawn by the same player as the stage. One small stage
// draws them one after the other and is given back when there is nothing left to draw.
const WIDTH = 440, HEIGHT = 330;
/** `frame` is the moment at which the effect fills the picture most. */
export type EffectPicture = { src: string; frame: number };
const drawn = new WeakMap<VfxGraph, Map<string, Promise<EffectPicture>>>();
let queue: Promise<unknown> = Promise.resolve();

/** Looks down at a circle of radius `half` with `high` metres of effect above it, from as near as shows all of it. */
function frameOn(half: number, high: number): [[number, number, number], [number, number, number]] {
  const camera = new THREE.PerspectiveCamera(40, WIDTH / HEIGHT, 0.05, 1000);
  const target = new THREE.Vector3(0, high * 0.42, 0);
  const points = Array.from({ length: 24 }, (_, i) => {
    const turn = ((i % 12) / 12) * Math.PI * 2, top = i >= 12;
    return new THREE.Vector3(Math.sin(turn) * half * (top ? 0.6 : 1), top ? high : 0, Math.cos(turn) * half * (top ? 0.6 : 1));
  });
  const seen = new THREE.Vector3();
  const place = (away: number) => {
    camera.position.set(0, target.y + away * 0.4, away * 0.92);
    camera.lookAt(target);
    camera.updateMatrixWorld();
    return points.every((p) => {
      seen.copy(p).project(camera);
      return seen.z < 1 && Math.abs(seen.x) < 0.94 && Math.abs(seen.y) < 0.94;
    });
  };
  let near = 0.2, far = 400;
  for (let i = 0; i < 24; i++) {
    const middle = Math.sqrt(near * far);
    if (place(middle)) far = middle;
    else near = middle;
  }
  place(far);
  return [camera.position.toArray(), target.toArray()];
}

async function draw(graph: VfxGraph, color: string): Promise<EffectPicture> {
  const bytes = await compiledEffect(graph, color);
  const canvas = document.createElement("canvas");
  const stage = createEffectStage(canvas, daemonGas, { figures: [], eye: [0, 2, 6], target: [0, 1, 0], fov: 40, daylight: 0.35 });
  try {
    const player = await stage.addEffect(bytes, { position: [0, 0, 0], rotation: 0, scale: 1, startFrame: 0, intensity: 1 });
    const [half, high] = player.header!.extent;
    stage.look(...frameOn(Math.max(half, 0.4), Math.max(high, 0.6)));
    const small = document.createElement("canvas");
    small.width = 64;
    small.height = 48;
    const pen = small.getContext("2d", { willReadFrequently: true })!;
    const look = (frame: number) => {
      stage.render(frame);
      pen.drawImage(canvas, 0, 0, small.width, small.height);
      return pen.getImageData(0, 0, small.width, small.height).data;
    };
    stage.setSize(WIDTH / 2, HEIGHT / 2);
    const length = previewLength(graph.design);
    const empty = look(-1);
    let best = { frame: 0, change: -1 };
    for (let i = 0; i < 12; i++) {
      const frame = Math.round(((i + 0.5) / 12) * length), shown = look(frame);
      let change = 0;
      for (let k = 0; k < shown.length; k++) change += Math.abs(shown[k] - empty[k]);
      if (change > best.change) best = { frame, change };
    }
    stage.setSize(WIDTH, HEIGHT);
    stage.render(best.frame);
    return { src: canvas.toDataURL("image/webp", 0.85), frame: best.frame };
  } finally {
    stage.dispose();
  }
}

export function effectPicture(graph: VfxGraph, color: string): Promise<EffectPicture> {
  let colors = drawn.get(graph);
  if (!colors) drawn.set(graph, (colors = new Map()));
  let picture = colors.get(color);
  if (!picture) {
    picture = queue.then(() => draw(graph, color));
    queue = picture.catch(() => undefined);
    colors.set(color, picture);
    picture.catch(() => colors.delete(color));
  }
  return picture;
}
