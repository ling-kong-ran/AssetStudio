import * as THREE from "three";
import type { VfxGraph } from "./vfx";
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
export function frameOn(half: number, high: number): [[number, number, number], [number, number, number]] {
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

/** How far around and above its origin an effect shows: `change` is what it changes, from 0 to 255, in a picture that
 * `frameOn` took. Counted as `room` of core_daemon/vfx/review.py does. Null for an effect that shows nothing. */
function roomOf(change: Float32Array, columns: number, eye: number[], target: number[]): [number, number] | null {
  const rows = change.length / columns, away = Math.hypot(eye[1] - target[1], eye[2] - target[2]);
  const half = away * Math.tan((20 * Math.PI) / 180);
  const across = new Map<number, number>(), up = new Map<number, number>();
  let all = 0;
  change.forEach((value, i) => {
    if (value <= 6) return;
    const weight = value * value, x = i % columns, y = Math.floor(i / columns);
    const side = (Math.abs(((x + 0.5) * 2) / columns - 1) * half * columns) / rows;
    const height = target[1] + ((1 - ((y + 0.5) * 2) / rows) * half * away) / Math.abs(eye[2] - target[2]);
    across.set(side, (across.get(side) ?? 0) + weight);
    up.set(height, (up.get(height) ?? 0) + weight);
    all += weight;
  });
  if (!all) return null;
  const most = (weights: Map<number, number>) => {
    let sum = 0;
    for (const [place, weight] of [...weights].sort((a, b) => a[0] - b[0])) if ((sum += weight) >= 0.98 * all) return place;
    return Math.max(...weights.keys());
  };
  return [most(across), Math.max(0, most(up))];
}

/** Frame the visible part of the animation with the existing renderer. The compiler's
 * conservative bounds can include wide paths that are transparent for most of a run. */
export function frameSequence(stage: ReturnType<typeof createEffectStage>, canvas: HTMLCanvasElement,
                              extent: [number, number], length: number) {
  const [wide, tall] = extent;
  const [eye, target] = frameOn(Math.max(wide, 0.4), Math.max(tall, 0.6));
  stage.look(eye, target);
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
  const empty = look(-1);
  const most = new Float32Array(small.width * small.height);
  let best = { frame: 0, change: -1 };
  for (let i = 0; i < 12; i++) {
    const frame = Math.round(((i + 0.5) / 12) * (length - 1)), shown = look(frame);
    let change = 0;
    for (let k = 0; k < shown.length; k++) {
      const by = Math.abs(shown[k] - empty[k]);
      change += by;
      most[k >> 2] = Math.max(most[k >> 2], by);
    }
    if (change > best.change) best = { frame, change };
  }
  const room = roomOf(most, small.width, eye, target);
  const [from, aim] = room
    ? frameOn(Math.max(Math.min(room[0], wide), 0.4), Math.max(Math.min(room[1], tall), 0.6))
    : [eye, target];
  stage.look(from, aim);
  return { eye: from, target: aim, frame: best.frame, aspect: WIDTH / HEIGHT };
}

async function draw(graph: VfxGraph, color: string): Promise<EffectPicture> {
  const bytes = await compiledEffect(graph, color);
  const canvas = document.createElement("canvas");
  const stage = createEffectStage(canvas, daemonGas, { eye: [0, 2, 6], target: [0, 1, 0], fov: 40, reach: 9, fps: 30 });
  try {
    const player = await stage.addEffect(bytes, { id: "effect", x: 0, y: 0, z: 0, rotation: 0, scale: 1, startFrame: 0, intensity: 1, visible: true });
    const best = frameSequence(stage, canvas, player.header!.extent, player.header!.total);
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
