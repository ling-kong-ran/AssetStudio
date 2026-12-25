import * as THREE from "three";
import type { Lens } from "../scene/picture/finish";
import { createPicture, LAYERS, type Quality } from "../scene/picture/picture";
import type { LoadedSet } from "../scene/picture/set";
import type { Look, Sight } from "./look";

/** A layer that takes longer is the last one of a picture that is only looked at. */
const PATIENCE_MS = 150;
/** Shares of its width and height that a picture is drawn with while the scene plays. It goes on to the next one when the
 * graphics card has not finished a frame before the one after it is due, `LATE` times in a row. */
const COARSER = [1, 0.85, 0.7, 0.6, 0.5], LATE = 3;

export interface SetLook extends Look {
  setSet(set: LoadedSet | null): void;
  setQuality(quality: Quality): void;
  /** The picture as it is kept, in its own size and always as good as it gets (stills.ts takes the same). */
  capture(camera: THREE.PerspectiveCamera, lens: Lens | null, width: number, height: number): ImageData;
}

/** A scene in its set. Whatever stands still becomes finer from one drawn frame to the next. */
export function createSetLook(renderer: THREE.WebGLRenderer, quality: Quality): SetLook {
  const scene = new THREE.Scene(), marks = new THREE.Scene(), picture = createPicture(renderer, scene, quality);
  const grid = new THREE.GridHelper(40, 40, 0xffffff, 0xffffff);
  Object.assign(grid.material, { transparent: true, opacity: 0.16, depthWrite: false });
  grid.position.y = 0.004;
  marks.add(grid);
  const gl = renderer.getContext() as WebGL2RenderingContext;
  let wanted = quality, set: LoadedSet | null = null, size = { width: 1, height: 1 }, sharp = 1, frame = 0, drawn = false;
  let played: WebGLSync | null = null, overdue = 0, coarser = 0;

  function present() {
    picture.show(null);
    picture.over(marks);
  }
  function rest() {
    cancelAnimationFrame(frame);
    frame = 0;
  }
  /** Goes on for as long as the graphics card keeps up. */
  function refine() {
    const began = performance.now(), done = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const next = () => {
      const late = performance.now() - began;
      if (done && gl.clientWaitSync(done, 0, 0) === gl.TIMEOUT_EXPIRED) {
        if (late < PATIENCE_MS) frame = requestAnimationFrame(next);
        else gl.deleteSync(done);
        return;
      }
      gl.deleteSync(done);
      if (late > PATIENCE_MS) return;
      picture.more();
      present();
      if (picture.layers < LAYERS) refine();
    };
    frame = requestAnimationFrame(next);
  }
  /** How large the next picture of a scene that plays is. */
  function pace(moving: boolean) {
    const behind = !!played && gl.clientWaitSync(played, 0, 0) === gl.TIMEOUT_EXPIRED;
    gl.deleteSync(played);
    played = null;
    overdue = behind ? overdue + 1 : 0;
    if (!moving) coarser = 0;
    else if (overdue === LATE) {
      coarser = Math.min(coarser + 1, COARSER.length - 1);
      overdue = 0;
    }
    return COARSER[coarser];
  }
  const inPixels = (ratio: number) => ({ width: Math.max(1, Math.round(size.width * ratio)), height: Math.max(1, Math.round(size.height * ratio)) });

  return {
    scene,
    marks,
    setSet(next) {
      if (next === set) return;
      rest();
      set = next;
      picture.setSet(set);
    },
    setQuality(next) {
      wanted = next;
      picture.setQuality(next);
    },
    setSize(width, height, ratio) {
      size = { width, height };
      sharp = ratio;
      const all = inPixels(sharp);
      renderer.setPixelRatio(1);
      renderer.setSize(all.width, all.height, false);
    },
    setGrid(on) {
      grid.visible = on;
    },
    ground: (ray) => set?.ground(ray) ?? null,
    draw({ camera, rect, lens, moving }: Sight) {
      rest();
      drawn = true;
      // While it plays, the pixels of a dense screen would cost the frames.
      const share = pace(moving), ratio = moving ? Math.min(1, sharp) * share : sharp;
      const area = { left: rect.left * ratio, top: rect.top * ratio, width: rect.width * ratio, height: rect.height * ratio };
      picture.begin(camera, { ...inPixels(ratio), area, lens });
      present();
      if (moving) {
        played = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
        gl.flush();
      } else refine();
    },
    marksChanged() {
      if (!drawn) return false;
      present();
      return true;
    },
    capture(camera, lens, width, height) {
      rest();
      drawn = false;
      picture.setQuality("fine");
      const into = new THREE.WebGLRenderTarget(width, height, { depthBuffer: false });
      try {
        picture.begin(camera, { width, height, lens });
        while (picture.layers < LAYERS) picture.more();
        picture.show(into);
        const raw = new Uint8Array(width * height * 4), image = new ImageData(width, height), row = width * 4;
        renderer.readRenderTargetPixels(into, 0, 0, width, height, raw);
        for (let y = 0; y < height; y++) image.data.set(raw.subarray((height - 1 - y) * row, (height - y) * row), y * row);
        return image;
      } finally {
        into.dispose();
        renderer.setRenderTarget(null);
        picture.setQuality(wanted);
      }
    },
    dispose() {
      rest();
      gl.deleteSync(played);
      picture.dispose();
      grid.dispose();
    },
  };
}
