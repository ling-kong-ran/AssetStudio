import * as THREE from "three";
import type { GasSource } from "../../vfx/gas";
import { createContent, throwCamera } from "./content";
import { createPicture, LAYERS } from "./picture";
import type { LoadedSet } from "./set";
import { putCamera, type ShotCamera } from "./shots";

/** Takes pictures of a scene in its set, one frame after the other. The view of the director shows the same (Viewport.tsx). */
export function createStills(canvas: HTMLCanvasElement, gas: GasSource, set: LoadedSet, fps: number) {
  const renderer = createSceneRenderer(canvas, true);
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera();
  const picture = createPicture(renderer, scene), content = createContent(scene, gas, fps);
  picture.setSet(set);
  return {
    addActor: content.addActor,
    addEffect: content.addEffect,
    picture,
    take(frame: number, shot: ShotCamera, width: number, height: number, layers = LAYERS) {
      renderer.setSize(width, height, false);
      putCamera(camera, shot);
      throwCamera(camera, content.show(frame, camera.position));
      picture.begin(camera, { width, height, lens: shot.lens });
      while (picture.layers < layers) picture.more();
      picture.show(null);
    },
    dispose() {
      content.dispose();
      picture.dispose();
      set.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}

/** The settings a picture (picture.ts) counts on. */
export function createSceneRenderer(canvas: HTMLCanvasElement, keep = false) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance", preserveDrawingBuffer: keep });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  return renderer;
}
