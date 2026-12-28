import * as THREE from "three";
import { createContent, throwCamera } from "../scene/picture/content";
import type { GasSource } from "./gas";
import { createEffectOutput, type Inspection } from "./output";
import { readSceneLight, type EffectView } from "./player";

export type StageOptions = {
  eye: [number, number, number];
  target: [number, number, number];
  fov: number;
  // From 0 at night to 1 at noon; NEUTRAL when nobody says.
  daylight?: number;
  // Of the frames that are asked for, and of the start frames of actors and effects.
  fps: number;
  // Metres around the middle that have shadows; the ground loses itself behind them.
  reach: number;
};

/** Light from all around, brighter from above, so that what mirrors has something to mirror. */
function surroundings(renderer: THREE.WebGLRenderer) {
  const above = new THREE.Color(0xa8b8d0), below = new THREE.Color(0x4a4038), wide = 256, high = 128; // the faces the renderer makes of it are a quarter as wide, and it needs 16 pixels and more
  const pixels = new Float32Array(wide * high * 4), one = new THREE.Color();
  for (let y = 0; y < high; y++) {
    const up = Math.sin(((y + 0.5) / high - 0.5) * Math.PI);
    one.lerpColors(below, above, THREE.MathUtils.smoothstep(up, -0.15, 0.15));
    for (let x = 0; x < wide; x++) pixels.set([one.r, one.g, one.b, 1], (y * wide + x) * 4);
  }
  const picture = new THREE.DataTexture(pixels, wide, high, THREE.RGBAFormat, THREE.FloatType);
  picture.mapping = THREE.EquirectangularReflectionMapping;
  picture.magFilter = picture.minFilter = THREE.LinearFilter;
  picture.needsUpdate = true;
  const maker = new THREE.PMREMGenerator(renderer), light = maker.fromEquirectangular(picture);
  maker.dispose();
  picture.dispose();
  return { light, mean: above.add(below).multiplyScalar(0.5) };
}

/** Squares, light and dark in turn: `across` and `up` of them on a picture that lies over something once. */
function squares(across: number, up: number) {
  const picture = new THREE.DataTexture(new Uint8Array([40, 40, 40, 255, 215, 215, 215, 255, 215, 215, 215, 255, 40, 40, 40, 255]), 2, 2);
  picture.wrapS = picture.wrapT = THREE.RepeatWrapping;
  picture.repeat.set(across / 2, up / 2);
  picture.needsUpdate = true;
  return picture;
}

/** The light in which an effect is looked at for itself: what shines and what only takes light can both be seen. */
export const NEUTRAL = 0.35;

/** A plain place to look at effects and characters: ground, stand-ins, a key light and the workshop's picture output. Pictures of
 * whole scenes are taken by scene/picture/stills.ts. */
export function createEffectStage(canvas: HTMLCanvasElement, gas: GasSource, options: StageOptions) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const background = new THREE.Color();
  scene.background = background;
  scene.fog = new THREE.Fog(background, options.reach * 1.55, options.reach * 5.1);
  const wide = options.reach * 22;
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(wide, wide).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x57534e, roughness: 0.92 }),
  );
  const tiles = squares(wide * 4, wide * 4), wall = squares(48, 27);
  ground.receiveShadow = true;
  scene.add(ground);
  const key = new THREE.DirectionalLight(0xdfe8ff);
  key.position.set(-5.4, 10, 6.8).multiplyScalar(options.reach / 9);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = key.shadow.camera.bottom = -options.reach;
  key.shadow.camera.right = key.shadow.camera.top = options.reach;
  key.shadow.camera.far = options.reach * 4;
  key.shadow.bias = -0.0005;
  scene.add(key);
  const sky = surroundings(renderer), around = new THREE.Color();
  scene.environment = sky.light.texture;
  /** From 0 at night to 1 at noon, and below 0 darker than that night, down to nothing at all for -1 and for null. */
  function light(time: number | null) {
    const day = Math.max(0, time ?? -1), left = Math.min(1, 1 + (time ?? -1));
    background.setRGB(0.012, 0.014, 0.018).lerp(new THREE.Color(0.32, 0.35, 0.4), day).multiplyScalar(left);
    (scene.fog as THREE.Fog).color.copy(background);
    key.intensity = left * (0.35 + 2.4 * day);
    scene.environmentIntensity = (left * (0.12 + 1.1 * day)) / Math.PI;
    around.copy(sky.mean).multiplyScalar(scene.environmentIntensity);
  }
  light(options.daylight ?? NEUTRAL);
  /** Whether squares are on the ground and behind it. What only bends the picture of what is behind it is not seen before a plain place. */
  function rule(on: boolean) {
    scene.background = on ? wall : background;
    if ((ground.material.map !== null) === on) return;
    ground.material.map = on ? tiles : null;
    ground.material.needsUpdate = true;
  }
  const camera = new THREE.PerspectiveCamera(options.fov, 1, 0.05, options.reach * 22);
  const output = createEffectOutput(renderer);
  const target = new THREE.Vector3(...options.target), eye = new THREE.Vector3(...options.eye);
  const content = createContent(scene, gas, options.fps);
  return {
    renderer,
    camera,
    light,
    rule,
    addEffect: content.addEffect,
    changeEffect: content.changeEffect,
    addActor: content.addActor,
    setSize(width: number, height: number) {
      renderer.setPixelRatio(1);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      output.setSize();
    },
    look(from: [number, number, number], at: [number, number, number]) {
      eye.set(...from);
      target.set(...at);
    },
    render(frame: number, layers: Pick<EffectView, "only" | "without" | "counting"> & { coverage?: boolean; inspection?: Inspection } = {}) {
      const thrown = content.show(frame, eye, layers);
      camera.up.set(0, 1, 0);
      camera.position.copy(eye);
      camera.lookAt(target);
      throwCamera(camera, thrown);
      scene.updateMatrixWorld();
      readSceneLight(scene, around);
      output.render(scene, camera, layers.coverage ? { channel: "coverage", ev: 0 } : layers.inspection);
    },
    dispose() {
      output.dispose();
      content.dispose();
      sky.light.dispose();
      tiles.dispose();
      wall.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
