import * as THREE from "three";
import { createContent, throwCamera } from "../scene/picture/content";
import type { GasSource } from "./gas";
import { createEffectOutput } from "./output";
import { readSceneLight, type EffectView } from "./player";

export type StageOptions = {
  // Stand-ins as tall as a person, at these places on the ground, so that light, size and shadow can be judged.
  figures: [number, number][];
  eye: [number, number, number];
  target: [number, number, number];
  fov: number;
  // 0 is night, 1 a bright studio, -1 has no light at all.
  daylight: number;
  // Of the frames that are asked for, and of the start frames of actors and effects.
  fps: number;
  // Metres around the middle that have shadows; the ground loses itself behind them.
  reach: number;
};

function figure() {
  const group = new THREE.Group();
  const cloth = new THREE.MeshStandardMaterial({ color: 0x8d8a86, roughness: 0.75 });
  const add = (geometry: THREE.BufferGeometry, x: number, y: number, z: number, tilt = 0) => {
    const mesh = new THREE.Mesh(geometry, cloth);
    mesh.position.set(x, y, z);
    mesh.rotation.z = tilt;
    mesh.castShadow = mesh.receiveShadow = true;
    group.add(mesh);
  };
  add(new THREE.SphereGeometry(0.115, 24, 16), 0, 1.66, 0);
  add(new THREE.CapsuleGeometry(0.17, 0.36, 8, 20), 0, 1.22, 0);
  add(new THREE.CapsuleGeometry(0.14, 0.12, 8, 20), 0, 0.92, 0);
  for (const s of [-1, 1]) {
    add(new THREE.CapsuleGeometry(0.075, 0.7, 6, 14), 0.1 * s, 0.45, 0, 0.03 * s);
    add(new THREE.CapsuleGeometry(0.052, 0.5, 6, 14), 0.27 * s, 1.14, 0, 0.16 * s);
  }
  return group;
}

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
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(options.reach * 22, options.reach * 22).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x57534e, roughness: 0.92 }),
  );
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
  const sky = new THREE.HemisphereLight(0xa8b8d0, 0x4a4038);
  scene.add(key, sky);
  /** From 0 at night to 1 at noon, and below 0 darker than that night, down to nothing at all for -1 and for null. */
  function light(time: number | null) {
    const day = Math.max(0, time ?? -1), left = Math.min(1, 1 + (time ?? -1));
    background.setRGB(0.012, 0.014, 0.018).lerp(new THREE.Color(0.32, 0.35, 0.4), day).multiplyScalar(left);
    (scene.fog as THREE.Fog).color.copy(background);
    key.intensity = left * (0.35 + 2.4 * day);
    sky.intensity = left * (0.12 + 1.1 * day);
  }
  light(options.daylight);
  const figures = options.figures.map(() => figure());
  if (figures.length) scene.add(...figures);
  /** Where the figures of the options stand. Those that are left over are not shown. */
  function place(places: [number, number][]) {
    if (places.length > figures.length) throw new Error(`${places.length} places for ${figures.length} figures`);
    figures.forEach((one, i) => (one.visible = i < places.length));
    places.forEach(([x, z], i) => {
      figures[i].position.set(x, 0, z);
      figures[i].lookAt(0, 0, 0);
    });
  }
  place(options.figures);
  const camera = new THREE.PerspectiveCamera(options.fov, 1, 0.05, options.reach * 22);
  const output = createEffectOutput(renderer);
  const target = new THREE.Vector3(...options.target), eye = new THREE.Vector3(...options.eye);
  const content = createContent(scene, gas, options.fps);
  return {
    renderer,
    camera,
    light,
    place,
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
    render(frame: number, layers: Pick<EffectView, "only" | "without" | "counting"> = {}) {
      const thrown = content.show(frame, eye, layers);
      camera.up.set(0, 1, 0);
      camera.position.copy(eye);
      camera.lookAt(target);
      throwCamera(camera, thrown);
      scene.updateMatrixWorld();
      readSceneLight(scene);
      output.render(scene, camera);
    },
    dispose() {
      content.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
