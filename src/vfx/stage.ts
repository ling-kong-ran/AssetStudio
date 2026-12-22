import * as THREE from "three";
import { createEffectOutput } from "./output";
import { createEffectPlayer, sceneLight } from "./player";
import type { GasSource } from "./gas";

export type StageOptions = {
  // Stand-ins as tall as a person, at these places on the ground, so that light, size and shadow can be judged.
  figures: [number, number][];
  eye: [number, number, number];
  target: [number, number, number];
  fov: number;
  // 0 is night, 1 a bright studio.
  daylight: number;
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

/** A plain place to look at one effect: ground, stand-ins, a key light and the workshop's picture output. */
export function createEffectStage(canvas: HTMLCanvasElement, gas: GasSource, options: StageOptions) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const day = options.daylight;
  scene.background = new THREE.Color(0.012, 0.014, 0.018).lerp(new THREE.Color(0.32, 0.35, 0.4), day);
  scene.fog = new THREE.Fog(scene.background, 14, 46);
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(200, 200).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x57534e, roughness: 0.92 }),
  );
  ground.receiveShadow = true;
  scene.add(ground);
  const key = new THREE.DirectionalLight(0xdfe8ff, 0.35 + 2.4 * day);
  key.position.set(-5.4, 10, 6.8);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = key.shadow.camera.bottom = -9;
  key.shadow.camera.right = key.shadow.camera.top = 9;
  key.shadow.bias = -0.0005;
  const sky = new THREE.HemisphereLight(0xa8b8d0, 0x4a4038, 0.12 + 1.1 * day);
  scene.add(key, sky);
  sceneLight.keyDirection.value.copy(key.position).normalize();
  sceneLight.keyColor.value.copy(key.color).multiplyScalar(key.intensity / Math.PI);
  sceneLight.ambient.value.copy(sky.color).multiplyScalar(sky.intensity / Math.PI);
  for (const [x, z] of options.figures) {
    const stand = figure();
    stand.position.set(x, 0, z);
    stand.lookAt(0, 0, 0);
    scene.add(stand);
  }
  const player = createEffectPlayer(gas);
  scene.add(player.group);
  const camera = new THREE.PerspectiveCamera(options.fov, 1, 0.05, 200);
  const output = createEffectOutput(renderer);
  const moved = new THREE.Vector4(), target = new THREE.Vector3(...options.target);
  return {
    player,
    renderer,
    camera,
    setSize(width: number, height: number) {
      renderer.setPixelRatio(1);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      output.setSize();
    },
    render(frame: number, intensity = 1) {
      player.update(frame, { intensity });
      camera.position.set(...options.eye);
      camera.up.set(0, 1, 0);
      camera.lookAt(target);
      player.shake(frame, camera.position, moved);
      camera.translateX(moved.x);
      camera.translateY(moved.y);
      camera.rotateZ((moved.w * Math.PI) / 180);
      output.render(scene, camera);
    },
  };
}
