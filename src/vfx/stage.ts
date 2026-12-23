import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { offsetFrom, wayOf, type Way } from "./effect";
import { createEffectOutput } from "./output";
import { createEffectPlayer, readSceneLight, type EffectPlayer, type EffectView } from "./player";
import type { GasSource } from "./gas";

export type Placement = {
  position: [number, number, number];
  /** Degrees around the vertical axis. */
  rotation: number;
  scale: number;
  startFrame: number;
};
export type EffectPlacement = Placement & { intensity: number };
/** Keeps an effect at a bone of an actor, or at the actor itself when `bone` is empty, until `releaseFrame`. */
export type Hold = { actor: number; bone: string; releaseFrame: number | null };
/** An outside point that a bone of an actor moves, or the actor itself when `bone` is empty. `offset` is metres along its axes. */
export type OutsidePoint = { point: string; actor: number; bone: string; offset: [number, number, number] };
export type ActorPlacement = Placement & { clip: number; speed: number; loop: boolean; visible: boolean };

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

/** A plain place to look at effects and characters: ground, stand-ins, a key light and the workshop's picture output. */
export function createEffectStage(canvas: HTMLCanvasElement, gas: GasSource, options: StageOptions) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, preserveDrawingBuffer: true });
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const scene = new THREE.Scene();
  const background = new THREE.Color();
  scene.background = background;
  scene.fog = new THREE.Fog(background, 14, 46);
  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(200, 200).rotateX(-Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0x57534e, roughness: 0.92 }),
  );
  ground.receiveShadow = true;
  scene.add(ground);
  const key = new THREE.DirectionalLight(0xdfe8ff);
  key.position.set(-5.4, 10, 6.8);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  key.shadow.camera.left = key.shadow.camera.bottom = -9;
  key.shadow.camera.right = key.shadow.camera.top = 9;
  key.shadow.bias = -0.0005;
  const sky = new THREE.HemisphereLight(0xa8b8d0, 0x4a4038);
  scene.add(key, sky);
  /** From 0 at night to 1 at noon. Nothing at all for null. */
  function light(time: number | null) {
    const day = time ?? 0;
    background.setRGB(0.012, 0.014, 0.018).lerp(new THREE.Color(0.32, 0.35, 0.4), day).multiplyScalar(time === null ? 0 : 1);
    (scene.fog as THREE.Fog).color.copy(background);
    key.intensity = time === null ? 0 : 0.35 + 2.4 * day;
    sky.intensity = time === null ? 0 : 0.12 + 1.1 * day;
  }
  light(options.daylight);
  const figures = options.figures.map(() => figure());
  if (figures.length) scene.add(...figures);
  /** Where each of the figures of the options stands. */
  function place(places: [number, number][]) {
    if (places.length !== figures.length) throw new Error(`${places.length} places for ${figures.length} figures`);
    places.forEach(([x, z], i) => {
      figures[i].position.set(x, 0, z);
      figures[i].lookAt(0, 0, 0);
    });
  }
  place(options.figures);
  const camera = new THREE.PerspectiveCamera(options.fov, 1, 0.05, 200);
  const output = createEffectOutput(renderer);
  const moved = new THREE.Vector4(), target = new THREE.Vector3(...options.target);
  const eye = new THREE.Vector3(...options.eye);
  const effects: { player: EffectPlayer; place: EffectPlacement; root: THREE.Object3D; hold?: Hold; at?: THREE.Object3D; outside: Record<string, Way> }[] = [];
  const actors: { mixer?: THREE.AnimationMixer; action?: THREE.AnimationAction; length: number; place: ActorPlacement; root: THREE.Object3D }[] = [];
  const seat = (place: Placement) => {
    const root = new THREE.Group();
    root.position.set(...place.position);
    root.rotation.y = (place.rotation * Math.PI) / 180;
    root.scale.setScalar(place.scale);
    scene.add(root);
    return root;
  };
  const poseAt = ({ mixer, action, length, place }: (typeof actors)[number], frame: number) => {
    if (!mixer || !action) return;
    const seconds = (Math.max(0, frame - place.startFrame) / 30) * place.speed;
    // Set on the action: a mixer that is moved to the end of a clip begins it again.
    action.time = place.loop && length ? seconds % length : Math.min(seconds, length);
    mixer.update(0);
  };
  const nodeOf = (actor: number, bone: string) => {
    let at: THREE.Object3D | undefined = bone ? undefined : actors[actor].root;
    // The loader renames nodes and keeps the name of the file beside it.
    if (bone) actors[actor].root.traverse((o) => {
      if (!at && (o.userData.name ?? o.name) === bone) at = o;
    });
    if (!at) throw new Error(`No bone ${bone}`);
    return at;
  };
  return {
    renderer,
    camera,
    light,
    place,
    /** Actors an effect is held by have to be there first. */
    async addEffect(bytes: ArrayBuffer, place: EffectPlacement, hold?: Hold, points: OutsidePoint[] = []) {
      const player = createEffectPlayer(gas);
      const root = seat(place);
      root.add(player.group);
      const at = hold && nodeOf(hold.actor, hold.bone);
      const outside = Object.fromEntries(points.map(({ point, actor, bone, offset }) => {
        const node = nodeOf(actor, bone);
        return [point, wayOf((n) => {
          poseAt(actors[actor], place.startFrame + n);
          actors[actor].root.updateWorldMatrix(true, true);
          return offsetFrom(node.matrixWorld, offset);
        })];
      }));
      effects.push({ player, place, root, hold, at, outside });
      await player.load(bytes);
      if (player.errors.length) throw new Error(player.errors.join("; "));
      return player;
    },
    async addActor(bytes: ArrayBuffer, place: ActorPlacement) {
      const { scene: body, animations } = await new GLTFLoader().parseAsync(bytes, "");
      body.traverse((o) => {
        if (o instanceof THREE.Mesh) o.castShadow = o.receiveShadow = true;
      });
      const root = seat(place);
      root.add(body);
      const clip = animations[place.clip];
      const mixer = clip && new THREE.AnimationMixer(body);
      actors.push({ mixer, action: mixer?.clipAction(clip).play(), length: clip?.duration ?? 0, place, root });
    },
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
      // The ways of outside points pose the actors at other moments, so they come first.
      for (const { place, outside } of effects) for (const way of Object.values(outside)) way(Math.floor(frame - place.startFrame) + 2);
      for (const actor of actors) {
        poseAt(actor, frame);
        actor.root.visible = actor.place.visible;
      }
      camera.position.copy(eye);
      camera.up.set(0, 1, 0);
      camera.lookAt(target);
      scene.updateMatrixWorld();
      const shift = new THREE.Vector4();
      for (const { player, place, root, hold, at, outside } of effects) {
        if (at && (hold!.releaseFrame === null || frame <= hold!.releaseFrame)) {
          at.getWorldPosition(root.position);
          root.updateMatrixWorld();
        }
        player.update(frame - place.startFrame, { intensity: place.intensity, outside, ...layers });
        shift.add(player.shake(frame - place.startFrame, camera.position, moved));
      }
      camera.translateX(shift.x);
      camera.translateY(shift.y);
      camera.rotateZ((shift.w * Math.PI) / 180);
      readSceneLight(scene);
      output.render(scene, camera);
    },
    dispose() {
      effects.forEach(({ player }) => player.dispose());
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
