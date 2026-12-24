import * as THREE from "three";
import { createActorBody } from "../../src/scene/picture/actors";
import { partCopies, partFaces } from "../../src/scene/picture/levels";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { createSceneRenderer, createStills } from "../../src/scene/picture/stills";
import type { LoadedSet, SetLight } from "../../src/scene/picture/set";
import type { ShotCamera } from "../../src/scene/picture/shots";
import { createSetLook } from "../../src/viewport/setLook";

// Runs in the browser (scene-picture.spec.ts): small sets whose light can be worked out by hand.

type Three = [number, number, number];
export interface Plain {
  /** cd/m2 from everywhere above the horizon. */
  sky: number;
  lights?: SetLight[];
  /** Boxes: middle, size, and what share of the light they send back; `glow` in units of the picture instead. The picture of
   * their bumps leans up by `lean` degrees. */
  boxes?: { at: Three; size: Three; albedo?: number; glow?: number; lean?: number }[];
  haze?: LoadedSet["about"]["haze"];
  exposure: number;
  bloom?: number;
}
/** Of the floor and, if they say nothing else, of the boxes. */
export const ALBEDO = 0.5;
const SCALE = 100;

function set({ sky, lights = [], boxes = [], haze = null, exposure, bloom = 0 }: Plain): LoadedSet {
  const model = new THREE.Group();
  const add = (geometry: THREE.BufferGeometry, material: THREE.Material, at: Three) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(...at);
    mesh.castShadow = mesh.receiveShadow = true;
    model.add(mesh);
  };
  const plain = (albedo: number) => new THREE.MeshStandardMaterial({ color: new THREE.Color(albedo, albedo, albedo), roughness: 1, metalness: 0 });
  add(new THREE.PlaneGeometry(400, 400).rotateX(-Math.PI / 2), plain(ALBEDO), [0, 0, 0]);
  const leaning = (degrees: number) => {
    const angle = (degrees * Math.PI) / 180, bumps = new THREE.DataTexture(new Uint8Array([128, 128 + 127 * Math.sin(angle), 128 + 127 * Math.cos(angle), 255]), 1, 1);
    bumps.needsUpdate = true;
    return bumps;
  };
  for (const { at, size, albedo = ALBEDO, glow, lean } of boxes)
    add(new THREE.BoxGeometry(...size), glow ? new THREE.MeshBasicMaterial({ color: new THREE.Color(glow, glow, glow) }) : Object.assign(plain(albedo), lean ? { normalMap: leaning(lean) } : {}), at);
  model.updateMatrixWorld(true);
  const wide = 64, high = 32, data = new Uint16Array(wide * high * 4), one = THREE.DataUtils.toHalfFloat(1);
  for (let y = 0; y < high; y++) for (let x = 0; x < wide; x++) data.set([...Array(3).fill(THREE.DataUtils.toHalfFloat((y < high / 2 ? 1 : ALBEDO) * (sky / SCALE))), one], (y * wide + x) * 4);
  const picture = new THREE.DataTexture(data, wide, high, THREE.RGBAFormat, THREE.HalfFloatType);
  Object.assign(picture, { mapping: THREE.EquirectangularReflectionMapping, flipY: true, magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, needsUpdate: true });
  return {
    about: { scale: SCALE, lights, haze, finish: { exposure, bloom, vignette: 0 }, nodes: [], bounds: [[-200, 0, -200], [200, 3, 200]], notes: [] },
    model, sky: picture, mean: [sky / SCALE, sky / SCALE, sky / SCALE], dispose() {},
  };
}

/** A camera at a place that looks at another; everything is sharp unless `fStop` says how little is. */
function camera([eye, at, fov = 30, fStop = null]: [Three, Three, number?, (number | null)?]): ShotCamera {
  const lens = new THREE.PerspectiveCamera(), to = new THREE.Vector3(...at);
  lens.position.set(...eye);
  if (Math.abs(to.clone().sub(lens.position).normalize().y) > 0.999) lens.up.set(0, 0, -1);
  lens.lookAt(to);
  return { position: eye, rotation: lens.quaternion.toArray() as number[], fov, lens: { focus: to.distanceTo(lens.position), fStop, sensor: 24 } };
}

const fresh = (width: number, height: number) => {
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  canvas.style.cssText = `position:fixed;left:0;top:0;width:${width}px;height:${height}px`;
  document.body.replaceChildren(canvas);
  return canvas;
};
const noGas = async () => { throw new Error("no gas here"); };
function pixels(from: CanvasImageSource, width: number, height: number) {
  const to = Object.assign(document.createElement("canvas"), { width, height }).getContext("2d")!;
  to.drawImage(from, 0, 0);
  return Array.from(to.getImageData(0, 0, width, height).data);
}

export type View = Parameters<typeof camera>[0];
/** RGBA of a still, from its upper left corner. */
export function still(plain: Plain, view: View, width: number, height: number) {
  const canvas = fresh(width, height), stills = createStills(canvas, noGas, set(plain), 30);
  stills.take(0, camera(view), width, height);
  const out = pixels(canvas, width, height);
  stills.dispose();
  return out;
}

/** Three hundred copies of a model on the ground, as they come in the file of a set or parted, and the triangles that one drawing takes. */
export function field(kind: "stone" | "grass", parted: boolean, plain: Plain, view: View, width: number, height: number) {
  const canvas = fresh(width, height), built = set(plain), stills = createStills(canvas, noGas, built, 30), count = 300;
  const blades = Array.from({ length: 60 }, (_, i) => new THREE.PlaneGeometry(0.006, 0.4).translate(0, 0.2, 0).rotateY(i * 1.3).translate(0.25 * Math.sin(i * 2.4), 0, 0.25 * Math.cos(i * 4.1)));
  const shape = kind === "stone" ? new THREE.SphereGeometry(0.3, 48, 36) : mergeGeometries(blades), dealt = new THREE.Object3D();
  const copies = new THREE.InstancedMesh(shape, new THREE.MeshStandardMaterial({ color: 0x808080, roughness: 1, side: THREE.DoubleSide }), count);
  for (let i = 0; i < count; i++) {
    const far = 1.2 * Math.sqrt(i + 1), way = i * 2.39996;
    dealt.position.set(far * Math.cos(way), 0, far * Math.sin(way));
    dealt.rotation.y = i;
    dealt.scale.setScalar(0.6 + 0.4 * Math.sin(i * 7));
    dealt.updateMatrix();
    copies.setMatrixAt(i, dealt.matrix);
  }
  built.model.add(copies);
  if (parted) partCopies(copies);
  for (const o of built.model.children) o.castShadow = o.receiveShadow = true;
  built.model.updateMatrixWorld(true);
  stills.take(0, camera(view), width, height, 1);
  const { triangles } = stills.picture.cost;
  stills.take(0, camera(view), width, height);
  const shot = pixels(canvas, width, height);
  stills.dispose();
  return { shot, triangles };
}

/** Hilly land of 80000 triangles that reaches far around the camera, as it comes or parted, and the triangles that one drawing takes. */
export function land(parted: boolean, plain: Plain, view: View, width: number, height: number) {
  const canvas = fresh(width, height), built = set(plain), stills = createStills(canvas, noGas, built, 30);
  const shape = new THREE.PlaneGeometry(300, 300, 200, 200).rotateX(-Math.PI / 2), { position } = shape.attributes;
  for (let i = 0; i < position.count; i++) position.setY(i, 0.05 + 4 * Math.sin(position.getX(i) / 9) ** 2 * Math.cos(position.getZ(i) / 14) ** 2 * Math.min(1, Math.hypot(position.getX(i), position.getZ(i)) / 40));
  shape.computeVertexNormals();
  const hills = new THREE.Mesh(shape, new THREE.MeshStandardMaterial({ color: 0x808080, roughness: 1 }));
  built.model.add(hills);
  if (parted) partFaces(hills);
  for (const o of built.model.children) o.castShadow = o.receiveShadow = true;
  built.model.updateMatrixWorld(true);
  stills.take(0, camera(view), width, height, 1);
  const { triangles } = stills.picture.cost, shot = pixels(canvas, width, height);
  stills.dispose();
  return { shot, triangles };
}

/** An arm of two bones that bends and grows: how far its farthest point is from the middle of the ball around it, and how far that reaches. */
export function arm(bend: number, grown: number) {
  const shape = new THREE.CylinderGeometry(0.1, 0.1, 2, 8, 20).translate(0, 1, 0), { position } = shape.attributes, lower = new THREE.Bone(), upper = new THREE.Bone();
  const along = Array.from({ length: position.count }, (_, i) => Math.min(1, Math.max(0, position.getY(i) - 0.5)));
  shape.setAttribute("skinIndex", new THREE.Uint16BufferAttribute(along.flatMap(() => [0, 1, 0, 0]), 4));
  shape.setAttribute("skinWeight", new THREE.Float32BufferAttribute(along.flatMap((up) => [1 - up, up, 0, 0]), 4));
  const mesh = new THREE.SkinnedMesh(shape, new THREE.MeshStandardMaterial()), scene = new THREE.Group(), root = new THREE.Group();
  upper.position.y = 1;
  scene.add(lower.add(upper), mesh);
  scene.scale.setScalar(0.5);
  scene.updateMatrixWorld(true);
  mesh.bind(new THREE.Skeleton([lower, upper]));
  const body = createActorBody(root, { scene, animations: [] });
  upper.rotation.z = bend;
  upper.scale.setScalar(grown);
  body.pose({ id: "arm", x: 0, y: 0, z: 0, rotation: 0, scale: 1, pivot: [0, 0, 0], visible: true, clipIndex: 0, startFrame: 0, speed: 1, loop: true }, 0, 30);
  const { center, radius } = mesh.boundingSphere!, at = new THREE.Vector3();
  const farthest = along.reduce((most, _, i) => Math.max(most, mesh.getVertexPosition(i, at).distanceTo(center)), 0);
  return { farthest, radius };
}

/** What the view of the director shows once it is calm, with `around` pixels above and below the picture, and what it keeps. */
export async function view(plain: Plain, from: View, width: number, height: number, around: number, quality: "fast" | "fine") {
  const canvas = fresh(width, height + 2 * around), renderer = createSceneRenderer(canvas, true), look = createSetLook(renderer, quality);
  const shot = camera(from), eye = new THREE.PerspectiveCamera(), built = set(plain);
  const opened = (high: number) => {
    eye.position.fromArray(shot.position);
    eye.quaternion.fromArray(shot.rotation);
    Object.assign(eye, { fov: (Math.atan((Math.tan((shot.fov * Math.PI) / 360) * high) / height) * 360) / Math.PI, aspect: width / high, near: 0.05, far: 4000 });
    eye.updateProjectionMatrix();
    eye.updateMatrixWorld();
    return eye;
  };
  look.setSize(width, height + 2 * around, 1);
  look.setGrid(false);
  look.setSet(built);
  look.scene.updateMatrixWorld(true);
  look.draw({ camera: opened(height + 2 * around), rect: { left: 0, top: around, width, height }, lens: shot.lens, moving: false });
  let last = "", same = 0;
  while (same < 10) {
    await new Promise((done) => requestAnimationFrame(done));
    const now = canvas.toDataURL();
    same = now === last ? same + 1 : 0;
    last = now;
  }
  const all = pixels(canvas, width, height + 2 * around).slice(around * width * 4, (around + height) * width * 4);
  const kept = Array.from(look.capture(opened(height), shot.lens, width, height).data);
  look.dispose();
  renderer.dispose();
  renderer.forceContextLoss();
  return { live: all, kept };
}

/** How wide the view draws a scene after twenty frames of playing on a graphics card that is late with every one of them or with none, and once it stands still. */
export function playing(late: boolean, plain: Plain, from: View, width: number, height: number) {
  const canvas = fresh(width, height), renderer = createSceneRenderer(canvas, true), look = createSetLook(renderer, "fast"), shot = camera(from);
  const gl = renderer.getContext() as WebGL2RenderingContext, make = gl.renderbufferStorageMultisample.bind(gl), eye = new THREE.PerspectiveCamera(shot.fov, width / height, 0.05, 4000);
  let wide = 0;
  gl.renderbufferStorageMultisample = (target, samples, format, w, h) => {
    wide = w;
    make(target, samples, format, w, h);
  };
  gl.clientWaitSync = () => (late ? gl.TIMEOUT_EXPIRED : gl.CONDITION_SATISFIED);
  eye.position.fromArray(shot.position);
  eye.quaternion.fromArray(shot.rotation);
  look.setSize(width, height, 1);
  look.setSet(set(plain));
  look.scene.updateMatrixWorld(true);
  const draw = (moving: boolean) => (look.draw({ camera: eye, rect: { left: 0, top: 0, width, height }, lens: shot.lens, moving }), wide);
  const widths = [...Array.from({ length: 20 }, () => draw(true)), draw(false)];
  look.dispose();
  renderer.dispose();
  renderer.forceContextLoss();
  return { played: widths[19], stood: widths[20] };
}
