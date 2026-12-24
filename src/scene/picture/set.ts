import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { HDRLoader } from "three/addons/loaders/HDRLoader.js";
import type { Vec3 } from "../../types";
import { partCopies, partFaces } from "./levels";

/** A set as core_daemon/scene_design/sets.py builds it; there it is written down what every field means. */
export interface SetLight {
  id: string;
  type: "sun" | "point" | "spot" | "area";
  color: Vec3;
  strength: number;
  at: Vec3;
  to?: Vec3;
  size?: number;
  angle?: number;
  range?: number;
  shadow: boolean;
}
export interface BuiltSet {
  /** Radiance in cd/m2 of a pixel of the sky picture that is 1. */
  scale: number;
  lights: SetLight[];
  haze: { color: Vec3; sky: boolean; density: number; falloff: number } | null;
  finish: { exposure: number; bloom: number; vignette: number };
  nodes: { name: string; shadow: boolean }[];
  bounds: [Vec3, Vec3];
  notes: string[];
}

/** What of a set can be looked at: its model, the picture of its sky, and what is written about it. */
export interface LoadedSet {
  about: BuiltSet;
  model: THREE.Group;
  /** All-round picture, ready for the graphics card, with smaller copies for blurred looks. */
  sky: THREE.DataTexture;
  /** Mean of the sky picture over all directions. */
  mean: Vec3;
  dispose(): void;
}

/** What a surface of 1 cd/m2 becomes before the tone curve. */
export const exposureOf = (ev: number) => 1 / (1.2 * 2 ** ev);

export async function loadSet(about: BuiltSet, glb: ArrayBuffer, hdr: ArrayBuffer): Promise<LoadedSet> {
  const picture = new HDRLoader().parse(hdr) as unknown as { width: number; height: number; data: Uint16Array };
  const sky = new THREE.DataTexture(picture.data, picture.width, picture.height, THREE.RGBAFormat, THREE.HalfFloatType);
  Object.assign(sky, {
    mapping: THREE.EquirectangularReflectionMapping, colorSpace: THREE.LinearSRGBColorSpace, flipY: true, wrapS: THREE.RepeatWrapping,
    magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, needsUpdate: true,
  });
  const mean: Vec3 = [0, 0, 0];
  let all = 0;
  for (let y = 4; y < picture.height; y += 8) {
    const weight = Math.sin(((y + 0.5) / picture.height) * Math.PI);
    for (let x = 4; x < picture.width; x += 8) {
      for (let c = 0; c < 3; c++) mean[c] += weight * THREE.DataUtils.fromHalfFloat(picture.data[(y * picture.width + x) * 4 + c]);
      all += weight;
    }
  }
  const { scene: model } = await new GLTFLoader().parseAsync(glb, ""), meshes: THREE.Mesh[] = [];
  model.traverse((o) => {
    if (o instanceof THREE.Mesh) meshes.push(o);
  });
  for (const mesh of meshes) {
    if (mesh instanceof THREE.InstancedMesh) partCopies(mesh);
    else partFaces(mesh);
  }
  const dark = new Set(about.nodes.filter((node) => !node.shadow).map((node) => node.name));
  for (const top of model.children) {
    const casts = !dark.has(top.userData.name ?? top.name);
    top.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      o.castShadow = casts;
      o.receiveShadow = true;
    });
  }
  model.updateMatrixWorld(true);
  return {
    about, model, sky,
    mean: mean.map((v) => v / all) as Vec3,
    dispose() {
      sky.dispose();
      disposeTree(model);
    },
  };
}

export function disposeTree(root: THREE.Object3D) {
  const parts = new Set<{ dispose(): void }>();
  root.traverse((o) => {
    if (!(o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.Line)) return;
    parts.add(o.geometry);
    if (o instanceof THREE.InstancedMesh) parts.add(o);
    for (const material of [o.material].flat() as THREE.Material[]) {
      parts.add(material);
      for (const value of Object.values(material)) if (value instanceof THREE.Texture) parts.add(value);
    }
  });
  for (const part of parts) part.dispose();
}
