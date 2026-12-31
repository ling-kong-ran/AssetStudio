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
  /** `model`: a model of the library. It shines as it does as an actor, whatever the exposure; everything else shines in cd/m2. */
  nodes: { name: string; shadow: boolean; model?: boolean }[];
  bounds: [Vec3, Vec3];
  notes: string[];
}

/** What of a set can be looked at: its model, the picture of its sky, and what is written about it. */
export interface LoadedSet {
  about: BuiltSet;
  model: THREE.Group;
  /** All-round picture, ready for the graphics card, with smaller copies for blurred looks. */
  sky: THREE.DataTexture;
  /** Where a ray meets the ground first. */
  ground(ray: THREE.Raycaster): THREE.Vector3 | null;
  dispose(): void;
}

/** What the builder calls the ground among the nodes. */
const GROUND = "ground";

/** What a surface of 1 cd/m2 becomes before the tone curve. */
export const exposureOf = (ev: number) => 1 / (1.2 * 2 ** ev);

export async function loadSet(about: BuiltSet, glb: ArrayBuffer, hdr: ArrayBuffer): Promise<LoadedSet> {
  const picture = new HDRLoader().parse(hdr) as unknown as { width: number; height: number; data: Uint16Array };
  const sky = new THREE.DataTexture(picture.data, picture.width, picture.height, THREE.RGBAFormat, THREE.HalfFloatType);
  Object.assign(sky, {
    mapping: THREE.EquirectangularReflectionMapping, colorSpace: THREE.LinearSRGBColorSpace, flipY: true, wrapS: THREE.RepeatWrapping,
    magFilter: THREE.LinearFilter, minFilter: THREE.LinearMipmapLinearFilter, generateMipmaps: true, needsUpdate: true,
  });
  const { scene: model } = await new GLTFLoader().parseAsync(glb, ""), meshes: THREE.Mesh[] = [], glowing = new Set<THREE.MeshStandardMaterial>();
  const nodes = new Map(about.nodes.map((node) => [node.name, node]));
  for (const top of model.children) {
    const node = nodes.get(top.userData.name ?? top.name);
    if (!node) throw new Error(`No node ${top.name} in the list of the set`);
    top.traverse((o) => {
      if (!(o instanceof THREE.Mesh)) return;
      meshes.push(o);
      o.castShadow = node.shadow;
      o.receiveShadow = true;
      if (!node.model) for (const material of [o.material].flat()) if (material instanceof THREE.MeshStandardMaterial) glowing.add(material);
    });
  }
  for (const material of glowing) material.emissiveIntensity *= exposureOf(about.finish.exposure);
  for (const mesh of meshes) {
    if (mesh instanceof THREE.InstancedMesh) partCopies(mesh);
    else partFaces(mesh);
  }
  model.updateMatrixWorld(true);
  const ground = model.children.filter((o) => o.name === GROUND);
  return {
    about, model, sky,
    ground: (ray) => ray.intersectObjects(ground)[0]?.point ?? null,
    dispose() {
      sky.dispose();
      disposeTree(model);
    },
  };
}

/** A second viewport needs its own graph, shader hooks and uniforms. Geometry, maps and sky remain owned by the source. */
export function anotherView(source: LoadedSet): LoadedSet {
  const model = source.model.clone(true);
  const materials = new Map<THREE.Material, THREE.Material>();
  const copy = (material: THREE.Material) => {
    if (!materials.has(material)) materials.set(material, material.clone());
    return materials.get(material)!;
  };
  model.traverse(node => {
    if (!(node instanceof THREE.Mesh)) return;
    node.material = Array.isArray(node.material) ? node.material.map(copy) : copy(node.material);
  });
  return { ...source, model, dispose() {
    for (const material of materials.values()) material.dispose();
    model.traverse(node => { if (node instanceof THREE.InstancedMesh) node.dispose(); });
  } };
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
