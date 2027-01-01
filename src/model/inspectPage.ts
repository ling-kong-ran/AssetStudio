import * as THREE from "three";
import type { GLTF } from "three/addons/loaders/GLTFLoader.js";
import { bytes } from "../headlessBytes";
import { inspectMaterials, type SurfaceInspection } from "../modelInspection";
import { surfaceIds, type SurfaceId } from "./surfaceIds";
import { createStageBackdrop } from "../stageTokens";
import { fitLight, modelLoader, modelRenderer, prepareSurface, releaseModel, type LightingPreset,
  studioEnvironment, studioLights, validateSelfContained } from "./lighting";

type Triplet = [number, number, number];
type View = { center: Triplet; eye: Triplet; up: Triplet; orbit?: boolean; lighting?: LightingPreset;
              inspection?: SurfaceInspection } & (
  { perspective: { distance: number; focal: number; shiftX: number; shiftY: number } } |
  { span: number; depth: number }
);

/** Same square sensor and off-axis projection as the fitted Blender concept camera. */
function inspectionCamera(view: View, bounds: THREE.Box3) {
  const center = new THREE.Vector3(...view.center);
  const eye = new THREE.Vector3(...view.eye);
  let camera: THREE.PerspectiveCamera | THREE.OrthographicCamera;
  if ("perspective" in view) {
    const { distance, focal, shiftX, shiftY } = view.perspective;
    if (![distance, focal, shiftX, shiftY].every(Number.isFinite) || !(distance > 0 && focal > 0))
      throw Error("Invalid fitted camera");
    const radius = bounds.getBoundingSphere(new THREE.Sphere()).radius + bounds.getCenter(new THREE.Vector3()).distanceTo(center);
    const far = distance + 2 * radius;
    const near = Math.max(far / 1e6, distance - 2 * radius);
    camera = new THREE.PerspectiveCamera(THREE.MathUtils.radToDeg(2 * Math.atan(.5 / focal)), 1, near, far);
    camera.setViewOffset(1, 1, shiftX, -shiftY, 1, 1);
    camera.position.copy(center).addScaledVector(eye, distance);
  } else {
    const half = view.span / 2, reach = Math.max(view.span, view.depth);
    camera = new THREE.OrthographicCamera(-half, half, half, -half, .1 * reach, 4 * reach);
    camera.position.copy(center).addScaledVector(eye, 2 * reach);
  }
  camera.up.fromArray(view.up);
  camera.lookAt(center);
  return camera;
}

/** A marked edit reviews one mesh in its local frame. Its nodes can include other meshes or repeated instances. */
async function prototype(asset: GLTF, mesh: number) {
  const definition = asset.parser.json.meshes?.[mesh];
  if (!definition) throw Error(`Unknown mesh ${mesh}`);
  const source: THREE.Object3D = await asset.parser.getDependency("mesh", mesh);
  const group = new THREE.Group();
  const pieces = source instanceof THREE.Mesh ? [source] : source.children.slice(0, definition.primitives.length);
  for (const item of pieces) {
    if (item instanceof THREE.Mesh) group.add(new THREE.Mesh(item.geometry, item.material));
  }
  if (!group.children.length) throw Error(`Mesh ${mesh} has no triangles`);
  return group;
}

function surfaces(root: THREE.Object3D) {
  const seen = new Set<THREE.Material>();
  root.traverse((node) => {
    if (node instanceof THREE.Mesh)
      for (const material of Array.isArray(node.material) ? node.material : [node.material]) seen.add(material);
  });
  return Array.from(seen, m => ({
    alphaTest: m.alphaTest, blended: m.transparent, opacity: m.opacity,
    ...(m instanceof THREE.MeshStandardMaterial && {
      roughness: m.roughness, metalness: m.metalness, normalMap: !!m.normalMap, roughnessMap: !!m.roughnessMap,
      metalnessMap: !!m.metalnessMap, emissive: m.emissive.toArray(), emissiveIntensity: m.emissiveIntensity,
    }),
    ...(m instanceof THREE.MeshPhysicalMaterial && {
      transmission: m.transmission, transmissionMap: !!m.transmissionMap, ior: m.ior,
      thickness: m.thickness, thicknessMap: !!m.thicknessMap, clearcoat: m.clearcoat,
      clearcoatRoughness: m.clearcoatRoughness,
    }),
  }));
}

type Input = { size: number; mesh: number | null; sha256: string; locator?: SurfaceId[] };

export async function open({ size, mesh, sha256, locator }: Input) {
  const data = await bytes("/source.glb");
  const sum = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  if (Array.from(sum, x => x.toString(16).padStart(2, "0")).join("") !== sha256)
    throw Error("The model changed before rendering");
  validateSelfContained(data);
  const loader = modelLoader();
  const failed: string[] = [];
  loader.manager.onError = () => failed.push("texture");
  const asset = await loader.parseAsync(data, "");
  if (failed.length) throw Error(`Failed to load ${failed.length} embedded model resources`);
  const root = mesh === null ? asset.scene : await prototype(asset, mesh);
  const canvas = document.createElement("canvas");
  const renderer = modelRenderer(canvas);
  renderer.setPixelRatio(1);
  renderer.setSize(size, size, false);
  renderer.debug.onShaderError = (gl, program) => {
    throw Error(`WebGL material error: ${gl.getProgramInfoLog(program)}`);
  };
  const scene = new THREE.Scene();
  const backdrop = createStageBackdrop();
  if (!backdrop) throw Error("Could not create the model viewer background");
  scene.background = backdrop;
  const light = studioEnvironment(renderer, scene);
  const { key, apply } = studioLights(scene);
  prepareSurface(root, renderer);
  scene.add(root);
  const bounds = new THREE.Box3().setFromObject(root, true);
  if (bounds.isEmpty()) throw Error("Empty model");
  fitLight(key, bounds.getCenter(new THREE.Vector3()), Math.max(.5, bounds.getSize(new THREE.Vector3()).length() * .55));
  const materials = surfaces(root);
  if (!materials.length) throw Error("No renderable surfaces");
  if (locator && mesh !== null) throw Error("Surface IDs require the model's original nodes");
  const ids = locator && surfaceIds(renderer, asset, scene, size, locator);
  const through = materials.some(m => m.blended || m.alphaTest > 0 || (m.transmission ?? 0) > 0);
  // A known screen-space background makes transmission and cutouts visible even in an empty studio.
  const cells = new Uint8Array(8 * 8 * 4);
  for (let i = 0; i < 64; ++i) {
    const luminance = ((i & 1) ^ ((i >> 3) & 1)) ? 255 : 16;
    cells.set([luminance, luminance, luminance, 255], 4 * i);
  }
  const grid = new THREE.DataTexture(cells, 8, 8);
  grid.needsUpdate = true;
  const coverage = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false, side: THREE.DoubleSide });
  const black = new THREE.Color(0);
  const png = (camera: THREE.Camera) => {
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    if (gl.isContextLost()) throw Error("WebGL context lost");
    const error = gl.getError();
    if (error !== gl.NO_ERROR) throw Error(`WebGL failed to render the model (error ${error})`);
    return canvas.toDataURL("image/png");
  };
  return {
    materials,
    async draw(view: View) {
      const { orbit, lighting = "studio" } = view;
      apply(lighting, renderer);
      const camera = inspectionCamera(view, bounds);
      const restore = view.inspection && view.inspection !== "standard" ? inspectMaterials(root, view.inspection) : null;
      let color: string, transmission: string | null;
      try {
        color = png(camera);
        scene.background = grid;
        transmission = through && !orbit ? png(camera) : null;
      } finally {
        restore?.();
        scene.background = backdrop;
      }
      // Independent, opaque pass connects the viewer render to the CPU silhouette even on cutouts and transmission.
      scene.overrideMaterial = coverage;
      scene.background = black;
      const solid = png(camera);
      scene.overrideMaterial = null;
      scene.background = backdrop;
      return { color, solid, transmission, ...(ids && { locator: await ids.draw(camera) }) };
    },
    dispose() {
      ids?.dispose();
      releaseModel(asset);
      backdrop?.dispose();
      coverage.dispose();
      grid.dispose();
      key.shadow.dispose();
      light.envRT.dispose();
      light.pmrem.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
    },
  };
}
