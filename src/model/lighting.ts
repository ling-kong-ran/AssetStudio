import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/addons/loaders/GLTFLoader.js";
import { t } from "../i18n";

export type LightingPreset = "studio" | "rim" | "soft";

/** Bright, neutral softbox studio used for image-based lighting on the light viewport. */
function createLightStudioEnvironment(renderer: THREE.WebGLRenderer): {
  envRT: THREE.WebGLRenderTarget;
  pmrem: THREE.PMREMGenerator;
} {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#55585e");
  const plane = new THREE.PlaneGeometry();
  const materials: THREE.MeshBasicMaterial[] = [];
  const panel = (position: [number, number, number], w: number, h: number, color: number, gain: number) => {
    const material = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(gain), toneMapped: false });
    materials.push(material);
    const mesh = new THREE.Mesh(plane, material);
    mesh.scale.set(w, h, 1);
    mesh.position.set(...position);
    mesh.lookAt(0, 0, 0);
    scene.add(mesh);
    return mesh;
  };
  panel([3.4, 1.8, 3.2], 1.6, 5.5, 0xffffff, 5.2); // key softbox
  panel([-3.4, 1.2, 2.4], 1.4, 4.5, 0xf2f5ff, 2.4); // fill strip
  panel([-2.6, 1.4, -3.4], 0.9, 5, 0xffffff, 3.4); // rim strip
  panel([0, 4.2, 0], 4, 4, 0xffffff, 2.2).rotation.set(Math.PI / 2, 0, 0); // overhead
  panel([0, -3.5, 0], 30, 30, 0xb9bdc4, 0.9).rotation.set(-Math.PI / 2, 0, 0); // light floor bounce
  const pmrem = new THREE.PMREMGenerator(renderer);
  try {
    return { envRT: pmrem.fromScene(scene, 0.02), pmrem };
  } catch (error) {
    pmrem.dispose();
    throw error;
  } finally {
    plane.dispose();
    for (const m of materials) m.dispose();
  }
}

export const LIGHTING_PRESETS: Record<
  LightingPreset,
  {
    label: string;
    bg: string;
    exposure: number;
    envIntensity: number;
    hemiSky: number;
    hemiGround: number;
    hemiIntensity: number;
    keyColor: number;
    keyIntensity: number;
    keyPos: [number, number, number];
    rimColor: number;
    rimIntensity: number;
    rimPos: [number, number, number];
    fillColor: number;
    fillIntensity: number;
    fillPos: [number, number, number];
  }
> = {
  studio: {
    get label() { return t("明亮影棚"); },
    bg: "#e4e6ea",
    exposure: 1.0,
    envIntensity: 0.42,
    hemiSky: 0xffffff,
    hemiGround: 0xbfc4cc,
    hemiIntensity: 0.32,
    keyColor: 0xfff8ee,
    keyIntensity: 2.55,
    keyPos: [3.8, 6.2, 4.4],
    rimColor: 0xf4f7ff,
    rimIntensity: 1.35,
    rimPos: [-4.2, 3.6, -4.6],
    fillColor: 0xeef2fa,
    fillIntensity: 0.32,
    fillPos: [-3.2, 1.4, 3.5],
  },
  rim: {
    get label() { return t("电影逆光"); },
    bg: "#090d14",
    exposure: 1.12,
    envIntensity: 1.05,
    hemiSky: 0x8fb8ff,
    hemiGround: 0x12151f,
    hemiIntensity: 0.16,
    keyColor: 0xffd6a5,
    keyIntensity: 1.85,
    keyPos: [3.5, 5.0, 3.5],
    rimColor: 0x85aaff,
    rimIntensity: 3.1,
    rimPos: [-3.0, 4.4, -4.8],
    fillColor: 0x59b8ff,
    fillIntensity: 0.2,
    fillPos: [-4.0, 1.8, 2.2],
  },
  soft: {
    get label() { return t("柔和审模"); },
    bg: "#1b242c",
    exposure: 1.08,
    envIntensity: 1.1,
    hemiSky: 0xf2f8ff,
    hemiGround: 0x3b4852,
    hemiIntensity: 0.65,
    keyColor: 0xffffff,
    keyIntensity: 1.65,
    keyPos: [4.0, 6.5, 5.0],
    rimColor: 0xcde7ff,
    rimIntensity: 0.95,
    rimPos: [-4.0, 3.5, -3.5],
    fillColor: 0xffeeda,
    fillIntensity: 0.65,
    fillPos: [-3.5, 2.0, 3.8],
  },
};

export function validateSelfContained(bytes: ArrayBuffer) {
  if (bytes.byteLength < 20) throw Error(t("GLB 文件头不完整"));
  const view = new DataView(bytes);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2)
    throw Error(t("请选择 glTF 2.0 二进制模型（.glb）"));
  if (view.getUint32(8, true) !== bytes.byteLength)
    throw Error(t("GLB 文件长度与文件头不符"));
  const length = view.getUint32(12, true);
  if (view.getUint32(16, true) !== 0x4e4f534a || length > bytes.byteLength - 20)
    throw Error(t("GLB 缺少完整的场景描述"));
  const json = JSON.parse(
    new TextDecoder().decode(new Uint8Array(bytes, 20, length)),
  );
  if (json.asset?.version !== "2.0")
    throw Error(t("此模型需要 glTF 2.0 场景描述"));
  for (const item of [...(json.buffers ?? []), ...(json.images ?? [])]) {
    if (
      item.uri !== undefined &&
      !(typeof item.uri === "string" && /^data:/i.test(item.uri))
    ) {
      throw Error(t("模型含外部资源，请先将网格缓冲与贴图嵌入 GLB"));
    }
  }
}

export function releaseModel(gltf: GLTF) {
  const geometries = new Set<THREE.BufferGeometry>(),
    materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>(),
    bitmaps = new Set<ImageBitmap>(),
    skeletons = new Set<THREE.Skeleton>();
  for (const scene of gltf.scenes)
    scene.traverse((object) => {
      if (
        object instanceof THREE.Mesh ||
        object instanceof THREE.Points ||
        object instanceof THREE.Line
      ) {
        geometries.add(object.geometry);
        for (const material of Array.isArray(object.material)
          ? object.material
          : [object.material])
          materials.add(material);
      }
      if (object instanceof THREE.SkinnedMesh) skeletons.add(object.skeleton);
    });
  for (const material of materials) {
    for (const value of Object.values(material))
      if (value instanceof THREE.Texture) textures.add(value);
    material.dispose();
  }
  for (const texture of textures) {
    if (
      typeof ImageBitmap !== "undefined" &&
      texture.image instanceof ImageBitmap
    )
      bitmaps.add(texture.image);
    texture.dispose();
  }
  for (const bitmap of bitmaps) bitmap.close();
  for (const geometry of geometries) geometry.dispose();
  for (const skeleton of skeletons) skeleton.dispose();
}

export function modelRenderer(canvas: HTMLCanvasElement) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.75));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = LIGHTING_PRESETS.studio.exposure;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  return renderer;
}

export function modelLoader() {
  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    if (!/^(data:|blob:)/i.test(url)) throw Error(t("此模型含未嵌入的外部资源"));
    return url;
  });
  return new GLTFLoader(manager);
}

export function studioEnvironment(renderer: THREE.WebGLRenderer, scene: THREE.Scene) {
  const environment = createLightStudioEnvironment(renderer);
  scene.environment = environment.envRT.texture;
  scene.environmentIntensity = LIGHTING_PRESETS.studio.envIntensity;
  return environment;
}

export function studioLights(scene: THREE.Scene) {
  const hemi = new THREE.HemisphereLight(
    LIGHTING_PRESETS.studio.hemiSky,
    LIGHTING_PRESETS.studio.hemiGround,
    LIGHTING_PRESETS.studio.hemiIntensity,
  );
  scene.add(hemi);

  const key = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studio.keyColor,
    LIGHTING_PRESETS.studio.keyIntensity,
  );
  key.position.set(...LIGHTING_PRESETS.studio.keyPos);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.025;
  scene.add(key);
  scene.add(key.target);

  const rim = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studio.rimColor,
    LIGHTING_PRESETS.studio.rimIntensity,
  );
  rim.position.set(...LIGHTING_PRESETS.studio.rimPos);
  scene.add(rim);

  const fill = new THREE.DirectionalLight(
    LIGHTING_PRESETS.studio.fillColor,
    LIGHTING_PRESETS.studio.fillIntensity,
  );
  fill.position.set(...LIGHTING_PRESETS.studio.fillPos);
  scene.add(fill);
  const apply = (mode: LightingPreset, renderer: THREE.WebGLRenderer) => {
    const preset = LIGHTING_PRESETS[mode];
    renderer.toneMappingExposure = preset.exposure;
    scene.environmentIntensity = preset.envIntensity;
    hemi.color.setHex(preset.hemiSky);
    hemi.groundColor.setHex(preset.hemiGround);
    hemi.intensity = preset.hemiIntensity;
    for (const [light, label] of [[key, "key"], [rim, "rim"], [fill, "fill"]] as const) {
      light.color.setHex(preset[`${label}Color`]);
      light.intensity = preset[`${label}Intensity`];
      light.position.fromArray(preset[`${label}Pos`]);
    }
  };
  return { key, apply };
}

export function fitLight(key: THREE.DirectionalLight, center: THREE.Vector3, radius: number) {
  key.target.position.copy(center);
  key.shadow.camera.left = -radius * 1.6;
  key.shadow.camera.right = radius * 1.6;
  key.shadow.camera.top = radius * 1.6;
  key.shadow.camera.bottom = -radius * 1.6;
  key.shadow.camera.near = 0.1;
  key.shadow.camera.far = Math.max(25, radius * 12);
  key.shadow.camera.updateProjectionMatrix();
}

export function prepareSurface(root: THREE.Object3D, renderer: THREE.WebGLRenderer | null) {
  // Enable crisp anisotropic texture filtering, shadows, and IBL reflections on loaded PBR materials
  const maxAniso = renderer ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 1;
  root.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      const allTransparent = mats.length > 0 && mats.every((m) => m instanceof THREE.Material && m.transparent);
      node.castShadow = !allTransparent;
      node.receiveShadow = !allTransparent;
      for (const m of mats) {
        if (m instanceof THREE.MeshStandardMaterial) {
          if (m.transparent) {
            // Prevent alpha-blended eyelashes, eyebrows, and glossy corneas from z-fighting or turning blocky.
            m.depthWrite = false;
          }
          if (m.alphaTest > 0) {
            // Ensure 0-thickness alpha-tested cutout cards remain visible from both sides.
            m.side = THREE.DoubleSide;
          }
          if (m.aoMap) {
            const authored = Number.isFinite(m.aoMapIntensity) ? m.aoMapIntensity : 1.0;
            m.aoMapIntensity = Math.min(1.25, Math.max(0.0, authored));
          }
          for (const tex of [m.map, m.normalMap, m.roughnessMap, m.metalnessMap, m.emissiveMap, m.aoMap]) {
            if (tex) {
              tex.anisotropy = Math.max(tex.anisotropy || 1, maxAniso);
            }
          }
          m.needsUpdate = true;
        }
      }
    }
  });
}
