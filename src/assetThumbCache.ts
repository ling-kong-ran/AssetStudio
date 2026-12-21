/**
 * Lightweight studio thumbnail fetcher + single-context offscreen Three.js renderer
 * with persistent server disk caching (GET/POST /assets/{id}/thumbnail).
 */
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { apiBytes, apiJson, post } from "./coreApi";

const memoryCache = new Map<string, string>();
const inflight = new Map<string, Promise<string | null>>();

type QueueItem = {
  assetId: string;
  resolve: (url: string | null) => void;
};

const renderQueue: QueueItem[] = [];
let queueRunning = false;

let sharedRenderer: THREE.WebGLRenderer | null = null;
const THUMB_SIZE = 256;

function ensureRenderer(): THREE.WebGLRenderer | null {
  if (typeof document === "undefined") return null;
  if (sharedRenderer) return sharedRenderer;
  try {
    const canvas = document.createElement("canvas");
    canvas.width = THUMB_SIZE;
    canvas.height = THUMB_SIZE;
    const r = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: false,
      preserveDrawingBuffer: true,
      powerPreference: "low-power",
    });
    r.setSize(THUMB_SIZE, THUMB_SIZE, false);
    r.setPixelRatio(1);
    r.outputColorSpace = THREE.SRGBColorSpace;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.15;
    sharedRenderer = r;
    return r;
  } catch {
    return null;
  }
}

function disposeObject(root: THREE.Object3D) {
  const geos = new Set<THREE.BufferGeometry>();
  const mats = new Set<THREE.Material>();
  const texs = new Set<THREE.Texture>();
  root.traverse((obj) => {
    if (obj instanceof THREE.Mesh) {
      geos.add(obj.geometry);
      const list = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of list) mats.add(m);
    }
  });
  for (const m of mats) {
    for (const v of Object.values(m)) {
      if (v instanceof THREE.Texture) texs.add(v);
    }
    m.dispose();
  }
  for (const t of texs) t.dispose();
  for (const g of geos) g.dispose();
}

async function renderGlbToDataUrl(assetId: string): Promise<string | null> {
  const renderer = ensureRenderer();
  if (!renderer) return null;
  try {
    const raw = await apiBytes(`/assets/${encodeURIComponent(assetId)}/file`);
    const loader = new GLTFLoader();
    const gltf = await loader.parseAsync(raw, "");

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#141924");

    // Soft studio 3-point lighting for crisp silhouettes & PBR sheen
    const hemi = new THREE.HemisphereLight(0xf3f7ff, 0x262e3d, 1.35);
    scene.add(hemi);
    const key = new THREE.DirectionalLight(0xfff6e8, 2.3);
    key.position.set(3.2, 4.4, 3.8);
    scene.add(key);
    const rim = new THREE.DirectionalLight(0x7cb8ff, 1.45);
    rim.position.set(-3.4, 2.6, -3.2);
    scene.add(rim);
    const fill = new THREE.DirectionalLight(0xdce8ff, 0.85);
    fill.position.set(-2.5, 1.2, 2.8);
    scene.add(fill);

    scene.add(gltf.scene);

    // Pose animated characters/skeletons at 35% of their primary clip for dynamic silhouette thumbnails
    if (gltf.animations && gltf.animations.length > 0) {
      const clip = gltf.animations[0];
      if (clip && clip.duration > 0) {
        const mixer = new THREE.AnimationMixer(gltf.scene);
        const action = mixer.clipAction(clip);
        action.play();
        mixer.setTime(clip.duration * 0.35);
      }
    }
    gltf.scene.updateMatrixWorld(true);

    let meshCount = 0;
    const bones: THREE.Bone[] = [];
    gltf.scene.traverse((obj) => {
      if (obj instanceof THREE.Mesh && obj.geometry) meshCount += 1;
      if (obj instanceof THREE.Bone) bones.push(obj);
    });

    let rigPreview: THREE.Group | null = null;
    const box = new THREE.Box3();
    if (meshCount > 0) {
      box.setFromObject(gltf.scene);
    }

    // Bone-only motion GLB: synthesize crisp articulated 3D skeleton pose preview so motion cards are never blank
    if ((meshCount === 0 || box.isEmpty()) && bones.length > 0) {
      rigPreview = new THREE.Group();
      const bonePositions: THREE.Vector3[] = [];
      const bPosA = new THREE.Vector3();
      const bPosB = new THREE.Vector3();
      for (const b of bones) {
        b.getWorldPosition(bPosA);
        bonePositions.push(bPosA.clone());
        box.expandByPoint(bPosA);
      }
      const bSize = new THREE.Vector3();
      box.getSize(bSize);
      const scaleRef = Math.max(bSize.x, bSize.y, bSize.z, 0.8);
      const jointR = scaleRef * 0.022;
      const limbR = scaleRef * 0.012;

      const jointGeo = new THREE.SphereGeometry(jointR, 10, 8);
      const jointMat = new THREE.MeshStandardMaterial({
        color: 0x38bdf8,
        emissive: 0x0ea5e9,
        emissiveIntensity: 0.45,
        roughness: 0.28,
        metalness: 0.35,
      });
      const limbMat = new THREE.MeshStandardMaterial({
        color: 0x94a3b8,
        emissive: 0x1d4ed8,
        emissiveIntensity: 0.22,
        roughness: 0.38,
        metalness: 0.45,
      });
      const upVec = new THREE.Vector3(0, 1, 0);
      const dirVec = new THREE.Vector3();

      for (const b of bones) {
        b.getWorldPosition(bPosA);
        const jMesh = new THREE.Mesh(jointGeo, jointMat);
        jMesh.position.copy(bPosA);
        rigPreview.add(jMesh);
        if (b.parent instanceof THREE.Bone) {
          b.parent.getWorldPosition(bPosB);
          dirVec.subVectors(bPosA, bPosB);
          const len = dirVec.length();
          if (len > scaleRef * 0.004 && len < scaleRef * 0.65) {
            const cyl = new THREE.Mesh(
              new THREE.CylinderGeometry(limbR * 0.72, limbR * 1.12, len, 7),
              limbMat,
            );
            cyl.position.copy(bPosB).addScaledVector(dirVec, 0.5);
            cyl.quaternion.setFromUnitVectors(upVec, dirVec.clone().normalize());
            rigPreview.add(cyl);
          }
        }
      }
      // Subtle luminous studio floor ring under posed skeleton
      const floorRing = new THREE.Mesh(
        new THREE.RingGeometry(scaleRef * 0.22, scaleRef * 0.25, 36),
        new THREE.MeshBasicMaterial({
          color: 0x38bdf8,
          transparent: true,
          opacity: 0.45,
          side: THREE.DoubleSide,
        }),
      );
      floorRing.rotation.x = -Math.PI / 2;
      floorRing.position.set(
        (box.min.x + box.max.x) * 0.5,
        box.min.y,
        (box.min.z + box.max.z) * 0.5,
      );
      rigPreview.add(floorRing);
      scene.add(rigPreview);
    }

    const center = new THREE.Vector3();
    const size = new THREE.Vector3();
    if (box.isEmpty()) {
      center.set(0, 0.5, 0);
      size.set(1, 1, 1);
    } else {
      box.getCenter(center);
      box.getSize(size);
    }
    const maxDim = Math.max(size.x, size.y, size.z, 0.05);
    const camera = new THREE.PerspectiveCamera(36, 1, maxDim * 0.01, maxDim * 60);
    const dist = (maxDim * 0.5) / Math.tan(THREE.MathUtils.degToRad(18)) * 1.38;
    const dir = new THREE.Vector3(0.58, 0.34, 0.78).normalize();
    camera.position.copy(center).addScaledVector(dir, dist);
    camera.lookAt(center);
    camera.updateProjectionMatrix();

    renderer.render(scene, camera);
    const dataUrl = renderer.domElement.toDataURL("image/png");

    scene.remove(gltf.scene);
    disposeObject(gltf.scene);
    if (rigPreview) {
      scene.remove(rigPreview);
      disposeObject(rigPreview);
    }

    // Fire-and-forget server disk cache upload so subsequent loads are instant
    void apiJson(`/assets/${encodeURIComponent(assetId)}/thumbnail`, post({ dataUrl })).catch(() => {});
    return dataUrl;
  } catch {
    return null;
  }
}

async function drainQueue() {
  if (queueRunning) return;
  queueRunning = true;
  try {
    while (renderQueue.length > 0) {
      const item = renderQueue.shift()!;
      const cached = memoryCache.get(item.assetId);
      if (cached) {
        item.resolve(cached);
        continue;
      }
      const url = await renderGlbToDataUrl(item.assetId);
      if (url) memoryCache.set(item.assetId, url);
      item.resolve(url);
      // Yield a frame between thumbnails so UI stays silky smooth
      await new Promise((r) => setTimeout(r, 35));
    }
  } finally {
    queueRunning = false;
  }
}

/**
 * Resolve a crisp 3D thumbnail URL for any GLB asset:
 * 1) In-memory cache
 * 2) Server cached PNG / Master 3D hero shot (GET /__studio/api/assets/{id}/thumbnail)
 * 3) Sequential offscreen Three.js render + server cache persistence
 */
export function getAssetThumbnail(assetId: string): Promise<string | null> {
  if (!assetId) return Promise.resolve(null);
  const hit = memoryCache.get(assetId);
  if (hit) return Promise.resolve(hit);
  const existing = inflight.get(assetId);
  if (existing) return existing;

  const p = (async () => {
    try {
      const serverUrl = `/__studio/api/assets/${encodeURIComponent(assetId)}/thumbnail`;
      const res = await fetch(serverUrl, { method: "GET" });
      if (res.status === 200) {
        const blob = await res.blob();
        if (blob.size >= 64) {
          const objUrl = URL.createObjectURL(blob);
          memoryCache.set(assetId, objUrl);
          return objUrl;
        }
      }
    } catch {
      // Fall through to offscreen Three.js render
    }

    return await new Promise<string | null>((resolve) => {
      renderQueue.push({ assetId, resolve });
      void drainQueue();
    });
  })().finally(() => {
    inflight.delete(assetId);
  });

  inflight.set(assetId, p);
  return p;
}
