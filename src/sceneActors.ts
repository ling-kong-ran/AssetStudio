import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/addons/loaders/GLTFLoader.js";
import { apiBytes, errorCode, errorPayload } from "./coreApi";
import { t } from "./i18n";
import { FPS } from "./sceneLimits";
import type { SceneActor } from "./types";
import { offsetFrom } from "./vfx/effect";
import { fileNodeName } from "./gltfNames";

export interface ActorMeta {
  bones: string[];
  clips: string[];
  demoMannequin?: boolean;
}

export interface ActorUnavailable {
  code: string;
  label: string;
  action: "retry" | "plans" | "login" | null;
  detail: string;
}

export interface ActorRuntime {
  assetId: string;
  root: THREE.Group;
  modelRoot: THREE.Group | null;
  mixer: THREE.AnimationMixer | null;
  clips: THREE.AnimationClip[];
  activeClipIndex: number;
  activeAction: THREE.AnimationAction | null;
  bones: THREE.Object3D[];
  loaded: boolean;
  disposed: boolean;
  unavailable: ActorUnavailable | null;
  retry(): void;
  update(actor: SceneActor, frame: number): void;
  getSocketWorldPosition(
    actor: SceneActor,
    boneName: string,
    mode: "follow" | "detach_at_start",
    currentFrame: number,
    out: THREE.Vector3,
  ): boolean;
  /** Where a bone, or the actor itself for `Root`, is at any frame of the scene, `offset` metres along its axes. Null while
   * the model is not there or has no such bone. Afterwards the actor may stand in another pose: `update` brings it back. */
  placeAt(actor: SceneActor, boneName: string, offset: [number, number, number], frame: number): [number, number, number] | null;
  pick(raycaster: THREE.Raycaster): number;
  dispose(): void;
}

const loader = new GLTFLoader();
type ActorSource = { bytes: ArrayBuffer; demoMannequin: boolean };
const rawBytesCache = new Map<string, Promise<ActorSource>>();

async function actorSource(assetId: string): Promise<ActorSource> {
  const id = encodeURIComponent(assetId);
  const bytes = await apiBytes("/assets/" + id + "/file");
  const size = new DataView(bytes).getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, size)));
  if (!json.meshes?.length && json.animations?.length) {
    throw Object.assign(
      new Error(t("该动作资产不含角色网格，请先在动作工坊重定向绑定角色")),
      { code: "CHARACTER_BINDING_REQUIRED" },
    );
  }
  return { bytes, demoMannequin: false };
}

function fetchAssetGlb(assetId: string): Promise<ActorSource> {
  let cached = rawBytesCache.get(assetId);
  if (!cached) {
    cached = actorSource(assetId).catch(
      (err) => {
        rawBytesCache.delete(assetId);
        throw err;
      },
    );
    rawBytesCache.set(assetId, cached);
  }
  return cached;
}

function disposeObjectTree(root: THREE.Object3D) {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  const textures = new Set<THREE.Texture>();
  root.traverse((obj) => {
    if (
      obj instanceof THREE.Mesh ||
      obj instanceof THREE.Points ||
      obj instanceof THREE.Line
    ) {
      geometries.add(obj.geometry);
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      mats.forEach((m) => materials.add(m));
    }
  });
  for (const mat of materials) {
    for (const val of Object.values(mat)) {
      if (val instanceof THREE.Texture) textures.add(val);
    }
    mat.dispose();
  }
  for (const tex of textures) tex.dispose();
  for (const geo of geometries) geo.dispose();
}

function findMatchingBone(
  bones: THREE.Object3D[],
  requested: string,
): THREE.Object3D | null {
  if (!requested || requested === "Root") return null;
  return bones.find((b) => fileNodeName(b) === requested) ?? null;
}

export function clearActorBytesCache(assetId?: string) {
  if (assetId) rawBytesCache.delete(assetId);
  else rawBytesCache.clear();
}

function unavailableFromError(err: unknown): ActorUnavailable {
  const code = errorCode(err) ?? "UNAVAILABLE";
  const payload = errorPayload(err);
  const lapsed = Boolean(payload?.subscriptionLapsed);
  const detail = err instanceof Error ? err.message : String(err);
  if (code === "ONLINE_REQUIRED" || code === "OFFLINE_NOT_CACHED") {
    return { code, label: t("需要联网"), action: "retry", detail };
  }
  if (code === "AUTH_REQUIRED" || code === "LICENCE_EXPIRED") {
    return { code, label: t("需登录"), action: "login", detail };
  }
  if (code === "CHARACTER_BINDING_REQUIRED") {
    return { code, label: t("需绑定角色"), action: null, detail };
  }
  if (code === "PRESET_WITHDRAWN") {
    // Taken down by the publisher: nothing to retry, buy or sign in for.
    return { code, label: t("已下架"), action: null, detail };
  }
  if (code === "NOT_ENTITLED") {
    return {
      code,
      label: lapsed ? t("订阅已到期") : t("需要商业授权"),
      action: "plans",
      detail,
    };
  }
  return { code, label: t("暂不可用"), action: "retry", detail };
}

function buildUnavailablePlaceholder(): { group: THREE.Group; hitMesh: THREE.Mesh } {
  const group = new THREE.Group();
  const boxGeo = new THREE.BoxGeometry(0.86, 1.68, 0.86);
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(boxGeo),
    new THREE.LineBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.85,
    }),
  );
  edges.position.y = 0.84;
  const hitMesh = new THREE.Mesh(
    boxGeo,
    new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      transparent: true,
      opacity: 0.08,
      depthWrite: false,
    }),
  );
  hitMesh.position.y = 0.84;
  group.add(edges, hitMesh);
  return { group, hitMesh };
}

export function createActorRuntime(
  actorId: string,
  assetId: string,
  onReady: (meta: ActorMeta) => void,
  onInvalidate: () => void,
): ActorRuntime {
  const root = new THREE.Group();
  root.name = `actor-root-${actorId}`;
  const meshes: THREE.Mesh[] = [];
  let gltfRef: GLTF | null = null;
  let placeholderGroup: THREE.Group | null = null;
  let lastEvalKey = "";
  let loadSeq = 0;

  function clearPlaceholder() {
    if (!placeholderGroup) return;
    root.remove(placeholderGroup);
    disposeObjectTree(placeholderGroup);
    placeholderGroup = null;
  }

  const runtime: ActorRuntime = {
    assetId,
    root,
    modelRoot: null,
    mixer: null,
    clips: [],
    activeClipIndex: -1,
    activeAction: null,
    bones: [],
    loaded: false,
    disposed: false,
    unavailable: null,
    retry() {
      if (runtime.disposed) return;
      rawBytesCache.delete(assetId);
      load();
    },

    update(actor, frame) {
      root.visible = actor.visible;
      root.position.set(actor.x, actor.y, actor.z);
      root.rotation.set(0, (actor.rotation * Math.PI) / 180, 0);
      root.scale.setScalar(actor.scale);
      if (!runtime.loaded || !runtime.mixer || !runtime.clips.length) {
        root.updateMatrixWorld(true);
        return;
      }
      const clipIdx = Math.max(
        0,
        Math.min(runtime.clips.length - 1, actor.clipIndex),
      );
      if (clipIdx !== runtime.activeClipIndex) {
        runtime.activeAction?.stop();
        const clip = runtime.clips[clipIdx];
        const action = runtime.mixer.clipAction(clip);
        action.reset();
        action.enabled = true;
        action.play();
        runtime.activeAction = action;
        runtime.activeClipIndex = clipIdx;
      }
      const clip = runtime.clips[clipIdx];
      const localSec = Math.max(0, (frame - actor.startFrame) / FPS) * actor.speed;
      const dur = Math.max(0.001, clip.duration);
      const t = actor.loop ? localSec % dur : Math.min(localSec, dur - 0.0001);
      const evalKey = `${clipIdx}:${t.toFixed(4)}`;
      if (evalKey !== lastEvalKey) {
        runtime.mixer.setTime(t);
        lastEvalKey = evalKey;
      }
      root.updateMatrixWorld(true);
    },

    getSocketWorldPosition(actor, boneName, mode, sampleFrame, out) {
      if (!boneName || boneName === "Root") {
        out.set(actor.x, actor.y, actor.z);
        return true;
      }
      if (!runtime.loaded) {
        return false;
      }
      const bone = findMatchingBone(runtime.bones, boneName);
      if (!bone) {
        return false;
      }
      if (mode === "detach_at_start" && runtime.mixer && runtime.clips.length) {
        // Sample bone world position at the skill trigger frame (sampleFrame), then restore current frame
        const savedKey = lastEvalKey;
        runtime.update(actor, sampleFrame);
        bone.getWorldPosition(out);
        if (savedKey) {
          const [, tStr] = savedKey.split(":");
          const tVal = Number(tStr);
          if (Number.isFinite(tVal)) {
            runtime.mixer.setTime(tVal);
            lastEvalKey = savedKey;
            root.updateMatrixWorld(true);
          }
        }
        return true;
      }
      root.updateMatrixWorld(true);
      bone.getWorldPosition(out);
      return true;
    },

    placeAt(actor, boneName, offset, frame) {
      if (!runtime.loaded) return null;
      const bone = boneName === "Root" ? root : findMatchingBone(runtime.bones, boneName);
      if (!bone) return null;
      runtime.update(actor, frame);
      return offsetFrom(bone.matrixWorld, offset);
    },

    pick(raycaster) {
      if (!root.visible || !meshes.length) return Infinity;
      root.updateMatrixWorld(true);
      const hits = raycaster.intersectObjects(meshes, false);
      return hits.length ? hits[0].distance : Infinity;
    },

    dispose() {
      runtime.disposed = true;
      runtime.mixer?.stopAllAction();
      runtime.mixer = null;
      clearPlaceholder();
      if (gltfRef) {
        disposeObjectTree(gltfRef.scene);
        gltfRef = null;
      }
      root.clear();
      meshes.length = 0;
      runtime.bones.length = 0;
    },
  };

  function markUnavailable(err: unknown) {
    const info = unavailableFromError(err);
    runtime.unavailable = info;
    if (!runtime.loaded && !placeholderGroup) {
      const ph = buildUnavailablePlaceholder();
      placeholderGroup = ph.group;
      meshes.push(ph.hitMesh);
      root.add(ph.group);
    }
    onInvalidate();
  }

  function load() {
    const seq = ++loadSeq;
    runtime.unavailable = null;
    clearPlaceholder();
    meshes.length = 0;
    void fetchAssetGlb(assetId)
      .then(({ bytes, demoMannequin }) => {
        if (runtime.disposed || seq !== loadSeq) return;
        loader.parse(
          bytes.slice(0),
          "",
          (gltf) => {
            if (runtime.disposed || seq !== loadSeq) {
              disposeObjectTree(gltf.scene);
              return;
            }
            clearPlaceholder();
            runtime.unavailable = null;
            gltfRef = gltf;
            const wrapper = new THREE.Group();
            wrapper.add(gltf.scene);

            // Normalize extreme scales (e.g. cm/mm external exports) & ground feet onto y=0
            gltf.scene.updateMatrixWorld(true);
            const box = new THREE.Box3().setFromObject(gltf.scene);
            const size = new THREE.Vector3();
            const center = new THREE.Vector3();
            if (!box.isEmpty()) {
              box.getSize(size);
              box.getCenter(center);
              const maxDim = Math.max(size.x, size.y, size.z);
              let normScale = 1.0;
              if (maxDim > 0.0001 && (maxDim < 0.35 || maxDim > 7.5)) {
                normScale = 2.0 / maxDim;
              }
              gltf.scene.scale.multiplyScalar(normScale);
              gltf.scene.position.set(
                -center.x * normScale,
                -box.min.y * normScale,
                -center.z * normScale,
              );
            }

            const boneNames: string[] = [];
            gltf.scene.traverse((obj) => {
              if (obj instanceof THREE.Mesh) {
                obj.frustumCulled = false;
                // Only the director's showcase stages have shadow-casting lights.
                obj.castShadow = true;
                obj.receiveShadow = true;
                meshes.push(obj);
                const mats = Array.isArray(obj.material)
                  ? obj.material
                  : [obj.material];
                for (const mat of mats) {
                  if (mat instanceof THREE.MeshStandardMaterial) {
                    mat.envMapIntensity = 0.85;
                    mat.needsUpdate = true;
                  }
                }
              }
              if (obj instanceof THREE.Bone) {
                runtime.bones.push(obj);
                const name = fileNodeName(obj);
                if (name && !boneNames.includes(name)) boneNames.push(name);
              }
            });
            // Also index named mesh/node sockets as fallback if no skeleton bones exist
            if (runtime.bones.length === 0) {
              gltf.scene.traverse((obj) => {
                const name = fileNodeName(obj);
                if (obj !== gltf.scene && name) {
                  runtime.bones.push(obj);
                  if (!boneNames.includes(name)) boneNames.push(name);
                }
              });
            }

            runtime.modelRoot = wrapper;
            root.add(wrapper);
            runtime.clips = gltf.animations ?? [];
            if (runtime.clips.length > 0) {
              runtime.mixer = new THREE.AnimationMixer(gltf.scene);
            }
            runtime.loaded = true;
            onReady({
              demoMannequin,
              bones: ["Root", ...boneNames],
              clips: runtime.clips.map((c, idx) => c.name || t("动作 {index}", { index: String(idx + 1) })),
            });
            onInvalidate();
          },
          (err) => {
            if (runtime.disposed || seq !== loadSeq) return;
            markUnavailable(err instanceof Error ? err : new Error(t("模型无法读取")));
          },
        );
      })
      .catch((err) => {
        if (runtime.disposed || seq !== loadSeq) return;
        markUnavailable(err);
      });
  }

  load();

  return runtime;
}
