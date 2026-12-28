import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { apiBytes, errorCode, errorPayload } from "./coreApi";
import { t } from "./i18n";
import type { SceneActor } from "./types";
import { createActorBody, stand, WHOLE, type ActorBody } from "./scene/picture/actors";
import { disposeTree } from "./scene/picture/set";

export interface ActorMeta {
  assetId: string;
  bones: string[];
  clips: string[];
  demoMannequin?: boolean;
  unavailable?: ActorUnavailable;
  retry?: () => void;
}

export interface ActorUnavailable {
  code: string;
  label: string;
  action: "retry" | "plans" | "login" | null;
  detail: string;
}

export interface ActorRuntime {
  assetId: string;
  /** Stands where the actor stands, turned and scaled like it. */
  root: THREE.Group;
  /** The model with its motions. Null while it is not there. */
  body: ActorBody | null;
  disposed: boolean;
  unavailable: ActorUnavailable | null;
  retry(): void;
  /** Shows the actor as it is at a frame of a scene with `fps` frames a second. */
  update(actor: SceneActor, frame: number, fps: number): void;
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
  onMeta: (meta: ActorMeta) => void,
  onInvalidate: () => void,
): ActorRuntime {
  const root = new THREE.Group();
  root.name = `actor-root-${actorId}`;
  let placeholder: ReturnType<typeof buildUnavailablePlaceholder> | null = null;
  let loadSeq = 0;

  function clearPlaceholder() {
    if (!placeholder) return;
    root.remove(placeholder.group);
    disposeTree(placeholder.group);
    placeholder = null;
  }

  const runtime: ActorRuntime = {
    assetId,
    root,
    body: null,
    disposed: false,
    unavailable: null,
    retry() {
      if (runtime.disposed) return;
      rawBytesCache.delete(assetId);
      load();
    },
    update(actor, frame, fps) {
      root.visible = actor.visible;
      stand(root, actor);
      runtime.body?.pose(actor, frame, fps);
      root.updateMatrixWorld(true);
    },
    pick(raycaster) {
      const meshes = runtime.body?.meshes ?? (placeholder ? [placeholder.hitMesh] : []);
      if (!root.visible || !meshes.length) return Infinity;
      root.updateMatrixWorld(true);
      return raycaster.intersectObjects(meshes, false)[0]?.distance ?? Infinity;
    },
    dispose() {
      runtime.disposed = true;
      runtime.body?.stop();
      clearPlaceholder();
      if (runtime.body) disposeTree(runtime.body.model);
      runtime.body = null;
      root.clear();
    },
  };

  function markUnavailable(err: unknown) {
    const info = unavailableFromError(err);
    runtime.unavailable = info;
    onMeta({ assetId, bones: [], clips: [], unavailable: info, retry: info.action === "retry" ? runtime.retry : undefined });
    if (!runtime.body && !placeholder) {
      placeholder = buildUnavailablePlaceholder();
      root.add(placeholder.group);
    }
    onInvalidate();
  }

  function load() {
    const seq = ++loadSeq;
    runtime.unavailable = null;
    clearPlaceholder();
    // Invalidate the previous list before a replacement or a retry can be picked from it.
    onMeta({ assetId, bones: [], clips: [] });
    void fetchAssetGlb(assetId)
      .then(({ bytes, demoMannequin }) => {
        if (runtime.disposed || seq !== loadSeq) return;
        loader.parse(
          bytes.slice(0),
          "",
          (gltf) => {
            if (runtime.disposed || seq !== loadSeq) {
              disposeTree(gltf.scene);
              return;
            }
            clearPlaceholder();
            runtime.unavailable = null;
            const body = (runtime.body = createActorBody(root, gltf));
            onMeta({
              assetId,
              demoMannequin,
              bones: [WHOLE, ...body.bones],
              clips: body.clips.map((c, idx) => c.name || t("动作 {index}", { index: String(idx + 1) })),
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
