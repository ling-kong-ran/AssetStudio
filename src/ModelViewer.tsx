import { useEffect, useRef, useState, type ReactNode } from "react";
import * as THREE from "three";
import { GLTFLoader, type GLTF } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { t, useT } from "./i18n";
import { inspectMaterials, type InspectionMode } from "./modelInspection";
import { attachMannequin, type MannequinMode } from "./mannequin";
import { PoseRigController, type PoseBoneOverride, type PoseGizmoOptions } from "./poseGizmo";
import { createJointPoser, sanitizedPartName, tintMeshes, type CheckedJoint, type JointPoser, type JointValues } from "./modelJoints";
import { createStageBackdrop, stageColor, stageColorOver } from "./stageTokens";

export type LightingPreset = "studio" | "rim" | "soft";

/** Vertical field of view of the viewer camera, and its focal length on a 35 mm frame (24 mm high). */
const VIEWER_FOV = 42;
export const MODEL_VIEWER_FOCAL_MM = Math.round(12 / Math.tan(THREE.MathUtils.degToRad(VIEWER_FOV / 2)));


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

const LIGHTING_PRESETS: Record<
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

export interface ModelInfo {
  parts: string[];
  clips: string[];
  bones: string[];
  morphs?: string[];
  clipDurations?: number[];
  /** Triangles stored for each part group (same keys as parts). */
  partTriangles?: Record<string, number>;
  /** Spacing of the ground grid in metres, when the model has a grid. */
  gridCell?: number;
}
export interface WeaponPreviewSpec {
  enabled: boolean;
  boneName: string;
  gripPreset: "staff_vertical" | "sword_blade_up" | "dagger_reverse" | "wand_point" | "custom";
  offset: [number, number, number];
  rotationDeg: [number, number, number];
  scale: number;
}
export interface ViewportVisualSnip {
  id: string;
  imageDataUrl: string;
  mode: "box" | "circle";
  label: string;
  hitParts: string[];
  camera: {
    position: [number, number, number];
    target: [number, number, number];
    fov: number;
    coordSpace: "gltf_yup";
  };
}

interface SnipStroke {
  kind: "box" | "circle";
  /** Coordinates in CSS pixels relative to viewport overlay */
  points: Array<{ x: number; y: number }>;
}

interface CapturedSnipFrame {
  rawDataUrl: string;
  width: number;
  height: number;
  camera: ViewportVisualSnip["camera"];
}

/** Joint try-out hooks. Values are applied in the glTF scene frame without re-parsing the model. */
export interface ViewerJointApi {
  pose: (joints: CheckedJoint[], values: JointValues) => void;
  tint: (colliding: string[], focused: string[]) => void;
  /** A part node's matrix in the glTF scene frame (column-major), or null when it is not loaded. */
  partMatrix: (name: string) => number[] | null;
}

interface ModelViewerProps {
  bytes: ArrayBuffer | null;
  /** Optional modular outfit / accessory GLB overlaid cleanly on top of the base model. */
  overlayBytes?: ArrayBuffer | null;
  /** Live morph target (BlendShape) weights applied by target name. */
  morphWeights?: Record<string, number>;
  /** Keep the camera fixed while comparing meshes in the same revision family. */
  framingGroup?: string;
  onInfo?: (info: ModelInfo) => void;
  clipIndex?: number;
  playing?: boolean;
  /** Playback speed multiplier (e.g. 0.25, 0.5, 1, 1.5). */
  playbackRate?: number;
  /** Optional loop [startSeconds, endSeconds] range for trimmed preview. */
  loopRange?: [number, number] | null;
  /** One-click camera angle preset trigger. */
  cameraPreset?: { view: "iso" | "front" | "side" | "back"; seq: number } | null;
  /** Seconds in the selected clip. When provided, the parent owns the playback clock. */
  time?: number;
  /** Fired during playback when the integer 30-FPS frame changes so timeline & playhead stay in sync. */
  onTimeChange?: (seconds: number) => void;
  showSkeleton?: boolean;
  showGroundGrid?: boolean;
  weaponPreview?: WeaponPreviewSpec | null;
  mannequinMode?: MannequinMode;
  poseGizmo?: PoseGizmoOptions;
  poseResetToken?: number;
  onSelectBone?: (info: { bone: string; canonical: string; label: string } | null) => void;
  onPoseCommit?: (overrides: PoseBoneOverride[]) => void;
  hideOverlayControls?: boolean;
  /** Enable interactive click part highlight & screenshot-snip visual annotation inside the viewport. */
  partSelectEnabled?: boolean;
  /** Controlled toggle for single-click 3D component highlighting (used when parent renders its own toolbar). */
  clickPickEnabled?: boolean;
  /** Hide the built-in top-left part/snip toolbar when parent mounts its own floating studio dock. */
  hidePartToolbar?: boolean;
  selectedParts?: string[];
  onSelectParts?: (parts: string[]) => void;
  /** Fired when user finishes drawing a red box/circle on a frozen close-up screenshot of the 3D viewport. */
  onCaptureSnip?: (snip: ViewportVisualSnip) => void;
  /** Incrementing token from parent to programmatically launch screenshot-snip mode (e.g. "+ 继续截图"). */
  triggerSnipSeq?: number;
  onError?: (message: string) => void;
  onJointApi?: (api: ViewerJointApi | null) => void;
  /** Controlled inspection mode; pair with hideOverlayControls to drop the built-in picker. */
  inspection?: InspectionMode;
  /** Part groups to hide (visibility toggles of a parts list). */
  hiddenParts?: string[];
  /** Camera requests: back to the default framing, or frame one part. */
  viewRequest?: { kind: "reset" | "focus"; part?: string | null; seq: number } | null;
  /**
   * Darkroom stage overlays (SPEC §8) for a viewer inside a .dr stage: camera readout top left, axis gizmo bottom
   * left, grid readout bottom right, stage buttons top right, and a leader-line callout on one part.
   */
  stageOverlays?: {
    callout?: { part: string; label: ReactNode } | null;
    buttons?: ReactNode;
    readout?: ReactNode;
    gridLabel?: ReactNode;
  };
}

function validateSelfContained(bytes: ArrayBuffer) {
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

function releaseModel(gltf: GLTF) {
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

function overlayEdges(root: THREE.Object3D) {
  const materials = [false, true].map(hasChart => {
    const material = new THREE.MeshBasicMaterial({
      color: 0x6ee7c8, wireframe: !hasChart, transparent: true, opacity: 0.32,
      depthTest: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1,
      polygonOffsetUnits: -1, toneMapped: false,
    });
    if (hasChart) {
      material.onBeforeCompile = shader => {
        shader.vertexShader = "attribute vec3 _as_face; varying vec3 faceChart;\n" +
          shader.vertexShader.replace("#include <begin_vertex>", "#include <begin_vertex>\nfaceChart = _as_face;");
        shader.fragmentShader = "varying vec3 faceChart;\n" + shader.fragmentShader.replace(
          "#include <color_fragment>", `#include <color_fragment>
          vec2 edge = min(faceChart.xy, 1.0 - faceChart.xy);
          vec2 px = edge / max(fwidth(faceChart.xy), vec2(0.00001));
          float dist = min(px.x, px.y);
          if (faceChart.z > 0.5) {
            float diagonal = 1.0 - faceChart.x - faceChart.y;
            dist = min(dist, diagonal / max(fwidth(diagonal), 0.00001));
          }
          diffuseColor.a *= 1.0 - smoothstep(0.25, 1.15, dist);
          if (diffuseColor.a < 0.005) discard;`,
        );
      };
    }
    return material;
  });
  const meshes: THREE.Mesh[] = [];
  root.traverse(node => { if (node instanceof THREE.Mesh && !node.userData.__asHighlightOverlay) meshes.push(node); });
  const overlays = meshes.map(mesh => {
    const material = materials[Number(mesh.geometry.hasAttribute("_as_face"))];
    const overlay = mesh instanceof THREE.SkinnedMesh
      ? new THREE.SkinnedMesh(mesh.geometry, material) : new THREE.Mesh(mesh.geometry, material);
    if (overlay instanceof THREE.SkinnedMesh && mesh instanceof THREE.SkinnedMesh) {
      overlay.bindMode = mesh.bindMode;
      overlay.bind(mesh.skeleton, mesh.bindMatrix);
      overlay.bindMatrixInverse.copy(mesh.bindMatrixInverse);
    }
    overlay.morphTargetInfluences = mesh.morphTargetInfluences;
    overlay.frustumCulled = false;
    overlay.renderOrder = mesh.renderOrder + 1;
    mesh.add(overlay);
    return overlay;
  });
  return () => {
    for (const mesh of overlays) mesh.removeFromParent();
    for (const material of materials) material.dispose();
  };
}

function collectInfo(asset: GLTF): ModelInfo {
  // A glTF mesh can produce a separate THREE.Mesh for each material.
  // Report the same groups that selection and highlighting actually target.
  const groups = getMeshGroupsByPart(asset.scene);
  const parts = Array.from(groups.keys()),
    bones: string[] = [],
    morphSet = new Set<string>();
  asset.scene.traverse((node) => {
    if (node instanceof THREE.Mesh) {
      if (node.morphTargetDictionary) {
        for (const k of Object.keys(node.morphTargetDictionary)) {
          morphSet.add(k);
        }
      }
    }
    if (node instanceof THREE.Bone)
      bones.push(node.name || t("骨骼 {index}", { index: String(bones.length + 1) }));
  });
  const partTriangles: Record<string, number> = {};
  for (const [part, meshes] of groups) {
    partTriangles[part] = meshes.reduce((sum, mesh) => {
      const geom = mesh.geometry;
      return sum + Math.floor((geom.index?.count ?? geom.attributes.position?.count ?? 0) / 3);
    }, 0);
  }
  return {
    parts,
    partTriangles,
    bones,
    morphs: Array.from(morphSet),
    clipDurations: asset.animations.map(clip => clip.duration),
    clips: asset.animations.map(
      (clip, index) => clip.name || t("动作 {index}", { index: String(index + 1) }),
    ),
  };
}

function wireframe(
  ctx: CanvasRenderingContext2D,
  camera: THREE.Camera,
  model: THREE.Group | undefined,
  w: number,
  h: number,
) {
  ctx.fillStyle = "#e6e8ec";
  ctx.fillRect(0, 0, w, h);
  if (!model) return;
  const vertex = new THREE.Vector3();
  const meshes: THREE.Mesh[] = [];
  model.traverseVisible((node) => {
    if (node instanceof THREE.Mesh) meshes.push(node);
  });
  const tris = meshes.reduce(
    (sum, m) =>
      sum +
      (m.geometry.index?.count ?? m.geometry.attributes.position?.count ?? 0) /
        3,
    0,
  );
  const stride = Math.max(1, Math.ceil(tris / 14000));
  ctx.strokeStyle = "#5b6270";
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  for (const mesh of meshes) {
    const geom = mesh.geometry,
      index = geom.index;
    if (!geom.attributes.position) continue;
    const count = index?.count ?? geom.attributes.position.count;
    for (let i = 0; i + 2 < count; i += 3 * stride) {
      const corners: { x: number; y: number }[] = [];
      for (let j = 0; j < 3; j++) {
        mesh.getVertexPosition(index ? index.getX(i + j) : i + j, vertex);
        vertex.applyMatrix4(mesh.matrixWorld).project(camera);
        if (vertex.z < -1 || vertex.z > 1) break;
        corners.push({
          x: ((vertex.x + 1) * w) / 2,
          y: ((1 - vertex.y) * h) / 2,
        });
      }
      if (corners.length !== 3) continue;
      ctx.moveTo(corners[0].x, corners[0].y);
      ctx.lineTo(corners[1].x, corners[1].y);
      ctx.lineTo(corners[2].x, corners[2].y);
      ctx.closePath();
    }
  }
  ctx.stroke();
}

type ViewerRuntime = {
  load: (bytes: ArrayBuffer | null) => void;
  loadOverlay: (bytes: ArrayBuffer | null) => void;
  refresh: () => void;
  setInspection: (mode: InspectionMode) => void;
  setMannequinMode: (mode: MannequinMode) => void;
  setPoseGizmo: (opts?: PoseGizmoOptions) => void;
  clearPoseOverrides: () => void;
  setCameraView: (view: "iso" | "front" | "side" | "back") => void;
  setSelectedParts: (parts: string[]) => void;
  setHiddenParts: (parts: string[]) => void;
  view: (request: { kind: "reset" | "focus"; part?: string | null }) => void;
  captureFrame: () => CapturedSnipFrame | null;
  pickPartsInScreenRect: (minX: number, minY: number, maxX: number, maxY: number) => string[];
};

function resolvePartIdFromMesh(mesh: THREE.Object3D, sceneRoot: THREE.Object3D): string {
  // An articulated glTF node can be nested under another part and contain
  // multiple material primitives. Its nearest joint owns all those primitives.
  let cur: THREE.Object3D | null = mesh;
  let candidate = mesh.name || "";
  while (cur && cur !== sceneRoot) {
    if (cur.userData.studioJoint && cur.name) return cur.name;
    if (cur.parent === sceneRoot && cur.name) {
      return cur.name;
    }
    if (cur.name && cur.parent && cur.parent.parent === sceneRoot) {
      candidate = cur.name;
    }
    cur = cur.parent;
  }
  return candidate.replace(/_\d+$/, "") || mesh.name || "part";
}

function getMeshGroupsByPart(sceneRoot: THREE.Object3D): Map<string, THREE.Mesh[]> {
  const map = new Map<string, THREE.Mesh[]>();
  sceneRoot.traverse((node) => {
    if (node instanceof THREE.Mesh && !node.userData.__asHighlightOverlay) {
      const pid = resolvePartIdFromMesh(node, sceneRoot);
      const list = map.get(pid);
      if (list) list.push(node);
      else map.set(pid, [node]);
    }
  });
  return map;
}

export default function ModelViewer(props: ModelViewerProps) {
  useT(); // re-render on language change; the module-level t is used here because the long effects below read it at call time
  const hostRef = useRef<HTMLDivElement>(null),
    latest = useRef(props),
    runtime = useRef<ViewerRuntime | null>(null);
  const gizmoRef = useRef<SVGSVGElement>(null);
  const calloutRef = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState("");
  const [ownInspection, setInspection] = useState<InspectionMode>("standard");
  const inspection = props.inspection ?? ownInspection;
  const [hasWebGL, setHasWebGL] = useState(false);
  const [clickPickMode, setClickPickMode] = useState(false);
  const effectiveClickPick = props.clickPickEnabled ?? clickPickMode;
  const clickPickRef = useRef(false);
  clickPickRef.current = effectiveClickPick;
  const [snipFrame, setSnipFrame] = useState<CapturedSnipFrame | null>(null);
  const [snipBrush, setSnipBrush] = useState<"circle" | "box">("circle");
  const [snipStrokes, setSnipStrokes] = useState<SnipStroke[]>([]);
  const [draftStroke, setDraftStroke] = useState<SnipStroke | null>(null);
  const snipOverlayRef = useRef<HTMLDivElement>(null);
  const snipCountRef = useRef(0);
  latest.current = props;
  useEffect(() => {
    const host = hostRef.current!;
    let canvas = document.createElement("canvas"),
      renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({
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
    } catch {
      canvas = document.createElement("canvas");
    }
    const ctx = renderer ? null : canvas.getContext("2d");
    setHasWebGL(Boolean(renderer));
    canvas.dataset.renderer = renderer ? "webgl" : "canvas2d";
    canvas.setAttribute(
      "aria-label",
      renderer ? t("模型三维视口") : t("模型几何线框视口"),
    );
    canvas.style.cssText =
      "display:block;width:100%;height:100%;touch-action:none";
    host.appendChild(canvas);
    const manager = new THREE.LoadingManager();
    manager.setURLModifier((url) => {
      if (!/^(data:|blob:)/i.test(url)) throw Error(t("此模型含未嵌入的外部资源"));
      return url;
    });
    const loader = new GLTFLoader(manager),
      scene = new THREE.Scene();

    let pmrem: THREE.PMREMGenerator | null = null;
    let envRT: THREE.WebGLRenderTarget | null = null;
    if (renderer) {
      try {
        ({ envRT, pmrem } = createLightStudioEnvironment(renderer));
        scene.environment = envRT.texture;
        scene.environmentIntensity = LIGHTING_PRESETS.studio.envIntensity;
      } catch {
        // Fallback safely if headless WebGL lacks float render targets
      }
    }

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

    // Neutral stage from the --stage-* tokens, rebuilt when the theme changes.
    let stageBackdrop = createStageBackdrop();
    const isDarkTheme = () =>
      typeof document !== "undefined" && document.documentElement.dataset.theme !== "light";
    const stageGridColors = () => [stageColorOver("--stage-grid-axis", "--stage-floor"), stageColorOver("--stage-grid", "--stage-floor")] as const;

    const shadowPlaneMat = new THREE.ShadowMaterial({
      opacity: isDarkTheme() ? 0.42 : 0.24,
      color: stageColor("--stage-vignette").color,
    });
    const shadowPlaneGeo = new THREE.PlaneGeometry(10, 10);
    const shadowPlane = new THREE.Mesh(shadowPlaneGeo, shadowPlaneMat);
    shadowPlane.rotation.x = -Math.PI / 2;
    shadowPlane.receiveShadow = true;
    shadowPlane.visible = false;
    scene.add(shadowPlane);

    const applyStudioTheme = () => {
      const dark = isDarkTheme();
      stageBackdrop?.dispose();
      stageBackdrop = createStageBackdrop();
      scene.background = stageBackdrop ?? stageColor("--stage-wall").color;
      shadowPlaneMat.opacity = dark ? 0.42 : 0.24;
      shadowPlaneMat.color.copy(stageColor("--stage-vignette").color);
      if (groundGrid) {
        const pos = groundGrid.position.clone();
        const vis = groundGrid.visible;
        const span = Number(groundGrid.userData.__asGridSpan) || 3;
        scene.remove(groundGrid);
        groundGrid.dispose();
        const [axisColor, lineColor] = stageGridColors();
        groundGrid = new THREE.GridHelper(span, 16, axisColor, lineColor);
        groundGrid.userData.__asGridSpan = span;
        const gm = groundGrid.material as THREE.Material | THREE.Material[];
        for (const m of Array.isArray(gm) ? gm : [gm]) {
          m.transparent = true;
          m.opacity = 1;
          m.depthWrite = false;
        }
        groundGrid.position.copy(pos);
        groundGrid.visible = vis;
        scene.add(groundGrid);
      }
      invalidate();
    };
    scene.background = stageBackdrop ?? stageColor("--stage-wall").color;
    const themeObserver =
      typeof MutationObserver !== "undefined" && typeof document !== "undefined"
        ? new MutationObserver(applyStudioTheme)
        : null;
    themeObserver?.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

    const camera = new THREE.PerspectiveCamera(VIEWER_FOV, 1, 0.01, 1000);
    camera.position.set(3, 2.2, 4);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = false;
    let width = 0,
      height = 0,
      disposed = false,
      generation = 0,
      pending = false,
      raf = 0;
    let asset: GLTF | undefined,
      overlayAsset: GLTF | undefined,
      overlayTicket = 0,
      mixer: THREE.AnimationMixer | undefined,
      action: THREE.AnimationAction | undefined,
      skeletonHelper: THREE.SkeletonHelper | undefined,
      groundGrid: THREE.GridHelper | undefined;
    let index = -1,
      seconds = 0,
      lastTick = 0,
      lastReportedFrame = -1;
    let inspectionMode: InspectionMode = "standard";
    let mannequinMode: MannequinMode = latest.current.mannequinMode ?? "none";
    let removeMannequin: (() => void) | undefined;
    let removeEdges: (() => void) | undefined;
    let restoreMaterials: (() => void) | undefined;
    let clearPartHighlights: (() => void) | undefined;
    let activeSelectedParts: string[] = Array.isArray(latest.current.selectedParts) ? [...latest.current.selectedParts] : [];
    let jointPoser: JointPoser | undefined;
    let jointPose: { joints: CheckedJoint[]; values: JointValues } = { joints: [], values: {} };
    let jointTint: { colliding: string[]; focused: string[] } = { colliding: [], focused: [] };
    let clearJointTint: (() => void) | undefined;
    const collideMat = new THREE.MeshBasicMaterial({
      color: 0xff3b30, transparent: true, opacity: 0.42, depthWrite: false, depthFunc: THREE.LessEqualDepth,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, toneMapped: false,
    });
    const focusMat = collideMat.clone();
    focusMat.color.setHex(0x38d9ff);
    focusMat.opacity = 0.16;
    const applyJointTint = () => {
      clearJointTint?.();
      clearJointTint = undefined;
      if (!asset) return;
      const groups = getMeshGroupsByPart(asset.scene);
      const meshesOf = (names: string[]) =>
        names.flatMap((name) => groups.get(name) ?? groups.get(sanitizedPartName(name)) ?? []);
      const red = new Set(jointTint.colliding);
      const undo = [
        tintMeshes(meshesOf([...red]), collideMat),
        tintMeshes(meshesOf(jointTint.focused.filter((name) => !red.has(name))), focusMat),
      ];
      clearJointTint = () => undo.forEach((fn) => fn());
    };

    const applyPartHighlights = (parts: string[]) => {
      clearPartHighlights?.();
      clearPartHighlights = undefined;
      activeSelectedParts = [...parts];
      if (!renderer || !asset || parts.length === 0) return;

      const selectedSet = new Set(parts);
      const groups = getMeshGroupsByPart(asset.scene);
      const restoreOps: Array<() => void> = [];
      const edgeMat = new THREE.LineBasicMaterial({
        color: 0x38d9ff,
        transparent: true,
        opacity: 0.92,
        depthTest: true,
      });

      for (const [pid, meshes] of groups.entries()) {
        if (!selectedSet.has(pid)) continue;
        for (const mesh of meshes) {
          // 1. Subtle cyan-blue emissive highlight on cloned material
          const origMat = mesh.material;
          const mats = Array.isArray(origMat) ? origMat : [origMat];
          const clonedMats = mats.map((m) => {
            if (m instanceof THREE.MeshStandardMaterial) {
              const c = m.clone();
              c.emissive = new THREE.Color(0x169cff);
              c.emissiveIntensity = Math.max(c.emissiveIntensity || 0, 0.48);
              c.needsUpdate = true;
              return c;
            }
            return m;
          });
          mesh.material = Array.isArray(origMat) ? clonedMats : clonedMats[0];
          restoreOps.push(() => {
            mesh.material = origMat;
            for (const cm of clonedMats) {
              if (!mats.includes(cm)) cm.dispose();
            }
          });

          // 2. Crisp electric-blue silhouette edge wireframe overlay
          const edgesGeo = new THREE.EdgesGeometry(mesh.geometry, 26);
          const lines = new THREE.LineSegments(edgesGeo, edgeMat);
          lines.userData.__asHighlightOverlay = true;
          lines.renderOrder = 20;
          mesh.add(lines);
          restoreOps.push(() => {
            mesh.remove(lines);
            edgesGeo.dispose();
          });
        }
      }

      clearPartHighlights = () => {
        for (const fn of restoreOps) fn();
        edgeMat.dispose();
      };
    };
    const poseController = renderer
      ? new PoseRigController({
          scene,
          camera,
          domElement: canvas,
          orbit: controls,
          onInvalidate: () => invalidate(),
          onSelectBone: (info) => latest.current.onSelectBone?.(info),
          onPoseCommit: (overrides) => latest.current.onPoseCommit?.(overrides),
        })
      : null;
    const clearOverlay = () => {
      if (overlayAsset) {
        scene.remove(overlayAsset.scene);
        releaseModel(overlayAsset);
        overlayAsset = undefined;
      }
    };
    const applyMannequin = (mode: MannequinMode) => {
      removeMannequin?.();
      removeMannequin = undefined;
      mannequinMode = mode;
      if (asset && mode !== "none") {
        removeMannequin = attachMannequin(asset.scene, mode);
      }
    };
    let hiddenParts = new Set<string>(latest.current.hiddenParts ?? []);
    const applyHidden = () => {
      if (!asset) return;
      for (const [pid, meshes] of getMeshGroupsByPart(asset.scene))
        for (const mesh of meshes) mesh.visible = !hiddenParts.has(pid);
    };
    const partNode = (name: string) =>
      asset?.scene.getObjectByName(sanitizedPartName(name)) ?? asset?.scene.getObjectByName(name);
    const overlayBox = new THREE.Box3();
    const overlayPoint = new THREE.Vector3();
    const gizmoAxes = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)];
    /** Keep the stage overlays on the picture: axis gizmo follows the camera, the callout follows its part. */
    const updateOverlays = () => {
      const gizmo = gizmoRef.current;
      if (gizmo) {
        const inverse = camera.quaternion.clone().invert();
        gizmoAxes.forEach((axis, i) => {
          const v = axis.clone().applyQuaternion(inverse);
          const line = gizmo.querySelectorAll("line")[i];
          const label = gizmo.querySelectorAll("text")[i];
          const x = 20 + v.x * 14, y = 20 - v.y * 14;
          line?.setAttribute("x2", x.toFixed(1));
          line?.setAttribute("y2", y.toFixed(1));
          label?.setAttribute("x", (20 + v.x * 18 - 3).toFixed(1));
          label?.setAttribute("y", (20 - v.y * 18 + 4).toFixed(1));
          label?.setAttribute("opacity", Math.hypot(v.x, v.y) < 0.35 ? "0" : "1");
        });
      }
      const callout = calloutRef.current;
      if (!callout) return;
      const spec = latest.current.stageOverlays?.callout;
      const node = spec && asset ? partNode(spec.part) : undefined;
      if (!node || !width || !height) {
        callout.style.visibility = "hidden";
        return;
      }
      overlayBox.setFromObject(node, true);
      if (overlayBox.isEmpty()) {
        callout.style.visibility = "hidden";
        return;
      }
      overlayBox.getCenter(overlayPoint).project(camera);
      if (overlayPoint.z > 1 || overlayPoint.z < -1) {
        callout.style.visibility = "hidden";
        return;
      }
      const ax = ((overlayPoint.x + 1) / 2) * width;
      const ay = ((1 - overlayPoint.y) / 2) * height;
      const dx = ax < width * 0.42 ? 150 : -150;
      const dy = ay < 96 ? 52 : -52;
      callout.style.visibility = "visible";
      const anchor = callout.querySelector<HTMLElement>(".anchor");
      const svg = callout.querySelector<SVGSVGElement>("svg");
      const line = callout.querySelector<SVGLineElement>("line");
      const label = callout.querySelector<HTMLElement>(".label");
      if (anchor) Object.assign(anchor.style, { left: ax + "px", top: ay + "px" });
      if (svg) Object.assign(svg.style, { left: ax + "px", top: ay + "px" });
      line?.setAttribute("x2", String(dx));
      line?.setAttribute("y2", String(dy));
      if (label) {
        label.style.top = ay + dy + "px";
        if (dx < 0) Object.assign(label.style, { left: "auto", right: width - (ax + dx) + "px" });
        else Object.assign(label.style, { right: "auto", left: ax + dx + "px" });
      }
    };
    const applyInspection = (mode: InspectionMode) => {
      removeEdges?.();
      removeEdges = undefined;
      restoreMaterials?.();
      inspectionMode = mode;
      restoreMaterials = renderer && asset && mode !== "standard"
        ? inspectMaterials(asset.scene, mode) : undefined;
      if (renderer && asset && mode === "wireframe") removeEdges = overlayEdges(asset.scene);
    };
    const clear = () => {
      clearJointTint?.();
      clearJointTint = undefined;
      jointPoser = undefined;
      clearPartHighlights?.();
      clearPartHighlights = undefined;
      poseController?.bindRig(null, 0);
      removeMannequin?.();
      removeMannequin = undefined;
      removeEdges?.();
      removeEdges = undefined;
      restoreMaterials?.();
      restoreMaterials = undefined;
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      lastTick = 0;
      lastReportedFrame = -1;
      shadowPlane.visible = false;
      if (skeletonHelper) {
        scene.remove(skeletonHelper);
        skeletonHelper.dispose();
        skeletonHelper = undefined;
      }
      if (groundGrid) {
        scene.remove(groundGrid);
        groundGrid.dispose();
        groundGrid = undefined;
      }
      if (asset) {
        mixer?.stopAllAction();
        mixer?.uncacheRoot(asset.scene);
        scene.remove(asset.scene);
        releaseModel(asset);
      }
      asset = undefined;
      mixer = undefined;
      action = undefined;
      index = -1;
      seconds = 0;
    };
    function invalidate() {
      if (disposed || pending) return;
      pending = true;
      queueMicrotask(() => {
        pending = false;
        if (!disposed) draw();
      });
    }
    const fit = (view: "iso" | "front" | "side" | "back" | "keep" = "iso", target?: THREE.Object3D) => {
      if (!asset) return;
      const box = new THREE.Box3().setFromObject(target ?? asset.scene, true);
      if (box.isEmpty()) return;
      const sphere = box.getBoundingSphere(new THREE.Sphere());
      const radius = Math.max(0.01, sphere.radius);
      const halfFov = THREE.MathUtils.degToRad(camera.fov / 2);
      const distance =
        (1.15 * radius) /
        Math.sin(
          Math.min(halfFov, Math.atan(Math.tan(halfFov) * camera.aspect)),
        );
      const dir =
        view === "keep"
          ? camera.position.clone().sub(controls.target).lengthSq() > 1e-12
            ? camera.position.clone().sub(controls.target)
            : new THREE.Vector3(1, 0.65, 1.23)
          : view === "front"
          ? new THREE.Vector3(0, 0.14, 1)
          : view === "side"
            ? new THREE.Vector3(1, 0.12, 0)
            : view === "back"
              ? new THREE.Vector3(0, 0.14, -1)
              : new THREE.Vector3(1, 0.65, 1.23);
      controls.target.copy(sphere.center);
      camera.position.copy(sphere.center).addScaledVector(dir.normalize(), distance);
      if (!target) {
        // Framing a single part keeps the clip planes and zoom limits of the whole model.
        camera.near = Math.max(0.0001, radius / 1000);
        camera.far = Math.max(30 * radius, distance * 6);
        controls.minDistance = radius * 0.12;
        controls.maxDistance = distance * 5;
      }
      camera.updateProjectionMatrix();
      controls.update();
    };
    function draw() {
      const state = latest.current;
      const next = asset?.animations.length
        ? Math.max(
            0,
            Math.min(
              asset.animations.length - 1,
              Math.floor(state.clipIndex ?? 0),
            ),
          )
        : -1;
      if (next !== index && asset && mixer) {
        action?.stop();
        action =
          next >= 0 ? mixer.clipAction(asset.animations[next]) : undefined;
        action?.play();
        index = next;
        seconds = 0;
        lastTick = 0;
      }
      if (action && mixer) {
        const duration = action.getClip().duration;
        const controlled =
          typeof state.time === "number" && Number.isFinite(state.time);
        const rate = Math.max(0.1, Math.min(4, state.playbackRate ?? 1));
        const loopStart = state.loopRange ? Math.max(0, Math.min(duration, state.loopRange[0])) : 0;
        const loopEnd = state.loopRange ? Math.max(loopStart + 0.03, Math.min(duration, state.loopRange[1])) : duration;
        if (controlled) seconds = Math.max(0, Math.min(duration, state.time!));
        else if (state.playing && duration > 0) {
          const now = performance.now();
          if (lastTick) {
            const span = Math.max(0.03, loopEnd - loopStart);
            const rel = seconds < loopStart || seconds > loopEnd ? 0 : seconds - loopStart;
            seconds = loopStart + ((rel + ((now - lastTick) / 1000) * rate) % span);
          } else if (seconds < loopStart || seconds > loopEnd) {
            seconds = loopStart;
          }
          lastTick = now;
        }
        if (!state.playing || controlled) lastTick = 0;
        action.enabled = true;
        action.paused = true;
        action.time = seconds;
        mixer.update(0);
        if (!state.playing) {
          poseController?.applyActiveOverridesToRig();
        }
        const curFrameInt = Math.round(seconds * 30);
        if (!controlled && state.playing && curFrameInt !== lastReportedFrame) {
          lastReportedFrame = curFrameInt;
          state.onTimeChange?.(seconds);
        }
        poseController?.syncAfterFrame(mixer, action.getClip(), seconds, action, Boolean(state.playing && !controlled));
        if (!controlled && state.playing && duration > 0 && !raf) {
          raf = requestAnimationFrame(() => {
            raf = 0;
            invalidate();
          });
        }
      } else if (asset) {
        poseController?.applyActiveOverridesToRig();
        poseController?.syncAfterFrame();
      }
      if (asset && state.morphWeights) {
        const mw = state.morphWeights;
        asset.scene.traverse((node) => {
          if (node instanceof THREE.Mesh && node.morphTargetDictionary && node.morphTargetInfluences) {
            for (const [mName, mVal] of Object.entries(mw)) {
              const mIdx = node.morphTargetDictionary[mName];
              if (mIdx !== undefined) {
                node.morphTargetInfluences[mIdx] = mVal;
              }
            }
          }
        });
      }
      if (skeletonHelper) {
        skeletonHelper.visible = Boolean(state.showSkeleton);
      }
      if (groundGrid) {
        groundGrid.visible = Boolean(state.showGroundGrid);
      }
      // 60 FPS real-time 3D weapon socket preview attached directly to the target Bone
      if (asset) {
        const wp = state.weaponPreview;
        let previewGroup = asset.scene.getObjectByName("__as_live_weapon_preview__") as THREE.Group | undefined;
        if (wp?.enabled) {
          let boneObj: THREE.Object3D | undefined;
          const reqLow = (wp.boneName || "RightHand").toLowerCase().replace(/[:_\-\s]/g, "");
          asset.scene.traverse((node) => {
            if (!boneObj && node instanceof THREE.Bone) {
              const nl = node.name.toLowerCase().replace(/[:_\-\s]/g, "");
              if (nl === reqLow || nl.endsWith(reqLow)) boneObj = node;
            }
          });
          if (boneObj) {
            if (!previewGroup) {
              previewGroup = new THREE.Group();
              previewGroup.name = "__as_live_weapon_preview__";
              const shaft = new THREE.Mesh(
                new THREE.CylinderGeometry(0.012, 0.014, 1.15, 12),
                new THREE.MeshStandardMaterial({ color: 0x251b32, roughness: 0.35, metalness: 0.7 }),
              );
              shaft.position.set(0, 0.14, 0);
              const gem = new THREE.Mesh(
                new THREE.OctahedronGeometry(0.055, 1),
                new THREE.MeshStandardMaterial({
                  color: 0xb978ff,
                  emissive: 0x9b4dff,
                  emissiveIntensity: 1.6,
                  roughness: 0.15,
                }),
              );
              gem.position.set(0, 0.76, 0);
              previewGroup.add(shaft, gem);
            }
            if (previewGroup.parent !== boneObj) {
              boneObj.add(previewGroup);
            }
            // Use cached body-only reference height measured once at GLB load (eliminates positive feedback loop & per-frame Box3 walk!)
            const charH = Math.max(0.3, Number(asset.scene.userData.__asBodyHeight) || 1.0);
            const ws = new THREE.Vector3();
            boneObj.getWorldScale(ws);
            const invBoneScale = 1 / Math.max(0.001, (ws.x + ws.y + ws.z) / 3);
            const s = (charH / 1.05) * Math.max(0.1, wp.scale || 1) * invBoneScale;
            previewGroup.scale.setScalar(s);
            previewGroup.position.set(
              (wp.offset[0] || 0) * invBoneScale,
              (0.065 * charH + (wp.offset[1] || 0)) * invBoneScale,
              (0.018 * charH + (wp.offset[2] || 0)) * invBoneScale,
            );
            const baseRot: [number, number, number] =
              wp.gripPreset === "staff_vertical"
                ? [0, 0, -Math.PI / 2]
                : wp.gripPreset === "sword_blade_up"
                  ? [0, 0, -Math.PI * 0.42]
                  : wp.gripPreset === "dagger_reverse"
                    ? [0, 0, Math.PI / 2]
                    : wp.gripPreset === "wand_point"
                      ? [0, 0, 0]
                      : [0, 0, 0];
            previewGroup.rotation.set(
              baseRot[0] + THREE.MathUtils.degToRad(wp.rotationDeg[0] || 0),
              baseRot[1] + THREE.MathUtils.degToRad(wp.rotationDeg[1] || 0),
              baseRot[2] + THREE.MathUtils.degToRad(wp.rotationDeg[2] || 0),
            );
            previewGroup.visible = true;
          }
        } else if (previewGroup) {
          previewGroup.visible = false;
        }
      }
      scene.updateMatrixWorld(true);
      camera.updateMatrixWorld();
      if (renderer) renderer.render(scene, camera);
      else if (ctx) wireframe(ctx, camera, asset?.scene, width, height);
      updateOverlays();
    }
    let framedGroup: string | undefined;
    function load(bytes: ArrayBuffer | null) {
      const ticket = ++generation;
      const group = latest.current.framingGroup;
      clear();
      if (!bytes || !group || group !== framedGroup) {
        latest.current.onInfo?.({ parts: [], clips: [], bones: [] });
      }
      setStatus(bytes ? t("正在读取模型…") : "");
      invalidate();
      if (!bytes) return;
      void (async () => {
        try {
          validateSelfContained(bytes);
          const next = await loader.parseAsync(bytes, "");
          if (disposed || ticket !== generation) {
            releaseModel(next);
            return;
          }
          asset = next;
          // Enable crisp anisotropic texture filtering, shadows, and IBL reflections on loaded PBR materials
          const maxAniso = renderer ? Math.min(8, renderer.capabilities.getMaxAnisotropy()) : 1;
          next.scene.traverse((node) => {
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
          scene.add(next.scene);
          applyMannequin(mannequinMode);
          mixer = new THREE.AnimationMixer(next.scene);
          const info = collectInfo(next);
          applyInspection(inspectionMode);
          applyPartHighlights(activeSelectedParts);
          if (info.bones.length > 0) {
            skeletonHelper = new THREE.SkeletonHelper(next.scene);
            const mat = skeletonHelper.material;
            if (mat instanceof THREE.LineBasicMaterial) {
              mat.depthTest = false;
              mat.transparent = true;
              mat.opacity = 0.88;
            }
            skeletonHelper.renderOrder = 999;
            skeletonHelper.visible = Boolean(latest.current.showSkeleton);
            scene.add(skeletonHelper);
          }
          const box = new THREE.Box3().setFromObject(next.scene, true);
          const floorY = box.isEmpty() ? 0 : box.min.y;
          poseController?.bindRig(next.scene, floorY);
          if (latest.current.poseGizmo) {
            poseController?.setOptions(latest.current.poseGizmo);
          }
          if (!box.isEmpty()) {
            const size = box.getSize(new THREE.Vector3());
            const center = box.getCenter(new THREE.Vector3());
            const radius = Math.max(0.5, size.length() * 0.55);
            next.scene.userData.__asBodyHeight = Math.max(0.3, size.y || 1.0);
            const span = Math.max(2.4, Math.max(size.x, size.z) * 3.0);
            const [axisColor, lineColor] = stageGridColors();
            groundGrid = new THREE.GridHelper(span, 16, axisColor, lineColor);
            groundGrid.userData.__asGridSpan = span;
            {
              const gm = groundGrid.material as THREE.Material | THREE.Material[];
              for (const m of Array.isArray(gm) ? gm : [gm]) {
                m.transparent = true;
                m.opacity = 1;
                m.depthWrite = false;
              }
            }
            groundGrid.position.set(center.x, box.min.y, center.z);
            groundGrid.visible = Boolean(latest.current.showGroundGrid);
            scene.add(groundGrid);
            info.gridCell = span / 16;
            // Position ground contact shadow catcher & fit directional shadow frustum to model bounds
            shadowPlane.position.set(center.x, box.min.y - 0.002, center.z);
            shadowPlane.scale.setScalar(Math.max(0.4, span / 8));
            shadowPlane.visible = Boolean(renderer);
            key.target.position.copy(center);
            key.shadow.camera.left = -radius * 1.6;
            key.shadow.camera.right = radius * 1.6;
            key.shadow.camera.top = radius * 1.6;
            key.shadow.camera.bottom = -radius * 1.6;
            key.shadow.camera.near = 0.1;
            key.shadow.camera.far = Math.max(25, radius * 12);
            key.shadow.camera.updateProjectionMatrix();
          }
          if (!group || group !== framedGroup) fit();
          framedGroup = group;
          jointPoser = createJointPoser(next.scene);
          jointPoser.apply(jointPose.joints, jointPose.values);
          applyJointTint();
          applyHidden();
          setStatus(renderer ? "" : t("几何线框预览"));
          latest.current.onInfo?.(info);
          invalidate();
        } catch (error) {
          if (disposed || ticket !== generation) return;
          clear();
          const message =
            error instanceof Error ? error.message : t("模型无法读取");
          setStatus(message);
          latest.current.onError?.(message);
          invalidate();
        }
      })();
    }
    function loadOverlay(overlayBytes: ArrayBuffer | null) {
      const ticket = ++overlayTicket;
      clearOverlay();
      invalidate();
      if (!overlayBytes) return;
      void (async () => {
        try {
          validateSelfContained(overlayBytes);
          const next = await loader.parseAsync(overlayBytes, "");
          if (disposed || ticket !== overlayTicket) {
            releaseModel(next);
            return;
          }
          next.scene.traverse((node) => {
            if (node instanceof THREE.Mesh) {
              node.castShadow = true;
              node.receiveShadow = true;
            }
          });
          overlayAsset = next;
          scene.add(next.scene);
          invalidate();
        } catch (err) {
          if (!disposed && ticket === overlayTicket) {
            latest.current.onError?.(err instanceof Error ? err.message : t("叠加服装加载失败"));
          }
        }
      })();
    }
    const resize = () => {
      const bounds = host.getBoundingClientRect(),
        w = Math.max(1, Math.round(bounds.width)),
        h = Math.max(1, Math.round(bounds.height));
      if (w === width && h === height) return;
      width = w;
      height = h;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      if (renderer) renderer.setSize(w, h, false);
      else {
        canvas.width = w;
        canvas.height = h;
      }
      invalidate();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();
    controls.addEventListener("change", invalidate);
    canvas.addEventListener("webglcontextrestored", invalidate);

    // Interactive single-click 3D component picking (optional secondary mode; orbiting always works!)
    const raycaster = new THREE.Raycaster();
    let pointerDownPos: { x: number; y: number; additive: boolean } | null = null;

    const pickPartsInScreenRect = (minX: number, minY: number, maxX: number, maxY: number): string[] => {
      if (!asset) return [];
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return [];
      asset.scene.updateMatrixWorld(true);
      camera.updateMatrixWorld();
      const targets: THREE.Object3D[] = [];
      asset.scene.traverse((n) => {
        if (n instanceof THREE.Mesh && !n.userData.__asHighlightOverlay) targets.push(n);
      });
      if (targets.length === 0) return [];

      // Sample a 6x6 raycast grid strictly inside the user's red box/circle to capture visible front-most parts!
      const counts = new Map<string, number>();
      const steps = 6;
      const x0 = Math.max(0, Math.min(rect.width, minX));
      const x1 = Math.max(0, Math.min(rect.width, maxX));
      const y0 = Math.max(0, Math.min(rect.height, minY));
      const y1 = Math.max(0, Math.min(rect.height, maxY));
      for (let ix = 0; ix < steps; ix++) {
        const fx = (ix + 0.5) / steps;
        const px = x0 + (x1 - x0) * fx;
        for (let iy = 0; iy < steps; iy++) {
          const fy = (iy + 0.5) / steps;
          const py = y0 + (y1 - y0) * fy;
          const ndc = new THREE.Vector2((px / rect.width) * 2 - 1, -(py / rect.height) * 2 + 1);
          raycaster.setFromCamera(ndc, camera);
          const hits = raycaster.intersectObjects(targets, false);
          if (hits.length > 0) {
            const pid = resolvePartIdFromMesh(hits[0].object, asset.scene);
            counts.set(pid, (counts.get(pid) ?? 0) + 1);
          }
        }
      }
      return Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .map(([pid]) => pid);
    };

    const onPointerDown = (e: PointerEvent) => {
      if (!latest.current.partSelectEnabled || !clickPickRef.current || e.button !== 0 || !asset) return;
      const rect = canvas.getBoundingClientRect();
      pointerDownPos = {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        additive: e.ctrlKey || e.metaKey || e.shiftKey,
      };
    };

    const onPointerUp = (e: PointerEvent) => {
      if (!pointerDownPos) return;
      const start = pointerDownPos;
      pointerDownPos = null;
      if (!latest.current.partSelectEnabled || !clickPickRef.current || !asset || !latest.current.onSelectParts) return;

      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const endX = e.clientX - rect.left;
      const endY = e.clientY - rect.top;
      const dist = Math.hypot(endX - start.x, endY - start.y);

      // Crisp click-to-select when pointer moved < 5px (never interferes with orbit drag!)
      if (dist < 5) {
        const ndc = new THREE.Vector2(
          (endX / rect.width) * 2 - 1,
          -(endY / rect.height) * 2 + 1,
        );
        raycaster.setFromCamera(ndc, camera);
        const targets: THREE.Object3D[] = [];
        asset.scene.traverse((n) => {
          if (n instanceof THREE.Mesh && !n.userData.__asHighlightOverlay) targets.push(n);
        });
        const hits = raycaster.intersectObjects(targets, false);
        if (hits.length > 0) {
          const pid = resolvePartIdFromMesh(hits[0].object, asset.scene);
          const cur = latest.current.selectedParts ?? [];
          if (start.additive) {
            const next = cur.includes(pid) ? cur.filter((p) => p !== pid) : [...cur, pid];
            latest.current.onSelectParts(next);
          } else {
            const next = cur.includes(pid) ? cur.filter((p) => p !== pid) : [pid];
            latest.current.onSelectParts(next);
          }
        } else if (!start.additive && (latest.current.selectedParts?.length ?? 0) > 0) {
          latest.current.onSelectParts([]);
        }
      }
    };

    canvas.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("pointerup", onPointerUp);

    runtime.current = {
      load,
      loadOverlay,
      refresh: invalidate,
      setInspection(mode) {
        applyInspection(mode);
        applyPartHighlights(activeSelectedParts);
        invalidate();
      },
      setMannequinMode(mode) {
        applyMannequin(mode);
        invalidate();
      },
      setPoseGizmo(opts) {
        if (poseController && opts) {
          poseController.setOptions(opts);
        }
      },
      clearPoseOverrides() {
        poseController?.clearLocalOverrides();
        invalidate();
      },
      setCameraView(view) {
        fit(view);
        invalidate();
      },
      setSelectedParts(parts) {
        applyPartHighlights(parts);
        invalidate();
      },
      setHiddenParts(parts) {
        hiddenParts = new Set(parts);
        applyHidden();
        invalidate();
      },
      view(request) {
        const node = request.kind === "focus" && request.part ? partNode(request.part) : undefined;
        if (node) fit("keep", node);
        else fit("iso");
        invalidate();
      },
      captureFrame() {
        const rect = canvas.getBoundingClientRect();
        if (rect.width < 10 || rect.height < 10) return null;
        scene.updateMatrixWorld(true);
        camera.updateMatrixWorld();
        if (renderer) renderer.render(scene, camera);
        else if (ctx) wireframe(ctx, camera, asset?.scene, width, height);
        try {
          const rawDataUrl = canvas.toDataURL("image/png");
          const p = camera.position;
          const t = controls.target;
          return {
            rawDataUrl,
            width: Math.round(rect.width),
            height: Math.round(rect.height),
            camera: {
              position: [Number(p.x.toFixed(4)), Number(p.y.toFixed(4)), Number(p.z.toFixed(4))],
              target: [Number(t.x.toFixed(4)), Number(t.y.toFixed(4)), Number(t.z.toFixed(4))],
              fov: Number(camera.fov.toFixed(2)),
              coordSpace: "gltf_yup",
            },
          };
        } catch {
          return null;
        }
      },
      pickPartsInScreenRect,
    };
    latest.current.onJointApi?.({
      pose(joints, values) {
        jointPose = { joints, values };
        jointPoser?.apply(joints, values);
        invalidate();
      },
      tint(colliding, focused) {
        jointTint = { colliding, focused };
        applyJointTint();
        invalidate();
      },
      partMatrix(name) {
        const node = asset?.scene.getObjectByName(sanitizedPartName(name));
        if (!asset || !node) return null;
        asset.scene.updateMatrixWorld(true);
        return asset.scene.matrixWorld.clone().invert().multiply(node.matrixWorld).toArray();
      },
    });
    return () => {
      latest.current.onJointApi?.(null);
      canvas.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("pointerup", onPointerUp);
      disposed = true;
      generation++;
      overlayTicket++;
      runtime.current = null;
      clearOverlay();
      clear();
      collideMat.dispose();
      focusMat.dispose();
      poseController?.dispose();
      shadowPlaneGeo.dispose();
      shadowPlaneMat.dispose();
      themeObserver?.disconnect();
      stageBackdrop?.dispose();
      envRT?.dispose();
      pmrem?.dispose();
      observer.disconnect();
      controls.removeEventListener("change", invalidate);
      controls.dispose();
      canvas.removeEventListener("webglcontextrestored", invalidate);
      renderer?.dispose();
      canvas.remove();
    };
  }, []);
  useEffect(() => runtime.current?.load(props.bytes), [props.bytes]);
  useEffect(() => runtime.current?.loadOverlay(props.overlayBytes ?? null), [props.overlayBytes]);
  useEffect(() => runtime.current?.setInspection(inspection), [inspection]);
  useEffect(() => runtime.current?.setMannequinMode(props.mannequinMode ?? "none"), [props.mannequinMode]);
  useEffect(() => runtime.current?.setPoseGizmo(props.poseGizmo), [props.poseGizmo]);
  useEffect(() => {
    if (props.poseResetToken) runtime.current?.clearPoseOverrides();
  }, [props.poseResetToken]);
  useEffect(() => {
    if (props.cameraPreset) runtime.current?.setCameraView(props.cameraPreset.view);
  }, [props.cameraPreset]);
  useEffect(() => {
    runtime.current?.setSelectedParts(props.selectedParts ?? []);
  }, [props.selectedParts]);
  const hiddenKey = (props.hiddenParts ?? []).join("\n");
  useEffect(() => {
    runtime.current?.setHiddenParts(hiddenKey ? hiddenKey.split("\n") : []);
  }, [hiddenKey]);
  useEffect(() => {
    if (props.viewRequest) runtime.current?.view(props.viewRequest);
  }, [props.viewRequest]);
  const calloutPart = props.stageOverlays?.callout?.part ?? "";
  useEffect(() => runtime.current?.refresh(), [calloutPart]);

  const startSnipSession = () => {
    const cap = runtime.current?.captureFrame();
    if (!cap) return;
    setSnipFrame(cap);
    setSnipStrokes([]);
    setDraftStroke(null);
  };

  useEffect(() => {
    if (props.triggerSnipSeq && props.triggerSnipSeq > 0) {
      startSnipSession();
    }
  }, [props.triggerSnipSeq]);

  const commitSnipSession = () => {
    if (!snipFrame || !props.onCaptureSnip) {
      setSnipFrame(null);
      return;
    }
    const allStrokes = draftStroke ? [...snipStrokes, draftStroke] : snipStrokes;
    const img = new Image();
    img.onload = () => {
      const maxDim = 1024;
      const scaleOut = Math.min(1, maxDim / Math.max(img.width, img.height));
      const outW = Math.max(1, Math.round(img.width * scaleOut));
      const outH = Math.max(1, Math.round(img.height * scaleOut));
      const c = document.createElement("canvas");
      c.width = outW;
      c.height = outH;
      const c2d = c.getContext("2d");
      if (!c2d) {
        setSnipFrame(null);
        return;
      }
      c2d.drawImage(img, 0, 0, outW, outH);
      const sx = outW / Math.max(1, snipFrame.width);
      const sy = outH / Math.max(1, snipFrame.height);

      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      const drawPath = (stroke: SnipStroke, color: string, lw: number) => {
        c2d.strokeStyle = color;
        c2d.lineWidth = lw;
        c2d.lineCap = "round";
        c2d.lineJoin = "round";
        if (stroke.kind === "box" && stroke.points.length >= 2) {
          const p0 = stroke.points[0];
          const p1 = stroke.points[stroke.points.length - 1];
          const rx = Math.min(p0.x, p1.x) * sx;
          const ry = Math.min(p0.y, p1.y) * sy;
          const rw = Math.abs(p1.x - p0.x) * sx;
          const rh = Math.abs(p1.y - p0.y) * sy;
          c2d.strokeRect(rx, ry, rw, rh);
        } else if (stroke.points.length >= 2) {
          c2d.beginPath();
          c2d.moveTo(stroke.points[0].x * sx, stroke.points[0].y * sy);
          for (let i = 1; i < stroke.points.length; i++) {
            c2d.lineTo(stroke.points[i].x * sx, stroke.points[i].y * sy);
          }
          c2d.stroke();
        }
      };

      const baseLw = Math.max(3, Math.round(outW * 0.006));
      for (const st of allStrokes) {
        for (const p of st.points) {
          if (p.x < minX) minX = p.x;
          if (p.x > maxX) maxX = p.x;
          if (p.y < minY) minY = p.y;
          if (p.y > maxY) maxY = p.y;
        }
        drawPath(st, "rgba(0,0,0,0.55)", baseLw + 3);
        drawPath(st, "#ff3b30", baseLw);
      }

      if (!Number.isFinite(minX) || maxX - minX < 8 || maxY - minY < 8) {
        minX = snipFrame.width * 0.2;
        maxX = snipFrame.width * 0.8;
        minY = snipFrame.height * 0.2;
        maxY = snipFrame.height * 0.8;
      }
      const hitParts = runtime.current?.pickPartsInScreenRect(minX, minY, maxX, maxY) ?? [];
      snipCountRef.current += 1;
      const imageDataUrl = c.toDataURL("image/png");
      props.onCaptureSnip?.({
        id: `snip_${Date.now()}_${snipCountRef.current}`,
        imageDataUrl,
        mode: allStrokes.some((s) => s.kind === "box") && !allStrokes.some((s) => s.kind === "circle") ? "box" : "circle",
        label: t("特写标注 #{index}", { index: String(snipCountRef.current) }),
        hitParts,
        camera: snipFrame.camera,
      });
      setSnipFrame(null);
      setSnipStrokes([]);
      setDraftStroke(null);
    };
    img.src = snipFrame.rawDataUrl;
  };

  useEffect(() => {
    if (!snipFrame) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setSnipFrame(null);
        setSnipStrokes([]);
        setDraftStroke(null);
      } else if (e.key === "Enter") {
        e.preventDefault();
        commitSnipSession();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [snipFrame, snipStrokes, draftStroke]);

  useEffect(
    () => runtime.current?.refresh(),
    [
      props.clipIndex,
      props.time,
      props.playing,
      props.playbackRate,
      props.loopRange,
      props.showSkeleton,
      props.showGroundGrid,
      props.weaponPreview,
      props.morphWeights,
    ],
  );
  return (
    <div
      className="model-viewer"
      style={{
        position: "relative",
        width: "100%",
        height: "100%",
        minHeight: 160,
      }}
    >
      <div
        ref={hostRef}
        data-testid="model-canvas"
        style={{
          position: "absolute",
          inset: 0,
          cursor: props.partSelectEnabled && effectiveClickPick ? "pointer" : undefined,
        }}
      />
      {snipFrame && (
        <div
          ref={snipOverlayRef}
          className="mv-snip-overlay"
          data-testid="viewport-snip-overlay"
          onPointerDown={(e) => {
            if (e.button !== 0 || !snipOverlayRef.current) return;
            const targetEl = e.target as HTMLElement | null;
            if (targetEl?.closest(".mv-snip-toolbar")) return;
            const rect = snipOverlayRef.current.getBoundingClientRect();
            const pt = { x: e.clientX - rect.left, y: e.clientY - rect.top };
            setDraftStroke({ kind: snipBrush, points: [pt, pt] });
          }}
          onPointerMove={(e) => {
            if (!draftStroke || !snipOverlayRef.current) return;
            const rect = snipOverlayRef.current.getBoundingClientRect();
            const pt = {
              x: Math.max(0, Math.min(rect.width, e.clientX - rect.left)),
              y: Math.max(0, Math.min(rect.height, e.clientY - rect.top)),
            };
            setDraftStroke((prev) => {
              if (!prev) return null;
              if (prev.kind === "box") return { ...prev, points: [prev.points[0], pt] };
              const last = prev.points[prev.points.length - 1];
              if (Math.hypot(pt.x - last.x, pt.y - last.y) < 2.5) return prev;
              return { ...prev, points: [...prev.points, pt] };
            });
          }}
          onPointerUp={() => {
            if (!draftStroke) return;
            const p0 = draftStroke.points[0];
            const pLast = draftStroke.points[draftStroke.points.length - 1];
            const valid = draftStroke.kind === "box"
              ? Math.hypot(pLast.x - p0.x, pLast.y - p0.y) >= 8
              : draftStroke.points.length >= 3;
            if (valid) {
              setSnipStrokes((prev) => [...prev, draftStroke]);
            }
            setDraftStroke(null);
          }}
          style={{
            position: "absolute",
            inset: 0,
            zIndex: 18,
            cursor: "crosshair",
            userSelect: "none",
            touchAction: "none",
            boxShadow: "inset 0 0 0 2.5px rgba(255, 59, 48, 0.85)",
          }}
        >
          <img
            src={snipFrame.rawDataUrl}
            alt={t("冻结特写截图")}
            draggable={false}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              objectFit: "fill",
              pointerEvents: "none",
            }}
          />
          <svg
            width={snipFrame.width}
            height={snipFrame.height}
            viewBox={`0 0 ${snipFrame.width} ${snipFrame.height}`}
            style={{
              position: "absolute",
              inset: 0,
              width: "100%",
              height: "100%",
              pointerEvents: "none",
            }}
          >
            {[...snipStrokes, ...(draftStroke ? [draftStroke] : [])].map((st, idx) => {
              if (st.kind === "box" && st.points.length >= 2) {
                const p0 = st.points[0];
                const p1 = st.points[st.points.length - 1];
                return (
                  <g key={idx}>
                    <rect
                      x={Math.min(p0.x, p1.x)}
                      y={Math.min(p0.y, p1.y)}
                      width={Math.abs(p1.x - p0.x)}
                      height={Math.abs(p1.y - p0.y)}
                      fill="rgba(255, 59, 48, 0.08)"
                      stroke="rgba(0,0,0,0.5)"
                      strokeWidth={6}
                      rx={4}
                    />
                    <rect
                      x={Math.min(p0.x, p1.x)}
                      y={Math.min(p0.y, p1.y)}
                      width={Math.abs(p1.x - p0.x)}
                      height={Math.abs(p1.y - p0.y)}
                      fill="none"
                      stroke="#ff3b30"
                      strokeWidth={3}
                      rx={4}
                    />
                  </g>
                );
              }
              const d = st.points.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
              return (
                <g key={idx}>
                  <path d={d} fill="none" stroke="rgba(0,0,0,0.5)" strokeWidth={6.5} strokeLinecap="round" strokeLinejoin="round" />
                  <path d={d} fill="none" stroke="#ff3b30" strokeWidth={3.5} strokeLinecap="round" strokeLinejoin="round" />
                </g>
              );
            })}
          </svg>
          <div className="mv-snip-toolbar" role="toolbar" aria-label={t("圈出问题部位")}>
            <span className="mv-snip-title">{t("圈出问题部位")}</span>
            <div className="seg" role="group" aria-label={t("标注笔刷")}>
              <button type="button" className={snipBrush === "circle" ? "is-active" : undefined}
                aria-pressed={snipBrush === "circle"} onClick={() => setSnipBrush("circle")}>{t("画红圈")}</button>
              <button type="button" className={snipBrush === "box" ? "is-active" : undefined}
                aria-pressed={snipBrush === "box"} onClick={() => setSnipBrush("box")}>{t("拉红框")}</button>
            </div>
            <button type="button" className="btn btn-quiet" disabled={snipStrokes.length === 0}
              onClick={() => setSnipStrokes((prev) => prev.slice(0, -1))}>{t("撤销")}</button>
            <button type="button" className="btn btn-quiet" onClick={() => {
              setSnipFrame(null);
              setSnipStrokes([]);
              setDraftStroke(null);
            }}>{t("取消")}</button>
            <button type="button" data-testid="confirm-snip-btn" className="btn btn-secondary" onClick={commitSnipSession}>
              {t("✓ 确认标注")}
            </button>
          </div>
        </div>
      )}
      {props.partSelectEnabled && !props.hidePartToolbar && !snipFrame && (
        <div
          role="group"
          aria-label={t("视口微调标注工具")}
          style={{
            position: "absolute",
            top: 10,
            left: 10,
            display: "flex",
            alignItems: "center",
            gap: 4,
            padding: 3,
            borderRadius: 9,
            background: "var(--stage-chip)",
            border: "none",
            backdropFilter: "blur(12px)",
            zIndex: 6,
          }}
        >
          {props.onCaptureSnip && (
            <button
              type="button"
              data-testid="start-snip-btn"
              onClick={startSnipSession}
              title={t("像截图一样冻结当前特写角度，画红圈或拉红框发给 AI 看图修复")}
              style={{
                height: 25,
                padding: "0 10px",
                borderRadius: 6,
                border: "none",
                fontSize: 11.5,
                fontWeight: 600,
                cursor: "pointer",
                background: "transparent",
                color: "var(--stage-text)",
                display: "inline-flex",
                alignItems: "center",
                gap: 5,
              }}
            >
              {t("✂ 截图圈选")}
            </button>
          )}
          <button
            type="button"
            onClick={() => setClickPickMode((v) => !v)}
            title={t("开启后点击 3D 部件可高亮选中（关闭时自由旋转）")}
            style={{
              height: 25,
              padding: "0 9px",
              borderRadius: 6,
              border: "none",
              fontSize: 11.5,
              fontWeight: 600,
              cursor: "pointer",
              background: clickPickMode ? "var(--bg-raised)" : "transparent",
              boxShadow: clickPickMode ? "inset 0 0 0 1px var(--accent)" : "none",
              color: clickPickMode ? "var(--text-1)" : "var(--stage-text)",
            }}
          >
            {clickPickMode ? t("点选组件 · 开") : t("点选组件")}
          </button>
        </div>
      )}
      {!props.hideOverlayControls && (
        <div
          role="group"
          aria-label={t("质检视图")}
          style={{
            position: "absolute",
            top: 10,
            right: 10,
            display: "flex",
            gap: 4,
            padding: 3,
            borderRadius: 9,
            background: "var(--stage-chip)",
            border: "none",
            boxShadow: "none",
            backdropFilter: "blur(16px)",
            zIndex: 5,
          }}
        >
          <select
            aria-label={t("质检视图")}
            title={t("质检视图")}
            disabled={!hasWebGL}
            value={hasWebGL ? inspection : "wireframe"}
            onChange={(e) => setInspection(e.target.value as InspectionMode)}
            style={{
              fontSize: 12,
              height: 26,
              padding: "0 26px 0 10px",
              borderRadius: 7,
              border: "none",
              appearance: "none",
              WebkitAppearance: "none",
              MozAppearance: "none",
              cursor: "pointer",
              backgroundColor: "transparent",
              color: "var(--stage-text)",
              fontWeight: 500,
              boxShadow: "none",
            }}
          >
            <option value="standard">{t("标准")}</option>
            <option value="chrome">{t("金属检视")}</option>
            <option value="checker">{t("UV棋盘")}</option>
            <option value="wireframe">{t("线框")}</option>
          </select>
        </div>
      )}
      {props.stageOverlays && (
        <>
          <div ref={calloutRef} className="callout" style={{ visibility: "hidden" }} aria-hidden={!props.stageOverlays.callout}>
            <i className="anchor" />
            <svg width="1" height="1"><line x1="0" y1="0" x2="-150" y2="-52" /></svg>
            {props.stageOverlays.callout && <span className="label">{props.stageOverlays.callout.label}</span>}
          </div>
          {props.stageOverlays.readout && <div className="corner at-tl">{props.stageOverlays.readout}</div>}
          {props.stageOverlays.buttons && <div className="corner at-tr">{props.stageOverlays.buttons}</div>}
          <div className="corner at-bl">
            <svg ref={gizmoRef} className="gizmo" width="40" height="40" viewBox="0 0 40 40" aria-hidden="true">
              <line x1="20" y1="20" x2="34" y2="20" style={{ stroke: "var(--axis-x)", strokeWidth: 1.75, strokeLinecap: "round" }} />
              <line x1="20" y1="20" x2="20" y2="6" style={{ stroke: "var(--axis-y)", strokeWidth: 1.75, strokeLinecap: "round" }} />
              <line x1="20" y1="20" x2="12" y2="27" style={{ stroke: "var(--axis-z)", strokeWidth: 1.75, strokeLinecap: "round" }} />
              <text x="35" y="23">X</text><text x="17" y="5">Y</text><text x="5" y="34">Z</text>
            </svg>
          </div>
          {props.stageOverlays.gridLabel && <div className="corner at-br">{props.stageOverlays.gridLabel}</div>}
        </>
      )}
      {status && props.stageOverlays && (
        <span role="status" className="stage-chip mv-stage-status">{status}</span>
      )}
      {status && !props.stageOverlays && (
        <span
          role="status"
          style={{
            position: "absolute",
            left: 14,
            bottom: 12,
            color: "var(--stage-text)",
            background: "var(--stage-chip)",
            border: "none",
            boxShadow: "none",
            borderRadius: 999,
            padding: "4px 10px",
            fontSize: 12,
          }}
        >
          {status}
        </span>
      )}
    </div>
  );
}
