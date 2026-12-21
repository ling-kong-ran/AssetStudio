import { useEffect, useRef, useState, type MutableRefObject } from "react";
import * as THREE from "three";
import { previewAnchorAt } from "./anchor";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { createDarkStudioEnvironment } from "./studioEnv";
import { createSceneEffect, type SceneEffect } from "./sceneEffect";
import { createContacts } from "./vfxContacts";
import { clearActorBytesCache, createActorRuntime, type ActorMeta, type ActorRuntime } from "./sceneActors";
import { openAccountDialog, openPlansDialog } from "./presets";
import type { SceneActor, SceneItem } from "./types";
import { SoftwareRenderer } from "./softwareRenderer";
import { createLinearOutput, createPostProcessor, type PostProcessor } from "./postProcess";
import { displayShader } from "./displayShader";
import { FPS } from "./sceneLimits";
import { formatFixed, t } from "./i18n";
import { stageColor, stageToken } from "./stageTokens";
import {
  createStageEnvironmentController,
  type DirectorCameraPreset,
  type StageEnvironmentPreset,
  type StageQuality,
} from "./stageEnvironments";

export type { DirectorCameraPreset, StageEnvironmentPreset, StageQuality };

export interface ViewportCaptureResult {
  width: number;
  height: number;
  imageDataUrl: string;
}

interface ViewportProps {
  items: SceneItem[];
  actors?: SceneActor[];
  selectedId: string | null;
  selectedActorId?: string | null;
  focusedLayerId?: string | null;
  frame: number;
  grid: boolean;
  anchorEnabled: boolean;
  view: "perspective" | "top";
  resetKey: number;
  frameAllKey?: number;
  replay: { id: string; frame: number } | null;
  stageEnvironment?: StageEnvironmentPreset;
  /** Showcase stages: reflection, bloom, shadow and particle budget. */
  stageQuality?: StageQuality;
  /** Showcase stages: bloom and vignette (tone mapping stays). */
  stageCinematic?: boolean;
  cameraPreset?: DirectorCameraPreset;
  cameraPresetSeq?: number;
  playing?: boolean;
  captureRef?: MutableRefObject<((maxWidth?: number) => ViewportCaptureResult | null) | null>;
  onSelect(id: string | null): void;
  onSelectActor?: (id: string | null) => void;
  onActorMeta?: (actorId: string, meta: ActorMeta) => void;
  onDropAsset(assetId: string, x: number, z: number, anchor?: "preview"): void;
  onBeginMove?: (id: string) => void;
  onPreviewMove?: (id: string, patch: { x: number; y: number; z: number }) => void;
  onCommitMove?: () => void;
  /** Show socket markers (bone attach points) of the selection, as `.socket` chips over the canvas. */
  socketMarkers?: boolean;
  /** Filmic tone mapping and bloom (director stage). Read once when the viewport mounts. */
  bloom?: boolean;
  onStageError?: (message: string) => void;
}

type GizmoAxis = "x" | "y" | "z" | "xz";

const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const MAX_VFX_LIGHTS = 4;

function anchorAt(frame: number, out: THREE.Vector3) {
  const { x, y, z } = previewAnchorAt(frame);
  return out.set(x, y, z);
}

function createMoveGizmo() {
  const root = new THREE.Group();
  root.visible = false;
  root.renderOrder = 12;

  const hitTargets: Array<{
    mesh: THREE.Object3D;
    axis: GizmoAxis;
    priority: number;
  }> = [];
  // Axis colours and the neutral plane handle come from the Darkroom tokens (--axis-*, --stage-joint).
  const hex = (name: string) => new THREE.Color(stageToken(name)).getHex();
  const axisX = hex("--axis-x"), axisY = hex("--axis-y"), axisZ = hex("--axis-z");
  const neutral = stageColor("--stage-joint").color.getHex();
  const visuals: Record<GizmoAxis, { mats: THREE.MeshBasicMaterial[]; base: number }> = {
    x: { mats: [], base: axisX },
    y: { mats: [], base: axisY },
    z: { mats: [], base: axisZ },
    xz: { mats: [], base: neutral },
  };

  const makeMat = (hex: number, opacity = 0.92) =>
    new THREE.MeshBasicMaterial({
      color: hex,
      transparent: true,
      opacity,
      depthTest: false,
      depthWrite: false,
      side: THREE.DoubleSide,
    });

  const makeHitMat = () =>
    new THREE.MeshBasicMaterial({
      transparent: true,
      opacity: 0,
      depthWrite: false,
      depthTest: false,
      colorWrite: false,
      side: THREE.DoubleSide,
    });

  const buildAxis = (
    axis: "x" | "y" | "z",
    dir: THREE.Vector3,
    hex: number,
  ) => {
    const startOffset = 0.42;
    const length = 1.3;
    const mat = makeMat(hex, 0.92);
    visuals[axis].mats.push(mat);

    const holder = new THREE.Group();
    const quat = new THREE.Quaternion().setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      dir,
    );
    holder.quaternion.copy(quat);

    const shaft = new THREE.Mesh(
      new THREE.CylinderGeometry(0.028, 0.028, length, 10),
      mat,
    );
    shaft.position.y = startOffset + length * 0.5;
    shaft.renderOrder = 12;

    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.095, 0.28, 12), mat);
    cone.position.y = startOffset + length + 0.12;
    cone.renderOrder = 12;

    // Raycast-visible but pixel-invisible generous collider starting past the center XZ dead-zone
    const collider = new THREE.Mesh(
      new THREE.CylinderGeometry(0.16, 0.16, length + 0.34, 8),
      makeHitMat(),
    );
    collider.position.y = startOffset + (length + 0.24) * 0.5;

    holder.add(shaft, cone, collider);
    root.add(holder);
    hitTargets.push(
      { mesh: collider, axis, priority: 2 },
      { mesh: shaft, axis, priority: 2 },
      { mesh: cone, axis, priority: 2 },
    );
  };

  buildAxis("x", new THREE.Vector3(1, 0, 0), axisX);
  buildAxis("y", new THREE.Vector3(0, 1, 0), axisY);
  buildAxis("z", new THREE.Vector3(0, 0, 1), axisZ);

  // Center XZ ground-plane drag pad + generous floor pick disc inside selection ring
  const padMat = makeMat(neutral, 0.18);
  visuals.xz.mats.push(padMat);
  const padBorderMat = makeMat(neutral, 0.7);
  visuals.xz.mats.push(padBorderMat);
  const pad = new THREE.Mesh(new THREE.PlaneGeometry(0.62, 0.62), padMat);
  pad.rotation.x = -Math.PI / 2;
  pad.position.set(0.45, 0.05, 0.45);
  pad.renderOrder = 12;

  const padRing = new THREE.Mesh(
    new THREE.RingGeometry(0.28, 0.35, 32),
    padBorderMat,
  );
  padRing.rotation.x = -Math.PI / 2;
  padRing.position.set(0, 0.055, 0);
  padRing.renderOrder = 12;

  const centerHit = new THREE.Mesh(
    new THREE.CircleGeometry(0.42, 18),
    makeHitMat(),
  );
  centerHit.rotation.x = -Math.PI / 2;
  centerHit.position.set(0, 0.055, 0);

  const padHit = new THREE.Mesh(
    new THREE.CircleGeometry(1.78, 24),
    makeHitMat(),
  );
  padHit.rotation.x = -Math.PI / 2;
  padHit.position.set(0, 0.05, 0);
  root.add(pad, padRing, centerHit, padHit);
  hitTargets.push(
    { mesh: pad, axis: "xz", priority: 3 },
    { mesh: centerHit, axis: "xz", priority: 3 },
    { mesh: padHit, axis: "xz", priority: 1 },
  );

  let highlighted: GizmoAxis | null = null;
  function setHighlight(axis: GizmoAxis | null) {
    if (highlighted === axis) return;
    highlighted = axis;
    (Object.keys(visuals) as GizmoAxis[]).forEach((k) => {
      const entry = visuals[k];
      const active = k === axis;
      for (const m of entry.mats) {
        m.color.setHex(active ? neutral : entry.base);
        if (k === "xz" && m === padMat) m.opacity = active ? 0.4 : 0.18;
        else m.opacity = active ? 1.0 : 0.9;
      }
    });
  }

  function dispose() {
    root.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.geometry.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        mats.forEach((m) => m.dispose());
      }
    });
  }

  return { root, hitTargets, setHighlight, dispose };
}

/** Selected object on the stage (SPEC §4): a dashed amber ring on the ground over a soft amber fill.
    Unit radius, scaled to the selection's footprint. */
function createSelectionRing() {
  const root = new THREE.Group();
  root.visible = false;
  const accent = new THREE.Color(stageToken("--accent"));
  const mat = (opacity: number) =>
    new THREE.MeshBasicMaterial({
      color: accent,
      transparent: true,
      opacity,
      depthWrite: false,
      side: THREE.DoubleSide,
      polygonOffset: true,
      polygonOffsetFactor: -2,
    });
  const fill = new THREE.Mesh(new THREE.CircleGeometry(1, 64), mat(0.13));
  const dashes = 40;
  const parts = Array.from({ length: dashes }, (_, i) =>
    new THREE.RingGeometry(0.972, 1, 3, 1, (i / dashes) * Math.PI * 2, ((Math.PI * 2) / dashes) * 0.56),
  );
  const ring = new THREE.Mesh(mergeGeometries(parts), mat(0.95));
  for (const g of parts) g.dispose();
  fill.rotation.x = ring.rotation.x = -Math.PI / 2;
  fill.renderOrder = ring.renderOrder = 9;
  root.add(fill, ring);
  return {
    root,
    place(x: number, z: number, radius: number) {
      root.position.set(x, 0.02, z);
      root.scale.setScalar(radius);
      root.visible = true;
    },
    dispose() {
      for (const mesh of [fill, ring]) {
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
      }
    },
  };
}

function composeStage() {
  const scene = new THREE.Scene();
  // Neutral dark stage (no blue cast) so effects and materials are judged on grey.
  const defaultBg = new THREE.Color("#141517");
  const defaultFog = new THREE.FogExp2("#141517", 0.026);
  scene.background = defaultBg;
  scene.fog = defaultFog;

  const hemi = new THREE.HemisphereLight(0x8aa4be, 0x161a20, 0.9);
  scene.add(hemi);
  const keyDir = new THREE.DirectionalLight(0xcbe0f5, 0.88);
  keyDir.position.set(7.5, 13.0, 6.5);
  scene.add(keyDir);
  const rimDir = new THREE.DirectionalLight(0x4b627c, 0.42);
  rimDir.position.set(-9.0, 6.0, -8.0);
  scene.add(rimDir);

  const vfxPointLights = Array.from({ length: MAX_VFX_LIGHTS }, () => {
    const light = new THREE.PointLight(0xffffff, 0, 14, 1.6);
    light.position.set(0, 1.2, 0);
    scene.add(light);
    return light;
  });

  const lightPositions = Array.from(
    { length: MAX_VFX_LIGHTS },
    () => new THREE.Vector3(0, 1, 0),
  );
  const lightColors = Array.from(
    { length: MAX_VFX_LIGHTS },
    () => new THREE.Vector3(0, 0, 0),
  );
  const lightPowers = new Float32Array(MAX_VFX_LIGHTS);

  const geometry = new THREE.PlaneGeometry(160, 160);
  const material = displayShader({
    uniforms: {
      uGrid: { value: 1 },
      uLightPos: { value: lightPositions },
      uLightCol: { value: lightColors },
      uLightPower: { value: lightPowers },
    },
    vertexShader: `
varying vec3 vWorld;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`,
    fragmentShader: `
precision highp float;
varying vec3 vWorld;
uniform float uGrid;
uniform vec3 uLightPos[${MAX_VFX_LIGHTS}];
uniform vec3 uLightCol[${MAX_VFX_LIGHTS}];
uniform float uLightPower[${MAX_VFX_LIGHTS}];

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 4; i++) {
    v += a * vnoise(p);
    p = rot * p * 2.04 + vec2(17.3, 31.7);
    a *= 0.5;
  }
  return v;
}
float stoneHeight(vec2 p) {
  vec2 slab = p * 0.55;
  vec2 cell = floor(slab);
  vec2 f = fract(slab);
  float jitter = (hash21(cell) - 0.5) * 0.06;
  vec2 edge = min(f, 1.0 - f);
  float seam = smoothstep(0.0, 0.045, min(edge.x, edge.y) + jitter * 0.25);
  float tileVar = (hash21(cell + 9.2) - 0.5) * 0.18;
  float grain = fbm(p * 1.85) * 0.65 + fbm(p * 5.2) * 0.35;
  return (0.28 + grain * 0.72 + tileVar) * (0.55 + 0.45 * seam);
}
float gridLines(vec2 p) {
  vec2 delta = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(0.0001));
  return 1.0 - min(min(delta.x, delta.y), 1.0);
}

void main() {
  vec2 p = vWorld.xz;
  float dist = length(p);
  float fall = exp(-dist * 0.045);
  float arena = exp(-dot(p, p) * 0.011);

  float eps = 0.06;
  float h0 = stoneHeight(p);
  float hx = stoneHeight(p + vec2(eps, 0.0));
  float hz = stoneHeight(p + vec2(0.0, eps));
  vec3 N = normalize(vec3((h0 - hx) * 1.45, 1.0, (h0 - hz) * 1.45));
  vec3 V = normalize(cameraPosition - vWorld);

  float wetness = smoothstep(0.46, 0.74, fbm(p * 0.42 + vec2(4.2, -3.1)));
  float specPow = mix(14.0, 62.0, wetness);
  float specStrength = mix(0.14, 0.62, wetness);

  vec3 stoneAlbedo = mix(vec3(0.050, 0.050, 0.052), vec3(0.097, 0.097, 0.100), h0);
  stoneAlbedo *= mix(1.0, 0.74, wetness * 0.6);

  vec3 moonDir = normalize(vec3(0.45, 0.82, 0.36));
  float moonDiff = max(dot(N, moonDir), 0.0);
  vec3 moonH = normalize(moonDir + V);
  float moonSpec = pow(max(dot(N, moonH), 0.0), specPow) * specStrength * 0.28;
  vec3 col = stoneAlbedo * (0.48 + 0.68 * moonDiff * (0.45 + 0.55 * arena))
    + vec3(0.20, 0.20, 0.21) * moonSpec * fall;

  for (int i = 0; i < ${MAX_VFX_LIGHTS}; i++) {
    float pwr = uLightPower[i];
    if (pwr <= 0.001) continue;
    vec3 toL = uLightPos[i] - vWorld;
    float d2 = dot(toL, toL) + 0.85;
    float atten = pwr / (1.0 + d2 * 0.36);
    vec3 L = normalize(toL);
    float ndl = max(dot(N, L), 0.0);
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), specPow) * specStrength;
    col += uLightCol[i] * (stoneAlbedo * 3.8 * ndl + vec3(spec * 0.58)) * atten;
  }

  float mesh = (gridLines(p) * 0.095 + gridLines(p * 0.2) * 0.14) * fall * uGrid;
  col += vec3(0.27, 0.27, 0.28) * mesh;

  float fogF = 1.0 - exp(-pow(dist * 0.026, 2.0));
  col = mix(col, vec3(0.078, 0.082, 0.090), clamp(fogF, 0.0, 1.0));
  // Display (sRGB) values; displayShader() converts them for the output.
  gl_FragColor = vec4(max(col, 0.0), 1.0);
}`,
  });
  const plane = new THREE.Mesh(geometry, material);
  plane.rotation.x = -Math.PI / 2;
  plane.position.y = -0.045;
  scene.add(plane);

  // Subtle dark-fantasy rim & fill lights so 3D characters & environment GLBs read crisply alongside VFX lights
  const actorKeyLight = new THREE.DirectionalLight(0xdce8ff, 1.35);
  actorKeyLight.position.set(5.5, 9.0, 6.0);
  const actorRimLight = new THREE.DirectionalLight(0x6dd5fa, 0.72);
  actorRimLight.position.set(-6.5, 5.0, -5.5);
  scene.add(actorKeyLight, actorRimLight);

  const marker = new THREE.Mesh(
    new THREE.RingGeometry(0.2, 0.225, 40),
    new THREE.MeshBasicMaterial({
      color: 0xf29e38,
      transparent: true,
      opacity: 0.89,
      side: THREE.DoubleSide,
      depthWrite: false,
    }),
  );
  marker.rotation.x = -Math.PI / 2;
  marker.visible = false;
  scene.add(marker);

  const gizmo = createMoveGizmo();
  scene.add(gizmo.root);
  const selRing = createSelectionRing();
  scene.add(selRing.root);

  const anchor = new THREE.Group();
  const pathPositions = Array.from({ length: 121 }, (_, index) =>
    anchorAt(index, new THREE.Vector3()),
  );
  const path = new THREE.Line(
    new THREE.BufferGeometry().setFromPoints(pathPositions),
    new THREE.LineDashedMaterial({
      color: 0xffc581,
      dashSize: 0.115,
      gapSize: 0.11,
      transparent: true,
      opacity: 0.7,
    }),
  );
  path.computeLineDistances();
  const gem = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.OctahedronGeometry(0.14)),
    new THREE.LineBasicMaterial({ color: 0xffd898, depthTest: false }),
  );
  gem.renderOrder = 3;
  anchor.add(gem);
  scene.add(anchor, path);

  return {
    scene,
    floor: plane,
    hemi,
    keyDir,
    rimDir,
    actorKeyLight,
    actorRimLight,
    defaultBg,
    defaultFog,
    material,
    vfxPointLights,
    lightPositions,
    lightColors,
    lightPowers,
    marker,
    gizmo,
    selRing,
    anchor,
    path,
    gem,
    dispose() {
      geometry.dispose();
      material.dispose();
      marker.geometry.dispose();
      marker.material.dispose();
      gizmo.dispose();
      selRing.dispose();
      path.geometry.dispose();
      path.material.dispose();
      gem.geometry.dispose();
      gem.material.dispose();
    },
  };
}

export default function Viewport(props: ViewportProps) {
  const container = useRef<HTMLDivElement>(null);
  const [stageError, setStageError] = useState<string | null>(null);
  const latest = useRef(props);
  latest.current = props;
  const requestDraw = useRef<() => void>(() => {});
  useEffect(
    () => requestDraw.current(),
    [
      props.items,
      props.actors,
      props.frame,
      props.selectedId,
      props.selectedActorId,
      props.focusedLayerId,
      props.grid,
      props.view,
      props.resetKey,
      props.frameAllKey,
      props.replay,
      props.anchorEnabled,
      props.stageEnvironment,
      props.stageQuality,
      props.stageCinematic,
      props.cameraPreset,
      props.cameraPresetSeq,
      props.playing,
    ],
  );

  useEffect(() => {
    const host = container.current!;
    let canvas = document.createElement("canvas");
    let renderer: THREE.WebGLRenderer | null = null;
    try {
      renderer = new THREE.WebGLRenderer({
        canvas,
        antialias: true,
        alpha: false,
        powerPreference: "high-performance",
      });
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    } catch {
      canvas = document.createElement("canvas");
    }
    canvas.setAttribute("aria-label", t("可旋转的三维特效预览场景"));
    canvas.dataset.renderer = renderer ? "webgl" : "canvas2d";
    canvas.style.cssText =
      "width:100%;height:100%;display:block;touch-action:none;";
    host.appendChild(canvas);
    const ctx = renderer ? null : canvas.getContext("2d");
    const stage = composeStage();
    const stageEnvController = createStageEnvironmentController(stage.scene, {
      floor: stage.floor,
      hemi: stage.hemi,
      keyDir: stage.keyDir,
      rimDir: stage.rimDir,
      actorKeyLight: stage.actorKeyLight,
      actorRimLight: stage.actorRimLight,
      defaultBg: stage.defaultBg,
      defaultFog: stage.defaultFog,
    }, renderer, invalidate, (error, id) => {
      const detail = error instanceof Error ? error.message : String(error);
      const msg = `${id}: ${detail}`;
      setStageError(msg);
      latest.current.onStageError?.(msg);
    });
    stage.scene.add(stageEnvController.root);
    let pmrem: THREE.PMREMGenerator | null = null;
    let envRT: THREE.WebGLRenderTarget | null = null;
    if (renderer) {
      try {
        ({ envRT, pmrem } = createDarkStudioEnvironment(renderer));
        stage.scene.environment = envRT.texture;
        stage.scene.environmentIntensity = 0.95;
      } catch {
        // Fallback safely when WebGL float targets are unavailable
      }
    }

    const anchorLabel = document.createElement("span");
    anchorLabel.textContent = t("预览锚点");
    anchorLabel.style.cssText =
      "display:none;position:absolute;left:0;top:0;pointer-events:none;box-shadow:0 0 0 1px var(--accent) inset;border-radius:var(--r-inner);background:var(--stage-chip);color:var(--stage-text);font:11px/1.5 var(--font-ui);padding:1px 5px;white-space:nowrap;";
    host.appendChild(anchorLabel);

    const dragHud = document.createElement("div");
    dragHud.className = "viewport-drag-hud";
    dragHud.style.display = "none";
    host.appendChild(dragHud);

    const anchorPos = new THREE.Vector3(),
      projected = new THREE.Vector3(),
      tmpColor = new THREE.Color();
    let snap = false;
    const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 180);
    const controls = new OrbitControls(camera, canvas);
    controls.enableDamping = false;
    controls.minDistance = 3;
    controls.maxDistance = 44;
    controls.maxPolarAngle = Math.PI * 0.46;
    controls.enablePan = true;
    const effects = new Map<string, {
      key: string;
      effect: SceneEffect;
      contacts?: ReturnType<typeof createContacts>;
    }>();
    const actorRuntimes = new Map<string, ActorRuntime>();
    const socketPos = new THREE.Vector3();
    const software = ctx ? new SoftwareRenderer() : null;
    // The director stage is filmic with bloom. The VFX workshop blends in linear light
    // and shows it untouched, like Godot Forward+, Unity Linear and Unreal.
    const bloom = !!latest.current.bloom;
    const post: PostProcessor | null = renderer
      ? bloom
        ? createPostProcessor(renderer)
        : createLinearOutput(renderer)
      : null;
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let width = 1,
      height = 1;
    let lastView: ViewportProps["view"] | null = null,
      lastReset = -1,
      lastFrameAll = props.frameAllKey ?? 0,
      lastStageEnv: StageEnvironmentPreset = "darkroom",
      lastCameraPreset: DirectorCameraPreset | undefined = undefined,
      lastCameraPresetSeq = -1;
    let userInteracting = false;
    let orbitAngle = Math.atan2(5.2, 6.2);
    let ambientTimeSec = 0;
    let previousItems: SceneItem[] | null = null;
    let previousActors: SceneActor[] | null = null;
    let pending = false,
      disposed = false;

    function invalidate() {
      if (pending || disposed) return;
      pending = true;
      queueMicrotask(() => {
        if (!disposed) draw();
        pending = false;
      });
    }
    requestDraw.current = invalidate;
    const onControlStart = () => {
      userInteracting = true;
    };
    const onControlEnd = () => {
      userInteracting = false;
      orbitAngle = Math.atan2(
        camera.position.x - controls.target.x,
        camera.position.z - controls.target.z,
      );
    };
    controls.addEventListener("start", onControlStart);
    controls.addEventListener("end", onControlEnd);
    controls.addEventListener("change", invalidate);
    canvas.addEventListener("webglcontextrestored", invalidate);

    const setCamera = (view: ViewportProps["view"]) => {
      controls.target.set(0, 0.48, 0);
      const size = Math.max(1, 1 / camera.aspect);
      if (view === "top") camera.position.set(0, 8.6 * size, 0.001);
      else camera.position.set(5.8 * size, 4.8 * size, 6.8 * size);
      controls.enableRotate = view === "perspective";
      controls.update();
      camera.updateMatrixWorld();
    };

    const applyCameraPreset = (preset: DirectorCameraPreset) => {
      if (preset === "director") {
        controls.target.set(0, 0.9, 0);
        camera.position.set(6.4, 3.6, 7.6);
        controls.enableRotate = true;
      } else if (preset === "closeup") {
        controls.target.set(0, 1.05, 0);
        camera.position.set(2.6, 1.45, 3.4);
        controls.enableRotate = true;
      } else if (preset === "top") {
        controls.target.set(0, 0, 0);
        camera.position.set(0, 11.5, 0.001);
        controls.enableRotate = false;
      } else if (preset === "orbit") {
        controls.target.set(0, 0.9, 0);
        orbitAngle = Math.atan2(5.2, 6.2);
        camera.position.set(5.2, 2.8, 6.2);
        controls.enableRotate = true;
      }
      controls.update();
      camera.updateMatrixWorld();
    };

    const frameAllItems = (
      items: SceneItem[],
      actors: SceneActor[],
      view: ViewportProps["view"],
    ) => {
      if (!items.length && !actors.length) return setCamera(view);
      let minX = Infinity,
        maxX = -Infinity,
        minZ = Infinity,
        maxZ = -Infinity;
      for (const it of items) {
        if (!it.visible) continue;
        minX = Math.min(minX, it.x);
        maxX = Math.max(maxX, it.x);
        minZ = Math.min(minZ, it.z);
        maxZ = Math.max(maxZ, it.z);
      }
      for (const ac of actors) {
        if (!ac.visible) continue;
        minX = Math.min(minX, ac.x);
        maxX = Math.max(maxX, ac.x);
        minZ = Math.min(minZ, ac.z);
        maxZ = Math.max(maxZ, ac.z);
      }
      if (!Number.isFinite(minX)) return setCamera(view);
      const cx = (minX + maxX) * 0.5;
      const cz = (minZ + maxZ) * 0.5;
      const span = Math.max(4.5, maxX - minX + 4.8, maxZ - minZ + 4.8);
      const dist = Math.max(8.2, span * 1.05);
      controls.target.set(cx, 0.75, cz);
      if (view === "top") {
        camera.position.set(cx, dist * 1.15, cz + 0.001);
      } else {
        camera.position.set(cx, dist * 0.56, cz + dist * 0.92);
      }
      controls.enableRotate = view === "perspective";
      controls.update();
      camera.updateMatrixWorld();
    };

    const resize = () => {
      const bounds = host.getBoundingClientRect();
      const nextWidth = Math.max(1, bounds.width),
        nextHeight = Math.max(1, bounds.height);
      if (width === nextWidth && height === nextHeight) return;
      width = nextWidth;
      height = nextHeight;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      if (renderer) {
        renderer.setSize(width, height, false);
        post?.setSize(width, height, renderer.getPixelRatio());
      } else {
        const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
        canvas.width = Math.round(width * ratio);
        canvas.height = Math.round(height * ratio);
        ctx?.setTransform(ratio, 0, 0, ratio, 0, 0);
      }
      invalidate();
    };
    const observer = new ResizeObserver(resize);
    observer.observe(host);
    resize();

    const setRay = (clientX: number, clientY: number) => {
      const rect = canvas.getBoundingClientRect();
      pointer.set(
        ((clientX - rect.left) / rect.width) * 2 - 1,
        1 - ((clientY - rect.top) / rect.height) * 2,
      );
      camera.updateMatrixWorld();
      raycaster.setFromCamera(pointer, camera);
    };

    const worldAt = (clientX: number, clientY: number) => {
      setRay(clientX, clientY);
      const position = raycaster.ray.intersectPlane(
        ground,
        new THREE.Vector3(),
      );
      return position && position.length() < 80 ? position : null;
    };

    const pickGizmoAxis = (): GizmoAxis | null => {
      if (!stage.gizmo.root.visible) return null;
      stage.gizmo.root.updateMatrixWorld(true);
      const hitMeshes = stage.gizmo.hitTargets.map((t) => t.mesh);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      if (!hits.length) return null;
      let best: { axis: GizmoAxis; priority: number } | null = null;
      for (const h of hits) {
        const entry = stage.gizmo.hitTargets.find((t) => t.mesh === h.object);
        if (!entry) continue;
        if (!best || entry.priority > best.priority) best = entry;
      }
      return best?.axis ?? null;
    };

    const pickSceneTargetAtRay = (): { kind: "item" | "actor"; id: string } | null => {
      raycaster.params.Points.threshold = 0.095;
      let picked: { kind: "item" | "actor"; id: string } | null = null;
      let distance = Infinity;
      for (const [id, entry] of effects) {
        const hit = entry.effect.pick(raycaster);
        if (hit < distance) {
          picked = { kind: "item", id };
          distance = hit;
        }
      }
      for (const [id, runtime] of actorRuntimes) {
        const hit = runtime.pick(raycaster);
        if (hit < distance) {
          picked = { kind: "actor", id };
          distance = hit;
        }
      }
      return picked;
    };

    const anchorScreen = () => {
      anchorAt(latest.current.frame, anchorPos);
      projected.copy(anchorPos).project(camera);
      return {
        x: ((projected.x + 1) * width) / 2,
        y: ((1 - projected.y) * height) / 2,
        depth: projected.z,
      };
    };
    const nearAnchor = (clientX: number, clientY: number) => {
      if (!latest.current.anchorEnabled) return false;
      const p = anchorScreen(),
        bounds = canvas.getBoundingClientRect();
      return (
        p.depth > -1 &&
        p.depth < 1 &&
        Math.hypot(clientX - bounds.left - p.x, clientY - bounds.top - p.y) < 30
      );
    };

    const dragover = (event: DragEvent) => {
      if (!event.dataTransfer?.types.includes("text/asset-id")) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
      const p = worldAt(event.clientX, event.clientY);
      snap = nearAnchor(event.clientX, event.clientY);
      stage.marker.visible = !!p && !snap;
      if (p) stage.marker.position.set(p.x, 0.075, p.z);
      invalidate();
    };
    const dragleave = () => {
      stage.marker.visible = false;
      snap = false;
      invalidate();
    };
    const drop = (event: DragEvent) => {
      const id = event.dataTransfer?.getData("text/asset-id");
      if (!id) return;
      event.preventDefault();
      dragleave();
      if (nearAnchor(event.clientX, event.clientY)) {
        latest.current.onDropAsset(id, 0, 0, "preview");
        return;
      }
      const p = worldAt(event.clientX, event.clientY);
      if (p)
        latest.current.onDropAsset(
          id,
          Math.round(p.x * 100) / 100,
          Math.round(p.z * 100) / 100,
        );
    };

    // Interactive 3D dragging state (supports gizmo axis X/Y/Z/XZ AND direct drag on selected VFX)
    interface MoveDragState {
      itemId: string;
      axis: GizmoAxis;
      fromGizmo: boolean;
      pointerId: number;
      downX: number;
      downY: number;
      started: boolean;
      plane: THREE.Plane;
      startHit: THREE.Vector3;
      origX: number;
      origY: number;
      origZ: number;
    }
    let moveDrag: MoveDragState | null = null;
    let down: { x: number; y: number } | null = null;

    const buildDragPlane = (axis: GizmoAxis, origin: THREE.Vector3) => {
      if (axis === "y") {
        // Vertical plane facing the camera horizontally so dragging up/down maps 1:1 to Y
        const camDir = new THREE.Vector3();
        camera.getWorldDirection(camDir);
        camDir.y = 0;
        if (camDir.lengthSq() < 1e-4) camDir.set(0, 0, 1);
        camDir.normalize();
        return new THREE.Plane().setFromNormalAndCoplanarPoint(camDir, origin);
      }
      return new THREE.Plane(new THREE.Vector3(0, 1, 0), -origin.y);
    };

    const pointerdown = (e: PointerEvent) => {
      if (e.button !== 0) {
        down = null;
        return;
      }
      down = { x: e.clientX, y: e.clientY };

      const state = latest.current;
      const selectedItem = state.items.find((it) => it.id === state.selectedId);
      const selectedActor = !selectedItem
        ? (state.actors ?? []).find((a) => a.id === state.selectedActorId)
        : undefined;
      const activeTarget = selectedItem
        ? { id: selectedItem.id, kind: "item" as const, x: selectedItem.x, y: selectedItem.y ?? 0, z: selectedItem.z }
        : selectedActor
          ? { id: selectedActor.id, kind: "actor" as const, x: selectedActor.x, y: selectedActor.y ?? 0, z: selectedActor.z }
          : null;
      if (!activeTarget || !state.onPreviewMove) return;

      setRay(e.clientX, e.clientY);
      const gizmoAxis = pickGizmoAxis();
      const rayHit = !gizmoAxis ? pickSceneTargetAtRay() : null;
      const hitSelected =
        Boolean(rayHit && rayHit.kind === activeTarget.kind && rayHit.id === activeTarget.id);

      if (gizmoAxis || hitSelected) {
        const axis: GizmoAxis = gizmoAxis ?? "xz";
        const worldOrigin =
          activeTarget.kind === "item"
            ? (effects.get(activeTarget.id)?.effect.group.position.clone() ??
                new THREE.Vector3(activeTarget.x, activeTarget.y, activeTarget.z))
            : (actorRuntimes.get(activeTarget.id)?.root.position.clone() ??
                new THREE.Vector3(activeTarget.x, activeTarget.y, activeTarget.z));
        const plane = buildDragPlane(axis, worldOrigin);
        const startHit = new THREE.Vector3();
        if (raycaster.ray.intersectPlane(plane, startHit)) {
          moveDrag = {
            itemId: activeTarget.id,
            axis,
            fromGizmo: Boolean(gizmoAxis),
            pointerId: e.pointerId,
            downX: e.clientX,
            downY: e.clientY,
            started: false,
            plane,
            startHit,
            origX: activeTarget.x,
            origY: activeTarget.y,
            origZ: activeTarget.z,
          };
          // Prevent OrbitControls from hijacking the pointer while dragging the effect/gizmo
          controls.enabled = false;
          stage.gizmo.setHighlight(axis);
          canvas.style.cursor = "grabbing";
          try {
            canvas.setPointerCapture(e.pointerId);
          } catch {
            // ignore synthetic pointer events in tests
          }
          e.stopImmediatePropagation();
          invalidate();
        }
      }
    };

    const pointermove = (e: PointerEvent) => {
      if (moveDrag) {
        const distPx = Math.hypot(
          e.clientX - moveDrag.downX,
          e.clientY - moveDrag.downY,
        );
        if (!moveDrag.started && distPx < 3) return;
        if (!moveDrag.started) {
          moveDrag.started = true;
          latest.current.onBeginMove?.(moveDrag.itemId);
        }
        setRay(e.clientX, e.clientY);
        const curHit = new THREE.Vector3();
        if (!raycaster.ray.intersectPlane(moveDrag.plane, curHit)) return;
        const delta = curHit.sub(moveDrag.startHit);
        let nx = moveDrag.origX;
        let ny = moveDrag.origY;
        let nz = moveDrag.origZ;
        if (moveDrag.axis === "x" || moveDrag.axis === "xz") nx += delta.x;
        if (moveDrag.axis === "z" || moveDrag.axis === "xz") nz += delta.z;
        if (moveDrag.axis === "y") ny += delta.y;

        if (e.shiftKey) {
          nx = Math.round(nx * 2) / 2;
          ny = Math.round(ny * 2) / 2;
          nz = Math.round(nz * 2) / 2;
        }
        if (moveDrag.axis === "y" && Math.abs(ny) < 0.08) ny = 0;
        nx = Math.max(-40, Math.min(40, Math.round(nx * 100) / 100));
        ny = Math.max(-4, Math.min(12, Math.round(ny * 100) / 100));
        nz = Math.max(-40, Math.min(40, Math.round(nz * 100) / 100));

        latest.current.onPreviewMove?.(moveDrag.itemId, {
          x: nx,
          y: ny,
          z: nz,
        });
        const axisLabel =
          moveDrag.axis === "xz"
            ? t("地面 XZ")
            : t("{axis} 轴", { axis: moveDrag.axis.toUpperCase() });
        const hudParams = { axis: axisLabel, x: formatFixed(nx, 2), y: formatFixed(ny, 2), z: formatFixed(nz, 2), shortcut: "Shift" };
        dragHud.textContent = e.shiftKey
          ? t("移动 [{axis}]  X {x} · Y {y} · Z {z} · 已吸附", hudParams)
          : t("移动 [{axis}]  X {x} · Y {y} · Z {z} · {shortcut} 吸附", hudParams);
        dragHud.style.display = "block";
        invalidate();
        return;
      }

      // Hover feedback for 3D gizmo axes & selected effect
      if (!stage.gizmo.root.visible) {
        if (canvas.style.cursor) canvas.style.cursor = "";
        return;
      }
      setRay(e.clientX, e.clientY);
      const hoverAxis = pickGizmoAxis();
      stage.gizmo.setHighlight(hoverAxis);
      if (hoverAxis) {
        canvas.style.cursor = "grab";
        invalidate();
      } else {
        const picked = pickSceneTargetAtRay();
        const isCurrent =
          picked &&
          ((picked.kind === "item" && picked.id === latest.current.selectedId) ||
            (picked.kind === "actor" && picked.id === latest.current.selectedActorId));
        canvas.style.cursor = isCurrent ? "move" : "";
        invalidate();
      }
    };

    const finishMoveDrag = () => {
      if (!moveDrag) return;
      const wasStarted = moveDrag.started;
      const pid = moveDrag.pointerId;
      moveDrag = null;
      controls.enabled = true;
      stage.gizmo.setHighlight(null);
      canvas.style.cursor = "";
      dragHud.style.display = "none";
      try {
        if (canvas.hasPointerCapture(pid)) canvas.releasePointerCapture(pid);
      } catch {
        // ignore
      }
      if (wasStarted) {
        latest.current.onCommitMove?.();
      }
      invalidate();
    };

    const pointerup = (e: PointerEvent) => {
      if (moveDrag) {
        const wasDragged = moveDrag.started || moveDrag.fromGizmo;
        finishMoveDrag();
        if (wasDragged) {
          down = null;
          return;
        }
      }
      if (
        !down ||
        e.button !== 0 ||
        Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4
      ) {
        down = null;
        return;
      }
      down = null;
      if (nearAnchor(e.clientX, e.clientY)) {
        const anchored = [...latest.current.items]
          .reverse()
          .find(
            (item) =>
              item.anchor === "preview" &&
              item.visible &&
              item.intensity > 0 &&
              (latest.current.replay?.id === item.id ||
                latest.current.frame >= item.startFrame),
          );
        if (anchored) {
          latest.current.onSelect(anchored.id);
          return;
        }
      }
      setRay(e.clientX, e.clientY);
      const picked = pickSceneTargetAtRay();
      if (picked?.kind === "actor") {
        latest.current.onSelect(null);
        latest.current.onSelectActor?.(picked.id);
      } else {
        latest.current.onSelectActor?.(null);
        latest.current.onSelect(picked?.id ?? null);
      }
    };

    host.addEventListener("dragover", dragover);
    host.addEventListener("dragleave", dragleave);
    host.addEventListener("drop", drop);
    canvas.addEventListener("pointerdown", pointerdown, { capture: true });
    window.addEventListener("pointermove", pointermove);
    window.addEventListener("pointerup", pointerup);
    window.addEventListener("pointercancel", finishMoveDrag);

    // Footprint of an actor on the ground, cached until its scale, rotation or model changes.
    const footprints = new Map<string, { key: string; dx: number; dz: number; radius: number }>();
    const footBox = new THREE.Box3();
    const footSize = new THREE.Vector3();
    const footCenter = new THREE.Vector3();
    function actorFootprint(actor: SceneActor, rt: ActorRuntime) {
      const key = `${actor.scale}|${actor.rotation}|${rt.modelRoot?.uuid ?? ""}`;
      const cached = footprints.get(actor.id);
      if (cached && cached.key === key) return cached;
      rt.root.updateMatrixWorld(true);
      footBox.setFromObject(rt.modelRoot ?? rt.root);
      const fp = { key, dx: 0, dz: 0, radius: 0.6 };
      if (!footBox.isEmpty()) {
        footBox.getSize(footSize);
        footBox.getCenter(footCenter);
        fp.dx = footCenter.x - rt.root.position.x;
        fp.dz = footCenter.z - rt.root.position.z;
        fp.radius = Math.max(0.35, Math.max(footSize.x, footSize.z) * 0.62);
      }
      if (rt.modelRoot) footprints.set(actor.id, fp);
      return fp;
    }

    // Socket markers: a ringed dot plus a name chip (ui.css .socket) over each attach point of the selection.
    const socketEls: HTMLSpanElement[] = [];
    const socketScreen = new THREE.Vector3();
    function placeSocketMarkers(list: Array<{ name: string; pos: THREE.Vector3 }>) {
      list.forEach((sk, i) => {
        let el = socketEls[i];
        if (!el) {
          el = document.createElement("span");
          el.className = "socket";
          el.style.pointerEvents = "none";
          el.append(document.createElement("i"), document.createElement("span"));
          host.appendChild(el);
          socketEls.push(el);
        }
        socketScreen.copy(sk.pos).project(camera);
        const visible = socketScreen.z > -1 && socketScreen.z < 1;
        el.style.display = visible ? "flex" : "none";
        el.style.left = `${((socketScreen.x + 1) / 2) * width}px`;
        el.style.top = `${((1 - socketScreen.y) / 2) * height}px`;
        (el.lastChild as HTMLSpanElement).textContent = sk.name;
      });
      for (let i = list.length; i < socketEls.length; i++) socketEls[i].style.display = "none";
    }

    // Placeholder pills for paid assets that are currently unavailable (offline / lapsed subscription).
    type PlaceholderPillSpec = {
      key: string;
      pos: THREE.Vector3;
      name: string;
      status: string;
      actionLabel: string | null;
      onAction: () => void;
    };
    const pillEls = new Map<string, { el: HTMLDivElement; label: HTMLSpanElement; btn: HTMLButtonElement; onAction: () => void }>();
    const pillScreen = new THREE.Vector3();
    function placePlaceholderPills(list: PlaceholderPillSpec[]) {
      const activeKeys = new Set<string>();
      for (const spec of list) {
        activeKeys.add(spec.key);
        let entry = pillEls.get(spec.key);
        if (!entry) {
          const el = document.createElement("div");
          el.className = "scene-placeholder-pill";
          const label = document.createElement("span");
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "sp-act";
          entry = { el, label, btn, onAction: spec.onAction };
          const cur = entry;
          btn.addEventListener("click", (ev) => {
            ev.stopPropagation();
            cur.onAction();
          });
          el.append(label, btn);
          host.appendChild(el);
          pillEls.set(spec.key, entry);
        }
        entry.onAction = spec.onAction;
        entry.label.textContent = `${spec.name} · ${spec.status}`;
        if (spec.actionLabel) {
          entry.btn.textContent = spec.actionLabel;
          entry.btn.style.display = "";
        } else {
          entry.btn.style.display = "none";
        }
        pillScreen.copy(spec.pos).project(camera);
        const visible = pillScreen.z > -1 && pillScreen.z < 1;
        entry.el.style.display = visible ? "inline-flex" : "none";
        entry.el.style.left = `${((pillScreen.x + 1) / 2) * width}px`;
        entry.el.style.top = `${((1 - pillScreen.y) / 2) * height}px`;
      }
      for (const [k, entry] of pillEls) {
        if (!activeKeys.has(k)) {
          entry.el.remove();
          pillEls.delete(k);
        }
      }
    }

    const onPresetsChanged = () => {
      clearActorBytesCache();
      for (const rt of actorRuntimes.values()) {
        if (rt.unavailable) rt.retry();
      }
      for (const item of latest.current.items) {
        if (item.unavailable && (item.originPreset || item.unavailable.assetId)) {
          window.dispatchEvent(
            new CustomEvent("studio-retry-vfx-item", {
              detail: { itemId: item.id, assetId: item.originPreset || item.unavailable.assetId },
            }),
          );
        }
      }
    };
    window.addEventListener("studio-presets-changed", onPresetsChanged);

    function draw() {
      const state = latest.current;
      const nextEnv: StageEnvironmentPreset = state.stageEnvironment ?? "darkroom";
      stageEnvController.setQuality(state.stageQuality ?? "high");
      stageEnvController.setCinematic(state.stageCinematic ?? true);
      if (nextEnv !== lastStageEnv) {
        lastStageEnv = nextEnv;
        setStageError(null);
        stageEnvController.setPreset(nextEnv, state.grid);
      } else if (nextEnv !== "darkroom") {
        stageEnvController.setGridVisible(state.grid);
      }

      const nextPresetSeq = state.cameraPresetSeq ?? 0;
      if (
        state.cameraPreset &&
        (state.cameraPreset !== lastCameraPreset || nextPresetSeq !== lastCameraPresetSeq)
      ) {
        lastCameraPreset = state.cameraPreset;
        lastCameraPresetSeq = nextPresetSeq;
        lastReset = state.resetKey;
        lastView = state.view;
        applyCameraPreset(state.cameraPreset);
      } else if (state.resetKey !== lastReset || state.view !== lastView) {
        lastReset = state.resetKey;
        lastView = state.view;
        if (state.cameraPreset && state.view !== "top") {
          applyCameraPreset(state.cameraPreset);
        } else {
          setCamera(state.view);
        }
      }
      if ((state.frameAllKey ?? 0) !== lastFrameAll) {
        lastFrameAll = state.frameAllKey ?? 0;
        frameAllItems(state.items, state.actors ?? [], state.view);
      }
      if (state.items !== previousItems) {
        const live = new Map(
          state.items.map((item) => [item.id, `${item.kind}:${item.assetId}`]),
        );
        for (const [id, entry] of effects) {
          if (live.get(id) !== entry.key) {
            stage.scene.remove(entry.effect.group);
            entry.contacts?.dispose();
            entry.effect.dispose();
            effects.delete(id);
          }
        }
        previousItems = state.items;
      }
      const actors = state.actors ?? [];
      if (actors !== previousActors) {
        const liveActors = new Map(actors.map((a) => [a.id, a.assetId]));
        for (const [id, rt] of actorRuntimes) {
          if (liveActors.get(id) !== rt.assetId) {
            stage.scene.remove(rt.root);
            rt.dispose();
            actorRuntimes.delete(id);
          }
        }
        previousActors = actors;
      }
      anchorAt(state.frame, anchorPos);
      stage.anchor.position.copy(anchorPos);
      stage.anchor.visible = stage.path.visible = state.anchorEnabled;
      if (state.anchorEnabled) {
        const p = anchorScreen(),
          x = Math.round(p.x),
          y = Math.round(p.y);
        const inFrame =
          p.depth > -1 &&
          p.depth < 1 &&
          x >= 0 &&
          x <= width &&
          y >= 0 &&
          y <= height;
        anchorLabel.style.display = inFrame ? "block" : "none";
        const key = String(x) + "," + String(y);
        if (host.dataset.anchorScreen !== key) {
          host.dataset.anchorScreen = key;
          host.dataset.anchorScreenX = String(x);
          host.dataset.anchorScreenY = String(y);
          anchorLabel.style.transform = `translate(${x + 10}px,${y - 17}px)`;
        }
        stage.gem.scale.setScalar(snap ? 1.6 : 1);
        stage.gem.material.color.setHex(snap ? 0xffffff : 0xffd898);
      } else if (host.dataset.anchorScreen !== undefined) {
        delete host.dataset.anchorScreen;
        delete host.dataset.anchorScreenX;
        delete host.dataset.anchorScreenY;
        anchorLabel.style.display = "none";
      }

      stage.material.uniforms.uGrid.value = state.grid ? 1 : 0;
      const timeSec = state.frame / FPS;
      if (nextEnv !== "darkroom") {
        stageEnvController.update(timeSec + ambientTimeSec, camera);
      }
      let activeLights = 0;
      let gizmoPlaced = false;
      let ringPlaced = false;
      const sockets: Array<{ name: string; pos: THREE.Vector3 }> = [];
      const placeholderPills: PlaceholderPillSpec[] = [];

      // Update all 3D GLB actors & skeletal AnimationMixers BEFORE VFX so bone sockets have exact frame matrices
      const actorMap = new Map<string, SceneActor>();
      const colliders: THREE.Object3D[] = [stage.floor];
      for (const actor of actors) {
        actorMap.set(actor.id, actor);
        let rt = actorRuntimes.get(actor.id);
        if (!rt) {
          rt = createActorRuntime(
            actor.id,
            actor.assetId,
            (meta) => latest.current.onActorMeta?.(actor.id, meta),
            invalidate,
          );
          actorRuntimes.set(actor.id, rt);
          stage.scene.add(rt.root);
        }
        rt.update(actor, state.frame);
        if (actor.visible && rt.unavailable) {
          const ua = rt.unavailable;
          placeholderPills.push({
            key: `actor:${actor.id}`,
            pos: new THREE.Vector3(actor.x, actor.y + 1.85 * actor.scale, actor.z),
            name: actor.name,
            status: ua.label,
            actionLabel: ua.action === "retry" ? t("重试") : ua.action === "plans" ? t("商业授权") : ua.action === "login" ? t("登录") : null,
            onAction: () => {
              if (ua.action === "retry") rt.retry();
              else if (ua.action === "plans") openPlansDialog();
              else if (ua.action === "login") openAccountDialog();
            },
          });
        }
        if (actor.visible && rt.modelRoot) colliders.push(rt.root);
        if (
          !state.selectedId &&
          actor.id === state.selectedActorId &&
          actor.visible &&
          Boolean(renderer)
        ) {
          stage.gizmo.root.position.copy(rt.root.position);
          const camDist = camera.position.distanceTo(stage.gizmo.root.position);
          stage.gizmo.root.scale.setScalar(
            Math.max(0.75, Math.min(2.2, camDist * 0.088)),
          );
          stage.gizmo.root.visible = true;
          gizmoPlaced = true;
          const fp = actorFootprint(actor, rt);
          stage.selRing.place(rt.root.position.x + fp.dx, rt.root.position.z + fp.dz, fp.radius);
          ringPlaced = true;
        }
      }

      for (const item of state.items) {
        if (item.unavailable && !item.vfx) {
          if (item.visible) {
            const ua = item.unavailable;
            const withdrawn = ua.code === "PRESET_WITHDRAWN";
            const status = withdrawn
              ? t("已下架")
              : ua.code === "ONLINE_REQUIRED" || ua.code === "OFFLINE_NOT_CACHED"
                ? t("需要联网")
                : ua.code === "AUTH_REQUIRED" || ua.code === "LICENCE_EXPIRED"
                  ? t("需登录")
                  : ua.subscriptionLapsed
                    ? t("订阅已到期")
                    : t("需要商业授权");
            const actionKind = withdrawn
              ? "none"
              : ua.code === "ONLINE_REQUIRED" || ua.code === "OFFLINE_NOT_CACHED"
                ? "retry"
                : ua.code === "AUTH_REQUIRED" || ua.code === "LICENCE_EXPIRED"
                  ? "login"
                  : "plans";
            const assetRef = item.originPreset || ua.assetId || item.assetId;
            placeholderPills.push({
              key: `item:${item.id}`,
              pos: new THREE.Vector3(item.x, item.y + 0.9 * item.scale, item.z),
              name: item.name,
              status,
              actionLabel: actionKind === "none" ? null : actionKind === "retry" ? t("重试") : actionKind === "plans" ? t("商业授权") : t("登录"),
              onAction: () => {
                if (actionKind === "none") {
                  // withdrawn: nothing to do
                } else if (actionKind === "retry") {
                  window.dispatchEvent(new CustomEvent("studio-retry-vfx-item", { detail: { itemId: item.id, assetId: assetRef } }));
                } else if (actionKind === "plans") {
                  openPlansDialog();
                } else {
                  openAccountDialog();
                }
              },
            });
          }
          continue;
        }
        let entry = effects.get(item.id);
        const effectKey = `${item.kind}:${item.assetId}`;
        if (!entry || entry.key !== effectKey) {
          if (entry) {
            stage.scene.remove(entry.effect.group);
            entry.contacts?.dispose();
            entry.effect.dispose();
          }
          entry = {
            key: effectKey,
            effect: createSceneEffect(Boolean(renderer), invalidate),
          };
          effects.set(item.id, entry);
          stage.scene.add(entry.effect.group);
        }
        const localFrame =
          state.replay?.id === item.id
            ? state.replay.frame
            : state.frame - item.startFrame;
        entry.effect.update(
          item,
          localFrame,
          item.id === state.selectedId ? state.focusedLayerId ?? null : null,
        );
        if (item.socketBinding && entry.effect.group.visible) {
          const boundActor = actorMap.get(item.socketBinding.actorId);
          const boundRt = actorRuntimes.get(item.socketBinding.actorId);
          if (boundActor && boundRt) {
            const sampleFrame =
              item.socketBinding.mode === "detach_at_start"
                ? item.startFrame
                : state.frame;
            const attached = boundRt.getSocketWorldPosition(
              boundActor,
              item.socketBinding.boneName,
              item.socketBinding.mode,
              sampleFrame,
              socketPos,
            );
            if (attached) {
              entry.effect.group.position.add(socketPos);
              const boneName = item.socketBinding.boneName;
              const showSocket =
                state.socketMarkers &&
                (item.id === state.selectedId || (!state.selectedId && boundActor.id === state.selectedActorId));
              if (showSocket && sockets.every((sk) => sk.name !== boneName)) {
                sockets.push({ name: boneName, pos: socketPos.clone() });
              }
            }
          }
        } else if (item.anchor === "preview" && entry.effect.group.visible) {
          entry.effect.group.position.add(anchorPos);
        }

        // Resolve after socket/anchor offsets and after re-sampling the unmodified clip.
        let contactLight: THREE.Vector3 | undefined;
        let impactGain = 1;
        const spatial = item.vfx?.design?.spatial === true && item.vfx.design.surface === "flow" ? item.vfx : null;
        if (spatial && entry.effect.group.visible) {
          const root = entry.effect.group.getObjectByName("VfxDesign");
          if (root instanceof THREE.Group) {
            entry.contacts ??= createContacts();
            entry.contacts.update(root, spatial, localFrame, colliders, item.color, item.intensity);
            const impact = root.userData.vfxImpact;
            if (impact) {
              contactLight = impact.point.clone().addScaledVector(impact.normal, 0.09).applyMatrix4(root.matrixWorld);
              impactGain = 1.4 * Math.max(0, 1 - impact.age / 13) ** 1.6;
            }
          }
        } else if (entry.contacts && !spatial) {
          entry.contacts.dispose();
          entry.contacts = undefined;
        }

        if (
          item.id === state.selectedId &&
          item.visible &&
          Boolean(renderer)
        ) {
          stage.gizmo.root.position.copy(entry.effect.group.position);
          // Scale gizmo gently with camera distance so handles stay comfortable even when zoomed out for comparison
          const camDist = camera.position.distanceTo(stage.gizmo.root.position);
          stage.gizmo.root.scale.setScalar(
            Math.max(0.75, Math.min(2.2, camDist * 0.088)),
          );
          stage.gizmo.root.visible = true;
          gizmoPlaced = true;
          stage.selRing.place(
            entry.effect.group.position.x,
            entry.effect.group.position.z,
            Math.max(0.35, 0.8 * item.scale),
          );
          ringPlaced = true;
        }

        if (entry.effect.group.visible && impactGain > 0 && activeLights < MAX_VFX_LIGHTS) {
          const pos = contactLight ?? entry.effect.group.position;
          const yLift = contactLight ? 0 : 1.15;
          tmpColor.set(item.color);
          stage.lightPositions[activeLights].set(pos.x, pos.y + yLift, pos.z);
          stage.lightColors[activeLights].set(
            tmpColor.r,
            tmpColor.g,
            tmpColor.b,
          );
          stage.lightPowers[activeLights] =
            Math.max(0, item.intensity) * impactGain;

          const pt = stage.vfxPointLights[activeLights];
          pt.color.copy(tmpColor);
          pt.position.set(pos.x, pos.y + yLift, pos.z);
          pt.intensity = stage.lightPowers[activeLights] * 3.4;
          activeLights++;
        }
      }

      if (!gizmoPlaced) stage.gizmo.root.visible = false;
      if (!ringPlaced) stage.selRing.root.visible = false;
      placeSocketMarkers(sockets);
      placePlaceholderPills(placeholderPills);

      for (let i = activeLights; i < MAX_VFX_LIGHTS; i++) {
        stage.lightPowers[i] = 0;
        stage.vfxPointLights[i].intensity = 0;
      }

      stage.scene.updateMatrixWorld(true);
      if (renderer && stageEnvController.render(camera)) {
        // A showcase stage drew the frame through its own finish.
      } else if (renderer && post) {
        post.render(stage.scene, camera);
      } else if (renderer) {
        renderer.render(stage.scene, camera);
      } else if (ctx) {
        software!.draw(
          ctx,
          camera,
          width,
          height,
          Array.from(effects.values(), (e) => e.effect),
          state.grid,
          state.anchorEnabled ? anchorPos : undefined,
          stage.marker,
          snap,
        );
      }
      canvas.dataset.renderCount = String(
        Number(canvas.dataset.renderCount ?? 0) + 1,
      );
    }
    invalidate();

    // Smooth ambient atmosphere & orbit camera rAF loop ONLY active in 3D Stage Director modes (darkroom untouched!)
    let rafId = 0;
    let lastTickMs = performance.now();
    const tickAmbient = (now: number) => {
      if (disposed) return;
      rafId = requestAnimationFrame(tickAmbient);
      const dt = Math.min(0.05, Math.max(0, (now - lastTickMs) / 1000));
      lastTickMs = now;
      const state = latest.current;
      const needsOrbit = state.cameraPreset === "orbit" && !userInteracting && !moveDrag;
      const needsEnvAnim = stageEnvController.animated();
      if (!needsOrbit && !needsEnvAnim) return;

      if (needsEnvAnim && !state.playing) {
        ambientTimeSec += dt;
      }
      if (needsOrbit) {
        const orbitRadius = Math.hypot(5.2, 6.2);
        orbitAngle += dt * (state.playing ? 0.42 : 0.24);
        controls.target.set(0, 0.9, 0);
        camera.position.set(
          Math.sin(orbitAngle) * orbitRadius,
          2.8,
          Math.cos(orbitAngle) * orbitRadius,
        );
        controls.update();
        camera.updateMatrixWorld();
      }
      invalidate();
    };
    rafId = requestAnimationFrame(tickAmbient);

    if (latest.current.captureRef) {
      latest.current.captureRef.current = (maxWidth = 960) => {
        if (disposed) return null;
        // Render synchronously right before reading the canvas so the WebGL backbuffer is guaranteed fresh
        draw();
        const srcW = canvas.width || width;
        const srcH = canvas.height || height;
        if (!srcW || !srcH) return null;
        const scale = Math.min(1, maxWidth / Math.max(srcW, 1));
        const outW = Math.max(64, Math.round(srcW * scale));
        const outH = Math.max(64, Math.round(srcH * scale));
        const off = document.createElement("canvas");
        off.width = outW;
        off.height = outH;
        const octx = off.getContext("2d");
        if (!octx) return null;
        octx.drawImage(canvas, 0, 0, outW, outH);
        return {
          width: outW,
          height: outH,
          imageDataUrl: off.toDataURL("image/png"),
        };
      };
    }
    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      if (latest.current.captureRef) latest.current.captureRef.current = null;
      requestDraw.current = () => {};
      observer.disconnect();
      controls.removeEventListener("start", onControlStart);
      controls.removeEventListener("end", onControlEnd);
      controls.removeEventListener("change", invalidate);
      controls.dispose();
      canvas.removeEventListener("webglcontextrestored", invalidate);
      host.removeEventListener("dragover", dragover);
      host.removeEventListener("dragleave", dragleave);
      host.removeEventListener("drop", drop);
      canvas.removeEventListener("pointerdown", pointerdown, { capture: true });
      window.removeEventListener("pointermove", pointermove);
      window.removeEventListener("pointerup", pointerup);
      window.removeEventListener("pointercancel", finishMoveDrag);
      window.removeEventListener("studio-presets-changed", onPresetsChanged);
      for (const entry of pillEls.values()) entry.el.remove();
      pillEls.clear();
      for (const { effect, contacts } of effects.values()) {
        contacts?.dispose();
        effect.dispose();
      }
      for (const rt of actorRuntimes.values()) rt.dispose();
      actorRuntimes.clear();
      stageEnvController.dispose();
      post?.dispose();
      envRT?.dispose();
      pmrem?.dispose();
      stage.dispose();
      renderer?.dispose();
      canvas.remove();
      anchorLabel.remove();
      dragHud.remove();
      for (const el of socketEls) el.remove();
    };
  }, []);

  return (
    <div
      ref={container}
      data-testid="scene-canvas"
      className="three-viewport"
      style={{ position: "absolute", inset: 0, overflow: "hidden" }}
    >
      {stageError && (
        <div
          className="banner error"
          role="alert"
          style={{ position: "absolute", top: 12, left: 12, right: 12, zIndex: 20, pointerEvents: "auto" }}
        >
          <span>{stageError}</span>
        </div>
      )}
    </div>
  );
}
