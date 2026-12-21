import * as THREE from "three";
import { onThemeChange, stageColor, stageColorOver, stageToken } from "./stageTokens";
import { CONTACT_LAYER } from "./stage/kit";
import { StageFinish } from "./stage/finish";
import type { ShowcaseBuilder, ShowcaseId, ShowcaseStage, StageQuality } from "./stage/types";

export type { ShowcaseId, StageQuality };

/**
 * `darkroom` is the VFX workshop's dark stage, `studio` the neutral cyclorama of the design spec (the director's
 * default); the others are the director's showcase stages under `src/stage/`, loaded when first picked.
 */
export type StageEnvironmentPreset = "darkroom" | "studio" | ShowcaseId;

export type DirectorCameraPreset = "director" | "closeup" | "top" | "orbit";

export interface DarkroomStageRefs {
  floor: THREE.Mesh;
  hemi: THREE.HemisphereLight;
  keyDir: THREE.DirectionalLight;
  rimDir: THREE.DirectionalLight;
  actorKeyLight: THREE.DirectionalLight;
  actorRimLight: THREE.DirectionalLight;
  defaultBg: THREE.Color;
  defaultFog: THREE.FogExp2;
}

export interface StageEnvironmentController {
  root: THREE.Group;
  getPreset(): StageEnvironmentPreset;
  setPreset(preset: StageEnvironmentPreset, showGrid?: boolean): void;
  setGridVisible(visible: boolean): void;
  setQuality(quality: StageQuality): void;
  /** Bloom and vignette of the showcase stages; tone mapping stays on. */
  setCinematic(on: boolean): void;
  /** True while a stage that moves on its own is shown, so frames are needed without playback. */
  animated(): boolean;
  update(timeSec: number, camera: THREE.Camera): void;
  /** Draws the frame through the showcase finish; false when the caller draws it (studio, darkroom). */
  render(camera: THREE.Camera): boolean;
  dispose(): void;
}

interface EnvRuntime {
  group: THREE.Group;
  grid: THREE.GridHelper;
  background: THREE.Color;
  fog: THREE.FogExp2;
}

const SHOWCASES: Record<ShowcaseId, () => Promise<{ build: ShowcaseBuilder }>> = {
  saltlake: () => import("./stage/saltlake"),
  aurora: () => import("./stage/aurora"),
  lava: () => import("./stage/lava"),
  starport: () => import("./stage/starport"),
  sanctum: () => import("./stage/sanctum"),
};

export function isShowcase(preset: string): preset is ShowcaseId {
  return Object.hasOwn(SHOWCASES, preset);
}

/* ============================================================================
   Deterministic PRNG & canvas textures of the studio cyclorama
   ============================================================================ */

function createRng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function makeCanvas(width: number, height: number): [HTMLCanvasElement, CanvasRenderingContext2D | null] {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  return [canvas, canvas.getContext("2d")];
}

function toCanvasTexture(
  canvas: HTMLCanvasElement,
  repeatX = 1,
  repeatY = 1,
  isColor = true,
): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = repeatX > 1 ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeatY > 1 ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  if (repeatX > 1 || repeatY > 1) tex.repeat.set(repeatX, repeatY);
  if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/* ============================================================================
   Studio cyclorama (无缝影棚)
   ============================================================================ */

function buildStudioEnvironment(): EnvRuntime {
  const group = new THREE.Group();
  group.name = "StageEnv_Studio";

  // Procedural studio plaster texture for the seamless curved cyclorama sweep
  const [cycCanvas, cycCtx] = makeCanvas(512, 512);
  if (cycCtx) {
    const grad = cycCtx.createLinearGradient(0, 0, 0, 512);
    // Neutral studio from the --stage-* tokens (wall → horizon → floor), so materials are never tinted.
    grad.addColorStop(0, stageToken("--stage-top"));
    grad.addColorStop(0.45, stageToken("--stage-wall"));
    grad.addColorStop(0.8, stageToken("--stage-horizon"));
    grad.addColorStop(1, stageToken("--stage-floor"));
    cycCtx.fillStyle = grad;
    cycCtx.fillRect(0, 0, 512, 512);

    const rng = createRng(1042);
    for (let i = 0; i < 6500; i++) {
      const x = rng() * 512;
      const y = rng() * 512;
      const v = rng() > 0.5 ? 255 : 18;
      cycCtx.fillStyle = `rgba(${v},${v},${v},0.022)`;
      cycCtx.fillRect(x, y, 2, 2);
    }
  }
  const cycTex = toCanvasTexture(cycCanvas, 1, 1, true);

  // Build true 360-degree seamless infinity cyclorama bowl (LatheGeometry) — zero exposed dark corners from any angle
  const lathePoints: THREE.Vector2[] = [
    new THREE.Vector2(0.01, -0.05),
    new THREE.Vector2(10.5, -0.05),
  ];
  const coveR = 8.0;
  const coveSegs = 22;
  for (let i = 1; i <= coveSegs; i++) {
    const a = (i / coveSegs) * (Math.PI * 0.5);
    const r = 10.5 + Math.sin(a) * coveR;
    const y = -0.05 + (1 - Math.cos(a)) * coveR;
    lathePoints.push(new THREE.Vector2(r, y));
  }
  lathePoints.push(new THREE.Vector2(10.5 + coveR, 28.0));

  const cycGeo = new THREE.LatheGeometry(lathePoints, 72);
  const cycMat = new THREE.MeshStandardMaterial({
    map: cycTex,
    color: 0xffffff,
    roughness: 0.92,
    metalness: 0.02,
    side: THREE.DoubleSide,
  });
  const cycMesh = new THREE.Mesh(cycGeo, cycMat);
  group.add(cycMesh);

  // Studio concrete floor disc with radial calibration rings
  const [floorCanvas, fCtx] = makeCanvas(1024, 1024);
  if (fCtx) {
    const cx = 512;
    const cy = 512;
    const bgGrad = fCtx.createRadialGradient(cx, cy, 40, cx, cy, 512);
    bgGrad.addColorStop(0, stageToken("--stage-horizon"));
    bgGrad.addColorStop(0.55, stageToken("--stage-floor"));
    bgGrad.addColorStop(1, stageToken("--stage-floor-deep"));
    fCtx.fillStyle = bgGrad;
    fCtx.fillRect(0, 0, 1024, 1024);

    // Subtle concrete aggregate noise
    const rng = createRng(2025);
    for (let i = 0; i < 12000; i++) {
      const x = rng() * 1024;
      const y = rng() * 1024;
      const shade = rng() > 0.5 ? 255 : 30;
      fCtx.fillStyle = `rgba(${shade},${shade},${shade},0.035)`;
      fCtx.fillRect(x, y, 2, 2);
    }

    // Crisp calibration rings (1m, 2m, 4m, 6m, 8m)
    const radii = [86, 172, 268, 368, 464];
    fCtx.strokeStyle = stageToken("--stage-grid-axis");
    fCtx.lineWidth = 2;
    for (let i = 0; i < radii.length; i++) {
      fCtx.beginPath();
      fCtx.setLineDash(i % 2 === 1 ? [10, 8] : []);
      fCtx.arc(cx, cy, radii[i], 0, Math.PI * 2);
      fCtx.stroke();
    }
    fCtx.setLineDash([]);

    // Degree radial spokes & center crosshair
    fCtx.strokeStyle = stageToken("--stage-grid");
    fCtx.lineWidth = 1.5;
    for (let deg = 0; deg < 360; deg += 30) {
      const rad = (deg * Math.PI) / 180;
      fCtx.beginPath();
      fCtx.moveTo(cx + Math.cos(rad) * 52, cy + Math.sin(rad) * 52);
      fCtx.lineTo(cx + Math.cos(rad) * 474, cy + Math.sin(rad) * 474);
      fCtx.stroke();
    }
    // Center studio mark
    fCtx.strokeStyle = stageToken("--stage-grid-axis");
    fCtx.lineWidth = 2.5;
    fCtx.beginPath();
    fCtx.moveTo(cx - 26, cy);
    fCtx.lineTo(cx + 26, cy);
    fCtx.moveTo(cx, cy - 26);
    fCtx.lineTo(cx, cy + 26);
    fCtx.stroke();
  }
  const floorTex = toCanvasTexture(floorCanvas, 1, 1, true);
  const floorDisc = new THREE.Mesh(
    new THREE.CircleGeometry(11.2, 72),
    new THREE.MeshStandardMaterial({
      map: floorTex,
      roughness: 0.72,
      metalness: 0.06,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    }),
  );
  floorDisc.rotation.x = -Math.PI / 2;
  floorDisc.position.y = -0.025;
  group.add(floorDisc);

  // Subtle physical overhead studio softbox panels (outside primary framing, visible when tilting up)
  const softboxMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc, side: THREE.DoubleSide });
  const frameMat = new THREE.MeshStandardMaterial({ color: 0x222324, roughness: 0.6, metalness: 0.4 });
  const softboxSpecs: Array<{ pos: [number, number, number]; rot: [number, number, number] }> = [
    { pos: [4.2, 8.8, 3.8], rot: [Math.PI * 0.42, -0.3, 0] },
    { pos: [-4.6, 8.2, 2.2], rot: [Math.PI * 0.4, 0.35, 0] },
  ];
  for (const sb of softboxSpecs) {
    const holder = new THREE.Group();
    holder.position.set(...sb.pos);
    holder.rotation.set(...sb.rot);
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(3.6, 2.1), softboxMat);
    const backing = new THREE.Mesh(new THREE.BoxGeometry(3.8, 2.3, 0.14), frameMat);
    backing.position.z = -0.09;
    holder.add(panel, backing);
    group.add(holder);
  }

  // 3-Point Studio Softbox Lighting
  const hemi = new THREE.HemisphereLight(0xf5f5f5, 0x4a4a4a, 1.35);
  const keyLight = new THREE.DirectionalLight(0xfff5e6, 2.1);
  keyLight.position.set(7.5, 11.5, 8.0);
  const fillLight = new THREE.DirectionalLight(0xe8e8e8, 1.15);
  fillLight.position.set(-8.5, 7.0, 5.5);
  const rimLight = new THREE.DirectionalLight(0xe6e6e6, 0.95);
  rimLight.position.set(0.5, 8.5, -9.5);
  group.add(hemi, keyLight, fillLight, rimLight);

  const grid = new THREE.GridHelper(22, 22, stageColorOver("--stage-grid-axis", "--stage-floor"), stageColorOver("--stage-grid", "--stage-floor"));
  grid.position.y = -0.012;
  (grid.material as THREE.Material).transparent = true;
  (grid.material as THREE.Material).opacity = 0.9;
  group.add(grid);

  return {
    group,
    grid,
    background: stageColor("--stage-top").color,
    fog: new THREE.FogExp2(stageColor("--stage-wall").color, 0.011),
  };
}

/* ============================================================================
   Controller
   ============================================================================ */

function disposeObjectTree(root: THREE.Object3D) {
  const textures = new Set<THREE.Texture>();
  root.traverse((obj) => {
    if (
      obj instanceof THREE.Mesh ||
      obj instanceof THREE.LineSegments ||
      obj instanceof THREE.Points ||
      obj instanceof THREE.Line
    ) {
      obj.geometry?.dispose();
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (!m) continue;
        const std = m as unknown as Record<string, unknown>;
        for (const key of ["map", "emissiveMap", "roughnessMap", "metalnessMap", "normalMap", "alphaMap"]) {
          const val = std[key];
          if (val instanceof THREE.Texture) textures.add(val);
        }
        m.dispose();
      }
    }
  });
  for (const t of textures) t.dispose();
}

export function createStageEnvironmentController(
  scene: THREE.Scene,
  darkroom: DarkroomStageRefs,
  renderer: THREE.WebGLRenderer | null,
  invalidate: () => void,
  onError?: (error: unknown, id: ShowcaseId) => void,
): StageEnvironmentController {
  const root = new THREE.Group();
  root.name = "StageEnvironmentsRoot";
  root.visible = false;

  let studio: EnvRuntime | null = null;
  /** The showcase on screen (or about to be), with its fog. Only one is kept on the GPU at a time. */
  let showcase: { id: ShowcaseId; stage: ShowcaseStage; fog: THREE.FogExp2 } | null = null;
  let requested: StageEnvironmentPreset = "darkroom";
  let shown: StageEnvironmentPreset = "darkroom";
  let loadToken = 0;
  let gridVisible = true;
  let quality: StageQuality = "high";
  let cinematic = true;
  let finish: StageFinish | null = null;
  // The viewport's own environment map, restored when leaving a showcase.
  let baseEnvironment: { map: THREE.Texture | null; intensity: number } | null = null;

  const ensureStudio = () => {
    if (!studio) {
      studio = buildStudioEnvironment();
      studio.group.visible = false;
      root.add(studio.group);
    }
    return studio;
  };

  const applyDarkroomVisibility = (isDarkroom: boolean) => {
    darkroom.floor.visible = isDarkroom;
    darkroom.hemi.visible = isDarkroom;
    darkroom.keyDir.visible = isDarkroom;
    darkroom.rimDir.visible = isDarkroom;
    darkroom.actorKeyLight.visible = isDarkroom;
    darkroom.actorRimLight.visible = isDarkroom;
  };

  const restoreEnvironment = () => {
    if (!baseEnvironment) return;
    scene.environment = baseEnvironment.map;
    scene.environmentIntensity = baseEnvironment.intensity;
    baseEnvironment = null;
  };

  function show(preset: StageEnvironmentPreset) {
    shown = preset;
    // Only the showcase stages have shadow-casting lights.
    if (renderer) renderer.shadowMap.enabled = isShowcase(preset);
    if (studio) studio.group.visible = false;
    if (showcase) showcase.stage.group.visible = false;
    if (preset === "darkroom") {
      root.visible = false;
      applyDarkroomVisibility(true);
      restoreEnvironment();
      scene.background = darkroom.defaultBg;
      scene.fog = darkroom.defaultFog;
      return;
    }
    root.visible = true;
    applyDarkroomVisibility(false);
    if (preset === "studio") {
      const env = ensureStudio();
      env.group.visible = true;
      env.grid.visible = gridVisible;
      restoreEnvironment();
      scene.background = env.background;
      scene.fog = env.fog;
      return;
    }
    const active = showcase!;
    active.stage.group.visible = true;
    active.stage.grid.visible = gridVisible;
    baseEnvironment ??= { map: scene.environment, intensity: scene.environmentIntensity };
    scene.environment = active.stage.environment;
    scene.environmentIntensity = active.stage.manifest.environmentIntensity;
    scene.background = null;
    scene.fog = active.fog;
  }

  // Leaving the showcases frees their stage and the finish's render targets.
  const dropShowcase = () => {
    finish?.dispose();
    finish = null;
    if (!showcase) return;
    root.remove(showcase.stage.group);
    showcase.stage.dispose();
    showcase = null;
  };

  async function load(id: ShowcaseId, token: number) {
    try {
      const { build } = await SHOWCASES[id]();
      if (token !== loadToken || !renderer) return;
      const stage = await build({ renderer, quality, assets: `./stage/${id}/`, invalidate });
      if (token !== loadToken) {
        stage.dispose();
        return;
      }
      const previous = showcase;
      showcase = { id, stage, fog: new THREE.FogExp2(stage.manifest.fog.color, stage.manifest.fog.density) };
      stage.group.visible = false;
      root.add(stage.group);
      show(id);
      if (previous) {
        root.remove(previous.stage.group);
        previous.stage.dispose();
      }
    } catch (error) {
      if (token !== loadToken) return;
      dropShowcase();
      if (onError) {
        onError(error, id);
      } else {
        throw error;
      }
    }
    invalidate();
  }

  function setPreset(preset: StageEnvironmentPreset, showGrid?: boolean) {
    if (typeof showGrid === "boolean") gridVisible = showGrid;
    requested = preset;
    loadToken++;
    if (!isShowcase(preset) || !renderer) {
      dropShowcase();
      show(preset === "darkroom" ? "darkroom" : "studio");
      return;
    }
    if (showcase?.id === preset) {
      show(preset);
      return;
    }
    // The neutral studio (or the stage already on screen) stays until the new stage is ready.
    if (shown === "darkroom") show("studio");
    void load(preset, loadToken);
  }

  function setGridVisible(visible: boolean) {
    gridVisible = visible;
    if (shown === "studio" && studio) studio.grid.visible = visible;
    if (showcase && shown === showcase.id) showcase.stage.grid.visible = visible;
  }

  function setQuality(next: StageQuality) {
    if (next === quality) return;
    quality = next;
    showcase?.stage.setQuality(next);
    finish?.setQuality(next);
  }

  const activeShowcase = () => (showcase && shown === showcase.id ? showcase.stage : null);

  function update(timeSec: number, camera: THREE.Camera) {
    activeShowcase()?.update(timeSec, camera);
  }

  // Assets cast the soft contact shadow: every shadow-casting mesh outside the stage joins its layer.
  const tagCasters = (object: THREE.Object3D) => {
    if (object === root) return;
    if ((object as THREE.Mesh).isMesh && object.castShadow) object.layers.enable(CONTACT_LAYER);
    for (const child of object.children) tagCasters(child);
  };

  function render(camera: THREE.Camera) {
    const stage = activeShowcase();
    if (!stage || !renderer) return false;
    tagCasters(scene);
    const shadows = renderer.shadowMap.autoUpdate;
    try {
      renderer.shadowMap.autoUpdate = false;
      stage.contact.update(renderer, scene);
      // Shadow maps are drawn once per frame: in the first pass that renders the scene.
      renderer.shadowMap.autoUpdate = true;
      for (const { reflection, surface } of stage.reflections) {
        if (reflection.update(renderer, scene, camera, surface)) renderer.shadowMap.autoUpdate = false;
      }
      finish ??= new StageFinish(renderer, quality);
      finish.render(scene, camera, stage.manifest, cinematic);
    } finally {
      renderer.shadowMap.autoUpdate = shadows;
    }
    return true;
  }

  // The studio preset is drawn from the theme's stage tokens: rebuild it when the theme changes.
  const stopThemeWatch = onThemeChange(() => {
    if (!studio) return;
    disposeObjectTree(studio.group);
    root.remove(studio.group);
    studio = null;
    if (shown === "studio") show("studio");
    invalidate();
  });

  function dispose() {
    stopThemeWatch();
    loadToken++;
    if (studio) {
      disposeObjectTree(studio.group);
      root.remove(studio.group);
      studio = null;
    }
    dropShowcase();
  }

  return {
    root,
    getPreset: () => requested,
    setPreset,
    setGridVisible,
    setQuality,
    setCinematic: (on) => {
      cinematic = on;
    },
    animated: () => activeShowcase() !== null,
    update,
    render,
    dispose,
  };
}
