import type * as THREE from "three";
import type { ContactShadow, PlanarReflection } from "./kit";

/** The showcase stages of the director. `studio` and `darkroom` are not showcases (see stageEnvironments.ts). */
export type ShowcaseId = "saltlake" | "aurora" | "lava" | "starport" | "sanctum";

/** high: full reflections, bloom and particles. balanced: half of each, for integrated GPUs. */
export type StageQuality = "high" | "balanced";

export interface StageLightSpec {
  /** Linear colour. */
  color: THREE.ColorRepresentation;
  intensity: number;
  /** Direction towards the light (normalised at build time). */
  direction: [number, number, number];
}

/** What a stage tells the controller and the cinematic finish. Values are tuned by looking at captures. */
export interface StageManifest {
  /** Tone-mapping exposure of the cinematic finish (ACES filmic). */
  exposure: number;
  bloom: { strength: number; radius: number; threshold: number };
  /** Darkening at the frame corners, 0 to 1. */
  vignette: number;
  /** Colour grade of the finish: linear tint and saturation (1 = unchanged). */
  grade: { tint: [number, number, number]; saturation: number };
  fog: { color: THREE.ColorRepresentation; density: number };
  /** Intensity of the stage's environment map on materials (scene.environmentIntensity). */
  environmentIntensity: number;
  /** Casts the shadows; also the light the VFX volume renderer takes as its key. */
  key: StageLightSpec & { shadowRadius: number };
  fill: StageLightSpec;
  rim: StageLightSpec;
  /** Opacity of the soft contact shadow under assets. */
  contactShadow: number;
  /** Colour of the ground grid lines (the grid toggle). */
  grid: THREE.ColorRepresentation;
}

export interface ShowcaseContext {
  renderer: THREE.WebGLRenderer;
  quality: StageQuality;
  /** URL of the stage's asset folder, ending in "/". */
  assets: string;
  /** Redraw request, for stages that finish loading after they are shown. */
  invalidate(): void;
}

export interface ShowcaseStage {
  /** Everything the stage adds to the scene: lights, ground, sky, particles. */
  group: THREE.Group;
  manifest: StageManifest;
  /** Prefiltered environment for image-based lighting (scene.environment). */
  environment: THREE.Texture;
  grid: THREE.Object3D;
  /** Soft contact shadow under the assets, redrawn before each frame. */
  contact: ContactShadow;
  /** Mirror surfaces, each re-rendered before each frame with the surface itself hidden. */
  reflections: Array<{ reflection: PlanarReflection; surface: THREE.Object3D }>;
  /** Per-frame animation; `camera` is the director camera. No allocations. */
  update(timeSec: number, camera: THREE.Camera): void;
  setQuality(quality: StageQuality): void;
  dispose(): void;
}

export type ShowcaseBuilder = (ctx: ShowcaseContext) => Promise<ShowcaseStage>;
