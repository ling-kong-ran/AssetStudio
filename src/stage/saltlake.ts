import * as THREE from "three";
import {
  captureEnvironment,
  ContactShadow,
  createGrid,
  createLightRig,
  createSkyDome,
  createSurfaceMaterial,
  disposeTree,
  loadTexture,
  PlanarReflection,
} from "./kit";
import type { ShowcaseBuilder, StageManifest, StageQuality } from "./types";

/* 镜面盐湖: a flooded salt flat at sunset. The sky is a photographed Poly Haven panorama (see
   public/stage/saltlake/lighting.json for the source and the measured sun); the ground is a real-time mirror
   of thin water over polygonal salt crust with slow ripples, so assets and effects stand on their own reflection. */

interface Lighting {
  sky: { file: string; scale: number; logRange: number; minElevationDeg: number };
  sun: { direction: [number, number, number]; color: [number, number, number]; irradiance: number; coneDeg: number; background: [number, number, number] };
}

const SKY = /* glsl */ `
uniform sampler2D tSky;
uniform float uSkyScale;
uniform float uLogRange;
uniform float uMinElev;
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uSunBg;
uniform float uSunCos;
uniform float uCapture;
uniform vec3 uHaze;

// The panorama stores ln(1 + x) / ln(1 + range) of the radiance over the sky median (see lighting.json).
vec3 decodeSky(vec3 v) {
  return (exp(v * log(1.0 + uLogRange)) - 1.0) * uSkyScale;
}
vec2 skyUv(vec3 d) {
  float elev = asin(clamp(d.y, -1.0, 1.0));
  return vec2(atan(d.z, d.x) * 0.15915494 + 0.5, (elev - uMinElev) / (1.5707963 - uMinElev));
}
// Equirect lookup with seam-safe derivatives (the u wrap would otherwise pick the smallest mip).
vec3 fetchSky(vec2 uv) {
  vec2 alt = vec2(fract(uv.x + 0.5) - 0.5, uv.y);
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  vec2 ax = dFdx(alt), ay = dFdy(alt);
  if (abs(ax.x) < abs(dx.x)) dx.x = ax.x;
  if (abs(ay.x) < abs(dy.x)) dy.x = ay.x;
  return decodeSky(textureGrad(tSky, uv, dx, dy).rgb);
}
vec3 upperSky(vec3 d, float t) {
  vec2 uv = skyUv(d);
  // Clouds drift: two phases of a slow wind blend so the motion never resets visibly. The sun stays put.
  float drift = smoothstep(0.03, 0.2, d.y) * smoothstep(0.985, 0.94, dot(d, uSunDir));
  float ph = fract(t * 0.012);
  vec2 wind = vec2(0.0035, 0.0006) * drift;
  vec3 a = fetchSky(uv + wind * (ph - 0.5));
  vec3 b = fetchSky(uv + wind * (fract(ph + 0.5) - 0.5));
  return mix(a, b, abs(ph * 2.0 - 1.0));
}
vec3 skyColor(vec3 d) {
  vec3 up = vec3(d.x, abs(d.y), d.z);
  vec3 col = upperSky(up, uTime);
  // Below the horizon the far water mirrors the sky.
  if (d.y < 0.0) col *= 0.78;
  // A faint mist band hugs the horizon and drifts.
  float az = atan(d.z, d.x);
  float mist = exp(-abs(d.y) * 38.0) * (0.55 + 0.45 * stNoise(vec2(az * 9.0 + uTime * 0.015, 3.0)));
  col = mix(col, uHaze, mist * 0.55);
  if (uCapture > 0.5) {
    // Environment capture: the sun is the key light, so it is cut from the image-based lighting.
    float s = smoothstep(uSunCos - 0.01, uSunCos + 0.004, dot(normalize(up), uSunDir));
    col = mix(col, min(col, uSunBg * 1.2), s);
  }
  return col;
}`;

const WATER = /* glsl */ `
uniform float uTime;
float ripple(vec2 q, float t) {
  return stNoise(q * 1.3 + t * vec2(0.09, 0.05))
    + 0.5 * stNoise(q * 3.1 - t * vec2(0.07, 0.12))
    + 0.22 * stNoise(q * 7.7 + t * vec2(0.18, -0.1));
}`;

const WATER_SURFACE = /* glsl */ `
vec2 q = P.xz;
float dist = length(cameraPosition - P);
// Polygonal salt crust under a film of water; ridges show as pale lines.
vec4 cell = stCells(q * 0.85);
float ridge = 1.0 - smoothstep(0.02, 0.11, cell.y - cell.x);
float mottle = stFbm(q * 1.7, 3);
vec3 salt = mix(vec3(0.55, 0.53, 0.52), vec3(0.78, 0.76, 0.74), mottle);
salt = mix(salt, vec3(0.93, 0.92, 0.9), ridge * 0.75);
// Shallow near the stage (the salt shows and takes shadows), a deep mirror further out.
float r = length(q);
float stageShade = mix(0.25, 1.0, smoothstep(0.0, 5.0, r));
float shallow = exp(-dot(q, q) * 0.004);
sAlbedo = salt * mix(0.14, 0.55, shallow) * mix(0.14, 1.0, smoothstep(0.0, 5.0, r));
// Soft wind ripples; calmer inside the 5 m stage patch and flattened with distance so the mirror stays clean.
float e = 0.05;
float h0 = ripple(q, uTime);
float hx = ripple(q + vec2(e, 0.0), uTime);
float hz = ripple(q + vec2(0.0, e), uTime);
float amp = 0.055 * mix(0.40, 1.0, smoothstep(0.0, 5.0, r)) / (1.0 + dist * 0.06);
sNormal = normalize(vec3(-(hx - h0) / e * amp, 1.0, -(hz - h0) / e * amp));
sRough = 0.04;
sReflect = stageShade;`;

const SUN_GAIN = 7;
// The photographed sky is far brighter than an effect's glow. Its radiance (and so the sun and the image-based
// lighting taken from it) is scaled down here, so the finish keeps the reference exposure effects are made for.
const SKY_GAIN = 0.17;

const MANIFEST_BASE: Omit<StageManifest, "key" | "rim"> = {
  exposure: 0.90,
  bloom: { strength: 0.28, radius: 0.48, threshold: 1.7 },
  vignette: 0.32,
  grade: { tint: [1.1, 1.0, 0.88], saturation: 1.18 },
  fog: { color: 0x8a7f92, density: 0.0065 },
  environmentIntensity: 1,
  // Warm-white front-left fill so tall props standing against the sunset read clearly in wood and iron.
  fill: { color: 0xffebd4, intensity: 3.15, direction: [0.08, 0.58, 0.81] },
  contactShadow: 0.85,
  grid: 0xe9e4f2,
};

export const build: ShowcaseBuilder = async (ctx) => {
  const lighting: Lighting = await fetch(ctx.assets + "lighting.json").then((r) => {
    if (!r.ok) throw new Error(`saltlake lighting: ${r.status}`);
    return r.json();
  });
  const skyTexture = await loadTexture(ctx.assets + lighting.sky.file, THREE.NoColorSpace);
  skyTexture.anisotropy = 4;
  skyTexture.wrapS = THREE.RepeatWrapping;

  const sunDir = new THREE.Vector3(...lighting.sun.direction).normalize();
  const sunColor = new THREE.Color(...lighting.sun.color);
  const manifest: StageManifest = {
    ...MANIFEST_BASE,
    key: {
      color: sunColor,
      // The measured sunset sun is weak against the sky; it is strengthened so the long shadows read.
      intensity: lighting.sun.irradiance * SUN_GAIN * SKY_GAIN,
      direction: lighting.sun.direction,
      shadowRadius: 3,
    },
    rim: {
      color: 0xff9a3c,
      intensity: 0.85,
      direction: lighting.sun.direction,
    },
  };

  const group = new THREE.Group();
  group.name = "StageSaltLake";

  const skyUniforms = {
    tSky: { value: skyTexture },
    uSkyScale: { value: lighting.sky.scale * SKY_GAIN },
    uLogRange: { value: lighting.sky.logRange },
    uMinElev: { value: THREE.MathUtils.degToRad(lighting.sky.minElevationDeg) },
    uTime: { value: 0 },
    uSunDir: { value: sunDir },
    uSunBg: { value: new THREE.Vector3(...lighting.sun.background).multiplyScalar(SKY_GAIN) },
    uSunCos: { value: Math.cos(THREE.MathUtils.degToRad(lighting.sun.coneDeg)) },
    uCapture: { value: 1 },
    uHaze: { value: new THREE.Color(...lighting.sun.background).multiplyScalar(1.1 * SKY_GAIN) },
  };
  const sky = createSkyDome(SKY, skyUniforms);
  const envTarget = captureEnvironment(ctx.renderer, [sky]);
  skyUniforms.uCapture.value = 0;
  group.add(sky);

  const reflectionScale = (q: StageQuality) => (q === "high" ? 0.5 : 0.25);
  const reflection = new PlanarReflection(reflectionScale(ctx.quality));
  const waterUniforms = { uTime: { value: 0 } };
  const water = new THREE.Mesh(
    new THREE.CircleGeometry(170, 96).rotateX(-Math.PI / 2),
    createSurfaceMaterial(
      { color: 0xffffff, roughness: 0.04, metalness: 0 },
      { uniforms: waterUniforms, pars: WATER, surface: WATER_SURFACE, reflection, reflectionDistortion: 0.045, reflectionBlur: 0.2 },
    ),
  );
  water.name = "StageSaltLakeWater";
  water.receiveShadow = true;
  group.add(water);

  const lights = createLightRig(manifest, ctx.quality, 13);
  group.add(lights.group);
  const contact = new ContactShadow(14, ctx.quality === "high" ? 512 : 256, manifest.contactShadow);
  group.add(contact.mesh);
  const grid = createGrid(manifest.grid, 0.12);
  group.add(grid);

  return {
    group,
    manifest,
    environment: envTarget.texture,
    grid,
    contact,
    reflections: [{ reflection, surface: water }],
    update(timeSec) {
      skyUniforms.uTime.value = timeSec;
      waterUniforms.uTime.value = timeSec;
    },
    setQuality(q) {
      reflection.scale = reflectionScale(q);
      lights.setQuality(q);
      contact.setResolution(q === "high" ? 512 : 256);
    },
    dispose() {
      disposeTree(group);
      lights.dispose();
      contact.dispose();
      reflection.dispose();
      envTarget.dispose();
      skyTexture.dispose();
    },
  };
};
