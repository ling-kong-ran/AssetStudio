import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { NOISE } from "./glsl";
import {
  captureEnvironment,
  ContactShadow,
  createGrid,
  createGroundDisc,
  createLightRig,
  createParticles,
  createSkyDome,
  createSurfaceMaterial,
  disposeTree,
  PlanarReflection,
} from "./kit";
import type { ShowcaseBuilder, StageManifest, StageQuality } from "./types";

/* 极光雪原: a white-blue snowfield beside a frozen lake under sweeping green-to-magenta aurora curtains and
   two jagged distant mountain ridges separated by cold valley fog. A crisp moon key casts sharp blue shadows
   while the aurora breathes emerald-teal rim light onto assets and mirrors cleanly in the lake. */

const RIDGE_GLSL = /* glsl */ `
float ridgePeak(float x) {
  float n1 = 1.0 - abs(stNoise(vec2(x * 2.6, 1.7)) * 2.0 - 1.0);
  float n2 = 1.0 - abs(stNoise(vec2(x * 6.8 + 3.1, 4.2)) * 2.0 - 1.0);
  float n3 = 1.0 - abs(stNoise(vec2(x * 16.0 + 7.4, 2.5)) * 2.0 - 1.0);
  return n1 * n1 * 0.58 + n2 * n2 * 0.30 + n3 * 0.12;
}
float ridgeFar(float az) {
  return 0.008 + 0.036 * ridgePeak(az + 0.6);
}
float ridgeNear(float az) {
  return 0.002 + 0.020 * ridgePeak(az * 1.25 + 4.3);
}`;

const SKY = /* glsl */ `
uniform float uTime;
${RIDGE_GLSL}
vec3 stars(vec3 d) {
  vec3 col = vec3(0.0);
  for (int layer = 0; layer < 2; layer++) {
    float scale = layer == 0 ? 270.0 : 540.0;
    vec3 p = d * scale;
    vec3 cell = floor(p);
    float h = stHash13(cell + float(layer) * 31.0);
    if (h > 0.986) {
      vec3 c = cell + vec3(stHash13(cell + 1.3), stHash13(cell + 7.1), stHash13(cell + 3.7));
      float r = length(p - c);
      float w = max(fwidth(p.x) + fwidth(p.y), 0.02);
      float twinkle = 0.65 + 0.35 * sin(uTime * (1.4 + 2.8 * h) + h * 90.0);
      float b = (h - 0.986) / 0.014;
      vec3 tint = mix(vec3(0.75, 0.88, 1.0), vec3(1.0, 0.88, 0.74), stHash13(cell + 9.0));
      col += tint * smoothstep(w * 1.5, 0.0, r) * (0.35 + 5.0 * b * b) * twinkle;
    }
  }
  return col;
}
vec3 skyColor(vec3 d) {
  float az = atan(d.z, d.x);
  float y = d.y;
  float lakeSide = pow(max(0.0, cos(az + 2.27)), 1.5);
  float mirrored = step(cameraPosition.y, 0.0);
  // Crisp cold night sky with soft emerald horizon glow and violet-magenta upper aurora wash.
  vec3 col = mix(vec3(0.018, 0.030, 0.056), vec3(0.005, 0.009, 0.022), smoothstep(0.0, 0.55, max(y, 0.0)));
  col += vec3(0.018, 0.085, 0.070) * exp(-max(y, 0.0) * 8.0) * (0.28 + 0.82 * lakeSide);
  col += vec3(0.062, 0.014, 0.072) * exp(-pow((y - 0.16) / 0.11, 2.0)) * lakeSide * 0.72;
  if (y > 0.0) {
    col += stars(d) * smoothstep(0.015, 0.09, y) * (1.0 - 0.85 * mirrored);
  }
  // Cold desaturated valley mist along the far horizon behind the 3D mountain silhouettes.
  vec3 coldFog = vec3(0.072, 0.105, 0.155) + vec3(0.012, 0.034, 0.032) * lakeSide;
  col = mix(col, coldFog, exp(-max(y, 0.0) * 18.0) * 0.55);
  if (y < 0.0) col = mix(col, coldFog * 0.65, smoothstep(0.0, -0.04, y));
  return col;
}`;

const CURTAIN_VERTEX = /* glsl */ `
attribute vec2 aCurtain;
uniform float uTime;
uniform float uPhase;
varying vec2 vC;
varying vec3 vWorld;
${NOISE}
void main() {
  vC = aCurtain;
  vec3 p = position;
  float t = uTime * 0.04;
  float fold = (stNoise(vec2(aCurtain.x * 6.5 + t + uPhase, uPhase * 0.7)) - 0.5) * 18.0;
  fold += sin(aCurtain.x * 24.0 - uTime * 0.22 + uPhase) * 2.4;
  p.xz += normalize(vec2(p.x, p.z)) * fold * (0.22 + 0.85 * aCurtain.y);
  vec4 w = modelMatrix * vec4(p, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const CURTAIN_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uPhase;
uniform float uGain;
uniform float uBack;
varying vec2 vC;
varying vec3 vWorld;
${NOISE}
${RIDGE_GLSL}
void main() {
  float u = vC.x;
  float v = vC.y;
  float t = uTime;
  // Soft fade right at the horizon; 3D mountain meshes occlude curtains cleanly via depth buffer.
  vec3 viewDir = normalize(vWorld - cameraPosition);
  float aboveRidge = smoothstep(0.0, 0.025, viewDir.y);
  if (aboveRidge < 0.002) discard;

  // Uneven curtain heights & real starry gaps with slow lateral drift.
  float drift = u + t * (uBack > 0.5 ? -0.006 : 0.010);
  float gapNoise = stFbm(vec2(drift * 7.5 + uPhase * 2.1, t * 0.016 + uPhase), 3);
  float gaps = smoothstep(0.38, 0.72, gapNoise);
  // Uneven ray tops: low folds hit violet/magenta by ~6-10 deg while tall spires reach ~35 deg.
  float topH = mix(0.14, 0.88, pow(stFbm(vec2(drift * 9.5 + uPhase, t * 0.013), 3), 1.35));
  float hemBase = 0.010 + 0.055 * stNoise(vec2(drift * 5.5 + uPhase * 1.7, t * 0.02));
  float vn = (v - hemBase) / max(topH - hemBase, 0.12);
  if (vn <= 0.0 || vn >= 1.0) discard;

  // Fine vertical rays drifting slowly along the curtain.
  float rFine = stNoise(vec2(drift * 240.0 + uPhase * 9.0, v * 0.85 + t * 0.04));
  float rMicro = stNoise(vec2(drift * 560.0 - t * 0.08 + uPhase * 17.0, v * 1.5));
  float rMacro = stNoise(vec2(drift * 52.0 - t * 0.05 + uPhase * 3.0, 1.3));
  float rays = (0.14 + 0.86 * pow(rFine * 0.55 + rMicro * 0.45, 2.2)) * (0.42 + 0.58 * rMacro);

  float hem = smoothstep(0.0, 0.08, vn);
  float taper = pow(1.0 - vn, 1.15);
  float ends = smoothstep(0.0, 0.10, u) * smoothstep(1.0, 0.90, u);
  float shimmer = 0.74 + 0.26 * stNoise(vec2(drift * 14.0 - t * 0.09, uPhase + t * 0.03));

  // Green at the base fading through teal into vivid violet and magenta at the top;
  // rear band leans further violet/magenta for rich layered colour depth.
  vec3 green = vec3(0.08, 1.0, 0.46);
  vec3 teal = vec3(0.06, 0.68, 0.78);
  vec3 violet = vec3(0.56, 0.15, 0.98);
  vec3 magenta = vec3(0.96, 0.16, 0.68);
  float colorV = clamp(vn + uBack * 0.26 + smoothstep(0.08, 0.26, viewDir.y) * 0.25, 0.0, 1.0);
  vec3 col = mix(green, teal, smoothstep(0.06, 0.26, colorV));
  col = mix(col, violet, smoothstep(0.20, 0.48, colorV));
  col = mix(col, magenta, smoothstep(0.46, 0.78, colorV));
  float upperLift = 1.0 + 0.85 * smoothstep(0.24, 0.72, colorV);
  float a = rays * hem * taper * ends * shimmer * (0.04 + 0.96 * gaps) * aboveRidge * upperLift * uGain;
  gl_FragColor = vec4(col * a, 1.0);
}`;

function curtainGeometry(radius: number, fromDeg: number, toDeg: number, base: number, height: number, columns = 180) {
  const positions: number[] = [];
  const curtain: number[] = [];
  const index: number[] = [];
  const rows = 4;
  for (let i = 0; i <= columns; i++) {
    const u = i / columns;
    const a = THREE.MathUtils.degToRad(fromDeg + (toDeg - fromDeg) * u);
    const r = radius * (1 + 0.1 * Math.sin(u * 5.7 + fromDeg * 0.1));
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    for (let j = 0; j <= rows; j++) {
      const v = j / rows;
      positions.push(x, base + height * v, z);
      curtain.push(u, v);
    }
    if (i < columns) {
      const k = i * (rows + 1);
      for (let j = 0; j < rows; j++) {
        index.push(k + j, k + rows + 1 + j, k + j + 1, k + j + 1, k + rows + 1 + j, k + rows + 2 + j);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("aCurtain", new THREE.Float32BufferAttribute(curtain, 2));
  geometry.setIndex(index);
  return geometry;
}

const MOUNTAIN_VERTEX = /* glsl */ `
attribute vec2 aMtn;
varying vec2 vMtn;
varying vec3 vWorld;
void main() {
  vMtn = aMtn;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const MOUNTAIN_FRAGMENT = /* glsl */ `
varying vec2 vMtn;
varying vec3 vWorld;
${NOISE}
void main() {
  float h = vMtn.x;
  float layer = vMtn.y;
  float az = atan(vWorld.z, vWorld.x);
  float crag = stFbm(vec2(az * 34.0 + layer * 5.0, h * 5.5), 3);
  // Luminous cold blue-grey valley mist sitting between the nearer and farther mountain layers.
  vec3 valleyMist = vec3(0.185, 0.240, 0.330);
  vec3 shoreMist = vec3(0.110, 0.150, 0.215);
  // Nearer layer (layer = 0): darker alpine silhouette; farther layer (layer = 1): taller and hazier behind valley fog.
  vec3 nearBase = mix(vec3(0.008, 0.013, 0.024), vec3(0.022, 0.034, 0.054), crag * 0.55 + h * 0.45);
  vec3 farBase = mix(vec3(0.060, 0.086, 0.130), vec3(0.102, 0.138, 0.195), crag * 0.40 + h * 0.60);
  vec3 col = mix(nearBase, farBase, layer);
  float ridgeRim = smoothstep(0.88, 1.0, h);
  col += mix(vec3(0.065, 0.095, 0.140), vec3(0.085, 0.125, 0.180), layer) * ridgeRim * 0.85;
  // Far layer fades strongly into luminous valley fog at its base so the dark near silhouettes read sharply against it.
  float farValley = smoothstep(0.78, 0.10, h);
  float nearFoot = smoothstep(0.15, 0.0, h);
  col = mix(col, valleyMist, layer * farValley * 0.88);
  col = mix(col, shoreMist, (1.0 - layer) * nearFoot * 0.50);
  gl_FragColor = vec4(col, 1.0);
}`;

function mountainRangeGeometry(
  radius: number,
  fromDeg: number,
  toDeg: number,
  minH: number,
  maxH: number,
  layer: number,
  seed: number,
  cols = 240,
) {
  const pos: number[] = [];
  const meta: number[] = [];
  const idx: number[] = [];
  const ridge = (x: number) => {
    const tri = (v: number) => 1 - Math.abs(((v % 2) + 2) % 2 - 1);
    const warp = Math.sin(x * 0.85 + seed) * 0.28 + Math.sin(x * 1.9 + seed * 1.7) * 0.12;
    const xw = x + warp;
    const a = Math.pow(tri(xw * 1.15 + seed), 1.35) * 0.48;
    const b = Math.pow(tri(xw * 2.75 + seed * 2.1 + 0.6), 1.45) * 0.29;
    const c = Math.pow(tri(xw * 6.4 + seed * 3.7 + 1.4), 1.40) * 0.15;
    const d = Math.pow(tri(xw * 14.5 + seed * 5.3 + 2.7), 1.35) * 0.08;
    return a + b + c + d;
  };
  for (let i = 0; i <= cols; i++) {
    const u = i / cols;
    const a = THREE.MathUtils.degToRad(fromDeg + (toDeg - fromDeg) * u);
    const r = radius * (1 + 0.06 * Math.sin(u * 11.3 + seed));
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    // Slight central saddle keeps aurora curtains visible above while craggy peaks frame left, centre-left and right.
    const pass = 1 - 0.20 * Math.exp(-Math.pow((u - 0.5) / 0.16, 2));
    const ends = Math.sin(Math.min(1, Math.max(0, u)) * Math.PI);
    const h = (minH + (maxH - minH) * ridge(u * 4.8)) * pass * Math.pow(ends, 0.20);
    pos.push(x, -0.35, z, x, h, z);
    meta.push(0, layer, 1, layer);
    if (i < cols) {
      const k = i * 2;
      idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("aMtn", new THREE.Float32BufferAttribute(meta, 2));
  g.setIndex(idx);
  return g;
}

const GROUND = /* glsl */ `
uniform float uTime;
uniform vec3 uMoonDir;
uniform vec3 uGlintDir;
float lakeMask(vec2 q) {
  vec2 dir = vec2(-0.644, -0.765);
  float along = dot(q, dir);
  float edge = 5.6 + 2.4 * (stFbm(q * 0.11 + 1.3, 3) - 0.5) * 2.0;
  return smoothstep(edge - 0.85, edge + 1.65, along);
}
float driftField(vec2 q) {
  // Wind-carved low-frequency snow dunes oriented across the moon key so slopes alternate light and soft blue-grey shadow.
  vec2 w = vec2(dot(q, vec2(-0.18, 0.98)), dot(q, vec2(-0.98, -0.18)));
  float broad = sin(w.x * 1.05 + stFbm(q * 0.12 + 2.1, 3) * 2.2) * 0.5 + 0.5;
  float swell = stFbm(vec2(w.x * 0.24, w.y * 0.08) + 3.4, 4);
  float medium = stFbm(q * 0.32 + 6.1, 3);
  return broad * 0.65 + swell * 0.62 + medium * 0.18;
}
float snowHeight(vec2 q) {
  float r = length(q);
  float drift = driftField(q);
  float hills = stFbm(q * 0.02 + 7.0, 3) * 4.5 * smoothstep(42.0, 125.0, r);
  float shore = 1.0 - smoothstep(-0.5, 6.2, dot(q, vec2(-0.644, -0.765)));
  return (drift * 0.55 * smoothstep(2.8, 10.0, r) * (0.25 + 0.75 * shore) + hills) * (1.0 - lakeMask(q));
}`;

const GROUND_VERTEX = /* glsl */ `transformed.y += snowHeight(transformed.xz);`;

const GROUND_SURFACE = /* glsl */ `
vec2 q = P.xz;
float r = length(q);
float dist = length(cameraPosition - P);
float lake = lakeMask(q);

// Low-frequency wind-carved snow drifts shaded from the moon key via height-field normal.
float e = 0.24;
float dScale = 1.08 * (1.0 - lake);
float h0 = snowHeight(q) + driftField(q) * dScale;
float hx = snowHeight(q + vec2(e, 0.0)) + driftField(q + vec2(e, 0.0)) * dScale;
float hz = snowHeight(q + vec2(0.0, e)) + driftField(q + vec2(0.0, e)) * dScale;
vec3 n = normalize(vec3(h0 - hx, e, h0 - hz));
float ripple = stNoise(vec2(dot(q, vec2(0.25, 0.96)) * 2.6, dot(q, vec2(-0.96, 0.25)) * 0.35)) - 0.5;
n = normalize(n + vec3(0.08 * ripple, 0.0, 0.08 * ripple) * (1.0 - lake));

// Near-white snow kept below ACES shoulder clipping so rolling drift light/shadow bands read cleanly (#e9f0f6 lit, #8fa3bd shadow).
float crest = clamp((driftField(q) - 0.42) * 1.15, 0.0, 1.0);
float driftLit = clamp((dot(n, uMoonDir) - 0.35) / 0.55, 0.0, 1.0);
vec3 snowTrough = vec3(0.31, 0.36, 0.44);
vec3 snowCrest = vec3(0.56, 0.61, 0.67);
vec3 snow = mix(snowTrough, snowCrest, mix(crest, driftLit, 0.62)) * (0.95 + 0.08 * stNoise(q * 1.6));

// Sparse view-dependent diamond sparkle glints across sunlit snow.
vec4 cell = stCells(q * 9.5);
float facet = stHash12(cell.zw);
vec3 fn = normalize(vec3(stHash12(cell.zw + 3.1) - 0.5, 0.78, stHash12(cell.zw + 7.7) - 0.5));
vec3 rv = reflect(-V, fn);
float glint = (pow(max(dot(rv, uMoonDir), 0.0), 95.0) + 0.45 * pow(max(dot(rv, uGlintDir), 0.0), 95.0)) * step(0.83, facet);
glint *= smoothstep(0.22, 0.0, cell.x) * exp(-dist * 0.055);
float twinkle = step(0.35, stHash12(cell.zw + floor(uTime * 2.2 + facet * 9.0)));

// Frozen lake: dark mirror ice with delicate cracks and frosted shore transition.
vec4 crack = stCells(q * 0.42);
float crackLine = 1.0 - smoothstep(0.0, 0.020, crack.y - crack.x);
float frost = stFbm(q * 1.8, 3) * 0.32;
float shoreFrost = smoothstep(0.0, 0.35, lake) * smoothstep(0.88, 0.25, lake);
vec3 ice = vec3(0.015, 0.028, 0.048) + vec3(0.15, 0.20, 0.27) * crackLine * 0.36 + vec3(0.05, 0.07, 0.10) * frost;
ice = mix(ice, vec3(0.32, 0.38, 0.46), shoreFrost * (0.35 + 0.45 * frost));

// Faint aurora green tint only on lit snow highlights (never entering shadows).
float litHighlight = smoothstep(0.45, 0.85, dot(n, uMoonDir)) * (0.45 + 0.55 * crest);
float grazing = pow(1.0 - max(dot(n, V), 0.0), 2.8);
vec3 auroraSheen = vec3(0.025, 0.085, 0.055) * litHighlight * (0.30 + 0.70 * grazing) * (1.0 - lake);

sAlbedo = mix(snow, ice, lake);
sRough = mix(0.76, 0.06 + 0.14 * crackLine + 0.18 * shoreFrost + 0.08 * frost, lake);
sNormal = normalize(mix(n, vec3(0.0, 1.0, 0.0), lake));
sReflect = lake * (1.0 - 0.55 * shoreFrost);
sEmissive = auroraSheen + vec3(0.84, 0.94, 1.0) * glint * twinkle * 11.5 * (1.0 - lake);`;

// Fine mid-ground snow: halved density, 1-2 px soft semi-transparent flakes at 1440x900.
const SNOW_MOTION = /* glsl */ `
vec3 particlePosition(vec4 s, float t) {
  float fall = 0.48 + 0.48 * s.z;
  float h = fract(s.y - t * fall / 8.5) * 8.5;
  float a = s.x * 6.2831;
  float r = 3.8 + sqrt(s.w) * 16.0;
  vec3 p = vec3(cos(a) * r, h, sin(a) * r);
  float wind = (8.5 - h) * 0.20;
  p.x += wind * 0.78 + sin(t * (0.45 + 0.55 * s.z) + s.w * 40.0) * 0.20;
  p.z += wind * -0.52 + cos(t * (0.40 + 0.45 * s.x) + s.y * 40.0) * 0.20;
  return p;
}
float particleAlpha(vec4 s, float t, vec3 p) {
  float h = p.y;
  float depthFade = smoothstep(5.0, 8.8, length(cameraPosition - p));
  return smoothstep(0.0, 0.5, h) * smoothstep(8.5, 7.2, h) * depthFade * (0.16 + 0.24 * s.z);
}`;

// At most 6 soft out-of-focus flakes near the lens at any time.
const NEAR_SNOW_MOTION = /* glsl */ `
vec3 particlePosition(vec4 s, float t) {
  float fall = 0.36 + 0.22 * s.z;
  float h = fract(s.y - t * fall / 5.2) * 5.2;
  float a = s.x * 6.2831;
  float r = 1.6 + s.w * 2.8;
  vec3 p = vec3(cos(a) * r + 3.4, h + 0.8, sin(a) * r + 4.0);
  p.x += sin(t * 0.42 + s.w * 20.0) * 0.32 + (5.2 - h) * 0.16;
  p.z += cos(t * 0.36 + s.x * 20.0) * 0.28;
  return p;
}
float particleAlpha(vec4 s, float t, vec3 p) {
  float h = p.y;
  return smoothstep(0.6, 1.3, h) * smoothstep(6.0, 4.8, h) * 0.20;
}`;

const MANIFEST: StageManifest = {
  exposure: 1.04,
  bloom: { strength: 0.24, radius: 0.46, threshold: 1.9 },
  vignette: 0.32,
  grade: { tint: [0.99, 1.0, 1.02], saturation: 1.04 },
  fog: { color: 0x162234, density: 0.0085 },
  environmentIntensity: 0.42,
  // Cool near-white moon key from camera-left-front (40 deg elev) + desaturated blue-grey fill for clean blue-grey shadows.
  key: { color: 0xeef4ff, intensity: 4.35, direction: [-0.08, 0.64, 0.76], shadowRadius: 1.8 },
  fill: { color: 0x9cb0cc, intensity: 1.02, direction: [0.65, 0.38, 0.45] },
  // Elevated pale-mint aurora rim avoids a specular glare pillar on the lake and keeps cast shadows desaturated blue-grey.
  rim: { color: 0x8ad6c4, intensity: 0.62, direction: [-0.54, 0.60, -0.59] },
  contactShadow: 0.82,
  grid: 0xb8e4ff,
};

export const build: ShowcaseBuilder = async (ctx) => {
  const group = new THREE.Group();
  group.name = "StageAurora";
  const time = { value: 0 };

  const sky = createSkyDome(SKY, { uTime: time });
  group.add(sky);

  // Two sweeping aurora curtain bands rising from the horizon to ~35 deg: primary emerald-to-magenta + fainter rear band.
  const curtains = new THREE.Group();
  const specs: Array<[number, number, number, number, number, number, number]> = [
    [98, -225, -40, 0, 70, 2.3, 0],
    [130, -210, -50, 2, 86, 1.15, 1],
  ];
  specs.forEach(([radius, from, to, base, height, gain, back], i) => {
    const material = new THREE.ShaderMaterial({
      uniforms: { uTime: time, uPhase: { value: i * 4.3 + 0.8 }, uGain: { value: gain }, uBack: { value: back } },
      vertexShader: CURTAIN_VERTEX,
      fragmentShader: CURTAIN_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      fog: false,
    });
    const mesh = new THREE.Mesh(curtainGeometry(radius, from, to, base, height), material);
    mesh.frustumCulled = false;
    mesh.renderOrder = -900 + i;
    curtains.add(mesh);
  });
  group.add(curtains);

  // Two low mountain silhouette ranges behind the frozen lake (about 2.5 and 3.5 degrees): higher ones hide the
  // curtains in the main camera, whose frame ends roughly 10 degrees above the horizon.
  const mtnParts = [
    mountainRangeGeometry(28, -235, -30, 0.35, 1.3, 0, 1.7),
    mountainRangeGeometry(52, -240, -25, 1.1, 3.3, 1, 5.3),
  ];
  const mountains = new THREE.Mesh(
    mergeGeometries(mtnParts),
    new THREE.ShaderMaterial({
      vertexShader: MOUNTAIN_VERTEX,
      fragmentShader: MOUNTAIN_FRAGMENT,
      side: THREE.DoubleSide,
      fog: false,
    }),
  );
  for (const g of mtnParts) g.dispose();
  mountains.name = "StageAuroraMountains";
  mountains.frustumCulled = false;
  group.add(mountains);

  // Capture IBL with muted aurora curtains so snow shadows take cool blue-grey sky light instead of neon green.
  const curtainMats = curtains.children.map((m) => (m as THREE.Mesh).material as THREE.ShaderMaterial);
  const origGains = curtainMats.map((m) => m.uniforms.uGain.value as number);
  curtainMats.forEach((m, i) => {
    m.uniforms.uGain.value = origGains[i] * 0.16;
  });
  const envTarget = captureEnvironment(ctx.renderer, [
    new THREE.Mesh(sky.geometry, sky.material),
    new THREE.Mesh(mountains.geometry, mountains.material),
    ...curtains.children.map((m) => new THREE.Mesh((m as THREE.Mesh).geometry, (m as THREE.Mesh).material)),
  ]);
  curtainMats.forEach((m, i) => {
    m.uniforms.uGain.value = origGains[i];
  });

  const reflectionScale = (q: StageQuality) => (q === "high" ? 0.5 : 0);
  const reflection = new PlanarReflection(reflectionScale(ctx.quality));
  const moonDir = new THREE.Vector3(...MANIFEST.key.direction).normalize();
  const ground = new THREE.Mesh(
    createGroundDisc(150, 64, 128),
    createSurfaceMaterial(
      { color: 0xffffff, roughness: 0.72, metalness: 0 },
      {
        uniforms: {
          uTime: time,
          uMoonDir: { value: moonDir },
          uGlintDir: { value: new THREE.Vector3(...MANIFEST.rim.direction).normalize() },
        },
        pars: GROUND,
        vertex: GROUND_VERTEX,
        surface: GROUND_SURFACE,
        reflection,
        reflectionDistortion: 0.003,
        reflectionBlur: 0.055,
        reflectionGain: 0.78,
        reflectionCap: 2.2,
      },
    ),
  );
  ground.name = "StageAuroraGround";
  ground.receiveShadow = true;
  group.add(ground);

  const snow = createParticles({
    count: 550,
    motion: SNOW_MOTION,
    size: 0.0055,
    color: 0xe9f0f6,
    intensity: 0.72,
    additive: false,
    shape: "return pow(max(0.0, 1.0 - length(c)), 2.2);",
  });
  const nearSnow = createParticles({
    count: 6,
    motion: NEAR_SNOW_MOTION,
    size: 0.018,
    color: 0xeef4fa,
    intensity: 0.72,
    additive: false,
    shape: "return pow(max(0.0, 1.0 - length(c)), 2.4);",
  });
  snow.setFraction(ctx.quality === "high" ? 1 : 0.45);
  nearSnow.setFraction(ctx.quality === "high" ? 1 : 0.67);
  group.add(snow.points, nearSnow.points);

  const lights = createLightRig(MANIFEST, ctx.quality, 12);
  group.add(lights.group);
  const hemi = new THREE.HemisphereLight(0x7c92b0, 0x52657e, 0.56);
  group.add(hemi);
  const rimBase = new THREE.Color(MANIFEST.rim.color);
  const rimCool = new THREE.Color(0x66b8e8);
  const contact = new ContactShadow(14, ctx.quality === "high" ? 512 : 256, MANIFEST.contactShadow);
  group.add(contact.mesh);
  const grid = createGrid(MANIFEST.grid, 0.12);
  group.add(grid);
  const size = new THREE.Vector2();

  return {
    group,
    manifest: MANIFEST,
    environment: envTarget.texture,
    grid,
    contact,
    reflections: [{ reflection, surface: ground }],
    update(timeSec, camera) {
      time.value = timeSec;
      ctx.renderer.getDrawingBufferSize(size);
      snow.update(timeSec, camera, size.y);
      nearSnow.update(timeSec, camera, size.y);
      const breathe = 0.5 + 0.5 * Math.sin(timeSec * 0.31) * Math.sin(timeSec * 0.17 + 1.3);
      lights.rim.color.copy(rimBase).lerp(rimCool, 0.35 * (1 - breathe));
      lights.rim.intensity = MANIFEST.rim.intensity * (0.78 + 0.42 * breathe);
    },
    setQuality(q) {
      reflection.scale = reflectionScale(q);
      snow.setFraction(q === "high" ? 1 : 0.45);
      nearSnow.setFraction(q === "high" ? 1 : 0.5);
      lights.setQuality(q);
      contact.setResolution(q === "high" ? 512 : 256);
    },
    dispose() {
      disposeTree(group);
      snow.dispose();
      nearSnow.dispose();
      lights.dispose();
      hemi.dispose();
      contact.dispose();
      reflection.dispose();
      envTarget.dispose();
    },
  };
};
