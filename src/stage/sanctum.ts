import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import { NOISE } from "./glsl";
import {
  captureEnvironment,
  ContactShadow,
  createGrid,
  createLightRig,
  createParticles,
  createSurfaceMaterial,
  disposeTree,
  PlanarReflection,
} from "./kit";
import type { ShowcaseBuilder, StageManifest, StageQuality } from "./types";

/* 圣殿光束: a vaulted limestone sanctum with four fluted columns per side joined by stone arches receding
   into warm amber fog. A tall arched window in the back wall casts a volumetric dust-filled cone of sunlight
   onto a warm pool at stage centre, flanked by flickering temple braziers over large polished stone slabs. */

const ALONG = new THREE.Vector3(-0.644, 0, -0.765).normalize();
const ACROSS = new THREE.Vector3(-ALONG.z, 0, ALONG.x);
const YAW = Math.atan2(ALONG.x, ALONG.z);

const HALF_WIDTH = 8.4;
const COL_X = 4.75;
const COL_ALONG = [0.6, 6.1, 11.6, 17.1];
const COL_H = 4.35;
// Ceiling sits above the 11.5 m top camera so tactical overhead views look cleanly down into the sanctum.
const HEIGHT = 13.0;
const NEAR = -14;
const FAR = 21.8;

// Back wall tall arched window: framed squarely inside the 2.39:1 main camera and close-up.
const WIN_HALF_W = 1.60;
const WIN_SILL = 1.15;
const WIN_SPRING = 3.35;
const WIN_CROWN = WIN_SPRING + WIN_HALF_W; // 4.95 m

const toLocalX = (across: number) => -across;
const toWorld = (across: number, y: number, along: number) =>
  new THREE.Vector3().addScaledVector(ACROSS, across).addScaledVector(ALONG, along).setY(y);

function normalizeGeo(raw: THREE.BufferGeometry) {
  const g = raw.index ? raw.toNonIndexed() : raw.clone();
  if (!g.getAttribute("normal")) g.computeVertexNormals();
  if (!g.getAttribute("uv")) {
    const count = g.getAttribute("position").count;
    g.setAttribute("uv", new THREE.BufferAttribute(new Float32Array(count * 2), 2));
  }
  for (const name of Object.keys(g.attributes)) {
    if (name !== "position" && name !== "normal" && name !== "uv") g.deleteAttribute(name);
  }
  raw.dispose();
  return g;
}

function localBox(w: number, h: number, d: number, across: number, y: number, along: number) {
  const g = new THREE.BoxGeometry(w, h, d);
  g.translate(toLocalX(across), y, along);
  return normalizeGeo(g);
}

/** Fluted shaft with 18 concave flutes and subtle classical entasis taper. */
function flutedShaft(across: number, y0: number, y1: number, rBot: number, rTop: number, flutes = 18) {
  const segs = flutes * 4;
  const rings = 3;
  const pos: number[] = [];
  const uvs: number[] = [];
  const idx: number[] = [];
  const cx = toLocalX(across);
  for (let j = 0; j <= rings; j++) {
    const v = j / rings;
    const y = y0 + (y1 - y0) * v;
    const entasis = Math.sin(v * Math.PI) * 0.022;
    const baseR = rBot + (rTop - rBot) * v + entasis;
    const fluteDepth = 0.036 * Math.sin(Math.min(1, Math.max(0, v)) * Math.PI * 0.92 + 0.12);
    for (let i = 0; i <= segs; i++) {
      const u = i / segs;
      const a = u * Math.PI * 2;
      const fPhase = (i % 4) / 4;
      const concave = Math.sin(fPhase * Math.PI);
      const r = baseR - fluteDepth * concave;
      pos.push(cx + Math.cos(a) * r, y, Math.sin(a) * r);
      uvs.push(u * 4, v * 4);
    }
  }
  const stride = segs + 1;
  for (let j = 0; j < rings; j++) {
    for (let i = 0; i < segs; i++) {
      const a = j * stride + i;
      const b = a + stride;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return normalizeGeo(g);
}

/** Proper classical column: square plinth, double torus base, 18-flute shaft, astragal + echinus + abacus capital. */
function buildColumn(across: number, along: number): THREE.BufferGeometry[] {
  const parts: THREE.BufferGeometry[] = [];
  const cx = toLocalX(across);
  parts.push(localBox(1.16, 0.34, 1.16, across, 0.17, along));
  const t1 = new THREE.TorusGeometry(0.45, 0.095, 7, 22);
  t1.rotateX(Math.PI / 2).translate(cx, 0.42, along);
  parts.push(normalizeGeo(t1));
  const t2 = new THREE.TorusGeometry(0.41, 0.065, 6, 20);
  t2.rotateX(Math.PI / 2).translate(cx, 0.56, along);
  parts.push(normalizeGeo(t2));
  const shaft = flutedShaft(across, 0.62, COL_H - 0.52, 0.42, 0.36, 18);
  shaft.translate(0, 0, along);
  parts.push(shaft);
  const neck = new THREE.TorusGeometry(0.365, 0.04, 6, 20);
  neck.rotateX(Math.PI / 2).translate(cx, COL_H - 0.50, along);
  parts.push(normalizeGeo(neck));
  const echinus = new THREE.CylinderGeometry(0.54, 0.365, 0.28, 20);
  echinus.translate(cx, COL_H - 0.33, along);
  parts.push(normalizeGeo(echinus));
  parts.push(localBox(1.14, 0.19, 1.14, across, COL_H - 0.095, along));
  return parts;
}

/** Semicircular stone arch ring + spandrel wall linking two columns along the colonnade. */
function buildColonnadeArch(across: number, z0: number, z1: number): THREE.BufferGeometry[] {
  const parts: THREE.BufferGeometry[] = [];
  const cx = toLocalX(across);
  const zMid = 0.5 * (z0 + z1);
  const span = Math.abs(z1 - z0);
  const rInner = Math.max(1.1, span * 0.5 - 0.56);
  const rOuter = rInner + 0.42;
  const springY = COL_H + 0.02;
  const archTopY = springY + rOuter + 0.25;
  const thick = 0.72;
  const segs = 12;
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI;
    const a1 = ((i + 1) / segs) * Math.PI;
    const am = 0.5 * (a0 + a1);
    const segLen = (rInner + rOuter) * 0.5 * (a1 - a0) * 1.06;
    const v = new THREE.BoxGeometry(thick, rOuter - rInner, segLen);
    v.rotateX(am - Math.PI / 2);
    const rMid = 0.5 * (rInner + rOuter);
    v.translate(cx, springY + Math.sin(am) * rMid, zMid - Math.cos(am) * rMid);
    parts.push(normalizeGeo(v));
    const zBlock = zMid - Math.cos(am) * rOuter;
    const yBot = springY + Math.sin(am) * (rOuter - 0.06);
    const hSpandrel = archTopY - yBot;
    if (hSpandrel > 0.08) {
      const zSpan = Math.abs(Math.cos(a1) - Math.cos(a0)) * rOuter + 0.08;
      parts.push(localBox(0.56, hSpandrel, Math.max(0.18, zSpan), across, yBot + hSpandrel * 0.5, zBlock));
    }
  }
  return parts;
}

/** Back wall with one tall arched window, deep splayed reveal and slender gothic stone tracery. */
function buildBackWall(): THREE.BufferGeometry[] {
  const parts: THREE.BufferGeometry[] = [];
  const t = 1.0;
  const zWall = FAR + t * 0.5;
  const sideW = HALF_WIDTH - WIN_HALF_W;
  parts.push(localBox(sideW, HEIGHT, t, -(WIN_HALF_W + sideW * 0.5), HEIGHT * 0.5, zWall));
  parts.push(localBox(sideW, HEIGHT, t, WIN_HALF_W + sideW * 0.5, HEIGHT * 0.5, zWall));
  parts.push(localBox(WIN_HALF_W * 2 + 0.2, WIN_SILL, t, 0, WIN_SILL * 0.5, zWall));
  parts.push(localBox(WIN_HALF_W * 2 + 0.5, 0.16, t + 0.35, 0, WIN_SILL + 0.04, zWall - 0.12));
  parts.push(localBox(WIN_HALF_W * 2 + 0.2, HEIGHT - WIN_CROWN, t, 0, (HEIGHT + WIN_CROWN) * 0.5, zWall));
  const segs = 14;
  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI;
    const a1 = ((i + 1) / segs) * Math.PI;
    const am = 0.5 * (a0 + a1);
    const x0 = -Math.cos(a0) * WIN_HALF_W;
    const x1 = -Math.cos(a1) * WIN_HALF_W;
    const yArch = WIN_SPRING + Math.sin(am) * WIN_HALF_W;
    const hFill = WIN_CROWN + 0.1 - yArch;
    if (hFill > 0.04) {
      parts.push(localBox(Math.abs(x1 - x0) + 0.06, hFill, t, 0.5 * (x0 + x1), yArch + hFill * 0.5, zWall));
    }
    const rRing = WIN_HALF_W + 0.12;
    const segW = rRing * (a1 - a0) * 1.08;
    const ring = new THREE.BoxGeometry(segW, 0.26, t + 0.22);
    ring.rotateZ(Math.PI / 2 - am);
    ring.translate(toLocalX(-Math.cos(am) * rRing), WIN_SPRING + Math.sin(am) * rRing, zWall - 0.08);
    parts.push(normalizeGeo(ring));
  }
  parts.push(localBox(0.11, WIN_CROWN - WIN_SILL - 0.15, 0.24, 0, 0.5 * (WIN_SILL + WIN_CROWN), zWall));
  parts.push(localBox(0.08, WIN_SPRING - WIN_SILL + 0.5, 0.20, -WIN_HALF_W * 0.5, 0.5 * (WIN_SILL + WIN_SPRING) + 0.2, zWall));
  parts.push(localBox(0.08, WIN_SPRING - WIN_SILL + 0.5, 0.20, WIN_HALF_W * 0.5, 0.5 * (WIN_SILL + WIN_SPRING) + 0.2, zWall));
  parts.push(localBox(WIN_HALF_W * 2, 0.11, 0.22, 0, WIN_SPRING, zWall));
  parts.push(localBox(WIN_HALF_W * 2, 0.09, 0.20, 0, WIN_SILL + (WIN_SPRING - WIN_SILL) * 0.52, zWall));
  return parts;
}

/** Volumetric sunlight shaft from the arched window toward stage centre: nested cone shells + cross-section volume slices. */
function buildBeamVolume() {
  const pos: number[] = [];
  const norm: number[] = [];
  const uvs: number[] = [];
  const meta: number[] = []; // (alongT, shellOrSlice, 0) where shellOrSlice < 0 => side shell (-scale), >= 1 => slice
  const idx: number[] = [];
  const p0 = new THREE.Vector3(0, 3.60, FAR - 0.10);
  const p1 = new THREE.Vector3(0, 0.0, 0.6);
  const axis = p1.clone().sub(p0).normalize();
  const up = new THREE.Vector3(0, 1, 0);
  const sideA = new THREE.Vector3().crossVectors(axis, up).normalize();
  const sideB = new THREE.Vector3().crossVectors(sideA, axis).normalize();

  // 1) Cross-section volume slices perpendicular to the beam axis (read clearly when looking down the hall).
  const slices = 20;
  const sliceSegs = 28;
  for (let s = 0; s < slices; s++) {
    const v = 0.02 + (s / (slices - 1)) * 0.78;
    const center = p0.clone().lerp(p1, v);
    const rx = (1.42 + 2.85 * v) * 1.08;
    const ry = (1.58 + 1.05 * v) * 1.08;
    const baseIdx = pos.length / 3;
    pos.push(center.x, center.y, center.z);
    norm.push(axis.x, axis.y, axis.z);
    uvs.push(0, 0);
    meta.push(v, 1.0, 0);
    for (let i = 0; i <= sliceSegs; i++) {
      const a = (i / sliceSegs) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const p = center.clone().addScaledVector(sideA, ca * rx).addScaledVector(sideB, sa * ry);
      pos.push(p.x, p.y, p.z);
      norm.push(axis.x, axis.y, axis.z);
      uvs.push(ca, sa);
      meta.push(v, 1.0, 0);
      if (i > 0) idx.push(baseIdx, baseIdx + i, baseIdx + i + 1);
    }
  }

  // 2) Three nested tapered cone shells (provide smooth volumetric edges from oblique/close-up angles).
  const segs = 32;
  const rings = 10;
  for (const scaleXY of [0.48, 0.78, 1.08]) {
    const baseIdx = pos.length / 3;
    for (let j = 0; j <= rings; j++) {
      const v = j / rings;
      const center = p0.clone().lerp(p1, v);
      const rx = (1.42 + 2.45 * v) * scaleXY;
      const ry = (1.55 + 0.98 * v) * scaleXY;
      for (let i = 0; i <= segs; i++) {
        const u = i / segs;
        const a = u * Math.PI * 2;
        const ca = Math.cos(a);
        const sa = Math.sin(a);
        const p = center.clone().addScaledVector(sideA, ca * rx).addScaledVector(sideB, sa * ry);
        if (p.y < 0.05) p.y = 0.05;
        const n = sideA
          .clone()
          .multiplyScalar(ca / Math.max(rx, 0.1))
          .addScaledVector(sideB, sa / Math.max(ry, 0.1))
          .normalize();
        pos.push(p.x, p.y, p.z);
        norm.push(n.x, n.y, n.z);
        uvs.push(u, v);
        meta.push(v, -scaleXY, 0);
      }
    }
    const stride = segs + 1;
    for (let j = 0; j < rings; j++) {
      for (let i = 0; i < segs; i++) {
        const a = baseIdx + j * stride + i;
        const b = a + stride;
        idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
  }

  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(norm, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  g.setAttribute("aMeta", new THREE.Float32BufferAttribute(meta, 3));
  g.setIndex(idx);
  g.rotateY(YAW);
  return g;
}

const STONE = /* glsl */ `
uniform vec3 uAlong;
uniform vec3 uAcross;
vec3 stoneBlocks(vec2 uv, out float mortar) {
  vec2 b = uv / vec2(1.4, 0.65);
  b.x += step(1.0, mod(floor(b.y), 2.0)) * 0.5;
  vec2 f = fract(b);
  vec2 e = min(f, 1.0 - f) * vec2(1.4, 0.65);
  mortar = 1.0 - smoothstep(0.010, 0.026, min(e.x, e.y));
  float h = stHash12(floor(b));
  vec3 c = mix(vec3(0.20, 0.175, 0.145), vec3(0.30, 0.26, 0.215), h) * (0.82 + 0.34 * stFbm(uv * 2.8, 3));
  return mix(c, vec3(0.08, 0.07, 0.06), mortar);
}`;

const WALL_SURFACE = /* glsl */ `
vec3 an = abs(sNormal);
vec2 uv = an.y > 0.7 ? vec2(dot(P, uAcross), dot(P, uAlong)) : vec2(dot(P, abs(dot(sNormal, uAlong)) > 0.7 ? uAcross : uAlong), P.y);
float mortar;
float stain = mix(1.0, 0.65, smoothstep(2.2, 0.0, P.y) * 0.45);
sAlbedo = stoneBlocks(uv, mortar) * stain;
sRough = mix(0.86, 0.94, mortar);
sAO = mix(1.0, 0.55, mortar);`;

const FLOOR_SURFACE = /* glsl */ `
vec2 k = vec2(dot(P, uAcross), dot(P, uAlong));
// Large polished running-bond limestone slabs (3.4 m x 2.1 m) with varied row offsets, not a uniform square grid.
float row = floor(k.y / 2.1);
float rowWidth = mix(3.0, 3.8, stHash12(vec2(row, 4.1)));
float rowShift = fract(row * 0.43 + stHash12(vec2(row, 9.7)) * 0.5) * rowWidth;
vec2 sg = vec2((k.x + rowShift) / rowWidth, k.y / 2.1);
vec2 cell = floor(sg);
vec2 f = fract(sg);
vec2 distEdge = min(f, 1.0 - f) * vec2(rowWidth, 2.1);
float joint = 1.0 - smoothstep(0.005, 0.018, min(distEdge.x, distEdge.y));
float bevel = 1.0 - smoothstep(0.015, 0.06, min(distEdge.x, distEdge.y));
float h = stHash12(cell + vec2(row * 3.1, 1.7));
float h2 = stHash12(cell * 1.7 + 11.3);

float vein = smoothstep(0.03, 0.0, abs(stFbm(k * 0.65 + h * 9.0, 4) - 0.5)) * 0.42;
float cloud = stFbm(k * 0.35 + h2 * 5.0, 3);
// Dark-medium aged travertine/limestone so props and the sunlit pool read with clear contrast.
vec3 slab = mix(vec3(0.085, 0.074, 0.062), vec3(0.135, 0.118, 0.098), h);
slab = mix(slab, slab * 1.24, vein);
slab *= 0.86 + 0.24 * cloud;

float aisleWear = smoothstep(5.5, 0.5, abs(k.x));
float patchWear = stFbm(k * 0.42 + 3.2, 3);
sAlbedo = mix(slab, vec3(0.032, 0.027, 0.022), joint * 0.72) * (1.0 - bevel * 0.08);
sRough = mix(0.42 + 0.16 * patchWear - 0.06 * aisleWear, 0.88, joint);
sReflect = (1.0 - joint) * (0.48 + 0.32 * aisleWear);

// Soft golden pool of sunlight landing on the floor at stage centre (stays below half of VFX brightness).
vec2 poolP = vec2(k.x / 2.7, (k.y - 0.6) / 3.5);
float pool = exp(-dot(poolP, poolP) * 1.55);
float mullions = 0.86 + 0.14 * cos(k.x * 2.1);
sEmissive = vec3(0.065, 0.046, 0.020) * pool * mullions * (1.0 - joint * 0.5);`;

// Tall arched window pane: luminous golden sunlit sky, visibly brighter than the beam it casts.
const WINDOW_VERTEX = /* glsl */ `
varying vec2 vWinUv;
void main() {
  vWinUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;

const WINDOW_FRAGMENT = /* glsl */ `
varying vec2 vWinUv;
void main() {
  float h = clamp(vWinUv.y, 0.0, 1.0);
  float cx = abs(vWinUv.x - 0.5) * 2.0;
  float archGlow = exp(-cx * cx * 1.1);
  vec3 core = mix(vec3(1.0, 0.84, 0.50) * 3.4, vec3(1.0, 0.94, 0.78) * 2.4, h);
  gl_FragColor = vec4(core * (0.72 + 0.38 * archGlow), 1.0);
}`;

const BEAM_VERTEX = /* glsl */ `
attribute vec3 aMeta;
varying vec2 vUv;
varying vec3 vMeta;
varying vec3 vNormalW;
varying vec3 vWorld;
void main() {
  vUv = uv;
  vMeta = aMeta;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  vNormalW = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const BEAM_FRAGMENT = /* glsl */ `
uniform float uTime;
uniform float uGain;
varying vec2 vUv;
varying vec3 vMeta;
varying vec3 vNormalW;
varying vec3 vWorld;
${NOISE}
void main() {
  vec3 V = normalize(cameraPosition - vWorld);
  float ndv = abs(dot(normalize(vNormalW), V));
  float alongT = vMeta.x;
  float isSlice = step(0.5, vMeta.y);
  // Fade out smoothly before reaching the floor pool so floor luminance does not increase.
  float along = smoothstep(0.0, 0.04, alongT) * smoothstep(0.84, 0.50, alongT);
  float floorFade = smoothstep(0.55, 1.45, vWorld.y);
  float haze = 0.74 + 0.26 * stFbm(vec2(vWorld.x + vWorld.z, vWorld.y) * 0.32 + vec2(uTime * 0.022, -uTime * 0.035), 3);
  float topFade = smoothstep(0.84, 0.50, abs(V.y));

  float shape = 0.0;
  if (isSlice > 0.5) {
    float r2 = dot(vUv, vUv);
    if (r2 >= 1.0) discard;
    // Crisper conical falloff so the expanding cone boundaries read cleanly across the dark upper hall.
    float radial = pow(max(1.0 - r2, 0.0), 1.35);
    // Soft mullion god-ray streaks streaming out of the arched window tracery.
    float streaks = 0.56 + 0.44 * cos(vUv.x * 6.28318 * 1.5 + stNoise(vec2(vUv.y * 3.0, uTime * 0.03)) * 0.5);
    shape = radial * streaks * smoothstep(0.14, 0.52, ndv) * 0.48;
  } else {
    float shellScale = -vMeta.y;
    float shellW = exp(-shellScale * shellScale * 0.65);
    float edge = smoothstep(0.0, 0.38, ndv) * pow(ndv, 0.45);
    float rays = 0.52 + 0.48 * sin(vUv.x * 25.13 + stNoise(vec2(vUv.x * 6.0, uTime * 0.04)) * 1.2);
    shape = edge * rays * shellW * 0.72;
  }

  float a = shape * along * floorFade * haze * topFade * uGain;
  if (a < 0.0005) discard;
  vec3 col = mix(vec3(1.0, 0.90, 0.62), vec3(1.0, 0.76, 0.42), alongT);
  gl_FragColor = vec4(col * a, 1.0);
}`;

const FLAME_VERTEX = /* glsl */ `
attribute vec3 aCenter;
attribute float aSeed;
varying vec2 vUv;
varying float vSeed;
void main() {
  vUv = uv;
  vSeed = aSeed;
  vec4 mv = modelViewMatrix * vec4(aCenter, 1.0);
  mv.xy += (uv - vec2(0.5, 0.12)) * vec2(0.62, 1.04);
  gl_Position = projectionMatrix * mv;
}`;

const FLAME_FRAGMENT = /* glsl */ `
uniform float uTime;
varying vec2 vUv;
varying float vSeed;
${NOISE}
void main() {
  vec2 p = vUv - vec2(0.5, 0.14);
  float t = uTime * 3.1 + vSeed * 11.7;
  float sway = sin(t * 1.4 + p.y * 5.0) * 0.06 * max(p.y + 0.1, 0.0);
  float n1 = stFbm(vec2(p.x * 6.5 + vSeed, p.y * 3.8 - t), 4);
  float n2 = stNoise(vec2(p.x * 13.0 - vSeed * 2.0, p.y * 7.0 - t * 1.6));
  float x = p.x + sway + (n1 - 0.5) * 0.24 * smoothstep(-0.08, 0.65, p.y);
  float hCenter = 0.68 + (n2 - 0.5) * 0.18;
  float hLeft = 0.45 + (n1 - 0.5) * 0.16;
  float hRight = 0.48 + (n2 - 0.5) * 0.16;
  float wC = 0.19 * (1.0 - smoothstep(-0.04, hCenter, p.y));
  float wL = 0.12 * (1.0 - smoothstep(-0.04, hLeft, p.y));
  float wR = 0.12 * (1.0 - smoothstep(-0.04, hRight, p.y));
  float tC = smoothstep(wC, wC * 0.15, abs(x)) * smoothstep(-0.10, 0.02, p.y) * smoothstep(hCenter, hCenter * 0.45, p.y);
  float tL = smoothstep(wL, wL * 0.15, abs(x + 0.11)) * smoothstep(-0.08, 0.04, p.y) * smoothstep(hLeft, hLeft * 0.4, p.y);
  float tR = smoothstep(wR, wR * 0.15, abs(x - 0.11)) * smoothstep(-0.08, 0.04, p.y) * smoothstep(hRight, hRight * 0.4, p.y);
  float mask = clamp(max(tC, max(tL, tR)), 0.0, 1.0);
  if (mask < 0.02) discard;
  float core = smoothstep(0.24, 0.0, length(vec2(x * 1.8, (p.y - 0.12) * 1.15)));
  vec3 outerCol = vec3(0.90, 0.15, 0.015);
  vec3 midCol = vec3(1.0, 0.44, 0.05);
  vec3 innerCol = vec3(1.0, 0.80, 0.28);
  vec3 col = mix(outerCol, midCol, smoothstep(0.15, 0.65, mask));
  col = mix(col, innerCol, core * 0.85);
  col *= 1.45 + 1.15 * core;
  gl_FragColor = vec4(col, mask * 0.94);
}`;

const DUST_MOTION = /* glsl */ `
uniform vec3 uAlong;
uniform vec3 uAcross;
vec3 particlePosition(vec4 s, float t) {
  float v = s.y;
  float along = mix(20.8, 1.2, v);
  float yCenter = mix(3.45, 0.65, v);
  float rx = mix(1.15, 2.55, v);
  float ry = mix(1.25, 1.45, v);
  float ang = s.x * 6.28318 + t * (0.04 + 0.04 * s.w);
  float rad = sqrt(s.z) * 0.86;
  vec3 p = uAlong * along + uAcross * (cos(ang) * rad * rx);
  p.y = max(0.30, yCenter + sin(ang) * rad * ry);
  p += vec3(sin(t * 0.16 + s.w * 40.0), sin(t * 0.11 + s.x * 35.0) * 0.45, cos(t * 0.14 + s.y * 45.0)) * 0.14;
  return p;
}
float particleAlpha(vec4 s, float t, vec3 p) {
  float twinkle = 0.55 + 0.45 * sin(t * (1.2 + s.w * 2.2) + s.x * 60.0);
  float heightFade = smoothstep(0.15, 0.55, p.y);
  return twinkle * heightFade * 0.9;
}`;

const MANIFEST: StageManifest = {
  exposure: 1.0,
  bloom: { strength: 0.26, radius: 0.50, threshold: 2.2 },
  vignette: 0.40,
  grade: { tint: [1.04, 1.0, 0.94], saturation: 1.06 },
  fog: { color: 0x1a130d, density: 0.022 },
  environmentIntensity: 0.58,
  // Warm clerestory key from camera-left-front (42 deg elev) exposes props; elevated window rim avoids a floor GGX glare streak.
  key: { color: 0xffe4b8, intensity: 3.15, direction: [-0.07, 0.67, 0.74], shadowRadius: 3 },
  fill: { color: 0xc9a078, intensity: 0.88, direction: [0.65, 0.35, 0.48] },
  rim: { color: 0xffd082, intensity: 1.75, direction: [ALONG.x * 0.82, 0.57, ALONG.z * 0.82] },
  contactShadow: 0.86,
  grid: 0xffd9a8,
};

export const build: ShowcaseBuilder = async (ctx) => {
  const group = new THREE.Group();
  group.name = "StageSanctum";
  const time = { value: 0 };
  const frameUniforms = { uAlong: { value: ALONG }, uAcross: { value: ACROSS } };
  const length = FAR - NEAR;
  const mid = (FAR + NEAR) / 2;

  const archParts: THREE.BufferGeometry[] = [];
  const t = 0.8;
  archParts.push(localBox(t, HEIGHT, length, -HALF_WIDTH - t * 0.5, HEIGHT * 0.5, mid));
  archParts.push(localBox(t, HEIGHT, length, HALF_WIDTH + t * 0.5, HEIGHT * 0.5, mid));
  archParts.push(localBox(HALF_WIDTH * 2 + 2 * t, HEIGHT, t, 0, HEIGHT * 0.5, NEAR - t * 0.5));
  archParts.push(localBox(HALF_WIDTH * 2 + 2 * t, t, length + 2 * t, 0, HEIGHT + t * 0.5, mid));
  archParts.push(...buildBackWall());

  for (const side of [-1, 1] as const) {
    const cx = side * COL_X;
    for (const z of COL_ALONG) archParts.push(...buildColumn(cx, z));
    for (let i = 0; i < COL_ALONG.length - 1; i++) {
      archParts.push(...buildColonnadeArch(cx, COL_ALONG[i], COL_ALONG[i + 1]));
    }
    archParts.push(...buildColonnadeArch(cx, COL_ALONG[COL_ALONG.length - 1], FAR + 0.4));
    const lintelLen = FAR - (COL_ALONG[0] - 5.5);
    const lintelMid = 0.5 * (FAR + (COL_ALONG[0] - 5.5));
    archParts.push(localBox(0.95, 0.55, lintelLen, cx, 7.15, lintelMid));
    archParts.push(localBox(1.22, 0.24, lintelLen, cx, 7.52, lintelMid));
    for (const z of COL_ALONG) {
      archParts.push(localBox(HALF_WIDTH - COL_X, 0.45, 0.65, side * (COL_X + (HALF_WIDTH - COL_X) * 0.5), COL_H + 0.2, z));
    }
  }

  const archGeo = mergeGeometries(archParts);
  archGeo.rotateY(YAW);
  for (const g of archParts) g.dispose();
  const walls = new THREE.Mesh(
    archGeo,
    createSurfaceMaterial({ color: 0xffffff, roughness: 0.88, metalness: 0 }, { uniforms: frameUniforms, pars: STONE, surface: WALL_SURFACE }),
  );
  walls.receiveShadow = true;
  walls.name = "StageSanctumArchitecture";
  group.add(walls);

  const reflectionScale = (q: StageQuality) => (q === "high" ? 0.5 : 0);
  const reflection = new PlanarReflection(reflectionScale(ctx.quality));
  const floorGeometry = new THREE.PlaneGeometry(HALF_WIDTH * 2, length).rotateX(-Math.PI / 2).rotateY(YAW);
  const floorCenter = toWorld(0, 0, mid);
  floorGeometry.translate(floorCenter.x, 0, floorCenter.z);
  const floor = new THREE.Mesh(
    floorGeometry,
    createSurfaceMaterial(
      { color: 0xffffff, roughness: 0.38, metalness: 0 },
      {
        uniforms: frameUniforms,
        pars: STONE,
        surface: FLOOR_SURFACE,
        reflection,
        reflectionDistortion: 0,
        reflectionBlur: 0.18,
        reflectionGain: 0.22,
        reflectionCap: 0.72,
      },
    ),
  );
  floor.receiveShadow = true;
  floor.name = "StageSanctumFloor";
  group.add(floor);

  const winPaneGeo = new THREE.PlaneGeometry(WIN_HALF_W * 2 + 0.2, WIN_CROWN - WIN_SILL + 0.1);
  winPaneGeo.rotateY(Math.PI);
  winPaneGeo.translate(0, 0.5 * (WIN_SILL + WIN_CROWN), FAR + 1.05);
  winPaneGeo.rotateY(YAW);
  const winPane = new THREE.Mesh(
    winPaneGeo,
    new THREE.ShaderMaterial({
      vertexShader: WINDOW_VERTEX,
      fragmentShader: WINDOW_FRAGMENT,
      fog: false,
    }),
  );
  winPane.name = "StageSanctumWindow";
  group.add(winPane);

  // Volumetric cone of sunlight from the back arched window crossing the upper hall toward stage centre.
  const beamGeo = buildBeamVolume();
  const beamUniforms = { uTime: time, uGain: { value: 0.56 } };
  const beam = new THREE.Mesh(
    beamGeo,
    new THREE.ShaderMaterial({
      uniforms: beamUniforms,
      vertexShader: BEAM_VERTEX,
      fragmentShader: BEAM_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      fog: false,
    }),
  );
  beam.name = "StageSanctumBeam";
  beam.frustumCulled = false;
  beam.renderOrder = 4;
  group.add(beam);

  const brazierCoords: Array<[number, number]> = [
    [-3.65, 2.3],
    [3.65, 2.3],
    [-3.65, 8.9],
    [3.65, 8.9],
  ];
  const brazierParts: THREE.BufferGeometry[] = [];
  const emberParts: THREE.BufferGeometry[] = [];
  const flamePositions: number[] = [];
  const flameUvs: number[] = [];
  const flameCenters: number[] = [];
  const flameSeeds: number[] = [];
  const brazierWorld: THREE.Vector3[] = [];

  brazierCoords.forEach(([across, along], i) => {
    const cx = toLocalX(across);
    const foot = new THREE.CylinderGeometry(0.32, 0.38, 0.24, 8);
    foot.translate(cx, 0.12, along);
    brazierParts.push(normalizeGeo(foot));
    const stem = new THREE.CylinderGeometry(0.11, 0.15, 0.72, 10);
    stem.translate(cx, 0.58, along);
    brazierParts.push(normalizeGeo(stem));
    const bowl = new THREE.CylinderGeometry(0.38, 0.18, 0.26, 12);
    bowl.translate(cx, 1.05, along);
    brazierParts.push(normalizeGeo(bowl));
    const rim = new THREE.TorusGeometry(0.38, 0.035, 6, 16);
    rim.rotateX(Math.PI / 2).translate(cx, 1.18, along);
    brazierParts.push(normalizeGeo(rim));
    const coal = new THREE.CylinderGeometry(0.31, 0.24, 0.06, 10);
    coal.translate(cx, 1.16, along);
    emberParts.push(normalizeGeo(coal));

    const wp = toWorld(across, 1.22, along);
    brazierWorld.push(wp);
    for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]]) {
      flamePositions.push(wp.x, wp.y, wp.z);
      flameUvs.push(u, v);
      flameCenters.push(wp.x, wp.y, wp.z);
      flameSeeds.push(i * 2.3 + 0.5);
    }
  });
  const brazierGeo = mergeGeometries(brazierParts);
  brazierGeo.rotateY(YAW);
  for (const g of brazierParts) g.dispose();
  const braziers = new THREE.Mesh(
    brazierGeo,
    new THREE.MeshStandardMaterial({ color: 0x261e18, roughness: 0.48, metalness: 0.78 }),
  );
  braziers.name = "StageSanctumBraziers";
  group.add(braziers);

  const emberGeo = mergeGeometries(emberParts);
  emberGeo.rotateY(YAW);
  for (const g of emberParts) g.dispose();
  const embers = new THREE.Mesh(
    emberGeo,
    new THREE.MeshBasicMaterial({ color: new THREE.Color(1.0, 0.35, 0.05).multiplyScalar(1.8) }),
  );
  group.add(embers);

  const flameGeometry = new THREE.BufferGeometry();
  flameGeometry.setAttribute("position", new THREE.Float32BufferAttribute(flamePositions, 3));
  flameGeometry.setAttribute("uv", new THREE.Float32BufferAttribute(flameUvs, 2));
  flameGeometry.setAttribute("aCenter", new THREE.Float32BufferAttribute(flameCenters, 3));
  flameGeometry.setAttribute("aSeed", new THREE.Float32BufferAttribute(flameSeeds, 1));
  const flames = new THREE.Mesh(
    flameGeometry,
    new THREE.ShaderMaterial({
      uniforms: { uTime: time },
      vertexShader: FLAME_VERTEX,
      fragmentShader: FLAME_FRAGMENT,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
      fog: false,
    }),
  );
  flames.frustumCulled = false;
  flames.renderOrder = 6;
  group.add(flames);

  const brazierLights = brazierWorld.slice(0, 2).map((p) => {
    const light = new THREE.PointLight(0xff8c30, 13, 14, 1.75);
    light.position.set(p.x, p.y + 0.45, p.z);
    group.add(light);
    return light;
  });

  const dust = createParticles({
    count: 1600,
    motion: DUST_MOTION,
    size: 0.024,
    color: 0xffe4b2,
    intensity: 2.3,
    additive: true,
    uniforms: frameUniforms,
  });
  dust.setFraction(ctx.quality === "high" ? 1 : 0.5);
  group.add(dust.points);

  const envTarget = captureEnvironment(ctx.renderer, [
    new THREE.Mesh(walls.geometry, walls.material),
    new THREE.Mesh(floor.geometry, floor.material),
    new THREE.Mesh(winPane.geometry, winPane.material),
  ]);

  const lights = createLightRig(MANIFEST, ctx.quality, 15);
  group.add(lights.group);
  const hemi = new THREE.HemisphereLight(0x524232, 0x221810, 0.45);
  group.add(hemi);
  // High-angle warm spotlight reinforcing the floor pool without causing a grazing mirror glare.
  const windowSpot = new THREE.SpotLight(0xffd796, 6.5, 28, 0.32, 0.78, 1.35);
  const spotPos = toWorld(0, 8.8, 9.5);
  windowSpot.position.copy(spotPos);
  windowSpot.target.position.set(0, 0.1, 0.4);
  group.add(windowSpot, windowSpot.target);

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
    reflections: [{ reflection, surface: floor }],
    update(timeSec, camera) {
      time.value = timeSec;
      ctx.renderer.getDrawingBufferSize(size);
      dust.update(timeSec, camera, size.y);
      const sun = 0.90 + 0.10 * Math.sin(timeSec * 0.23) * Math.sin(timeSec * 0.15 + 0.6);
      lights.rim.intensity = MANIFEST.rim.intensity * sun;
      beamUniforms.uGain.value = 0.56 * sun;
      brazierLights.forEach((light, i) => {
        light.intensity =
          13 * (0.80 + 0.12 * Math.sin(timeSec * 8.4 + i * 2.1) + 0.08 * Math.sin(timeSec * 14.9 + i * 1.3));
      });
    },
    setQuality(q) {
      reflection.scale = reflectionScale(q);
      dust.setFraction(q === "high" ? 1 : 0.5);
      lights.setQuality(q);
      contact.setResolution(q === "high" ? 512 : 256);
    },
    dispose() {
      disposeTree(group);
      dust.dispose();
      lights.dispose();
      hemi.dispose();
      windowSpot.dispose();
      for (const light of brazierLights) light.dispose();
      contact.dispose();
      reflection.dispose();
      envTarget.dispose();
    },
  };
};
