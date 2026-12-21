import * as THREE from "three";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";
import {
  captureEnvironment,
  ContactShadow,
  createGrid,
  createLightRig,
  createSkyDome,
  createSurfaceMaterial,
  disposeTree,
  PlanarReflection,
} from "./kit";
import type { ShowcaseBuilder, StageManifest, StageQuality } from "./types";

/* 星港甲板: the deck of a ship in orbit, open to space. Dark brushed orbital steel catches a restrained,
   blurred reflection of the planet and silhouette docking masts along the far edge with blinking beacons.
   Thin cyan-white landing rings and worn broken hazard arcs stay subordinate to ground effects. */

const FORWARD = new THREE.Vector2(-0.644, -0.765).normalize();
const EDGE = 12;
// Planet centered upper-left/upper-centre; sun illuminates ~1/3 of the visible disc on the upper-left limb.
const PLANET_DIR = new THREE.Vector3(-0.705, -0.175, -0.687).normalize();
const PLANET_SUN_DIR: [number, number, number] = [-0.79, 0.56, 0.25];

const SKY = /* glsl */ `
uniform float uTime;
uniform vec3 uSunDir;
uniform vec3 uPlanetDir;
uniform float uPlanetRadius;
uniform vec3 uCamOffset;
vec3 starField(vec3 d) {
  vec3 col = vec3(0.0);
  for (int layer = 0; layer < 3; layer++) {
    float scale = 180.0 * pow(2.0, float(layer));
    float plx = 0.0014 * float(layer + 1);
    vec3 drift = vec3(uTime * 0.00035 * float(layer + 1), 0.0, -uTime * 0.00025 * float(layer + 1));
    vec3 dp = normalize(d + uCamOffset * plx + drift);
    vec3 p = dp * scale;
    vec3 cell = floor(p);
    float h = stHash13(cell + float(layer) * 17.0);
    if (h > 0.986) {
      vec3 c = cell + vec3(stHash13(cell + 1.3), stHash13(cell + 7.1), stHash13(cell + 3.7));
      float w = max(fwidth(p.x) + fwidth(p.y), 0.02);
      float b = (h - 0.986) / 0.014;
      vec3 tint = mix(vec3(0.72, 0.84, 1.0), vec3(1.0, 0.84, 0.68), stHash13(cell + 5.0));
      col += tint * smoothstep(w * 1.5, 0.0, length(p - c)) * (0.25 + 4.5 * b * b * b);
    }
  }
  return col;
}
vec3 nebula(vec3 d) {
  vec3 n = normalize(vec3(0.3, 0.75, 0.6));
  float band = exp(-pow(dot(d, n) / 0.35, 2.0));
  vec3 q = d * 2.2;
  float a = stFbm3(q + vec3(0.0, uTime * 0.002, 0.0), 5);
  float b = stFbm3(q * 1.9 + 4.0, 4);
  vec3 col = vec3(0.09, 0.024, 0.14) * smoothstep(0.35, 0.8, a);
  col += vec3(0.015, 0.065, 0.13) * smoothstep(0.45, 0.85, b);
  col *= 1.0 - 0.8 * smoothstep(0.55, 0.75, stFbm3(q * 4.0, 3));
  return col * band * 1.3;
}
vec3 planet(vec3 d, inout float cover) {
  vec3 C = uPlanetDir;
  float R = sin(uPlanetRadius);
  float b = dot(d, C);
  float c = dot(C, C) - R * R;
  float disc = b * b - c;
  vec3 sun = normalize(uSunDir);
  float limb = acos(clamp(b, -1.0, 1.0)) - uPlanetRadius;
  vec3 col = vec3(0.0);
  if (disc > 0.0 && b > 0.0) {
    float t = b - sqrt(disc);
    vec3 N = normalize(d * t - C);
    float ang = uTime * 0.007;
    vec3 axis = normalize(vec3(0.2, 1.0, 0.1));
    vec3 Nr = N * cos(ang) + cross(axis, N) * sin(ang) + axis * dot(axis, N) * (1.0 - cos(ang));
    float land = smoothstep(0.52, 0.56, stFbm3(Nr * 2.6, 5));
    float lat = abs(dot(Nr, axis));
    vec3 ocean = vec3(0.01, 0.04, 0.11);
    vec3 ground = mix(vec3(0.10, 0.09, 0.05), vec3(0.05, 0.09, 0.04), stNoise3(Nr * 9.0));
    vec3 albedo = mix(ocean, ground, land);
    albedo = mix(albedo, vec3(0.78), smoothstep(0.82, 0.9, lat));
    float clouds = smoothstep(0.46, 0.74, stFbm3(Nr * 4.4 + vec3(uTime * 0.0035, 0.0, 0.0), 5));
    float bands = smoothstep(0.35, 0.85, 0.5 + 0.5 * sin(lat * 20.0 + stFbm3(Nr * 3.2, 3) * 3.6));
    float cloudMask = clamp(clouds * 0.72 + bands * 0.24 * (0.45 + 0.55 * clouds), 0.0, 0.86);
    albedo = mix(albedo, vec3(0.86, 0.91, 0.96), cloudMask);
    float ndl = dot(N, sun);
    float day = smoothstep(-0.14, 0.28, ndl);
    col = albedo * max(ndl, 0.0) * 3.6;
    float cities = smoothstep(0.8, 0.97, stNoise3(Nr * 160.0)) * smoothstep(0.4, 0.7, stNoise3(Nr * 12.0)) * land * (1.0 - clouds);
    col += vec3(1.0, 0.65, 0.3) * cities * (1.0 - day) * 0.55;
    float rim = pow(1.0 - max(dot(N, -d), 0.0), 3.2);
    col += vec3(0.24, 0.58, 1.45) * rim * (0.14 + day * 1.65);
    col += vec3(0.95, 0.45, 0.20) * rim * smoothstep(0.26, 0.0, abs(ndl)) * 0.50;
    cover = 1.0;
  }
  float sideLit = smoothstep(-0.35, 0.55, dot(normalize(d - C * b), sun));
  col += vec3(0.20, 0.54, 1.42) * exp(-max(limb, 0.0) / 0.0095) * (0.10 + 0.95 * sideLit) * step(0.0, limb);
  return col;
}
vec3 skyColor(vec3 d) {
  float cover = 0.0;
  vec3 p = planet(d, cover);
  float mirrored = step(cameraPosition.y, 0.0);
  vec3 col = mix(starField(d) * (1.0 - 0.85 * mirrored) + nebula(d), vec3(0.0), cover) + p;
  float s = dot(d, normalize(uSunDir));
  col += vec3(1.0, 0.97, 0.92) * (smoothstep(0.99985, 0.99992, s) * 160.0 + pow(max(s, 0.0), 600.0) * 3.2 + pow(max(s, 0.0), 30.0) * 0.05);
  return col;
}`;

const DECK = /* glsl */ `
uniform float uTime;
uniform vec2 uForward;
vec2 deckFrame(vec2 q) {
  return vec2(dot(q, vec2(-uForward.y, uForward.x)), dot(q, uForward));
}`;

const DECK_SURFACE = /* glsl */ `
vec2 q = P.xz;
vec2 k = deckFrame(q);
float r = length(q);
float t = uTime;
// 2 m dark gunmetal steel plates (#1b2026 base) with thin dark seams, bevel highlights and brushed sheen.
vec2 g = k / 2.0;
vec2 cell = floor(g);
vec2 f = fract(g);
vec2 edge = min(f, 1.0 - f) * 2.0;
float seam = min(edge.x, edge.y);
float groove = smoothstep(0.003, 0.010, seam);
float plate = stHash12(cell);
vec2 bevel = vec2(f.x < 0.5 ? -1.0 : 1.0, f.y < 0.5 ? -1.0 : 1.0) * (1.0 - smoothstep(0.0, 0.028, vec2(edge.x, edge.y)));
float bevelMask = 1.0 - smoothstep(0.008, 0.028, seam);
vec2 corner = min(f, 1.0 - f) * 2.0;
float bolt = smoothstep(0.016, 0.01, length(abs(corner - 0.06)));
float grain = stNoise(vec2(k.x * 210.0, k.y * 2.4)) * 0.55 + stNoise(vec2(k.x * 480.0, k.y * 5.8)) * 0.45;
float grime = stFbm(k * 0.55 + 2.3, 3);
vec3 gunmetal = vec3(0.095, 0.108, 0.126) * (0.80 + 0.34 * plate) * (0.86 + 0.22 * grain) * (0.86 + 0.20 * grime);
sAlbedo = gunmetal * mix(0.16, 1.0, groove);
sMetal = mix(0.0, 0.84, groove);
// Brushed anisotropic sheen: slightly crisper bevel highlight, blurred reflection dimmed within 3 m of centre.
sRough = mix(0.88, clamp(0.42 + 0.09 * plate + 0.11 * grain + 0.06 * (1.0 - grime) - 0.14 * bevelMask, 0.28, 0.70), groove);
sReflect = mix(0.26, 1.0, smoothstep(1.2, 3.2, r)) * groove;

vec2 sideAxis = vec2(-uForward.y, uForward.x);
vec2 bWorld = sideAxis * (bevel.x * 0.28 + (grain - 0.5) * 0.055) + uForward * (bevel.y * 0.28);
vec3 nDeck = vec3(bWorld.x, 1.0, bWorld.y);
// Worn, darker, narrower hazard stripes (#8a7a2e linear ~= 0.254, 0.195, 0.027) in broken scuffed segments.
float ang = atan(k.y, k.x);
float segPhase = fract(ang * 1.90986); // 12 broken segments
float segMask = smoothstep(0.14, 0.17, segPhase) * smoothstep(0.86, 0.83, segPhase);
float band = smoothstep(4.74, 4.78, r) * smoothstep(5.06, 5.02, r) * segMask;
float stripe = step(0.46, fract((k.x + k.y) * 1.8));
float scuff = smoothstep(0.22, 0.58, stFbm(k * 3.8 + 4.1, 4)) * (0.55 + 0.45 * smoothstep(0.18, 0.58, stNoise(k * 16.0 + 1.7)));
float paintCoverage = band * stripe * scuff;
vec3 wornYellow = vec3(0.254, 0.195, 0.027) * (0.75 + 0.35 * stNoise(k * 8.0));
sAlbedo = mix(sAlbedo, wornYellow, paintCoverage);
sMetal = mix(sMetal, 0.04, paintCoverage);
sRough = mix(sRough, 0.78, paintCoverage);
sReflect = mix(sReflect, 0.12, paintCoverage);
sAlbedo = mix(sAlbedo, sAlbedo * 0.35, bolt);
sNormal = normalize(nDeck);

// Thin cyan-white landing ring at ~40% of original brightness so it never competes with effects.
float ring = smoothstep(0.022, 0.0, abs(r - 4.55)) + smoothstep(0.015, 0.0, abs(r - 5.20)) * 0.55;
float lane = smoothstep(0.030, 0.0, abs(abs(k.x) - 7.4)) * step(-30.0, k.y);
float pulse = 0.82 + 0.18 * sin(t * 1.4 - k.y * 0.35);
vec3 cyanWhite = vec3(0.68, 0.94, 1.0);
sEmissive = cyanWhite * ring * 1.35 + vec3(0.32, 0.84, 1.0) * lane * 1.2 * pulse;
float scanR = fract(t * 0.11) * 14.0;
float scan = smoothstep(0.42, 0.0, abs(r - scanR)) * (1.0 - scanR / 14.0) * smoothstep(3.8, 5.4, r);
sEmissive += cyanWhite * scan * 0.16;
sEmissive += vec3(1.0, 0.52, 0.18) * smoothstep(0.055, 0.0, abs(k.y - ${(EDGE - 0.35).toFixed(2)})) * 2.2;`;

const MANIFEST: StageManifest = {
  exposure: 1.0,
  bloom: { strength: 0.26, radius: 0.46, threshold: 2.2 },
  vignette: 0.36,
  grade: { tint: [0.98, 1.0, 1.03], saturation: 1.05 },
  fog: { color: 0x05070c, density: 0.004 },
  environmentIntensity: 0.58,
  // Neutral white key from camera-left-front (42 deg elev) so wood reads warm; behind-left planet rim avoids a deck GGX hot-spot.
  key: { color: 0xfff8ee, intensity: 4.6, direction: [-0.07, 0.67, 0.74], shadowRadius: 1.6 },
  fill: { color: 0xb8c8de, intensity: 1.15, direction: [0.65, 0.35, 0.48] },
  rim: { color: 0x5ca8ff, intensity: 2.35, direction: [-0.96, 0.26, -0.10] },
  contactShadow: 0.85,
  grid: 0x8fe8ff,
};

function deckBox(w: number, h: number, d: number, x: number, y: number, z: number, rz = 0, rx = 0) {
  const g = new THREE.BoxGeometry(w, h, d);
  if (rz) g.rotateZ(rz);
  if (rx) g.rotateX(rx);
  g.translate(x, y, z);
  return g;
}

export const build: ShowcaseBuilder = async (ctx) => {
  const group = new THREE.Group();
  group.name = "StageStarport";
  const time = { value: 0 };
  const camOffset = new THREE.Vector3();
  const sky = createSkyDome(SKY, {
    uTime: time,
    uSunDir: { value: new THREE.Vector3(...PLANET_SUN_DIR).normalize() },
    uPlanetDir: { value: PLANET_DIR },
    uPlanetRadius: { value: THREE.MathUtils.degToRad(19) },
    uCamOffset: { value: camOffset },
  });
  group.add(sky);

  const reflectionScale = (q: StageQuality) => (q === "high" ? 0.5 : 0.25);
  const reflection = new PlanarReflection(reflectionScale(ctx.quality));
  const deckDepth = 52;
  const deckGeometry = new THREE.PlaneGeometry(60, deckDepth, 1, 1).rotateX(-Math.PI / 2);
  const yaw = Math.atan2(FORWARD.x, FORWARD.y);
  deckGeometry.translate(0, 0, EDGE - deckDepth / 2).rotateY(yaw);
  const deck = new THREE.Mesh(
    deckGeometry,
    createSurfaceMaterial(
      { color: 0xffffff, roughness: 0.44, metalness: 0.88 },
      {
        uniforms: { uTime: time, uForward: { value: FORWARD } },
        pars: DECK,
        surface: DECK_SURFACE,
        reflection,
        reflectionDistortion: 0.002,
        reflectionBlur: 0.34,
        reflectionGain: 0.34,
        reflectionCap: 0.90,
      },
    ),
  );
  deck.name = "StageStarportDeck";
  deck.receiveShadow = true;
  group.add(deck);

  // Dark deck-edge lip, communications mast, cantilevered docking arm & far mooring tower in silhouette.
  const hullParts: THREE.BufferGeometry[] = [];
  hullParts.push(deckBox(60, 1.6, 0.6, 0, -0.8, EDGE + 0.3));
  hullParts.push(
    deckBox(0.85, 0.55, 0.85, -7.8, 0.28, EDGE - 0.1),
    deckBox(0.32, 4.2, 0.32, -7.8, 2.35, EDGE - 0.1),
    deckBox(0.12, 1.3, 0.12, -7.8, 4.9, EDGE - 0.1),
    deckBox(2.2, 0.14, 0.16, -7.4, 3.2, EDGE - 0.1),
    deckBox(1.4, 0.11, 0.13, -7.8, 4.3, EDGE - 0.1),
    deckBox(0.12, 1.5, 0.12, -6.9, 2.55, EDGE - 0.1, 0.42),
  );
  hullParts.push(
    deckBox(1.1, 0.75, 1.0, 8.0, 0.38, EDGE - 0.1),
    deckBox(0.48, 3.9, 0.48, 8.0, 2.3, EDGE - 0.1),
    deckBox(2.9, 0.32, 0.36, 6.8, 4.15, EDGE + 0.35, 0.18),
    deckBox(0.24, 1.15, 0.28, 5.55, 3.6, EDGE + 0.5),
    deckBox(0.18, 2.1, 0.20, 7.25, 2.75, EDGE + 0.1, -0.45),
  );
  hullParts.push(
    deckBox(0.7, 0.5, 0.7, -11.6, 0.25, EDGE - 0.4),
    deckBox(0.24, 3.8, 0.24, -11.6, 2.15, EDGE - 0.4),
    deckBox(1.5, 0.12, 0.14, -11.2, 3.55, EDGE - 0.4),
  );
  const hullMat = new THREE.MeshStandardMaterial({ color: 0x161920, roughness: 0.55, metalness: 0.82 });
  const hullMesh = new THREE.Mesh(mergeGeometries(hullParts), hullMat);
  for (const g of hullParts) g.dispose();
  hullMesh.name = "StageStarportStructures";

  const trimMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.0, 0.52, 0.18).multiplyScalar(2.4) });
  const lipLight = new THREE.Mesh(new THREE.BoxGeometry(60, 0.05, 0.02), trimMat);
  lipLight.position.set(0, -0.12, EDGE + 0.61);

  const structure = new THREE.Group();
  structure.add(hullMesh, lipLight);

  const beaconSpecs: Array<{ pos: [number, number, number]; color: [number, number, number]; freq: number; phase: number }> = [
    { pos: [-7.8, 5.62, EDGE - 0.1], color: [1.0, 0.16, 0.10], freq: 1.15, phase: 0.0 },
    { pos: [-6.32, 3.22, EDGE - 0.1], color: [1.0, 0.18, 0.10], freq: 1.15, phase: 1.6 },
    { pos: [5.55, 3.02, EDGE + 0.5], color: [1.0, 0.58, 0.14], freq: 0.92, phase: 0.8 },
    { pos: [-11.6, 4.12, EDGE - 0.4], color: [0.55, 0.90, 1.0], freq: 1.45, phase: 2.3 },
  ];
  const beaconGeo = new THREE.SphereGeometry(0.10, 10, 8);
  const beacons = beaconSpecs.map((b) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(...b.color).multiplyScalar(3.6) });
    const mesh = new THREE.Mesh(beaconGeo, mat);
    mesh.position.set(...b.pos);
    structure.add(mesh);
    return { mat, base: new THREE.Color(...b.color), freq: b.freq, phase: b.phase };
  });
  structure.rotation.y = yaw;
  group.add(structure);

  const envTarget = captureEnvironment(ctx.renderer, [
    new THREE.Mesh(sky.geometry, sky.material),
    new THREE.Mesh(deck.geometry, deck.material),
  ]);

  const lights = createLightRig(MANIFEST, ctx.quality, 12);
  group.add(lights.group);
  const hemi = new THREE.HemisphereLight(0x3a4d68, 0x12161c, 0.28);
  group.add(hemi);
  const contact = new ContactShadow(14, ctx.quality === "high" ? 512 : 256, MANIFEST.contactShadow);
  group.add(contact.mesh);
  const grid = createGrid(MANIFEST.grid, 0.12);
  group.add(grid);

  return {
    group,
    manifest: MANIFEST,
    environment: envTarget.texture,
    grid,
    contact,
    reflections: [{ reflection, surface: deck }],
    update(timeSec, camera) {
      time.value = timeSec;
      camOffset.copy(camera.position);
      for (const b of beacons) {
        const p = Math.pow(0.5 + 0.5 * Math.sin(timeSec * Math.PI * b.freq + b.phase), 4.0);
        b.mat.color.copy(b.base).multiplyScalar(0.4 + 3.8 * p);
      }
    },
    setQuality(q) {
      reflection.scale = reflectionScale(q);
      lights.setQuality(q);
      contact.setResolution(q === "high" ? 512 : 256);
    },
    dispose() {
      disposeTree(group);
      lights.dispose();
      hemi.dispose();
      contact.dispose();
      reflection.dispose();
      envTarget.dispose();
    },
  };
};
