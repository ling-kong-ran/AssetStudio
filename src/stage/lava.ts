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
} from "./kit";
import type { ShowcaseBuilder, StageManifest } from "./types";

/* 熔岩裂谷: a volcanic gorge of bevelled basalt plates flanked by layered canyon walls receding into smoky
   orange fog, with a crusted lava river behind the stage. A pale warm front-left key exposes props cleanly
   while the river casts an orange rim and upward bounce. */

const ALONG = new THREE.Vector3(-0.644, 0, -0.765).normalize();
const ACROSS = new THREE.Vector3(-ALONG.z, 0, ALONG.x);

const SKY = /* glsl */ `
uniform float uTime;
vec3 skyColor(vec3 d) {
  float az = atan(d.z, d.x);
  float y = d.y;
  float t = uTime;
  vec2 q = d.xz / max(abs(y) + 0.16, 0.16);
  // Smoke ceiling lit orange from below, darker towards the top.
  float s1 = stFbm(q * 0.55 + vec2(t * 0.014, -t * 0.009), 5);
  float s2 = stFbm(q * 1.15 - vec2(t * 0.018, t * 0.011) + 4.3, 4);
  float billow = smoothstep(0.24, 0.84, s1 * 0.65 + s2 * 0.35);
  float zenithDark = smoothstep(0.0, 0.46, max(y, 0.0));
  float underLit = exp(-max(y, 0.0) * 4.5);
  float riverSide = 0.55 + 0.45 * pow(max(0.0, cos(az + 2.27)), 1.4);
  vec3 col = mix(vec3(0.075, 0.020, 0.008), vec3(0.007, 0.005, 0.007), zenithDark);
  col += vec3(0.68, 0.18, 0.028) * (0.35 + 0.65 * billow) * underLit * riverSide * 1.55;
  col += vec3(0.20, 0.048, 0.012) * billow * exp(-max(y, 0.0) * 2.1);
  // Distant hazy canyon silhouette across the far end of the rift.
  float shimmer = sin(az * 110.0 + t * 3.4 + stNoise(vec2(az * 24.0, t * 1.2)) * 3.5) * 0.0025 * exp(-abs(y) * 28.0) * riverSide;
  float yy = y + shimmer;
  float ridge = 0.026 + 0.085 * stFbm(vec2(az * 2.8, 1.3), 4) + 0.04 * pow(stNoise(vec2(az * 10.5, 3.1)), 2.0);
  ridge *= 0.42 + 0.58 * (1.0 - pow(max(0.0, cos(az + 2.27)), 3.0) * 0.52);
  if (yy < ridge) {
    float rim = smoothstep(ridge - 0.025, ridge, yy);
    vec3 cliff = vec3(0.020, 0.009, 0.007) + vec3(0.22, 0.052, 0.010) * smoothstep(ridge, 0.0, yy) * riverSide;
    cliff += vec3(0.18, 0.045, 0.01) * rim * underLit;
    float seam = smoothstep(0.93, 0.98, stNoise(vec2(az * 54.0, 2.7))) * smoothstep(ridge, ridge * 0.18, yy);
    float flow = 0.6 + 0.4 * stNoise(vec2(az * 54.0, yy * 38.0 + t * 1.4));
    cliff += vec3(2.2, 0.50, 0.06) * seam * flow;
    col = mix(cliff, col, 0.34);
  }
  if (y < 0.0) col = mix(col, vec3(0.06, 0.015, 0.005), smoothstep(0.0, -0.05, y));
  return col;
}`;

const CANYON_VERTEX = /* glsl */ `
attribute vec2 aWall;
attribute float aLayer;
varying vec2 vWall;
varying float vLayer;
varying vec3 vWorld;
void main() {
  vWall = aWall;
  vLayer = aLayer;
  vec4 w = modelMatrix * vec4(position, 1.0);
  vWorld = w.xyz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;

const CANYON_FRAGMENT = /* glsl */ `
uniform float uTime;
varying vec2 vWall;
varying float vLayer;
varying vec3 vWorld;
${NOISE}
void main() {
  float t = uTime;
  float dist = length(cameraPosition - vWorld);
  // Subtle heat shimmer restricted to the lower wall band directly above the river.
  float shimmerZone = smoothstep(5.5, 0.0, vWorld.y) * smoothstep(75.0, 20.0, dist);
  float shim = (stNoise(vec2(vWall.x * 24.0, vWall.y * 8.5 - t * 2.5)) - 0.5) * 0.024 * shimmerZone;
  vec2 uv = vec2(vWall.x + shim, vWall.y);
  // Stratified jagged basalt cliffs with orange underglow from the lava river.
  float strata = stFbm(vec2(uv.x * 10.0, uv.y * 5.2 + vLayer * 3.7), 4);
  float crag = stNoise(vec2(uv.x * 30.0, uv.y * 16.0));
  vec3 rock = vec3(0.018, 0.012, 0.012) * (0.65 + 0.7 * strata + 0.25 * crag);
  float underglow = exp(-max(vWorld.y, 0.0) * 0.19);
  rock += vec3(0.28, 0.062, 0.010) * underglow * (0.45 + 0.55 * strata);
  float topRim = smoothstep(0.76, 1.0, vWall.y);
  rock += vec3(0.16, 0.045, 0.012) * topRim * (0.45 + 0.55 * vLayer * 0.45);
  // Thin glowing lava falls and vertical magma seams trickling down the canyon cliffs.
  float colNoise = stNoise(vec2(uv.x * 15.0 + vLayer * 5.7, 2.3));
  float veinMask = smoothstep(0.79, 0.91, colNoise) * smoothstep(0.94, 0.58, uv.y) * smoothstep(0.02, 0.14, uv.y);
  float wiggle = stNoise(vec2(uv.x * 42.0 + vLayer * 3.1, uv.y * 9.0 + t * 0.7));
  float fall = veinMask * smoothstep(0.48, 0.84, wiggle);
  float seamH = smoothstep(0.84, 0.95, stNoise(vec2(uv.x * 7.5, uv.y * 16.0 + vLayer * 4.0))) * smoothstep(0.58, 0.05, uv.y);
  float flow = 0.72 + 0.28 * sin(uv.y * 24.0 + t * 3.2 + vLayer * 4.0);
  vec3 lava = vec3(3.2, 0.78, 0.10) * fall * flow + vec3(1.4, 0.28, 0.035) * seamH * 0.65;
  // Layered smoky orange-brown fog clearly separates the 3 overlapping silhouettes.
  vec3 smokeFog = mix(vec3(0.11, 0.032, 0.012), vec3(0.24, 0.068, 0.018), underglow);
  float layerMist = clamp(0.14 + vLayer * 0.27 + (1.0 - exp(-dist * 0.011)) * 0.42, 0.0, 0.85);
  vec3 col = mix(rock, smokeFog, layerMist) + lava * (1.0 - layerMist * 0.45);
  gl_FragColor = vec4(col, 1.0);
}`;

const GROUND = /* glsl */ `
uniform float uTime;
const vec2 RIVER_DIR = vec2(0.765, -0.644);
const vec2 RIVER_ACROSS = vec2(-0.644, -0.765);
float riverDist(vec2 q) {
  float along = dot(q, RIVER_DIR);
  float off = dot(q, RIVER_ACROSS) - 9.4 - sin(along * 0.13) * 2.4 - sin(along * 0.32 + 1.1) * 0.85;
  return abs(off) - 2.0 - 0.65 * stNoise(vec2(along * 0.22, 4.0));
}
// x = edge distance to crack, y = varied crack width, z = plate id hash.
vec3 plateCell(vec2 q) {
  vec2 warp = vec2(stFbm(q * 0.38 + 2.1, 3), stFbm(q * 0.38 + 9.4, 3)) - 0.5;
  vec4 c = stCells((q + warp * 0.85) * 0.56);
  float wVar = mix(0.024, 0.088, stNoise(q * 0.28 + 5.7));
  return vec3(c.y - c.x, wVar, stHash12(c.zw));
}
// Vertex relief: flat near the stage props, sunken river bed, rising outer canyon apron.
float basaltMacro(vec2 q) {
  float r = length(q);
  float micro = 0.04 * stFbm(q * 0.75, 3) * smoothstep(2.4, 6.0, r);
  float river = riverDist(q);
  float bank = smoothstep(0.9, -0.7, river) * 0.45;
  float across = abs(dot(q, RIVER_DIR));
  float along = dot(q, RIVER_ACROSS);
  float apron = pow(smoothstep(13.0, 52.0, across), 1.5) * smoothstep(2.0, 18.0, along) * (4.0 + 7.5 * stFbm(q * 0.055, 3));
  return micro - bank + apron;
}
// Fragment plate height: raised domed plate centres and bevelled edges from the crack pattern.
float plateRelief(vec2 q) {
  vec3 pc = plateCell(q);
  float bevel = smoothstep(pc.y * 0.3, pc.y * 2.2, pc.x);
  float dome = smoothstep(0.0, 0.48, pc.x);
  float tilt = (pc.z - 0.5) * 0.045;
  float grain = (stFbm(q * 2.8, 3) - 0.5) * 0.036;
  return basaltMacro(q) + bevel * 0.085 + dome * 0.05 + tilt + grain;
}
vec3 lavaColor(float heat) {
  vec3 c = mix(vec3(0.30, 0.018, 0.002), vec3(1.0, 0.22, 0.016), smoothstep(0.0, 0.52, heat));
  c = mix(c, vec3(1.0, 0.68, 0.18), smoothstep(0.52, 0.92, heat));
  return c * mix(0.95, 7.2, heat * heat);
}`;

const GROUND_VERTEX = /* glsl */ `transformed.y += basaltMacro(transformed.xz);`;

const GROUND_SURFACE = /* glsl */ `
vec2 q = P.xz;
float t = uTime;
float r = length(q);
float dist = length(cameraPosition - P);
float along = dot(q, RIVER_ACROSS);
float riverRaw = riverDist(q);
float riverMask = smoothstep(0.45, -0.4, riverRaw);
// Subtle heat shimmer restricted strictly to the river (zero shimmer on stage plates/props).
vec2 wob = (vec2(stNoise(q * 1.7 + t * 2.1), stNoise(q * 1.7 - t * 1.8)) - 0.5) * 0.065 * riverMask;
vec2 qs = q + wob;
float river = smoothstep(0.35, -0.35, riverDist(qs));

// Plate relief normal from finite differences of raised domes + bevelled edges.
float e = 0.042;
float h0 = plateRelief(q);
vec3 nPlate = normalize(vec3(h0 - plateRelief(q + vec2(e, 0.0)), e * 1.15, h0 - plateRelief(q + vec2(0.0, e))));
vec3 nMicro = vec3(stNoise(q * 8.0) - 0.5, 0.0, stNoise(q * 8.0 + 4.2) - 0.5) * 0.11;
sNormal = normalize(mix(nPlate + nMicro, vec3(0.0, 1.0, 0.0), river * 0.85));

// Varied-width cracks; kept very dim within 4 m of stage centre so effects read cleanly.
vec3 pc = plateCell(q);
float crack = smoothstep(pc.y, pc.y * 0.18, pc.x);
float crackEdge = smoothstep(pc.y * 2.5, pc.y * 0.4, pc.x);
float outerFade = 1.0 - smoothstep(22.0, 40.0, r);
float centerDim = mix(0.015, 1.0, smoothstep(3.8, 5.8, r));

// Dark volcanic basalt with subtle low specular that catches orange glow on raised bevels.
float grain = stFbm(q * 2.8, 4);
vec3 basalt = mix(vec3(0.016, 0.014, 0.015), vec3(0.040, 0.035, 0.034), grain) * (0.82 + 0.35 * pc.z);
float bevelCatch = smoothstep(pc.y * 0.5, pc.y * 1.9, pc.x) * (1.0 - smoothstep(pc.y * 1.9, pc.y * 4.2, pc.x));
basalt = mix(basalt, basalt * 1.28, bevelCatch * 0.55);

// River: larger cooled dark basalt crust rafts drifting slowly on the flow, brightest right at crust edges.
vec2 flow = RIVER_DIR * t * 0.22;
float magma = stFbm(qs * 0.62 - flow, 4);
float crustField = stFbm(qs * 0.88 - flow * 0.68 + 7.3, 4) * 0.68 + stCells(qs * 0.72 - flow * 0.52).x * 0.52;
float darkCrust = smoothstep(0.46, 0.59, crustField);
float crustRim = smoothstep(0.32, 0.47, crustField) * smoothstep(0.62, 0.47, crustField);
float riverHeat = clamp(magma * 0.92 + crustRim * 0.82 - darkCrust * 0.98, 0.0, 1.0);

// Crack heat outside the 4 m centre zone.
float live = smoothstep(0.35, 0.70, stNoise(q * 0.22 + 3.0));
float crackHeat = (0.34 + 0.45 * stFbm(q * 1.1 + vec2(t * 0.05, -t * 0.04), 3)) * live * outerFade;

float molten = max(river * (1.0 - darkCrust * 0.9), crack * centerDim);
float farRough = smoothstep(11.0, 24.0, along);
sAlbedo = mix(basalt, vec3(0.015, 0.010, 0.009), max(river, crack));
sMetal = mix(0.03, 0.0, max(river, crack));
sRough = mix(mix(0.56 + 0.20 * grain - bevelCatch * 0.14, 0.88, farRough), 0.78, max(river * darkCrust, crack));
sAO = mix(1.0, 0.45, crack * (1.0 - centerDim));

// Emission: crusted river + dim centre cracks + subtle orange edge bounce along river banks.
float bankHalo = smoothstep(2.8, 0.0, riverRaw) * 0.30 * smoothstep(3.6, 5.4, r);
vec3 riverEmit = lavaColor(riverHeat) * river + vec3(0.025, 0.006, 0.003) * river * darkCrust;
vec3 crackEmit = lavaColor(crackHeat * 0.72) * crack * centerDim * (1.0 - river);
vec3 edgeBounce = vec3(0.42, 0.075, 0.010) * max(bankHalo, crackEdge * 0.22 * centerDim * outerFade) * (1.0 - molten);
sEmissive = (riverEmit + crackEmit + edgeBounce) * exp(-dist * 0.0045);`;

const EMBER_MOTION = /* glsl */ `
vec3 particlePosition(vec4 s, float t) {
  float life = 6.5 + 4.0 * s.z;
  float age = fract(s.y + t / life);
  float a = s.x * 6.2831;
  float r = 2.8 + sqrt(s.w) * 16.0;
  vec3 p = vec3(cos(a) * r, age * (5.0 + 4.5 * s.z), sin(a) * r);
  p.x += sin(age * 8.0 + s.w * 30.0) * 0.5 * age + age * 1.0;
  p.z += cos(age * 6.5 + s.x * 30.0) * 0.5 * age - age * 0.7;
  return p;
}
float particleAlpha(vec4 s, float t, vec3 p) {
  float life = 6.5 + 4.0 * s.z;
  float age = fract(s.y + t / life);
  float flicker = 0.65 + 0.35 * sin(t * (7.0 + 8.0 * s.w) + s.x * 50.0);
  return smoothstep(0.0, 0.06, age) * (1.0 - age) * flicker;
}`;

const MANIFEST: StageManifest = {
  exposure: 1.0,
  bloom: { strength: 0.24, radius: 0.42, threshold: 2.3 },
  vignette: 0.38,
  grade: { tint: [1.03, 0.99, 0.96], saturation: 1.06 },
  fog: { color: 0x200a05, density: 0.011 },
  environmentIntensity: 0.65,
  // Pale warm front-left key (42 deg elev) exposes props cleanly; elevated orange rim avoids specular wash on the centre floor.
  key: { color: 0xffd9b0, intensity: 3.75, direction: [-0.07, 0.67, 0.74], shadowRadius: 3 },
  fill: { color: 0xffa06a, intensity: 1.05, direction: [0.68, 0.36, 0.45] },
  rim: { color: 0xff621a, intensity: 2.6, direction: [-0.55, 0.46, -0.69] },
  contactShadow: 0.85,
  grid: 0xffb07a,
};

function canyonWallStrip(
  side: -1 | 1,
  layer: number,
  alongStart: number,
  alongEnd: number,
  baseAcross: number,
  spreadAcross: number,
  height: number,
  seed: number,
  cols = 28,
) {
  const positions: number[] = [];
  const wallUvs: number[] = [];
  const layers: number[] = [];
  const index: number[] = [];
  const rows = 3;
  const hash = (x: number) => {
    const s = Math.sin(x * 127.1 + seed * 311.7) * 43758.5453;
    return s - Math.floor(s);
  };
  for (let i = 0; i <= cols; i++) {
    const u = i / cols;
    const along = alongStart + (alongEnd - alongStart) * u;
    // Plant both ends cleanly into the gorge floor so cliffs rise naturally instead of floating.
    const rise = Math.min(1, u / 0.18) * Math.min(1, (1 - u) / 0.16);
    const crag =
      0.55 +
      0.32 * Math.sin(u * 11.5 + seed) +
      0.22 * Math.abs(Math.sin(u * 19.0 + seed * 1.9)) +
      0.16 * (hash(i * 1.7) - 0.5);
    const h = Math.max(0.2, height * rise * crag);
    const across = side * (baseAcross + spreadAcross * u + Math.sin(u * 5.5 + seed) * 2.0);
    for (let r = 0; r <= rows; r++) {
      const v = r / rows;
      // Slope strictly outward as height increases so the base sits solidly on the floor.
      const lean = side * (v * v * 2.8);
      const p = new THREE.Vector3()
        .addScaledVector(ACROSS, across + lean)
        .addScaledVector(ALONG, along)
        .setY(-1.6 + v * (h + 1.6));
      positions.push(p.x, p.y, p.z);
      wallUvs.push(u, v);
      layers.push(layer);
    }
    if (i < cols) {
      const a = i * (rows + 1);
      const b = a + (rows + 1);
      for (let r = 0; r < rows; r++) {
        if (side > 0) index.push(a + r, a + r + 1, b + r, a + r + 1, b + r + 1, b + r);
        else index.push(a + r, b + r, a + r + 1, a + r + 1, b + r, b + r + 1);
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("aWall", new THREE.Float32BufferAttribute(wallUvs, 2));
  geometry.setAttribute("aLayer", new THREE.Float32BufferAttribute(layers, 1));
  geometry.setIndex(index);
  return geometry;
}

export const build: ShowcaseBuilder = async (ctx) => {
  const group = new THREE.Group();
  group.name = "StageLava";
  const time = { value: 0 };

  const sky = createSkyDome(SKY, { uTime: time });
  group.add(sky);

  const ground = new THREE.Mesh(
    createGroundDisc(150, 64, 128),
    createSurfaceMaterial(
      { color: 0xffffff, roughness: 0.68, metalness: 0.03 },
      { uniforms: { uTime: time }, pars: GROUND, vertex: GROUND_VERTEX, surface: GROUND_SURFACE },
    ),
  );
  ground.name = "StageLavaGround";
  ground.receiveShadow = true;
  group.add(ground);

  // Three overlapping canyon silhouette layers on both far sides of the rift.
  const wallGeos: THREE.BufferGeometry[] = [];
  for (const side of [-1, 1] as const) {
    const s = side > 0 ? 1.3 : 4.7;
    wallGeos.push(canyonWallStrip(side, 0, 14, 48, 8.8, 5.5, 10.5, s + 0.5));
    wallGeos.push(canyonWallStrip(side, 1, 26, 78, 9.8, 10.5, 17.5, s + 2.9));
    wallGeos.push(canyonWallStrip(side, 2, 46, 118, 8.5, 14.5, 27.0, s + 6.1));
  }
  const canyon = new THREE.Mesh(
    mergeGeometries(wallGeos),
    new THREE.ShaderMaterial({
      uniforms: { uTime: time },
      vertexShader: CANYON_VERTEX,
      fragmentShader: CANYON_FRAGMENT,
      side: THREE.DoubleSide,
      fog: false,
    }),
  );
  for (const g of wallGeos) g.dispose();
  canyon.name = "StageLavaCanyon";
  group.add(canyon);

  const envTarget = captureEnvironment(ctx.renderer, [
    new THREE.Mesh(sky.geometry, sky.material),
    new THREE.Mesh(ground.geometry, ground.material),
    new THREE.Mesh(canyon.geometry, canyon.material),
  ]);

  const embers = createParticles({
    count: 2000,
    motion: EMBER_MOTION,
    size: 0.042,
    color: 0xff7a24,
    intensity: 4.5,
    additive: true,
    shape: "return pow(max(0.0, 1.0 - length(c)), 2.5);",
  });
  embers.setFraction(ctx.quality === "high" ? 1 : 0.5);
  group.add(embers.points);

  const lights = createLightRig(MANIFEST, ctx.quality, 12);
  group.add(lights.group);
  // Orange hemisphere ground colour so prop undersides glow warm orange from the lava below.
  const hemi = new THREE.HemisphereLight(0x321c18, 0xff5212, 0.95);
  group.add(hemi);
  // Flickering bounce from the river nearest the stage.
  const glow = new THREE.PointLight(0xff6218, 16, 17, 1.6);
  glow.position.set(-5.0, 0.75, -6.4);
  group.add(glow);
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
    reflections: [],
    update(timeSec, camera) {
      time.value = timeSec;
      ctx.renderer.getDrawingBufferSize(size);
      embers.update(timeSec, camera, size.y);
      glow.intensity = 16 * (0.82 + 0.11 * Math.sin(timeSec * 6.7) + 0.07 * Math.sin(timeSec * 12.3 + 1.4));
      lights.rim.intensity = MANIFEST.rim.intensity * (0.9 + 0.1 * Math.sin(timeSec * 1.9));
    },
    setQuality(q) {
      embers.setFraction(q === "high" ? 1 : 0.5);
      lights.setQuality(q);
      contact.setResolution(q === "high" ? 512 : 256);
    },
    dispose() {
      disposeTree(group);
      embers.dispose();
      lights.dispose();
      hemi.dispose();
      glow.dispose();
      contact.dispose();
      envTarget.dispose();
    },
  };
};
