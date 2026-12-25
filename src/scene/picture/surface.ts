import * as THREE from "three";
import { GRAIN } from "./pass";

// What the materials of a scene get beside three.js's own shading: soft shadows from the picture of the lamps
// (lights.ts), ambient light that does not reach into corners (shade.ts), and haze. Each material keeps its own maps and
// values, and the shaders of materials outside of a scene are not touched.

/** The directions in which a haze that has the colour of the sky takes it, and the sky itself. */
export const SKY = /* glsl */ `
uniform sampler2D skyPicture;
uniform float skyLight;
uniform vec3 hazeColor;
uniform float hazeSky, hazeDensity, hazeFalloff;
vec3 skyAt(vec3 way, float blur) {
  return textureLod(skyPicture, vec2(atan(way.z, way.x) * .15915494 + .5, asin(clamp(way.y, -1., 1.)) * .31830989 + .5), blur).rgb * skyLight;
}
vec3 hazeAt(vec3 way) {
  return hazeSky > .5 ? skyAt(normalize(vec3(way.x, max(way.y, .01), way.z)), 4.) : hazeColor;
}
/** Share of the light that comes through the haze over this way from the eye. */
float throughHaze(float eyeHeight, vec3 way) {
  float far = length(way), rise = hazeFalloff * way.y;
  float thinner = abs(rise) < 1e-3 ? 1. - rise * .5 : (1. - exp(-clamp(rise, -40., 40.))) / rise;
  return exp(-min(60., hazeDensity * exp(-clamp(hazeFalloff * eyeHeight, -40., 40.)) * far * thinner));
}`;

const SHADOW = /* glsl */ `
uniform sampler2D lampDepth;
uniform highp sampler2DShadow lampTest;
uniform mat4 lampMatrix[LAMP_VIEWS];
uniform vec4 lampTile[LAMP_VIEWS];
uniform vec4 lampAbout[LAMP_VIEWS];
uniform float grainTurn;
${GRAIN}
vec2 leaf(int i, int count, float turn) {
  float angle = 2.39996323 * float(i) + turn;
  return sqrt((float(i) + .5) / float(count)) * vec2(cos(angle), sin(angle));
}
/** What the picture of a look holds for something this far away. */
float lampDepthOf(bool sun, float away, float near, float far) { return sun ? away / far : far * (away - near) / (away * (far - near)); }
/** How much of a lamp is seen from a place. The normal is that of the surface, without a map. */
float lampShare(int view, vec3 place, vec3 normal) {
  mat4 into = lampMatrix[view];
  vec4 tile = lampTile[view], about = lampAbout[view];
  bool sun = about.y == 0.;
  float reach = about.x, near = about.y, far = about.z;
  // The axes of the look in the scene; one metre along them takes share of the tile, for a lamp when it is a metre away.
  vec3 ahead = vec3(into[0].w, into[1].w, into[2].w);
  vec3 across = vec3(into[0].x, into[1].x, into[2].x) - .5 * ahead, up = vec3(into[0].y, into[1].y, into[2].y) - .5 * ahead;
  float share = length(across), pixel = about.w * (sun ? 1. : max(near, (into * vec4(place, 1.)).w));
  across /= share;
  up /= share;
  vec3 back = cross(across, up);
  float upright = dot(normal, back);
  vec4 seen = into * vec4(place + normal * pixel * (1. + 1.5 * sqrt(max(0., 1. - upright * upright))), 1.);
  vec3 at = seen.xyz / seen.w;
  if (seen.w <= 0. || at.z >= 1. || at.z < 0. || any(greaterThan(abs(at.xy - .5), vec2(.5)))) return 1.;
  float depth = sun ? at.z * far : seen.w;
  if (!sun) share /= seen.w;
  // How much deeper the plane of the surface lies for a metre along each axis.
  vec3 ray = sun ? -back : -back + (across * (at.x - .5) + up * (at.y - .5)) / (share * seen.w);
  vec2 lean = vec2(dot(normal, across), dot(normal, up)) / max(-dot(normal, ray), .2);
  float widest = .09 / share, turn = 6.2831853 * grain(gl_FragCoord.xy, grainTurn), wide = 1.5 * pixel;
  vec2 border = .5 / vec2(textureSize(lampDepth, 0)), low = tile.xy + border, high = tile.xy + tile.zw - border;
#if LOOK_UPS > 0
  float search = clamp(reach * (sun ? min(depth, 40.) : 2.), 2. * pixel, widest), found = 0., sum = 0.;
  for (int i = 0; i < LOOK_UPS; i++) {
    vec2 step = leaf(i, LOOK_UPS, turn) * search;
    float other = unpackRGBAToDepth(textureLod(lampDepth, clamp(tile.xy + (at.xy + step * share) * tile.zw, low, high), 0.));
    other = sun ? other * far : near * far / (far - other * (far - near));
    if (other < depth + dot(lean, step) - pixel * .5) { sum += other; found++; }
  }
  // Something narrow may stand between the looks: a pixel inside of a shadow would shine.
  if (found == 0.) return textureLod(lampTest, vec3(tile.xy + at.xy * tile.zw, lampDepthOf(sun, depth, near, far)), 0.);
  float nearer = sum / found;
  wide = clamp(reach * (depth - nearer) / (sun ? 1. : max(nearer, near)), wide, widest);
#endif
  float lit = 0.;
  for (int i = 0; i < TESTS; i++) {
    vec2 step = leaf(i, TESTS, turn + 1.) * wide;
    lit += textureLod(lampTest, vec3(clamp(tile.xy + (at.xy + step * share) * tile.zw, low, high), lampDepthOf(sun, depth + dot(lean, step), near, far)), 0.);
  }
  return lit / float(TESTS);
}
/** The smallest map of a sun that has the place, fading over into the next one. */
float sunShare(int first, vec3 place, vec3 normal) {
  if (first < 0) return 1.;
  float chance = grain(gl_FragCoord.yx + 17., grainTurn * 1.3247);
  for (int i = 0; i < CASCADES; i++) {
    vec3 at = abs((lampMatrix[first + i] * vec4(place, 1.)).xyz - .5);
    float edge = max(at.x, at.y);
    if (i == CASCADES - 1 ? edge < .5 : edge + .06 * chance < .45) return lampShare(first + i, place, normal);
  }
  return 1.;
}
/** The look at what the picture is of, and around it the one at everything the lamp shines on. */
float areaShare(int first, vec3 place, vec3 normal) {
  vec4 at = lampMatrix[first] * vec4(place, 1.);
  vec2 from = abs(at.xy / at.w - .5);
  bool inside = at.w > 0. && max(from.x, from.y) + .06 * grain(gl_FragCoord.yx + 17., grainTurn * 1.3247) < .45;
  return lampShare(inside ? first : first + 1, place, normal);
}
float pointShare(int first, vec3 place, vec3 lamp, vec3 normal) {
  vec3 way = place - lamp, size = abs(way);
  int side = size.x >= size.y && size.x >= size.z ? (way.x > 0. ? 0 : 1) : size.y >= size.z ? (way.y > 0. ? 2 : 3) : (way.z > 0. ? 4 : 5);
  return lampShare(first + side, place, normal);
}`;

const HEAD = /* glsl */ `
varying vec3 vAway;
${SKY}
uniform sampler2D cornerShade;
uniform float cornerScale;
uniform vec3 lightAround[9];
/** Lux from all sides on a surface that faces this way (lightTerms in picture.ts). three.js would look into its most blurred picture,
 * which gives too much weight to what is straight ahead: under a low sun the ground gets a fifth too little, a wall a quarter too much. */
vec3 lightOn(vec3 n) {
  vec3 sum = lightAround[0] + lightAround[1] * n.x + lightAround[2] * n.y + lightAround[3] * n.z + lightAround[4] * n.x * n.y + lightAround[5] * n.y * n.z
    + lightAround[6] * n.x * n.z + lightAround[7] * (3. * n.z * n.z - 1.) + lightAround[8] * (n.x * n.x - n.y * n.y);
  return max(sum, 0.);
}
/** Light from all around that reaches this pixel: 1 in the open. The picture is smaller, so its pixels count by their depth. */
float openness(float depth) {
  vec2 at = gl_FragCoord.xy * cornerScale - .5, part = fract(at);
  ivec2 low = ivec2(floor(at)), most = textureSize(cornerShade, 0) - 1;
  float sum = 0., all = 0.;
  for (int i = 0; i < 4; i++) {
    ivec2 step = ivec2(i & 1, i >> 1);
    vec2 found = texelFetch(cornerShade, clamp(low + step, ivec2(0), most), 0).rg;
    vec2 near = mix(1. - part, part, vec2(step));
    float weight = (near.x * near.y + .01) * exp(-60. * abs(found.g - depth) / depth);
    sum += found.r * weight;
    all += weight;
  }
  return all < 1e-3 ? 1. : mix(1., sum / all, min(1., all * 20.));
}
`;

/** Looks into a picture that is seen at a flat angle. */
const FLAT = 8;

/** Values of the set and of the picture that all its materials read. */
export type SurfaceUniforms = Record<string, THREE.IUniform>;
export interface SurfaceSettings {
  /** Looks for what stands in the way, and tests, for every soft shadow. No looks: every shadow is equally hard. */
  lookUps: number;
  tests: number;
  /** Views of lamps in the shadow picture. */
  views: number;
  cascades: number;
}

function replaced(source: string, what: string, by: string) {
  if (!source.includes(what)) throw new Error(`Shader without ${what.trim().slice(0, 60)}`);
  return source.replace(what, by);
}

const chunk = THREE.ShaderChunk;
/** three.js's own loops over the lamps, with the shadows of the set in place of its own. */
function lampLoops() {
  let text = chunk.lights_fragment_begin;
  const cut = (from: string, to: string, by: string) => {
    const a = text.indexOf(from), b = text.indexOf(to, a);
    if (a < 0 || b < 0) throw new Error("Light loops of three.js have changed");
    text = text.slice(0, a) + by + text.slice(b);
  };
  text = replaced(text, "IncidentLight directLight;", /* glsl */ `IncidentLight directLight;
  vec3 lampPlace = cameraPosition + vAway, lampNormal = inverseTransformDirection(nonPerturbedNormal, viewMatrix);`);
  // A side that is turned away is dark, also where bumps of its picture lean towards the lamp.
  const faced = (share: string) => `directLight.color *= dot(nonPerturbedNormal, directLight.direction) > 0. ? ${share} : 0.;`;
  const shares = (view: string, share: string) => `#if LAMP_VIEWS > 0
    if (${view} >= 0 && receiveShadow && directLight.visible) ${faced(share)}
    #endif`;
  text = replaced(text, "getPointLightInfo( pointLight, geometryPosition, directLight );", `getPointLightInfo( pointLight, geometryPosition, directLight );
    ${shares("pointView[ i ]", "pointShare(pointView[ i ], lampPlace, cameraPosition + (vec4(pointLight.position, 0.) * viewMatrix).xyz, lampNormal)")}`);
  text = replaced(text, "getSpotLightInfo( spotLight, geometryPosition, directLight );", `getSpotLightInfo( spotLight, geometryPosition, directLight );
    ${shares("spotView[ i ]", "lampShare(spotView[ i ], lampPlace, lampNormal)")}`);
  // The first sun is the one that only carries the shadow picture.
  cut("directionalLight = directionalLights[ i ];", "}\n\t#pragma unroll_loop_end", `#if UNROLLED_LOOP_INDEX > 0
    directionalLight = directionalLights[ i ];
    getDirectionalLightInfo( directionalLight, directLight );
    #if LAMP_VIEWS > 0
    if (receiveShadow) ${faced("sunShare(sunView[ i ], lampPlace, lampNormal)")}
    #endif
    RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
    #endif
  `);
  text = replaced(text, "rectAreaLight = rectAreaLights[ i ];", `rectAreaLight = rectAreaLights[ i ];
    #if LAMP_VIEWS > 0
    if (areaView[ i ] >= 0 && receiveShadow) rectAreaLight.color *= areaShare(areaView[ i ], lampPlace, lampNormal);
    #endif`);
  return text;
}
let loops: string | undefined;
const mapLights = () => replaced(chunk.lights_fragment_maps, "getIBLIrradiance( geometryNormal )", "lightOn( inverseTransformDirection( geometryNormal, viewMatrix ) )");

const CORNERS = /* glsl */ `
#include <aomap_fragment>
{
  float open = openness(vViewPosition.z);
  // Light that falls into a corner is sent on by its walls, more by bright ones.
  vec3 kept = material.diffuseColor, a = 2.0404 * kept - .3324, b = -4.7951 * kept + .6417, c = 2.7552 * kept + .6903;
  reflectedLight.indirectDiffuse *= max(vec3(open), ((open * a + b) * open + c) * open);
  reflectedLight.indirectSpecular *= computeSpecularOcclusion(saturate(dot(geometryNormal, geometryViewDir)), open, material.roughness);
  #ifdef USE_CLEARCOAT
  clearcoatSpecularIndirect *= open;
  #endif
  #ifdef USE_SHEEN
  sheenSpecularIndirect *= open;
  #endif
}`;
const HAZE = /* glsl */ `
if (hazeDensity > 0.) {
  float through = throughHaze(cameraPosition.y, vAway);
  gl_FragColor.rgb = gl_FragColor.rgb * through + hazeAt(normalize(vAway)) * (1. - through);
}`;

/**
 * Gives a material what a scene needs, once. Materials without light of the scene only get the haze; those of three.js's
 * standard kind get shadows and dark corners as well. The settings may change later; the material then needs an update.
 */
export function dress(material: THREE.Material, uniforms: SurfaceUniforms, settings: SurfaceSettings) {
  const { onBeforeCompile: before, customProgramCacheKey: key } = material;
  const own = key === THREE.Material.prototype.customProgramCacheKey ? before.toString() : null;
  const lit = material instanceof THREE.MeshStandardMaterial;
  material.onBeforeCompile = (shader, renderer) => {
    const { lookUps, tests, views, cascades } = settings;
    before.call(material, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = replaced(replaced(shader.vertexShader, "#include <common>", "#include <common>\nvarying vec3 vAway;"),
      "#include <fog_vertex>", "#include <fog_vertex>\nvAway = (vec4(mvPosition.xyz, 0.) * viewMatrix).xyz;");
    let text = shader.fragmentShader;
    if (lit) {
      loops ??= lampLoops();
      const heads = `#define LAMP_VIEWS ${views}\n#define LOOK_UPS ${lookUps}\n#define TESTS ${tests}\n#define CASCADES ${cascades}
#if NUM_POINT_LIGHTS > 0\nuniform int pointView[NUM_POINT_LIGHTS];\n#endif
#if NUM_SPOT_LIGHTS > 0\nuniform int spotView[NUM_SPOT_LIGHTS];\n#endif
#if NUM_DIR_LIGHTS > 0\nuniform int sunView[NUM_DIR_LIGHTS];\n#endif
#if NUM_RECT_AREA_LIGHTS > 0\nuniform int areaView[NUM_RECT_AREA_LIGHTS];\n#endif`;
      text = replaced(text, "#include <shadowmap_pars_fragment>", `#include <shadowmap_pars_fragment>\n${HEAD}\n${heads}\n#if LAMP_VIEWS > 0\n${SHADOW}\n#endif`);
      text = replaced(text, "#include <lights_fragment_begin>", loops);
      text = replaced(text, "#include <lights_fragment_maps>", mapLights());
      text = replaced(text, "#include <aomap_fragment>", CORNERS);
    } else text = replaced(text, "#include <common>", `#include <common>\nvarying vec3 vAway;\n${SKY}`);
    shader.fragmentShader = replaced(text, "#include <fog_fragment>", HAZE);
  };
  material.customProgramCacheKey = () => `${own ?? key.call(material)} scene ${lit} ${settings.lookUps} ${settings.tests} ${settings.views}`;
  // Floors are seen at flat angles, where a picture would smear a few metres from the camera.
  for (const map of Object.values(material)) if (map instanceof THREE.Texture) map.anisotropy = Math.max(map.anisotropy, FLAT);
  // The side towards the lamp throws the shadow, or light would shine through where a body touches the next one.
  if (material.side !== THREE.DoubleSide) material.shadowSide = THREE.DoubleSide;
  // Haze is part of the picture and not of the material.
  if ("fog" in material) material.fog = false;
  material.needsUpdate = true;
}
