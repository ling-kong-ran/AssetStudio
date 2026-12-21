// The effect material (docs/VFX_EFFECT_MATERIAL.md): one surface shader for art meshes,
// with every look in data (core_daemon/data/vfx_effect_materials.json). The shader
// computes a fixed list of generic features (rim, noise samples, bands, edges, highlights,
// rings, height) and each region of a mesh mixes them with its own weights:
//   b   = (B.phi) * (C.phi)
//   rgb = deep (D.phi + d1 b) + paint (P.phi + p1 b + p2 b^2) + light (L.phi + l1 b + l2 b^2 + l3 b^3)
//   a   = sat(A.phi + a1 b)
// Godot (bridges/vfx/effect.gd) implements the same lines; keep them identical.
import * as T from "three";
import data from "../../core_daemon/data/vfx_effect_materials.json" with { type: "json" };

export type EffectPass = keyof typeof data.passes;
export const FEATURE_COUNT = data.features.length;
// Features padded to whole vec4s; per region 6 vectors of features and 6 scalars.
const CHUNKS = Math.ceil(FEATURE_COUNT / 4);
const REGION = 6 * CHUNKS + 2;
const REGIONS = 4;

export const EFFECT_VERTEX = /* glsl */ `
uniform float aperture;
uniform float seed, phase, pulse, fade;
uniform vec3 smoothNormal, impact;
uniform vec4 wave1, wave2;
uniform float xyScale;
uniform vec4 nearCue;
uniform vec3 nearScale;
attribute vec3 detail;
varying vec3 vPos, vEye, vView, vDetail, vNormal;
varying vec2 vUv;
varying float vId, vNear;
float noiseId(float x) { return fract(52.982 * fract(0.06711*x + 0.00584*seed)); }
void main() {
  mat4 mv = modelViewMatrix * instanceMatrix;
  mat3 axes = mat3(mv);
  vec3 squares = vec3(dot(axes[0],axes[0]),dot(axes[1],axes[1]),dot(axes[2],axes[2]));
  vec3 camera = transpose(axes) * (isOrthographic ? vec3(0.,0.,1000.) : -mv[3].xyz) / squares;
  vec3 pos = position;
  // Depth cue: how far a piece's centre lies toward the viewer from a pivot on the
  // axis (nearCue = from, to, pivot height, on); near pieces may also grow
  // (nearScale = base, gain, pivot height of the piece).
  vNear = 0.;
  if (nearCue.w > 0.) {
    vec3 towardEye = normalize(transpose(mat3(modelViewMatrix)) * vec3(0., 0., 1.));
    vNear = smoothstep(nearCue.x, nearCue.y, dot(instanceMatrix[3].xyz - vec3(0., nearCue.z, 0.), towardEye));
    pos.y -= nearScale.z;
    pos *= nearScale.x + nearScale.y * vNear;
    pos.y += nearScale.z;
  }
  // A recessed opening sinks away from the viewer on either side.
  if (aperture > 0.) pos.z *= sign(camera.z);
  // Polar waves across a disc (amplitude, turns around, waves along the radius, speed).
  float r0 = length(pos.xy) * 2., a0 = 6.28318530718 * uv.x;
  pos.z += r0 * (wave1.x * sin(wave1.y * a0 - wave1.z * r0 + 6.28318530718 * wave1.w * phase)
               + wave2.x * cos(wave2.y * a0 - wave2.z * r0 + 6.28318530718 * wave2.w * phase));
  pos.xy *= xyScale;
  // Pieces lifted along their direction (detail) by the hit wave and the closing fade.
  if (impact.x + impact.y > 0.) {
    vec3 source = normalize(vec3(-.45 + .19 * sin(seed), .48, .83));
    float d = length(detail - source) - pulse * 2.36;
    float shock = exp2(-49. * d * d) * (1. - smoothstep(.84, 1., pulse));
    float release = fade * (impact.y + impact.z * fract(dot(detail, vec3(16., 17., 19.))));
    pos += detail * (impact.x * shock + release);
  }
  vPos = pos;
  vEye = camera - pos;
  vDetail = detail;
  vUv = uv;
  vId = noiseId(float(gl_InstanceID) + 13.81);
  vec4 view = mv * vec4(pos, 1.);
  vView = view.xyz;
  // Smooth closed shapes (an ellipsoid) take their normal from the position; faceted
  // pieces use the face normal from screen derivatives in the fragment.
  vNormal = smoothNormal.x > 0. ? normalize(axes * (normalize(pos * smoothNormal) / squares)) : vec3(0.);
  gl_Position = projectionMatrix * view;
}
`;

export const EFFECT_FRAGMENT = /* glsl */ `
uniform vec3 paint;
uniform sampler2D field;
uniform float phase, alpha, aperture, pulse, fade, seed;
uniform int mapMode, bandCoord, edgeMode, regionMode, ringSpace, hitSpace;
uniform vec3 mapU, mapV, lightDir, bandDir, dissolveMix;
uniform vec2 twist, scale1, scroll1, scale2, scroll2, facing, hitWake;
uniform float ringWarp, radiusScale, idShift, parallax1, parallax2, warp2, warp2y, bandWarp, bandWarpB, gleamWidth, rimPower, rimPower2, twistEps;
uniform vec4 band, band2, gleam, spark, rings, window, dissolve;
uniform vec2 offset1, offset2;
uniform vec4 weights[${REGIONS * REGION}];
varying vec3 vPos, vEye, vView, vDetail, vNormal;
varying vec2 vUv;
varying float vId, vNear;
const float tau = 6.28318530718;
float sat(float x) { return clamp(x, 0., 1.); }
float bell(float x) { return exp2(-x*x); }
float wsum(int base, vec4 phi[${CHUNKS}]) {
  float s = 0.;
  for (int i = 0; i < ${CHUNKS}; i++) s += dot(weights[base + i], phi[i]);
  return s;
}
void main() {
  vec3 V = normalize(-vView);
  vec3 N = dot(vNormal, vNormal) > .25 ? normalize(vNormal) : normalize(cross(dFdx(vView), dFdy(vView)));
  if (dot(N, V) < 0.) N = -N;
  vec3 sight = normalize(vEye);
  if (aperture > 0.) {
    if (abs(sight.z) < .001) discard;
    vec2 opening = vPos.xy - vPos.z * sight.xy / sight.z;
    if (length(opening) > aperture) discard;
  }
  float nv = abs(dot(N, V));
  float rim = 1. - nv;
  vec3 R = reflect(-V, N);
  vec3 bent = refract(-V, N, .763);
  float r = length(vPos.xy) * radiusScale;
  float ang = atan(vPos.y, vPos.x) / tau;
  vec2 base;
  if (mapMode == 0) base = vec2(dot(vPos, mapU), dot(vPos, mapV));
  else if (mapMode == 1) base = vec2(vUv.x - twist.x * (1. - r) + twist.y * log(twistEps + r), 1. - r);
  else if (mapMode == 2) base = vUv;
  else base = R.xy;
  vec2 id2 = vec2(vId, .7 * vId) * idShift;
  vec2 uv1 = base * scale1 + scroll1 * phase + parallax1 * bent.xy + id2 + offset1;
  vec2 uv2 = base * scale2 + scroll2 * phase - parallax2 * R.xy + id2 * scale2.x + offset2;
  vec3 f = texture2D(field, uv1).rgb;
  uv2 += vec2(warp2, warp2y) * (f.b - .5);
  vec3 g = texture2D(field, uv2).rgb;
  float height = sat(vPos.y);
  float coord = bandCoord == 0 ? height : bandCoord == 1 ? ang : bandCoord == 2 ? base.x
              : bandCoord == 3 ? dot(vPos, bandDir) : dot(vDetail, bandDir);
  float bandA = pow(.5 + .5 * cos(tau * (coord * band.x - band.y * phase + band.w * vId + bandWarp * f.r + bandWarpB * g.b)), band.z);
  float bandB = pow(.5 + .5 * cos(tau * (coord * band2.x - band2.y * phase + band2.w * vId + bandWarp * g.r)), band2.z);
  float edge = 0., bevel = 0.;
  if (edgeMode == 1) {
    vec3 e = vDetail / max(fwidth(vDetail), vec3(.0001));
    float nearest = min(e.x, min(e.y, e.z));
    edge = 1. - smoothstep(.04, .68, nearest);
    bevel = exp2(-1.42 * nearest);
  } else if (edgeMode == 2) {
    edge = 1. - smoothstep(.03, .09, min(vUv.x, 1. - vUv.x));
    bevel = bell((vUv.y - .5) * 4.);
  }
  float node = 0.;
  if (edgeMode == 3) {
    // Fan plates: u runs from the centre (0) to the rim (1), v across (-1..1).
    float pixel = max(.002, fwidth(vUv.x));
    float toEdge = 1. - vUv.x;
    edge = 1. - smoothstep(.009, .024 + pixel * .64, toEdge);
    bevel = bell((toEdge - .115) / (.019 + .39 * pixel));
    node = smoothstep(.77, .97, abs(vUv.y));
  }
  // Hit wave from a fixed point spreading with pulse, on the unit sphere or per piece.
  vec3 hp = hitSpace == 0 ? normalize(vPos) : vDetail;
  vec3 source = normalize(vec3(-.45 + .19 * sin(seed), .48, .83));
  float dist = length(hp - source) - pulse * 2.36;
  float live = 1. - smoothstep(.82, 1., pulse);
  float rand = fract(dot(vDetail, vec3(11.7, 21.33, 43.31)));
  float win = dot(window, window) > 0. ? smoothstep(window.x, window.y, r) * (1. - smoothstep(window.z, window.w, r)) : 1.;
  float gl = bell((dot(R, gleam.xyz) - gleam.w) * gleamWidth);
  float sp = pow(max(0., dot(R, normalize(spark.xyz))), spark.w);
  float ndl = dot(N, normalize(lightDir));
  // Rings on the surface, or on the local z = 0 plane where the view ray crosses it.
  float rr = r;
  if (ringSpace == 1) {
    float sz = abs(sight.z) < 1e-3 ? 1e-3 : sight.z;
    rr = length(vPos.xy - vPos.z / sz * sight.xy) * radiusScale;
  }
  rr += ringWarp * f.b;
  vec4 phi[${CHUNKS}];
  float x[${CHUNKS * 4}];
  x[0] = 1.; x[1] = rim; x[2] = pow(rim, rimPower); x[3] = f.r; x[4] = f.g; x[5] = f.b;
  x[6] = g.r; x[7] = g.g; x[8] = g.b; x[9] = bandA; x[10] = edge; x[11] = bevel;
  x[12] = gl; x[13] = sp; x[14] = height * height * height; x[15] = pow(1. - height, 7.);
  x[16] = bell((rr - rings.x) * rings.y); x[17] = bell((rr - rings.z) * rings.w); x[18] = ndl; x[19] = nv;
  x[20] = bandA * f.r; x[21] = f.r * g.r; x[22] = bandB;
  x[23] = gl_FrontFacing ? 1. : 0.; x[24] = bell(dist * 18.) * live; x[25] = bell((dist + hitWake.x) * hitWake.y) * live;
  x[26] = bell(length(vec2(dist, pulse * .87)) * 5.); x[27] = rand; x[28] = pow(rim, rimPower2);
  x[29] = bell((nv - facing.x) * facing.y); x[30] = win; x[31] = node;
  x[32] = 1. - fade; x[33] = vNear;
  for (int i = ${FEATURE_COUNT}; i < ${CHUNKS * 4}; i++) x[i] = 0.;
  for (int i = 0; i < ${CHUNKS}; i++) phi[i] = vec4(x[4*i], x[4*i+1], x[4*i+2], x[4*i+3]);
  int region = regionMode == 1 ? clamp(int(vDetail.x + .5), 0, ${REGIONS - 1}) : 0;
  int at = region * ${REGION};
  float D = wsum(at, phi), P = wsum(at + ${CHUNKS}, phi), L = wsum(at + ${2 * CHUNKS}, phi);
  float A = wsum(at + ${3 * CHUNKS}, phi);
  float b = wsum(at + ${4 * CHUNKS}, phi) * wsum(at + ${5 * CHUNKS}, phi);
  vec4 k0 = weights[at + ${6 * CHUNKS}], k1 = weights[at + ${6 * CHUNKS + 1}];
  // k0 = (p2, l2, l3, d1), k1 = (p1, l1, a1, -)
  vec3 light = mix(paint, vec3(1.), .55);
  vec3 deep = paint * mix(vec3(.59,.46,.43), vec3(.23,.32,1.), sat(paint.b*2.));
  vec3 rgb = deep * (D + k0.w * b) + paint * (P + k1.x * b + k0.x * b * b)
           + light * (L + k1.y * b + k0.y * b * b + k0.z * b * b * b);
  float coverage = sat(sat(A + k1.z * b) * alpha);
  // Optional radial window and dissolve by fade against noise, height and piece.
  if (window.w > 0.) coverage *= win;
  if (dissolve.x > 0.) {
    float hy = .5 + .5 * normalize(vPos).y;
    coverage *= smoothstep(fade * dissolve.x - dissolve.y, fade * dissolve.x + dissolve.z, dot(dissolveMix, vec3(f.r, hy, rand)));
  }
  if (coverage < .002) discard;
  gl_FragColor = vec4(max(rgb, vec3(0.)), coverage);
  #include <colorspace_fragment>
}
`;

/** Weights of one pass as vec4s: per region D, P, L, A, B, C (padded) then (p2,l2,l3,d1), (p1,l1,a1,0). */
export function packWeights(regions: Record<string, number[]>) {
  const out: T.Vector4[] = [];
  for (let region = 0; region < REGIONS; region++) {
    const w = regions[String(region)] ?? regions["0"];
    const k = FEATURE_COUNT;
    const pad = (start: number) => {
      const v = w.slice(start, start + k);
      while (v.length < CHUNKS * 4) v.push(0);
      for (let i = 0; i < CHUNKS; i++) out.push(new T.Vector4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]));
    };
    for (let m = 0; m < 6; m++) pad(m * k);
    const [p2, l2, l3, d1, p1, l1, a1 = 0] = w.slice(6 * k, 6 * k + 7);
    out.push(new T.Vector4(p2, l2, l3, d1), new T.Vector4(p1, l1, a1, 0));
  }
  return out;
}

export function effectSettings(pass: EffectPass) {
  return (data.passes[pass] as unknown as { settings: { depth?: boolean; frontOnly?: boolean } }).settings;
}

/** The uniforms of one effect pass, from its data entry. */
export function effectUniforms(pass: EffectPass, field: T.Texture) {
  const entry = data.passes[pass] as unknown as {
    settings: Record<string, number | number[] | boolean>;
    regions: Record<string, number[]>;
  };
  const s = entry.settings as Record<string, any>;
  const v2 = (a: number[]) => new T.Vector2(a[0], a[1]);
  const v3 = (a: number[]) => new T.Vector3(a[0], a[1], a[2]);
  const v4 = (a: number[]) => new T.Vector4(a[0], a[1], a[2], a[3]);
  return {
    paint: { value: new T.Color() },
    field: { value: field },
    phase: { value: 0 },
    pulse: { value: 0 },
    alpha: { value: 1 },
    fade: { value: 0 },
    seed: { value: 0 },
    aperture: { value: s.aperture ?? 0 },
    smoothNormal: { value: v3(s.smooth ?? [0, 0, 0]) },
    impact: { value: v3(s.impact ?? [0, 0, 0]) },
    wave1: { value: v4(s.wave1 ?? [0, 0, 0, 0]) },
    wave2: { value: v4(s.wave2 ?? [0, 0, 0, 0]) },
    xyScale: { value: s.xyScale ?? 1 },
    ringWarp: { value: s.ringWarp ?? 0 },
    nearCue: { value: v4(s.nearCue ?? [0, 0, 0, 0]) },
    nearScale: { value: v3(s.nearScale ?? [1, 0, 0]) },
    offset1: { value: v2(s.offset1 ?? [0, 0]) },
    offset2: { value: v2(s.offset2 ?? [0, 0]) },
    hitSpace: { value: s.hitSpace ?? 0 },
    bandDir: { value: v3(s.bandDir ?? [0, 1, 0]) },
    dissolveMix: { value: v3(s.dissolveMix ?? [0, 0, 0]) },
    facing: { value: v2(s.facing ?? [0, 0]) },
    hitWake: { value: v2(s.hitWake ?? [0.09, 4.5]) },
    rimPower2: { value: s.rimPower2 ?? 1 },
    twistEps: { value: s.twistEps ?? 0.026 },
    window: { value: v4(s.window ?? [0, 0, 0, 0]) },
    dissolve: { value: v4(s.dissolve ?? [0, 0, 0, 0]) },
    mapMode: { value: s.map },
    bandCoord: { value: s.bandCoord },
    edgeMode: { value: s.edge },
    regionMode: { value: s.regions ? 1 : 0 },
    ringSpace: { value: s.ringSpace ?? 0 },
    mapU: { value: v3(s.mapU) },
    mapV: { value: v3(s.mapV) },
    lightDir: { value: v3(s.light) },
    twist: { value: v2(s.twist) },
    scale1: { value: v2(s.scale1) },
    scroll1: { value: v2(s.scroll1) },
    scale2: { value: v2(s.scale2) },
    scroll2: { value: v2(s.scroll2) },
    radiusScale: { value: s.radius },
    idShift: { value: s.idShift },
    parallax1: { value: s.parallax1 },
    parallax2: { value: s.parallax2 },
    warp2: { value: s.warp2 ?? 0 },
    warp2y: { value: s.warp2y ?? 0 },
    bandWarpB: { value: s.bandWarpB ?? 0 },
    bandWarp: { value: s.bandWarp },
    gleamWidth: { value: s.gleamWidth },
    rimPower: { value: s.rimPower },
    band: { value: v4(s.band) },
    band2: { value: v4(s.band2 ?? [0, 0, 1, 0]) },
    gleam: { value: v4(s.gleam) },
    spark: { value: v4(s.spark) },
    rings: { value: v4(s.rings) },
    weights: { value: packWeights(entry.regions) },
  };
}
