/* GLSL shared by the showcase stages: hashing, value noise, fbm and cellular noise. Cheap ALU noise
   (no textures), so every stage stays one fetch-free shader per surface. */

export const NOISE = /* glsl */ `
float stHash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec2 stHash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
float stHash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}
float stNoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(stHash12(i), stHash12(i + vec2(1.0, 0.0)), u.x),
             mix(stHash12(i + vec2(0.0, 1.0)), stHash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float stNoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  vec3 u = f * f * (3.0 - 2.0 * f);
  float a = mix(mix(stHash13(i), stHash13(i + vec3(1, 0, 0)), u.x), mix(stHash13(i + vec3(0, 1, 0)), stHash13(i + vec3(1, 1, 0)), u.x), u.y);
  float b = mix(mix(stHash13(i + vec3(0, 0, 1)), stHash13(i + vec3(1, 0, 1)), u.x), mix(stHash13(i + vec3(0, 1, 1)), stHash13(i + vec3(1, 1, 1)), u.x), u.y);
  return mix(a, b, u.z);
}
const mat2 ST_ROT = mat2(0.80, 0.60, -0.60, 0.80);
float stFbm(vec2 p, int octaves) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 6; i++) {
    if (i >= octaves) break;
    v += a * stNoise(p);
    p = ST_ROT * p * 2.03 + 17.1;
    a *= 0.5;
  }
  return v;
}
float stFbm3(vec3 p, int octaves) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 5; i++) {
    if (i >= octaves) break;
    v += a * stNoise3(p);
    p = p * 2.02 + vec3(17.1, 31.7, 11.3);
    a *= 0.5;
  }
  return v;
}
// Cellular noise: x = distance to the nearest feature point, y = to the second nearest, zw = id of the nearest cell.
vec4 stCells(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  float d1 = 8.0;
  float d2 = 8.0;
  vec2 id = vec2(0.0);
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      vec2 g = vec2(float(x), float(y));
      vec2 o = stHash22(i + g);
      vec2 r = g + o - f;
      float d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; id = i + g; }
      else if (d < d2) { d2 = d; }
    }
  }
  return vec4(sqrt(d1), sqrt(d2), id);
}
`;
