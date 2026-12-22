import * as THREE from "three";

// Worn stone slabs with a metre grid. A standard material, so that every lamp in the scene lights it: what an effect
// does to the ground around it can only be judged on ground that takes light and shadow like a game's.
const HEAD = /* glsl */ `
varying vec3 vFloor;
uniform float uGrid;
float floorHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float floorNoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(floorHash(i), floorHash(i + vec2(1, 0)), f.x), mix(floorHash(i + vec2(0, 1)), floorHash(i + vec2(1, 1)), f.x), f.y);
}
float floorFbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) { v += a * floorNoise(p); p = mat2(0.8, 0.6, -0.6, 0.8) * p * 2.04 + vec2(17.3, 31.7); a *= 0.5; }
  return v;
}
float slabHeight(vec2 p) {
  vec2 slab = p * 0.55, cell = floor(slab), f = fract(slab), edge = min(f, 1.0 - f);
  float seam = smoothstep(0.0, 0.045, min(edge.x, edge.y) + (floorHash(cell) - 0.5) * 0.015);
  float grain = floorFbm(p * 1.85) * 0.65 + floorFbm(p * 5.2) * 0.35;
  return (0.28 + grain * 0.72 + (floorHash(cell + 9.2) - 0.5) * 0.18) * (0.55 + 0.45 * seam);
}
float gridLines(vec2 p) {
  vec2 d = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(0.0001));
  return 1.0 - min(min(d.x, d.y), 1.0);
}`;

export function createWorkshopFloor() {
  const grid = { value: 1 };
  const geometry = new THREE.PlaneGeometry(160, 160).rotateX(-Math.PI / 2);
  const material = new THREE.MeshStandardMaterial({ color: 0xffffff, metalness: 0, envMapIntensity: 0.25 });
  material.onBeforeCompile = (shader) => {
    shader.uniforms.uGrid = grid;
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\nvarying vec3 vFloor;")
      .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFloor = (modelMatrix * vec4(position, 1.0)).xyz;");
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\n" + HEAD)
      .replace("#include <map_fragment>", /* glsl */ `
vec2 floorAt = vFloor.xz;
float stone = slabHeight(floorAt);
float worn = smoothstep(0.4, 0.8, floorFbm(floorAt * 0.42 + vec2(4.2, -3.1)));
diffuseColor.rgb = mix(vec3(0.045), vec3(0.115), stone) * mix(1.0, 0.8, worn);`)
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = mix(0.95, 0.84, worn);")
      .replace("#include <normal_fragment_maps>", /* glsl */ `
{
  // The relief fades where a pixel covers more than the grain, which would only flicker.
  float fine = 1.0 - smoothstep(0.02, 0.12, max(fwidth(floorAt.x), fwidth(floorAt.y)));
  float hx = slabHeight(floorAt + vec2(0.06, 0.0)), hz = slabHeight(floorAt + vec2(0.0, 0.06));
  normal = normalize((viewMatrix * vec4(normalize(vec3((stone - hx) * 1.45 * fine, 1.0, (stone - hz) * 1.45 * fine)), 0.0)).xyz);
}`)
      .replace("#include <emissivemap_fragment>", /* glsl */ `
totalEmissiveRadiance += vec3(0.05) * (gridLines(floorAt) * 0.4 + gridLines(floorAt * 0.2)) * exp(-length(floorAt) * 0.05) * uGrid;`);
  };
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.y = -0.045;
  mesh.receiveShadow = true;
  return {
    mesh,
    setGrid(on: boolean) {
      grid.value = on ? 1 : 0;
    },
    dispose() {
      geometry.dispose();
      material.dispose();
    },
  };
}
