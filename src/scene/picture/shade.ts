import * as THREE from "three";
import { BEND_ORDER } from "../../vfx/behind";
import { GRAIN, lightTarget, type Passes } from "./pass";

/** Metres within which things keep the light of the sky from each other, and the share of the picture's height it may take. */
const REACH = 1.6, MOST = 0.3;

const LOOK = /* glsl */ `
${GRAIN}
uniform highp sampler2D depthPicture;
uniform mat4 toPicture;
uniform vec2 clip;
uniform float turn, reach, most;
/** The place that a pixel of the depth stands for, at its very middle: between two of them a wide floor would shade itself. */
vec3 placeAt(ivec2 px) {
  vec2 all = vec2(textureSize(depthPicture, 0)), uv = (vec2(px) + .5) / all;
  float d = texelFetch(depthPicture, px, 0).r, away = clip.x * clip.y / (clip.y * (1. - d) + clip.x * d);
  return vec3((uv * 2. - 1. + toPicture[2].xy) / vec2(toPicture[0].x, toPicture[1].y), -1.) * away;
}`;

// Ground-truth ambient occlusion (Jimenez, Wu, Pesce, Jarabo, 2016): how much of the half ball over a point is open,
// found from the horizon in a few directions.
const OPEN = /* glsl */ `
${LOOK}
void main() {
  ivec2 last = textureSize(depthPicture, 0) - 1, px = min(ivec2(gl_FragCoord.xy) * 2, last);
  if (texelFetch(depthPicture, px, 0).r >= 1.) { gl_FragColor = vec4(1., 1e4, 0., 1.); return; }
  vec3 here = placeAt(px);
  // The normal from those neighbours that lie on the same surface.
  vec3 l = placeAt(max(px - ivec2(1, 0), 0)), r = placeAt(min(px + ivec2(1, 0), last)), b = placeAt(max(px - ivec2(0, 1), 0)), t = placeAt(min(px + ivec2(0, 1), last));
  bool left = px.x > 0 && (px.x == last.x || abs(l.z - here.z) < abs(r.z - here.z)), below = px.y > 0 && (px.y == last.y || abs(b.z - here.z) < abs(t.z - here.z));
  vec3 dx = left ? here - l : r - here, dy = below ? here - b : t - here;
  vec3 normal = normalize(cross(dx, dy)), eye = normalize(-here);
  here += normal * .0015 * -here.z;
  float high = toPicture[1][1] * .5 / -here.z;
  float radius = min(reach, most / high), wide = radius * high * float(last.y + 1);
  float noise = grain(gl_FragCoord.xy, turn), other = grain(gl_FragCoord.yx + 11., turn * 1.3247);
  float open = 0.;
  for (int s = 0; s < SLICES; s++) {
    float angle = (float(s) + noise) * 3.14159265 / float(SLICES);
    vec3 way = vec3(cos(angle), sin(angle), 0.);
    vec3 side = way - dot(way, eye) * eye, axis = normalize(cross(way, eye));
    vec3 flat_ = normal - axis * dot(normal, axis);
    float share = length(flat_), cosine = clamp(dot(flat_, eye) / max(share, 1e-4), -1., 1.);
    float lean = sign(dot(side, flat_)) * acos(cosine);
    float horizon[2];
    for (int e = 0; e < 2; e++) {
      float to = e == 0 ? -1. : 1., lowest = cos(lean + to * 1.5707963), top = lowest;
      for (int i = 0; i < STEPS; i++) {
        float part = (float(i) + other) / float(STEPS);
        ivec2 at = px + ivec2(round(to * way.xy * max(part * part * wide, float(i) + 2.)));
        if (any(lessThan(at, ivec2(0))) || any(greaterThan(at, last))) break;
        vec3 there = placeAt(at) - here;
        float far = length(there);
        top = max(top, mix(lowest, dot(there / max(far, 1e-4), eye), clamp(2. - 2. * far / radius, 0., 1.)));
      }
      horizon[e] = to * acos(clamp(top, -1., 1.));
    }
    for (int e = 0; e < 2; e++) {
      float h = lean + clamp(horizon[e] - lean, -1.5707963, 1.5707963);
      open += share * .25 * (cosine + 2. * h * sin(lean) - cos(2. * h - lean));
    }
  }
  gl_FragColor = vec4(clamp(open / float(SLICES), 0., 1.), -here.z, 0., 1.);
}`.replaceAll("flat_", "flattened");

const SMOOTH = /* glsl */ `
varying vec2 vUv;
uniform sampler2D source;
uniform vec2 along;
void main() {
  vec2 here = texture2D(source, vUv).rg;
  float sum = here.r, all = 1.;
  for (int i = -3; i <= 3; i++) {
    if (i == 0) continue;
    vec2 there = texture2D(source, vUv + along * float(i)).rg;
    float weight = exp(-.12 * float(i * i) - 40. * abs(there.g - here.g) / here.g);
    sum += there.r * weight;
    all += weight;
  }
  gl_FragColor = vec4(sum / all, here.g, 0., 1.);
}`;

/** What stands in front of what: solid things only, without what effects bring. */
export function solid(o: THREE.Object3D): o is THREE.Mesh {
  if (!(o instanceof THREE.Mesh) || o.renderOrder >= BEND_ORDER) return false;
  return [o.material].flat().every((m: THREE.Material) => !m.transparent && !m.alphaTest && !m.alphaHash && m.depthWrite && m.colorWrite && !(m as THREE.MeshPhysicalMaterial).transmission);
}

/** Finds the places that light from all around does not reach. */
export function createCornerShade(renderer: THREE.WebGLRenderer, passes: Passes) {
  const depth = new THREE.WebGLRenderTarget(1, 1, { depthTexture: new THREE.DepthTexture(1, 1) });
  const targets = [lightTarget(), lightTarget()];
  for (const target of targets) target.texture.format = THREE.RGFormat;
  const plain = new THREE.MeshBasicMaterial({ colorWrite: false, side: THREE.DoubleSide });
  const open = passes.make({
    depthPicture: { value: depth.depthTexture }, toPicture: { value: new THREE.Matrix4() },
    clip: { value: new THREE.Vector2() }, turn: { value: 0 }, reach: { value: REACH }, most: { value: MOST },
  }, OPEN);
  const smooth = passes.make({ source: { value: null as THREE.Texture | null }, along: { value: new THREE.Vector2() } }, SMOOTH);
  const hidden: THREE.Object3D[] = [];
  return {
    get texture() {
      return targets[0].texture;
    },
    /** Directions that are looked into from every pixel, and looks along each way. */
    setDetail(slices: number, steps: number) {
      open.defines = { SLICES: slices, STEPS: steps };
      open.needsUpdate = true;
    },
    setSize(width: number, height: number) {
      depth.setSize(width, height);
      for (const target of targets) target.setSize(Math.ceil(width / 2), Math.ceil(height / 2));
    },
    /** `share`: of the height of the image that is the picture. */
    render(scene: THREE.Scene, camera: THREE.PerspectiveCamera, turn: number, share: number) {
      scene.traverseVisible((o) => {
        if ((o instanceof THREE.Mesh || o instanceof THREE.Line || o instanceof THREE.Points || o instanceof THREE.Sprite) && !solid(o)) hidden.push(o);
      });
      for (const o of hidden) o.visible = false;
      const { overrideMaterial, background } = scene, shadows = renderer.shadowMap.autoUpdate;
      scene.overrideMaterial = plain;
      scene.background = null;
      renderer.shadowMap.autoUpdate = false;
      renderer.setRenderTarget(depth);
      renderer.clear();
      renderer.render(scene, camera);
      Object.assign(scene, { overrideMaterial, background });
      renderer.shadowMap.autoUpdate = shadows;
      for (const o of hidden) o.visible = true;
      hidden.length = 0;
      const { width, height } = targets[0], u = open.uniforms;
      u.toPicture.value.copy(camera.projectionMatrix);
      u.clip.value.set(camera.near, camera.far);
      u.turn.value = turn;
      u.most.value = MOST * share;
      passes.run(open, targets[0]);
      for (const [from, to, x, y] of [[0, 1, 1 / width, 0], [1, 0, 0, 1 / height]] as const) {
        smooth.uniforms.source.value = targets[from].texture;
        smooth.uniforms.along.value.set(x, y);
        passes.run(smooth, targets[to]);
      }
    },
    dispose() {
      depth.depthTexture?.dispose();
      depth.dispose();
      for (const target of targets) target.dispose();
      plain.dispose();
    },
  };
}
