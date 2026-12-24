import * as THREE from "three";
import { GRAIN, lightTarget, type Passes } from "./pass";

/** The part of the image that is the picture, from its upper left corner; the free view shows more around it. */
export interface Area {
  left: number;
  top: number;
  width: number;
  height: number;
}
/** What the camera is set to. `fStop` null: everything is sharp. Sensor in millimetres of height. */
export interface Lens {
  focus: number;
  fStop: number | null;
  sensor: number;
}

/** Share of the light that bloom 1 spreads around, over ever larger circles. */
export const BLOOM = 0.24;
const RINGS = 6;
/** Height of the picture in the smallest circle, so that they are as wide in a small picture as in a large one. */
const RING = 288;
/** Steps in which a picture is made that small, enough for one of 9216 lines. */
const STEPS = 4;
/** The largest blur, as share of the picture's height. */
const WIDEST = 0.035;

/** The fixed curve from light to the screen: the ACES filmic fit by Stephen Hill, as three.js, Godot and Unity have it. */
export const CURVE = /* glsl */ `
vec3 curve(vec3 light) {
  const mat3 into = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777);
  const mat3 back = mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602);
  vec3 v = into * (light / .6);
  return clamp(back * ((v * (v + .0245786) - .000090537) / (v * (.983729 * v + .432951) + .238081)), 0., 1.);
}`;

// Every tap counts as far as its own blur reaches this pixel, and what is sharp in front is not spread over what lies behind.
const BLUR = /* glsl */ `
${GRAIN}
varying vec2 vUv;
uniform sampler2D source;
uniform highp sampler2D depthPicture;
uniform vec2 size, clip;
uniform float focus, strength, widest, turn;
float awayAt(vec2 uv) {
  float d = textureLod(depthPicture, uv, 0.).r;
  return clip.x * clip.y / (clip.y * (1. - d) + clip.x * d);
}
float blurOf(float away) { return clamp(strength * abs(away - focus) / away, 0., widest); }
void main() {
  float away = awayAt(vUv), own = blurOf(away), all = 1.;
  vec3 light = min(textureLod(source, vUv, 0.).rgb, vec3(60.)), sum = light;
  float start = 6.2831853 * grain(gl_FragCoord.xy, turn);
  for (int i = 0; i < TAPS; i++) {
    float angle = 2.39996323 * float(i) + start, far = sqrt((float(i) + .5) / float(TAPS)) * widest;
    vec2 uv = vUv + vec2(cos(angle), sin(angle)) * far / size;
    float there = awayAt(uv), blur = blurOf(there);
    if (there > away) blur = min(blur, own * 2.);
    float reached = smoothstep(far - .5, far + .5, blur);
    sum += mix(sum / all, min(textureLod(source, uv, 0.).rgb, vec3(60.)), reached);
    all++;
  }
  gl_FragColor = vec4(sum / all, 1.);
}`;

const SMALLER = /* glsl */ `
varying vec2 vUv;
uniform sampler2D source;
uniform vec2 px;
uniform bool first;
vec3 at(float x, float y) { return textureLod(source, vUv + px * vec2(x, y), 0.).rgb; }
/** A single very bright pixel would flicker as a large spot. */
vec3 calm(vec3 light) { return first ? light / (1. + .05 * max(light.r, max(light.g, light.b))) : light; }
void main() {
  vec3 middle = calm(at(-1., -1.)) + calm(at(1., -1.)) + calm(at(-1., 1.)) + calm(at(1., 1.));
  vec3 sides = at(0., -2.) + at(0., 2.) + at(-2., 0.) + at(2., 0.), corners = at(-2., -2.) + at(2., -2.) + at(-2., 2.) + at(2., 2.);
  gl_FragColor = vec4(max(vec3(0.), middle * .125 + calm(at(0., 0.)) * .125 + calm(sides / 4.) * .25 + calm(corners / 4.) * .125), 1.);
}`;
const LARGER = /* glsl */ `
varying vec2 vUv;
uniform sampler2D source, sharper;
uniform vec2 px;
uniform float spread;
void main() {
  vec3 sum = vec3(0.);
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++)
    sum += textureLod(source, vUv + px * vec2(x, y), 0.).rgb * float((2 - abs(x)) * (2 - abs(y)));
  gl_FragColor = vec4(mix(textureLod(sharper, vUv, 0.).rgb, sum / 16., spread), 1.);
}`;

const DEVELOP = /* glsl */ `
varying vec2 vUv;
uniform sampler2D source, glow;
uniform float bloom, vignette, share;
uniform vec4 area;
${CURVE}
void main() {
  vec3 light = textureLod(source, vUv, 0.).rgb;
  if (bloom > 0.) light = mix(light, textureLod(glow, vUv, 0.).rgb, bloom);
  vec2 aside = (vUv - area.xy) / area.zw * 2. - 1.;
  float dark = 1. + vignette * min(1., dot(aside, aside) * .5);
  gl_FragColor = vec4(curve(light / (dark * dark)) * share, share);
}`;

const SHOW = /* glsl */ `
${GRAIN}
varying vec2 vUv;
uniform sampler2D source;
void main() {
  vec4 sum = textureLod(source, vUv, 0.);
  // Always written for a screen, also into a target.
  gl_FragColor = sRGBTransferOETF(vec4(sum.rgb / sum.a, 1.));
  // Half a step of noise keeps wide, slow changes of brightness from showing steps.
  gl_FragColor.rgb += (grain(gl_FragCoord.xy, 0.) - .5) / 255.;
}`;

/** Heights of an image, as shares of its own, in which its light is spread: those on the way to the circles, then the circles. */
export function ringsOf(area: number) {
  const way: number[] = [];
  for (let share = 0.5; share * area > RING && way.length < STEPS; share /= 2) way.push(share);
  return { way, rings: Array.from({ length: RINGS }, (_, i) => RING / area / 2 ** i) };
}

/** From light to the picture: what is out of focus, light that spreads in the lens, darker corners, the curve. */
export function createFinish(passes: Passes) {
  const blurred = lightTarget(), sum = lightTarget();
  const way = Array.from({ length: STEPS }, () => lightTarget()), down = Array.from({ length: RINGS }, () => lightTarget()), up = Array.from({ length: RINGS - 1 }, () => lightTarget());
  const texture = () => ({ value: null as THREE.Texture | null }), pair = () => ({ value: new THREE.Vector2() });
  const blur = passes.make({ source: texture(), depthPicture: texture(), size: pair(), clip: pair(), focus: { value: 1 }, strength: { value: 0 }, widest: { value: 0 }, turn: { value: 0 } }, BLUR);
  const smaller = passes.make({ source: texture(), px: pair(), first: { value: false } }, SMALLER);
  const larger = passes.make({ source: texture(), sharper: texture(), px: pair(), spread: { value: 0.6 } }, LARGER);
  const develop = passes.make({ source: texture(), glow: texture(), bloom: { value: 0 }, vignette: { value: 0 }, share: { value: 1 }, area: { value: new THREE.Vector4() } }, DEVELOP,
    { blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, transparent: true });
  const show = passes.make({ source: texture() }, SHOW);
  const all = [blurred, sum, ...way, ...down, ...up];
  return {
    targets: all,
    /** Looks around a pixel for what is out of focus. */
    setDetail(taps: number) {
      blur.defines = { TAPS: taps };
      blur.needsUpdate = true;
    },
    setSize(width: number, height: number) {
      blurred.setSize(width, height);
      sum.setSize(width, height);
    },
    /** Adds one picture to the others of the same moment. The first of them begins anew. */
    add(renderer: THREE.WebGLRenderer, light: THREE.Texture, depth: THREE.Texture, camera: THREE.PerspectiveCamera, area: Area, lens: Lens | null,
      { bloom, vignette }: { bloom: number; vignette: number }, turn: number) {
      const { width, height } = blurred;
      let from = light;
      if (lens?.fStop) {
        const half = Math.tan((camera.fov * Math.PI) / 360) * (area.height / height);
        // Diameter of a point far away on the sensor, as share of its height: focal length squared by f-stop and distance.
        const long = lens.sensor / 1000 / 2 / half, u = blur.uniforms;
        u.strength.value = ((long * long) / lens.fStop / Math.max(1e-3, lens.focus - long) / (lens.sensor / 1000) / 2) * area.height;
        u.widest.value = Math.min(u.strength.value * 8, WIDEST * area.height);
        u.focus.value = lens.focus;
        u.source.value = light;
        u.depthPicture.value = depth;
        u.size.value.set(width, height);
        u.clip.value.set(camera.near, camera.far);
        u.turn.value = turn;
        if (u.widest.value > 0.4) {
          passes.run(blur, blurred);
          from = blurred.texture;
        }
      }
      if (bloom > 0) {
        const { way: steps, rings } = ringsOf(area.height);
        const smallerInto = (target: THREE.WebGLRenderTarget, share: number) => {
          target.setSize(Math.max(1, Math.round(width * share)), Math.max(1, Math.round(height * share)));
          return target;
        };
        let source = from, w = width, h = height;
        for (const [i, target] of [...steps.map((share, i) => smallerInto(way[i], share)), ...rings.map((share, i) => smallerInto(down[i], share))].entries()) {
          smaller.uniforms.source.value = source;
          smaller.uniforms.px.value.set(1 / w, 1 / h);
          smaller.uniforms.first.value = i === 0;
          passes.run(smaller, target);
          ({ width: w, height: h } = target);
          source = target.texture;
        }
        for (const [i, target] of up.entries()) target.setSize(down[i].width, down[i].height);
        for (let i = RINGS - 2; i >= 0; i--) {
          const below = i === RINGS - 2 ? down[RINGS - 1] : up[i + 1];
          larger.uniforms.source.value = below.texture;
          larger.uniforms.sharper.value = down[i].texture;
          larger.uniforms.px.value.set(1 / below.width, 1 / below.height);
          passes.run(larger, up[i]);
        }
      }
      const u = develop.uniforms;
      u.source.value = from;
      u.glow.value = up[0].texture;
      u.bloom.value = bloom * BLOOM;
      u.vignette.value = vignette;
      u.area.value.set(area.left / width, 1 - (area.top + area.height) / height, area.width / width, area.height / height);
      if (turn === 0) {
        renderer.setRenderTarget(sum);
        const color = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha();
        renderer.setClearColor(0, 0);
        renderer.clear();
        renderer.setClearColor(color, alpha);
      }
      passes.run(develop, sum);
    },
    /** What was added so far, as the screen or a file takes it. */
    show(into: THREE.WebGLRenderTarget | null) {
      show.uniforms.source.value = sum.texture;
      passes.run(show, into);
    },
    dispose() {
      for (const target of all) target.dispose();
    },
  };
}
