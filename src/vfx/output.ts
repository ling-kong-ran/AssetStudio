import * as THREE from "three";
import { BEND_LAYER } from "./player";

// The picture of the effect workshop: drawn in linear light with room above white, bent where layers refract, then
// bloomed and brought to the screen with a film curve. Games do these three things in their own post processing.
const LEVELS = 6;
const quadVertex = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
const down = `varying vec2 vUv; uniform sampler2D source; uniform vec2 texel; uniform bool first;
vec3 s(vec2 o) { vec3 c = min(texture2D(source, vUv + o * texel).rgb, vec3(200.)); return first ? c / (1. + max(c.r, max(c.g, c.b)) * .02) : c; }
void main() {
  vec3 c = s(vec2(0.)) * 4. + s(vec2(-1.)) + s(vec2(1.)) + s(vec2(-1., 1.)) + s(vec2(1., -1.));
  gl_FragColor = vec4(c / 8., 1.);
}`;
const up = `varying vec2 vUv; uniform sampler2D source; uniform vec2 texel;
vec3 s(float x, float y) { return texture2D(source, vUv + vec2(x, y) * texel).rgb; }
void main() {
  gl_FragColor = vec4((s(-2., 0.) + s(2., 0.) + s(0., 2.) + s(0., -2.) + 2. * (s(-1., 1.) + s(1., 1.) + s(-1., -1.) + s(1., -1.))) / 12., 1.);
}`;
const finish = `varying vec2 vUv; uniform sampler2D source, bloom, bend; uniform float amount, aspect, exposure;
vec3 film(vec3 x) {
  const mat3 a = mat3(.59719, .076, .0284, .35458, .90834, .13383, .04823, .01566, .83777);
  const mat3 b = mat3(1.60475, -.10208, -.00327, -.53108, 1.10813, -.07276, -.07367, -.00605, 1.07602);
  x = a * x;
  x = (x * (x + .0245786) - .000090537) / (x * (.983729 * x + .432951) + .238081);
  return clamp(b * x, 0., 1.);
}
void main() {
  vec2 o = clamp(texture2D(bend, vUv).rg, -.12, .12);
  vec2 at = clamp(vUv - vec2(o.x / aspect, o.y), 0., 1.);
  vec3 c = mix(texture2D(source, at).rgb, texture2D(bloom, at).rgb, amount);
  gl_FragColor = vec4(film(c * exposure), 1.);
  #include <colorspace_fragment>
}`;

export function createEffectOutput(renderer: THREE.WebGLRenderer) {
  const options = { type: THREE.HalfFloatType, depthBuffer: false } as const;
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const bend = new THREE.WebGLRenderTarget(1, 1, options);
  const chain = Array.from({ length: LEVELS }, () => new THREE.WebGLRenderTarget(1, 1, options));
  const pass = (fragmentShader: string, uniforms: Record<string, THREE.IUniform>, blending: THREE.Blending = THREE.NoBlending) =>
    new THREE.ShaderMaterial({
      uniforms: { source: { value: null }, texel: { value: new THREE.Vector2() }, ...uniforms },
      vertexShader: quadVertex,
      fragmentShader,
      blending,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      transparent: blending !== THREE.NoBlending,
    });
  const shrink = pass(down, { first: { value: true } });
  const grow = pass(up, {}, THREE.AdditiveBlending);
  const last = pass(finish, {
    bloom: { value: chain[0].texture },
    bend: { value: bend.texture },
    amount: { value: 0.045 },
    aspect: { value: 1 },
    exposure: { value: 1.35 },
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), last);
  quad.frustumCulled = false;
  const lens = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const clearColor = new THREE.Color();
  function run(material: THREE.ShaderMaterial, source: THREE.WebGLRenderTarget, into: THREE.WebGLRenderTarget | null) {
    material.uniforms.source.value = source.texture;
    material.uniforms.texel.value.set(1 / source.width, 1 / source.height);
    quad.material = material;
    renderer.setRenderTarget(into);
    renderer.render(quad, lens);
  }
  return {
    setSize() {
      const size = renderer.getDrawingBufferSize(new THREE.Vector2()).max(new THREE.Vector2(1, 1));
      target.setSize(size.x, size.y);
      bend.setSize(size.x, size.y);
      chain.forEach((t, i) => t.setSize(Math.max(1, size.x >> (i + 1)), Math.max(1, size.y >> (i + 1))));
      last.uniforms.aspect.value = size.x / size.y;
    },
    render(scene: THREE.Scene, camera: THREE.Camera) {
      const into = renderer.getRenderTarget(), automatic = renderer.autoClear, mask = camera.layers.mask;
      renderer.getClearColor(clearColor);
      const clearAlpha = renderer.getClearAlpha(), background = scene.background;
      try {
        renderer.setRenderTarget(target);
        renderer.clear();
        renderer.render(scene, camera);
        // Only the bending layers, over a buffer that starts at "no change".
        camera.layers.set(BEND_LAYER);
        scene.background = null;
        renderer.setRenderTarget(bend);
        renderer.setClearColor(0, 0);
        renderer.clear();
        renderer.autoClear = false;
        renderer.shadowMap.autoUpdate = false;
        renderer.render(scene, camera);
      } finally {
        camera.layers.mask = mask;
        scene.background = background;
        renderer.shadowMap.autoUpdate = true;
        renderer.setClearColor(clearColor, clearAlpha);
      }
      chain.forEach((t, i) => {
        shrink.uniforms.first.value = i === 0;
        run(shrink, i ? chain[i - 1] : target, t);
      });
      for (let i = LEVELS - 1; i; i--) run(grow, chain[i], chain[i - 1]);
      run(last, target, into);
      renderer.autoClear = automatic;
      renderer.setRenderTarget(into);
    },
    dispose() {
      [target, bend, ...chain].forEach((t) => t.dispose());
      [shrink, grow, last].forEach((m) => m.dispose());
      quad.geometry.dispose();
    },
  };
}
