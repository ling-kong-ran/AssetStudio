import * as THREE from "three";
import { bentAt, createBendBuffer } from "./bend";

// The picture of the workshop, without any post processing: what a game shows before it adds its own. Light is mixed in
// linear space with room above white, bent where layers refract, and cut off at the white of the screen.
const vertexShader = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
const fragmentShader = `varying vec2 vUv; uniform sampler2D source, bend; uniform float aspect; uniform bool bends;
${bentAt}
void main() {
  gl_FragColor = vec4(clamp(texture2D(source, bends ? bentAt(bend, vUv, aspect) : vUv).rgb, 0., 1.), 1.);
  #include <colorspace_fragment>
}`;

export function createEffectOutput(renderer: THREE.WebGLRenderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const bend = createBendBuffer(renderer);
  const screen = new THREE.ShaderMaterial({
    uniforms: { source: { value: target.texture }, bend: { value: bend.texture }, bends: { value: false }, aspect: { value: 1 } },
    vertexShader,
    fragmentShader,
    blending: THREE.NoBlending,
    depthTest: false,
    depthWrite: false,
    toneMapped: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), screen);
  quad.frustumCulled = false;
  const lens = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  return {
    setSize() {
      const size = renderer.getDrawingBufferSize(new THREE.Vector2()).max(new THREE.Vector2(1, 1));
      target.setSize(size.x, size.y);
      bend.setSize(size.x, size.y);
      screen.uniforms.aspect.value = size.x / size.y;
    },
    render(scene: THREE.Scene, camera: THREE.Camera) {
      const into = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      renderer.clear();
      renderer.render(scene, camera);
      screen.uniforms.bends.value = bend.draw(scene, camera);
      renderer.setRenderTarget(into);
      renderer.render(quad, lens);
    },
    dispose() {
      target.dispose();
      bend.dispose();
      screen.dispose();
      quad.geometry.dispose();
    },
  };
}
