import * as THREE from "three";

// The picture of the workshop, without any post processing: what a game shows before it adds its own. Light is mixed in
// linear space with room above white, and cut off at the white of the screen.
const vertexShader = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
const fragmentShader = `varying vec2 vUv; uniform sampler2D source;
void main() {
  gl_FragColor = vec4(clamp(texture2D(source, vUv).rgb, 0., 1.), 1.);
  #include <colorspace_fragment>
}`;

export function createEffectOutput(renderer: THREE.WebGLRenderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const screen = new THREE.ShaderMaterial({
    uniforms: { source: { value: target.texture } },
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
    },
    render(scene: THREE.Scene, camera: THREE.Camera) {
      const into = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      renderer.clear();
      renderer.render(scene, camera);
      renderer.setRenderTarget(into);
      renderer.render(quad, lens);
    },
    dispose() {
      target.dispose();
      screen.dispose();
      quad.geometry.dispose();
    },
  };
}
