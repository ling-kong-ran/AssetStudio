import * as THREE from "three";

// The picture of the workshop, without any post processing: what a game shows before it adds its own. Light is mixed in
// linear space with room above white, and cut off at the white of the screen.
const vertexShader = `varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }`;
export type Inspection = { channel: "final" | "rgb" | "alpha" | "depth"; ev: number };
export const neutral: Inspection = { channel: "final", ev: 0 };
let current = neutral;
const listeners = new Set<() => void>();
// Editor display only. Review players and prototype cameras own their inspection state.
export const inspection = {
  listen(update: () => void) {
    listeners.add(update);
    return () => { listeners.delete(update); };
  },
  current: () => current,
  set(next: Inspection) {
    current = next;
    listeners.forEach(update => update());
  },
  reset: () => inspection.set(neutral),
};

const fragmentShader = `varying vec2 vUv; uniform sampler2D source;
uniform sampler2D zBuffer;
uniform int mode;
uniform float gain;
void main() {
  vec4 color = texture2D(source, vUv);
  vec3 value = mode == 2 ? vec3(color.a) : mode == 3 ? vec3(sqrt(1. - texture2D(zBuffer, vUv).x)) :
               mode == 4 ? max(color.rgb, vec3(color.a)) : color.rgb * gain;
  gl_FragColor = vec4(clamp(value, 0., 1.), 1.);
  #include <colorspace_fragment>
}`;

export function createEffectOutput(renderer: THREE.WebGLRenderer) {
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 });
  const depth = new THREE.WebGLRenderTarget(1, 1, { depthTexture: new THREE.DepthTexture(1, 1) });
  const screen = new THREE.ShaderMaterial({
    uniforms: { source: { value: target.texture }, zBuffer: { value: null }, mode: { value: 0 }, gain: { value: 1 } },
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
    render(scene: THREE.Scene, camera: THREE.Camera, view: Inspection | { channel: "coverage"; ev: 0 } = neutral) {
      const into = renderer.getRenderTarget();
      const mode = { final: 0, rgb: 1, alpha: 2, depth: 3, coverage: 4 }[view.channel];
      const background = scene.background, clear = renderer.getClearAlpha();
      const muted = new Set<THREE.Material>();
      const isolate = mode === 1 || mode === 2 || mode === 4;
      if (isolate) {
        // Preserve opaque occlusion, remove the stage's own colour and alpha. Additive light
        // legitimately contributes RGB with zero alpha.
        scene.background = null;
        renderer.setClearAlpha(0);
        scene.traverseVisible(object => {
          const material = (object as THREE.Mesh).material;
          if (!material || object.userData.layer !== undefined) return;
          for (const m of [material].flat()) if (m.colorWrite) muted.add(m);
        });
        muted.forEach(m => { m.colorWrite = false; });
      }
      if (mode === 3) depth.setSize(target.width, target.height);
      try {
        renderer.setRenderTarget(mode === 3 ? depth : target);
        renderer.clear();
        renderer.render(scene, camera);
      } finally {
        renderer.setRenderTarget(into);
        if (isolate) {
          scene.background = background;
          renderer.setClearAlpha(clear);
        }
        muted.forEach(m => { m.colorWrite = true; });
      }
      screen.uniforms.mode.value = mode;
      screen.uniforms.gain.value = Math.pow(2, view.ev);
      screen.uniforms.zBuffer.value = mode === 3 ? depth.depthTexture : null;
      renderer.render(quad, lens);
    },
    dispose() {
      depth.dispose();
      target.dispose();
      screen.dispose();
      quad.geometry.dispose();
    },
  };
}
