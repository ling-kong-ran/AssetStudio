import * as THREE from "three";

const vertexShader = "varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }";

/** A value from 0 to 1 for every pixel that differs from its neighbours; those of the layers of one picture are spread evenly. */
export const GRAIN = /* glsl */ `
float grain(vec2 at, float layer) { return fract(52.9829189 * fract(dot(at, vec2(.06711056, .00583715))) + layer * .61803399); }`;

/** Draws over a whole target with one shader after the other. */
export function createPasses(renderer: THREE.WebGLRenderer) {
  const triangle = new THREE.BufferGeometry();
  triangle.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  triangle.setAttribute("uv", new THREE.BufferAttribute(new Float32Array([0, 0, 2, 0, 0, 2]), 2));
  const mesh = new THREE.Mesh(triangle);
  mesh.frustumCulled = false;
  const lens = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1), made: THREE.ShaderMaterial[] = [];
  return {
    make<U extends Record<string, THREE.IUniform>>(uniforms: U, fragmentShader: string, more: THREE.ShaderMaterialParameters = {}) {
      const material = new THREE.ShaderMaterial({ uniforms, vertexShader, fragmentShader, depthTest: false, depthWrite: false, toneMapped: false, blending: THREE.NoBlending, ...more });
      made.push(material);
      return material as THREE.ShaderMaterial & { uniforms: U };
    },
    run(material: THREE.ShaderMaterial, into: THREE.WebGLRenderTarget | null) {
      const shadows = renderer.shadowMap.autoUpdate, clear = renderer.autoClear;
      renderer.shadowMap.autoUpdate = renderer.autoClear = false;
      renderer.setRenderTarget(into);
      mesh.material = material;
      renderer.render(mesh, lens);
      renderer.shadowMap.autoUpdate = shadows;
      renderer.autoClear = clear;
    },
    dispose() {
      triangle.dispose();
      for (const material of made) material.dispose();
    },
  };
}
export type Passes = ReturnType<typeof createPasses>;

/** A picture in linear light, with room above white. */
export function lightTarget(more: THREE.RenderTargetOptions = {}) {
  return new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false, ...more });
}
