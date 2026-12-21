import * as THREE from "three";
import { createEmitterResponse } from "./vfxEmitterResponse";
import { displayDecode } from "./displayShader";

export interface PostProcessor {
  render(scene: THREE.Scene, camera: THREE.Camera): void;
  setSize(width: number, height: number, pixelRatio: number): void;
  dispose(): void;
}

const POST_VERT = `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const POST_FRAG = `
precision highp float;
varying vec2 vUv;
uniform sampler2D tDiffuse;
uniform vec2 uTexel;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 acesFilm(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

vec3 sampleBright(vec2 uv) {
  vec3 c = texture2D(tDiffuse, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
  float l = luma(c);
  // High threshold so only truly incandescent cores (magma, lightning, fire) bloom softly
  float soft = smoothstep(0.54, 1.02, l);
  return c * soft;
}

void main() {
  vec3 base = texture2D(tDiffuse, vUv).rgb;

  // Dual-ring physical HDR bloom for incandescent highlights
  vec2 s1 = uTexel * 2.2;
  vec2 s2 = uTexel * 5.8;
  vec3 inner =
    sampleBright(vUv + vec2(s1.x, 0.0)) +
    sampleBright(vUv - vec2(s1.x, 0.0)) +
    sampleBright(vUv + vec2(0.0, s1.y)) +
    sampleBright(vUv - vec2(0.0, s1.y)) +
    sampleBright(vUv + s1 * 0.72) +
    sampleBright(vUv - s1 * 0.72) +
    sampleBright(vUv + vec2(s1.x, -s1.y) * 0.72) +
    sampleBright(vUv + vec2(-s1.x, s1.y) * 0.72);
  vec3 outer =
    sampleBright(vUv + vec2(s2.x, 0.0)) +
    sampleBright(vUv - vec2(s2.x, 0.0)) +
    sampleBright(vUv + vec2(0.0, s2.y)) +
    sampleBright(vUv - vec2(0.0, s2.y)) +
    sampleBright(vUv + s2 * 0.72) +
    sampleBright(vUv - s2 * 0.72);
  vec3 bloom = (inner / 8.0) * 0.58 + (outer / 6.0) * 0.42;

  vec3 col = (base + bloom * 0.46) * 1.12;
  col = acesFilm(col);

  // Subtle dark-edge framing without crushing dungeon stone detail
  float dist = length(vUv - 0.5);
  col *= 1.0 - smoothstep(0.42, 1.02, dist) * 0.24;

  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
`;

/**
 * Plain linear output for the VFX workshop: the scene is drawn into a half-float,
 * multisampled target, so translucent layers blend in linear light like Godot
 * Forward+, Unity's Linear colour space and Unreal, then written to the canvas
 * encoded as sRGB. Radiant materials use a soft HDR shoulder and optical spread.
 * Transparent bakes and all legacy effects retain the plain linear copy.
 */
export function createLinearOutput(
  renderer: THREE.WebGLRenderer,
  { alpha = false }: { alpha?: boolean } = {},
): PostProcessor {
  const target = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    samples: 4,
    depthBuffer: true,
    stencilBuffer: false,
  });
  // MeshBasicMaterial encodes to the canvas colour space; the target holds linear values.
  // With alpha, the copy keeps the target's coverage for a transparent canvas.
  const material = new THREE.MeshBasicMaterial({
    map: target.texture,
    toneMapped: false,
    depthTest: false,
    depthWrite: false,
    transparent: alpha,
    blending: alpha ? THREE.NoBlending : THREE.NormalBlending,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material);
  const quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  let response: ReturnType<typeof createEmitterResponse> | undefined;
  return {
    // Pixel for pixel with the canvas, so the copy never resamples.
    setSize() {
      const size = renderer.getDrawingBufferSize(new THREE.Vector2());
      target.setSize(Math.max(1, size.x), Math.max(1, size.y));
    },
    render(scene: THREE.Scene, camera: THREE.Camera) {
      const prevTarget = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      renderer.clear();
      renderer.render(scene, camera);
      let radiant=false;
      if(!alpha)scene.traverseVisible(node=>{if(node.userData.radiantAtlas)radiant=true;});
      if(radiant) {
        response??=createEmitterResponse(renderer,target);
        response.render(prevTarget);
      } else {
        renderer.setRenderTarget(prevTarget);
        renderer.render(quad, quadCamera);
      }
    },
    dispose() {
      response?.dispose();
      target.dispose();
      quad.geometry.dispose();
      material.dispose();
    },
  };
}

/**
 * Unified physically-grounded ACES Filmic + HDR bloom renderer.
 * No gimmick filter presets; every VFX relies on its own 3D geometry, shaders, and lighting.
 */
export function createPostProcessor(renderer: THREE.WebGLRenderer): PostProcessor {
  const target = new THREE.WebGLRenderTarget(1, 1, {
    type: THREE.HalfFloatType,
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    depthBuffer: true,
    stencilBuffer: false,
  });

  const quadScene = new THREE.Scene();
  const quadCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const material = new THREE.ShaderMaterial({
    uniforms: {
      tDiffuse: { value: target.texture },
      uTexel: { value: new THREE.Vector2(1 / 1280, 1 / 720) },
    },
    vertexShader: POST_VERT,
    fragmentShader: POST_FRAG,
    depthTest: false,
    depthWrite: false,
  });

  const quadGeo = new THREE.PlaneGeometry(2, 2);
  quadScene.add(new THREE.Mesh(quadGeo, material));

  return {
    setSize(width: number, height: number, pixelRatio: number) {
      const rw = Math.max(1, Math.round(width * pixelRatio));
      const rh = Math.max(1, Math.round(height * pixelRatio));
      target.setSize(rw, rh);
      material.uniforms.uTexel.value.set(1 / rw, 1 / rh);
    },
    render(scene: THREE.Scene, camera: THREE.Camera) {
      const prevTarget = renderer.getRenderTarget();
      renderer.setRenderTarget(target);
      renderer.clear();
      // This pass has always fed display-colour shaders' raw values to its curve.
      displayDecode.value = 0;
      try {
        renderer.render(scene, camera);
      } finally {
        displayDecode.value = 1;
      }

      renderer.setRenderTarget(prevTarget);
      material.uniforms.tDiffuse.value = target.texture;
      renderer.render(quadScene, quadCamera);
    },
    dispose() {
      target.dispose();
      quadGeo.dispose();
      material.dispose();
    },
  };
}
