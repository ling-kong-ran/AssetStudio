import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { ShaderPass } from "three/addons/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import type { StageManifest, StageQuality } from "./types";

/* Cinematic finish of the director's showcase stages: bloom, vignette, ACES filmic tone mapping at the stage's
   exposure. Only the showcase stages use it; the studio, the darkroom and the VFX workshop keep the reference
   finish of postProcess.ts that effect previews are matched against. */

// Clamps the HDR frame (a mirror-sharp sun glint can overflow half floats, and bloom would spread the
// infinity over the frame) and darkens the corners.
const GradeShader = {
  name: "StageGrade",
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    amount: { value: 0.3 },
    tint: { value: new THREE.Vector3(1, 1, 1) },
    saturation: { value: 1 },
  },
  vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`,
  fragmentShader: /* glsl */ `
uniform sampler2D tDiffuse;
uniform float amount;
uniform vec3 tint;
uniform float saturation;
varying vec2 vUv;
void main() {
  vec4 c = texture2D(tDiffuse, vUv);
  if (c.r != c.r || c.g != c.g || c.b != c.b) c.rgb = vec3(0.0);
  // Hue-preserving ceiling: single blazing pixels would bloom into blocks.
  c.rgb = max(c.rgb, 0.0);
  c.rgb *= min(1.0, 12.0 / max(max(c.r, max(c.g, c.b)), 1e-4));
  float l = dot(c.rgb, vec3(0.2126, 0.7152, 0.0722));
  c.rgb = max(mix(vec3(l), c.rgb, saturation), 0.0) * tint;
  vec2 d = (vUv - 0.5) * vec2(1.0, 0.82);
  c.rgb *= 1.0 - amount * smoothstep(0.18, 0.78, dot(d, d) * 2.2);
  gl_FragColor = c;
}`,
};

export class StageFinish {
  private composer: EffectComposer;
  private readonly renderPass: RenderPass;
  private readonly bloom: UnrealBloomPass;
  private readonly grade: ShaderPass;
  private readonly output = new OutputPass();
  private readonly size = new THREE.Vector2();
  private width = 0;
  private height = 0;
  private quality: StageQuality;

  constructor(
    private readonly renderer: THREE.WebGLRenderer,
    quality: StageQuality,
  ) {
    this.quality = quality;
    this.composer = this.createComposer();
    this.renderPass = new RenderPass(new THREE.Scene(), new THREE.PerspectiveCamera());
    this.bloom = new UnrealBloomPass(new THREE.Vector2(256, 256), 0.5, 0.4, 1);
    this.grade = new ShaderPass(GradeShader);
    this.composer.addPass(this.renderPass);
    this.composer.addPass(this.grade);
    this.composer.addPass(this.bloom);
    this.composer.addPass(this.output);
  }

  private createComposer() {
    // Multisampled on high quality: the default framebuffer's antialiasing does not reach render targets.
    const target = new THREE.WebGLRenderTarget(1, 1, {
      type: THREE.HalfFloatType,
      samples: this.quality === "high" ? 4 : 0,
    });
    return new EffectComposer(this.renderer, target);
  }

  setQuality(quality: StageQuality) {
    if (quality === this.quality) return;
    this.quality = quality;
    const passes = this.composer.passes.slice();
    this.composer.dispose();
    this.composer = this.createComposer();
    for (const pass of passes) this.composer.addPass(pass);
    this.width = this.height = 0;
  }

  /** Renders the frame; `cinematic` false keeps tone mapping and exposure but drops bloom and vignette. */
  render(scene: THREE.Scene, camera: THREE.Camera, manifest: StageManifest, cinematic: boolean) {
    const renderer = this.renderer;
    renderer.getDrawingBufferSize(this.size);
    if (this.size.x !== this.width || this.size.y !== this.height) {
      this.width = this.size.x;
      this.height = this.size.y;
      this.composer.setPixelRatio(1);
      this.composer.setSize(this.width, this.height);
      // Bloom works from half resolution on high and quarter on balanced.
      const div = this.quality === "high" ? 1 : 2;
      this.bloom.setSize(Math.round(this.width / div), Math.round(this.height / div));
    }
    this.renderPass.scene = scene;
    this.renderPass.camera = camera;
    this.bloom.enabled = cinematic && manifest.bloom.strength > 0;
    this.bloom.strength = manifest.bloom.strength;
    this.bloom.radius = manifest.bloom.radius;
    this.bloom.threshold = manifest.bloom.threshold;
    this.grade.uniforms.amount.value = cinematic ? manifest.vignette : 0;
    this.grade.uniforms.tint.value.set(...manifest.grade.tint);
    this.grade.uniforms.saturation.value = manifest.grade.saturation;
    const toneMapping = renderer.toneMapping;
    const exposure = renderer.toneMappingExposure;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = manifest.exposure;
    try {
      this.composer.render();
    } finally {
      renderer.toneMapping = toneMapping;
      renderer.toneMappingExposure = exposure;
    }
  }

  dispose() {
    this.composer.dispose();
    this.bloom.dispose();
    this.grade.dispose();
    this.output.dispose();
    this.renderPass.dispose();
  }
}
