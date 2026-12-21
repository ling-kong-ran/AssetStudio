import * as THREE from "three";
import { FullScreenQuad } from "three/addons/postprocessing/Pass.js";
import { HorizontalBlurShader } from "three/addons/shaders/HorizontalBlurShader.js";
import { VerticalBlurShader } from "three/addons/shaders/VerticalBlurShader.js";
import { NOISE } from "./glsl";
import type { StageManifest, StageQuality } from "./types";

/* Building blocks shared by the showcase stages: sky dome, planar reflection, procedural PBR surfaces,
   GPU particles, contact shadow, light rig and environment capture. */

/** Layer of meshes that cast the soft contact shadow (assets with castShadow; set by the controller). */
export const CONTACT_LAYER = 7;

const SKY_VERTEX = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0);
  gl_Position = p.xyww;
}`;

/**
 * A sky at infinity. `body` defines `vec3 skyColor(vec3 dir)` returning linear HDR radiance; it is drawn
 * first, behind everything, from any camera (director, reflection and environment capture alike).
 */
export function createSkyDome(body: string, uniforms: Record<string, THREE.IUniform>) {
  const material = new THREE.ShaderMaterial({
    uniforms,
    vertexShader: SKY_VERTEX,
    fragmentShader: `
varying vec3 vDir;
${NOISE}
${body}
void main() {
  gl_FragColor = vec4(skyColor(normalize(vDir)), 1.0);
}`,
    side: THREE.BackSide,
    depthWrite: false,
    depthTest: false,
    fog: false,
  });
  const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 3), material);
  mesh.name = "StageSky";
  mesh.frustumCulled = false;
  mesh.renderOrder = -1000;
  return mesh;
}

/* ---------------------------------------------------------------------------------------------- */

/**
 * Mirror image of the scene in a horizontal plane, rendered from the director camera's reflection into a
 * reduced-resolution half-float target (the reflection math of three's Reflector, for a ground plane).
 */
export class PlanarReflection {
  readonly target: THREE.WebGLRenderTarget;
  readonly matrix = new THREE.Matrix4();
  private readonly virtualCamera = new THREE.PerspectiveCamera();
  private readonly size = new THREE.Vector2();
  private readonly cameraPos = new THREE.Vector3();
  private readonly lookAt = new THREE.Vector3();
  private readonly target3 = new THREE.Vector3();
  private readonly rotation = new THREE.Matrix4();
  private readonly plane = new THREE.Plane();
  private readonly clipPlane = new THREE.Vector4();
  private readonly q = new THREE.Vector4();
  private readonly normal = new THREE.Vector3(0, 1, 0);
  private readonly origin = new THREE.Vector3();

  /** 1 while the reflection is rendered; surfaces fall back to the environment map at 0. */
  readonly strength = { value: 1 };
  private scaleValue = 0;

  constructor(
    scale: number,
    private readonly planeY = 0,
  ) {
    this.scale = scale;
    this.target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: true });
    this.target.texture.generateMipmaps = false;
    this.origin.set(0, planeY, 0);
  }

  get scale() {
    return this.scaleValue;
  }

  /** Fraction of the drawing-buffer resolution; 0 turns the reflection off. */
  set scale(value: number) {
    this.scaleValue = value;
    this.strength.value = value > 0 ? 1 : 0;
  }

  /** Renders the reflection; `hide` is the reflecting surface itself. Returns false when skipped. */
  update(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.Camera, hide: THREE.Object3D) {
    const cam = camera as THREE.PerspectiveCamera;
    if (!cam.isPerspectiveCamera || this.scale <= 0) return false;
    renderer.getDrawingBufferSize(this.size);
    const w = Math.max(1, Math.round(this.size.x * this.scale));
    const h = Math.max(1, Math.round(this.size.y * this.scale));
    if (this.target.width !== w || this.target.height !== h) this.target.setSize(w, h);

    this.cameraPos.setFromMatrixPosition(cam.matrixWorld);
    if (this.cameraPos.y <= this.planeY) return false;
    const vc = this.virtualCamera;
    // Position, target and up vector mirrored in the plane (a proper rotation, so culling is unchanged).
    vc.position.set(this.cameraPos.x, 2 * this.planeY - this.cameraPos.y, this.cameraPos.z);
    this.rotation.extractRotation(cam.matrixWorld);
    this.lookAt.set(0, 0, -1).applyMatrix4(this.rotation).add(this.cameraPos);
    this.target3.subVectors(this.origin, this.lookAt).reflect(this.normal).negate().add(this.origin);
    vc.up.set(0, 1, 0).applyMatrix4(this.rotation).reflect(this.normal);
    vc.lookAt(this.target3);
    vc.far = cam.far;
    vc.layers.mask = cam.layers.mask;
    vc.updateMatrixWorld();
    vc.projectionMatrix.copy(cam.projectionMatrix);

    this.matrix.set(0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0, 1);
    this.matrix.multiply(vc.projectionMatrix).multiply(vc.matrixWorldInverse);

    // Oblique near plane on the mirror so nothing below the ground leaks into the reflection.
    this.plane.setFromNormalAndCoplanarPoint(this.normal, this.origin).applyMatrix4(vc.matrixWorldInverse);
    this.clipPlane.set(this.plane.normal.x, this.plane.normal.y, this.plane.normal.z, this.plane.constant);
    const pm = vc.projectionMatrix.elements;
    this.q.set(
      (Math.sign(this.clipPlane.x) + pm[8]) / pm[0],
      (Math.sign(this.clipPlane.y) + pm[9]) / pm[5],
      -1,
      (1 + pm[10]) / pm[14],
    );
    this.clipPlane.multiplyScalar(2 / this.clipPlane.dot(this.q));
    pm[2] = this.clipPlane.x;
    pm[6] = this.clipPlane.y;
    pm[10] = this.clipPlane.z + 1 - 0.003;
    pm[14] = this.clipPlane.w;

    const current = renderer.getRenderTarget();
    const xr = renderer.xr.enabled;
    renderer.xr.enabled = false;
    hide.visible = false;
    renderer.setRenderTarget(this.target);
    renderer.state.buffers.depth.setMask(true);
    if (!renderer.autoClear) renderer.clear();
    renderer.render(scene, vc);
    hide.visible = true;
    renderer.setRenderTarget(current);
    renderer.xr.enabled = xr;
    return true;
  }

  dispose() {
    this.target.dispose();
  }
}

/* ---------------------------------------------------------------------------------------------- */

export interface SurfaceSpec {
  uniforms?: Record<string, THREE.IUniform>;
  /** GLSL declared before main in both shaders (functions, uniforms). NOISE is always available. */
  pars?: string;
  /** GLSL run in the vertex shader before projection; may move `transformed` (object space, = world for stage meshes). */
  vertex?: string;
  /**
   * GLSL run once per fragment with `vec3 P` (world position) and `vec3 V` (world direction to the eye).
   * It may set: `sAlbedo` (vec3), `sRough` (float), `sMetal` (float), `sNormal` (world normal, starts as the
   * geometry's),
   * `sEmissive` (vec3, linear HDR) and `sAO` (float).
   */
  surface: string;
  /** Planar reflection that replaces the environment's specular radiance. */
  reflection?: PlanarReflection;
  /** Strength of the ripple distortion of the reflection (world normal xz to uv). */
  reflectionDistortion?: number;
  /** Stretch of the reflection along the view's vertical, scaled by roughness (wet or brushed look). */
  reflectionBlur?: number;
  /** Gain on the mirrored image (below 1 for surfaces that are only partly polished). */
  reflectionGain?: number;
  /** Hue-preserving linear radiance ceiling on the mirrored image (keeps reflected highlights below bloom). */
  reflectionCap?: number;
}

function hashString(text: string) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(36);
}

/**
 * A MeshStandardMaterial whose inputs come from GLSL: keeps three's lights, shadows, fog and IBL while the
 * stage writes albedo, roughness, normal and emission procedurally in world space.
 */
export function createSurfaceMaterial(params: THREE.MeshStandardMaterialParameters, spec: SurfaceSpec) {
  const material = new THREE.MeshStandardMaterial(params);
  const reflectionUniforms = spec.reflection
    ? {
        tReflect: { value: spec.reflection.target.texture },
        reflectMatrix: { value: spec.reflection.matrix },
        reflectDistortion: { value: spec.reflectionDistortion ?? 0.02 },
        reflectBlur: { value: spec.reflectionBlur ?? 0 },
        reflectGain: { value: spec.reflectionGain ?? 1 },
        reflectCap: { value: spec.reflectionCap ?? 1e4 },
        reflectMix: spec.reflection.strength,
      }
    : {};
  const reflection = !!spec.reflection;
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, spec.uniforms ?? {}, reflectionUniforms);
    shader.vertexShader = shader.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
varying vec3 vStageWorld;
${reflection ? "uniform mat4 reflectMatrix;\nvarying vec4 vReflectCoord;" : ""}
${spec.vertex ? NOISE + (spec.pars ?? "") : ""}`,
      )
      .replace(
        "#include <project_vertex>",
        `${spec.vertex ? `{\n${spec.vertex}\n}` : ""}
#include <project_vertex>
vStageWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;
${reflection ? "vReflectCoord = reflectMatrix * vec4(vStageWorld, 1.0);" : ""}`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
varying vec3 vStageWorld;
${reflection ? "uniform sampler2D tReflect;\nuniform float reflectDistortion;\nuniform float reflectBlur;\nuniform float reflectGain;\nuniform float reflectCap;\nuniform float reflectMix;\nvarying vec4 vReflectCoord;" : ""}
${NOISE}
${spec.pars ?? ""}`,
      )
      .replace(
        "#include <map_fragment>",
        `vec3 P = vStageWorld;
vec3 V = normalize(cameraPosition - P);
vec3 sAlbedo = diffuseColor.rgb;
float sRough = roughness;
float sMetal = metalness;
vec3 sNormal = inverseTransformDirection(normalize(vNormal), viewMatrix) * (gl_FrontFacing ? 1.0 : -1.0);
vec3 sEmissive = vec3(0.0);
float sAO = 1.0;
float sReflect = 1.0;
{
${spec.surface}
}
diffuseColor.rgb = sAlbedo;`,
      )
      .replace("#include <roughnessmap_fragment>", "float roughnessFactor = sRough;")
      .replace("#include <metalnessmap_fragment>", "float metalnessFactor = sMetal;")
      .replace(
        "#include <normal_fragment_maps>",
        `#include <normal_fragment_maps>
normal = normalize((viewMatrix * vec4(sNormal, 0.0)).xyz);`,
      )
      .replace(
        "#include <emissivemap_fragment>",
        `#include <emissivemap_fragment>
totalEmissiveRadiance += sEmissive;`,
      )
      .replace(
        "#include <aomap_fragment>",
        `#include <aomap_fragment>
reflectedLight.indirectDiffuse *= sAO;
reflectedLight.indirectSpecular *= mix(1.0, sAO, 0.6);`,
      );
    if (reflection) {
      shader.fragmentShader = shader.fragmentShader.replace(
        "#include <lights_fragment_maps>",
        `#include <lights_fragment_maps>
#if defined( RE_IndirectSpecular )
{
  vec2 ruv = vReflectCoord.xy / vReflectCoord.w + sNormal.xz * reflectDistortion;
  float spread = reflectBlur * roughnessFactor;
  float hSpread = spread * 0.45;
  vec3 refl = texture2D(tReflect, ruv).rgb * 0.24;
  refl += texture2D(tReflect, ruv + vec2(0.0, spread * 0.4)).rgb * 0.16;
  refl += texture2D(tReflect, ruv - vec2(0.0, spread * 0.4)).rgb * 0.16;
  refl += texture2D(tReflect, ruv + vec2(0.0, spread)).rgb * 0.10;
  refl += texture2D(tReflect, ruv - vec2(0.0, spread)).rgb * 0.10;
  refl += texture2D(tReflect, ruv + vec2(hSpread, spread * 0.25)).rgb * 0.06;
  refl += texture2D(tReflect, ruv - vec2(hSpread, spread * 0.25)).rgb * 0.06;
  refl += texture2D(tReflect, ruv + vec2(hSpread, -spread * 0.25)).rgb * 0.06;
  refl += texture2D(tReflect, ruv - vec2(hSpread, -spread * 0.25)).rgb * 0.06;
  float rm = max(max(refl.r, refl.g), refl.b);
  refl *= min(1.0, reflectCap / max(rm, 1e-4));
  float rg = reflectGain * sReflect;
  radiance = mix(radiance * min(1.0, rg), refl * rg, reflectMix);
}
#endif`,
      );
    }
  };
  const key = `stage-surface:${hashString(`${spec.pars}|${spec.vertex}|${spec.surface}`)}:${reflection}`;
  material.customProgramCacheKey = () => key;
  return material;
}

/* ---------------------------------------------------------------------------------------------- */

export interface ParticleSpec {
  count: number;
  /**
   * GLSL defining `vec3 particlePosition(vec4 seed, float t)` and `float particleAlpha(vec4 seed, float t, vec3 p)`.
   * `seed` holds four uniform random numbers per particle.
   */
  motion: string;
  /** World size of a particle. */
  size: number;
  color: THREE.ColorRepresentation;
  /** Linear HDR gain on the colour (bloom picks up values above the threshold). */
  intensity: number;
  additive: boolean;
  /** GLSL body returning the coverage of a point sprite from `vec2 c` (-1..1); default a soft disc. */
  shape?: string;
  uniforms?: Record<string, THREE.IUniform>;
}

/** GPU particles: positions are a function of seed and time in the vertex shader, one draw call, no CPU work. */
export function createParticles(spec: ParticleSpec) {
  const geometry = new THREE.BufferGeometry();
  const seeds = new Float32Array(spec.count * 4);
  let s = 0x9e3779b9;
  for (let i = 0; i < seeds.length; i++) {
    s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x297a2d39) >>> 0;
    seeds[i] = (s & 0xffffff) / 0x1000000;
  }
  geometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 4));
  // Positions are computed in the shader; the attribute only sizes the draw.
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(spec.count * 3), 3));
  geometry.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e4);
  const material = new THREE.ShaderMaterial({
    uniforms: THREE.UniformsUtils.merge([
      THREE.UniformsLib.fog,
      {
        uTime: { value: 0 },
        uSize: { value: spec.size },
        uScale: { value: 400 },
        uColor: { value: new THREE.Color(spec.color).multiplyScalar(spec.intensity) },
      },
    ]),
    vertexShader: /* glsl */ `
attribute vec4 aSeed;
uniform float uTime;
uniform float uSize;
uniform float uScale;
varying float vAlpha;
varying vec4 vSeed;
varying float vFogDepth;
${NOISE}
${spec.motion}
void main() {
  vec3 p = particlePosition(aSeed, uTime);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  float depth = max(0.05, -mv.z);
  gl_PointSize = clamp(uSize * (0.55 + 0.9 * aSeed.w) * uScale / depth, 0.0, 64.0);
  vAlpha = particleAlpha(aSeed, uTime, p) * smoothstep(0.3, 1.2, depth);
  vSeed = aSeed;
  vFogDepth = depth;
}`,
    fragmentShader: /* glsl */ `
uniform vec3 uColor;
uniform float fogDensity;
varying float vAlpha;
varying vec4 vSeed;
varying float vFogDepth;
float shape(vec2 c) {
  ${spec.shape ?? "return smoothstep(1.0, 0.0, length(c));"}
}
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float a = shape(c) * vAlpha;
  float fog = exp(-fogDensity * fogDensity * vFogDepth * vFogDepth);
  a *= fog;
  if (a < 0.003) discard;
  gl_FragColor = vec4(uColor * ${spec.additive ? "a" : "1.0"}, ${spec.additive ? "1.0" : "a"});
}`,
    transparent: true,
    depthWrite: false,
    blending: spec.additive ? THREE.AdditiveBlending : THREE.NormalBlending,
    fog: true,
  });
  Object.assign(material.uniforms, spec.uniforms ?? {});
  const points = new THREE.Points(geometry, material);
  points.frustumCulled = false;
  points.renderOrder = 5;
  const full = spec.count;
  return {
    points,
    material,
    /** Point scale for the camera's projection and the drawing-buffer height. */
    update(timeSec: number, camera: THREE.Camera, bufferHeight: number) {
      material.uniforms.uTime.value = timeSec;
      material.uniforms.uScale.value = camera.projectionMatrix.elements[5] * 0.5 * bufferHeight;
    },
    setFraction(f: number) {
      geometry.setDrawRange(0, Math.round(full * f));
    },
    dispose() {
      geometry.dispose();
      material.dispose();
    },
  };
}

/* ---------------------------------------------------------------------------------------------- */

/**
 * Soft contact shadow under the assets: their depth seen from below the ground, blurred twice and laid on
 * the ground as a darkening decal (the technique of three's contact-shadow example).
 */
export class ContactShadow {
  readonly mesh: THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial>;
  private readonly target: THREE.WebGLRenderTarget;
  private readonly blurTarget: THREE.WebGLRenderTarget;
  private readonly camera: THREE.OrthographicCamera;
  private readonly depthMaterial: THREE.MeshDepthMaterial;
  private readonly hBlur = new THREE.ShaderMaterial(HorizontalBlurShader);
  private readonly vBlur = new THREE.ShaderMaterial(VerticalBlurShader);
  private readonly quad = new FullScreenQuad();
  private readonly clear = new THREE.Color();

  constructor(
    private readonly extent: number,
    resolution: number,
    opacity: number,
    private readonly blur = 4.2,
  ) {
    this.target = new THREE.WebGLRenderTarget(resolution, resolution);
    this.target.texture.generateMipmaps = false;
    this.blurTarget = new THREE.WebGLRenderTarget(resolution, resolution);
    this.blurTarget.texture.generateMipmaps = false;
    this.mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(extent, extent).rotateX(Math.PI / 2),
      // Darkens by the blurred coverage stored in the target's alpha.
      new THREE.ShaderMaterial({
        uniforms: { tShadow: { value: this.target.texture }, opacity: { value: opacity } },
        vertexShader: /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`,
        fragmentShader: /* glsl */ `
uniform sampler2D tShadow;
uniform float opacity;
varying vec2 vUv;
void main() {
  gl_FragColor = vec4(0.0, 0.0, 0.0, pow(texture2D(tShadow, vUv).a, 0.5) * opacity);
}`,
        transparent: true,
        depthWrite: false,
      }),
    );
    this.mesh.scale.y = -1;
    this.mesh.position.y = 0.004;
    this.mesh.renderOrder = 2;
    this.mesh.name = "StageContactShadow";
    this.camera = new THREE.OrthographicCamera(-extent / 2, extent / 2, extent / 2, -extent / 2, 0, 3.2);
    this.camera.rotation.x = Math.PI / 2;
    this.camera.layers.set(CONTACT_LAYER);
    this.camera.updateMatrixWorld();
    this.depthMaterial = new THREE.MeshDepthMaterial();
    this.depthMaterial.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        "gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );",
        "gl_FragColor = vec4( vec3( 0.0 ), pow( clamp( 1.0 - fragCoordZ, 0.0, 1.0 ), 1.6 ) * 1.4 );",
      );
    };
    this.depthMaterial.depthTest = false;
    this.depthMaterial.depthWrite = false;
    this.depthMaterial.side = THREE.DoubleSide;
  }

  setResolution(resolution: number) {
    this.target.setSize(resolution, resolution);
    this.blurTarget.setSize(resolution, resolution);
  }

  update(renderer: THREE.WebGLRenderer, scene: THREE.Scene) {
    const current = renderer.getRenderTarget();
    const background = scene.background;
    const alpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clear);
    scene.background = null;
    scene.overrideMaterial = this.depthMaterial;
    renderer.setClearColor(0x000000, 0);
    renderer.setRenderTarget(this.target);
    renderer.clear();
    renderer.render(scene, this.camera);
    scene.overrideMaterial = null;
    scene.background = background;
    this.blurPass(renderer, this.blur / 256);
    this.blurPass(renderer, (this.blur * 0.4) / 256);
    renderer.setRenderTarget(current);
    renderer.setClearColor(this.clear, alpha);
  }

  private blurPass(renderer: THREE.WebGLRenderer, amount: number) {
    this.hBlur.uniforms.tDiffuse.value = this.target.texture;
    this.hBlur.uniforms.h.value = amount;
    this.quad.material = this.hBlur;
    renderer.setRenderTarget(this.blurTarget);
    this.quad.render(renderer);
    this.vBlur.uniforms.tDiffuse.value = this.blurTarget.texture;
    this.vBlur.uniforms.v.value = amount;
    this.quad.material = this.vBlur;
    renderer.setRenderTarget(this.target);
    this.quad.render(renderer);
  }

  dispose() {
    this.target.dispose();
    this.blurTarget.dispose();
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
    this.depthMaterial.dispose();
    this.hBlur.dispose();
    this.vBlur.dispose();
    this.quad.dispose();
  }

  get size() {
    return this.extent;
  }
}

/* ---------------------------------------------------------------------------------------------- */

const lightDir = (d: [number, number, number]) => new THREE.Vector3(...d).normalize();

/** Key (casts the shadows; named for the VFX volume renderer), coloured fill and rim from the manifest. */
export function createLightRig(manifest: StageManifest, quality: StageQuality, shadowExtent = 11) {
  const group = new THREE.Group();
  group.name = "StageLights";
  const key = new THREE.DirectionalLight(manifest.key.color, manifest.key.intensity);
  key.name = "StageKeyLight";
  key.position.copy(lightDir(manifest.key.direction).multiplyScalar(40));
  key.castShadow = true;
  const cam = key.shadow.camera;
  cam.left = cam.bottom = -shadowExtent;
  cam.right = cam.top = shadowExtent;
  cam.near = 1;
  cam.far = 90;
  key.shadow.bias = -0.0005;
  key.shadow.normalBias = 0.025;
  key.shadow.radius = manifest.key.shadowRadius;
  const fill = new THREE.DirectionalLight(manifest.fill.color, manifest.fill.intensity);
  fill.position.copy(lightDir(manifest.fill.direction).multiplyScalar(40));
  const rim = new THREE.DirectionalLight(manifest.rim.color, manifest.rim.intensity);
  rim.position.copy(lightDir(manifest.rim.direction).multiplyScalar(40));
  group.add(key, key.target, fill, rim);
  const setQuality = (q: StageQuality) => {
    const size = q === "high" ? 2048 : 1024;
    if (key.shadow.mapSize.x !== size) {
      key.shadow.mapSize.set(size, size);
      key.shadow.map?.dispose();
      key.shadow.map = null;
    }
  };
  setQuality(quality);
  return {
    group,
    key,
    fill,
    rim,
    setQuality,
    dispose() {
      key.shadow.map?.dispose();
      key.dispose();
      fill.dispose();
      rim.dispose();
    },
  };
}

/**
 * Flat ground disc in the XZ plane whose rings grow geometrically from the centre, so vertex displacement
 * has detail near the stage and the far ground stays cheap.
 */
export function createGroundDisc(radius: number, rings: number, segments: number, first = 0.2) {
  const ratio = Math.pow(radius / first, 1 / (rings - 1));
  const positions = [0, 0, 0];
  for (let r = 0; r < rings; r++) {
    const rad = first * Math.pow(ratio, r);
    for (let s = 0; s < segments; s++) {
      const a = (s / segments) * Math.PI * 2;
      positions.push(Math.cos(a) * rad, 0, Math.sin(a) * rad);
    }
  }
  const index: number[] = [];
  for (let s = 0; s < segments; s++) index.push(0, 1 + ((s + 1) % segments), 1 + s);
  for (let r = 0; r < rings - 1; r++) {
    const a = 1 + r * segments;
    const b = a + segments;
    for (let s = 0; s < segments; s++) {
      const s1 = (s + 1) % segments;
      index.push(a + s, a + s1, b + s, a + s1, b + s1, b + s);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("normal", new THREE.Float32BufferAttribute(positions.map((_, i) => (i % 3 === 1 ? 1 : 0)), 3));
  geometry.setIndex(index);
  return geometry;
}

/** Ground grid for the grid toggle: 1 m lines and brighter axes in the stage's colour, fading out by 12 m. */
export function createGrid(color: THREE.ColorRepresentation, opacity = 0.12, height = 0.006) {
  const material = new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(color) }, uOpacity: { value: Math.min(opacity, 0.12) } },
    vertexShader: /* glsl */ `
varying vec2 vXZ;
void main() {
  vec4 w = modelMatrix * vec4(position, 1.0);
  vXZ = w.xz;
  gl_Position = projectionMatrix * viewMatrix * w;
}`,
    fragmentShader: /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
varying vec2 vXZ;
float lines(vec2 p) {
  vec2 d = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2(1e-4));
  return 1.0 - min(min(d.x, d.y), 1.0);
}
void main() {
  vec2 ax = abs(vXZ) / max(fwidth(vXZ), vec2(1e-4));
  float axis = 1.0 - min(min(ax.x, ax.y), 1.0);
  float fade = 1.0 - smoothstep(4.0, 12.0, length(vXZ));
  float a = max(lines(vXZ) * 0.55, axis) * uOpacity * fade * fade;
  if (a < 0.003) discard;
  gl_FragColor = vec4(uColor, a);
}`,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    fog: false,
  });
  const grid = new THREE.Mesh(new THREE.PlaneGeometry(26, 26).rotateX(-Math.PI / 2), material);
  grid.position.y = height;
  grid.renderOrder = 3;
  grid.name = "StageGrid";
  return grid;
}

/** Prefiltered environment captured from the stage's own sky and surroundings (CubeCamera through PMREM). */
export function captureEnvironment(renderer: THREE.WebGLRenderer, objects: THREE.Object3D[], position = new THREE.Vector3(0, 1.2, 0)) {
  const scene = new THREE.Scene();
  for (const object of objects) scene.add(object);
  const pmrem = new THREE.PMREMGenerator(renderer);
  try {
    return pmrem.fromScene(scene, 0, 0.05, 400, { size: 256, position });
  } finally {
    pmrem.dispose();
    for (const object of objects) scene.remove(object);
  }
}

/** Loads an image as an sRGB texture; resolves only once it is decoded. */
export function loadTexture(url: string, colorSpace: THREE.ColorSpace = THREE.SRGBColorSpace) {
  return new Promise<THREE.Texture>((resolve, reject) => {
    new THREE.TextureLoader().load(
      url,
      (texture) => {
        texture.colorSpace = colorSpace;
        resolve(texture);
      },
      undefined,
      () => reject(new Error(`stage asset failed to load: ${url}`)),
    );
  });
}

export function disposeTree(root: THREE.Object3D) {
  root.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh && !(object as THREE.Points).isPoints && !(object as THREE.LineSegments).isLineSegments) return;
    mesh.geometry?.dispose();
    for (const material of [mesh.material].flat()) material?.dispose();
  });
}
