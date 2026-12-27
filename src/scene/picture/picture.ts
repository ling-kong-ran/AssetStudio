import * as THREE from "three";
import type { Vec3 } from "../../types";
import { BEND_ORDER, lendScene } from "../../vfx/behind";
import { readSceneLight, setGrain } from "../../vfx/player";
import { createFinish, type Area, type Lens } from "./finish";
import { CASCADES, createLamps, type Lamps } from "./lights";
import { createPasses, lightTarget } from "./pass";
import { exposureOf, type LoadedSet } from "./set";
import { createCornerShade } from "./shade";
import { dress, SKY, type SurfaceSettings, type SurfaceUniforms } from "./surface";

/** `fast` leaves out what a weak graphics card cannot do in time. Pictures that are kept are always `fine`. */
export type Quality = "fast" | "fine";
const QUALITY = {
  fast: { edge: 1024, lookUps: 0, tests: 6, slices: 1, steps: 4, samples: 2, taps: 20 },
  fine: { edge: 1536, lookUps: 10, tests: 14, slices: 2, steps: 5, samples: 4, taps: 40 },
};
/** Pictures of one moment that are laid over each other for one that is kept: edges, shadows and blur become smooth. */
export const LAYERS = 12;
/** The layer of three.js in which effects are drawn over the finished scene. */
const OVER = 1;
/** How often the light of the set is sent around: first what lamps light and what is seen of the sky, then that light sent on once more each time.
 * So it is dark where neither gets in. */
const ROUNDS = 3;
/** Where the light that the set itself sends around is measured. A little aside, because a browser without a graphics card draws nonsense
 * for triangles with a corner exactly beside the eye, and sets have many corners at round numbers. */
const MIDDLE = new THREE.Vector3(0.0137, 1.4071, 0.0093);

const SKY_VERTEX = `varying vec3 vWay;
void main() {
  vec4 far = inverse(projectionMatrix) * vec4(position.xy, 1., 1.);
  vWay = (vec4(far.xyz, 0.) * viewMatrix).xyz;
  gl_Position = vec4(position.xy, 1., 1.);
}`;
const SKY_FRAGMENT = `varying vec3 vWay;
${SKY}
void main() {
  // Its haze is in the picture already.
  vec3 light = skyAt(normalize(vWay), 0.);
  gl_FragColor = vec4(min(light, vec3(6e4)), 1.);
}`;

/** Which way a pixel of a face of a cube picture looks, for places from -1 to 1 on it. */
const FACES: ((x: number, y: number) => Vec3)[] = [(x, y) => [1, -y, -x], (x, y) => [-1, -y, x], (x, y) => [x, 1, y], (x, y) => [x, -1, -y], (x, y) => [x, -y, 1], (x, y) => [-x, -y, -1]];
/** What light from a direction adds to the terms that `lightOn` in surface.ts sums up: spherical harmonics up to the second degree, each
 * times the square of its factor and what a matt surface keeps of its degree. */
const lightTerms = ([x, y, z]: Vec3) => [1 / 4, x / 2, y / 2, z / 2, (15 / 16) * x * y, (15 / 16) * y * z, (15 / 16) * x * z, (5 / 64) * (3 * z * z - 1), (15 / 64) * (x * x - y * y)];
/** The picture of `surround` laid out like the picture of the sky. */
const ALL_WAYS = /* glsl */ `
#include <common>
#include <cube_uv_reflection_fragment>
uniform sampler2D light;
varying vec2 vUv;
void main() {
  float turn = (vUv.x - .5) * PI2, rise = (vUv.y - .5) * PI;
  gl_FragColor = vec4(textureCubeUV(light, vec3(cos(turn) * cos(rise), sin(rise), sin(turn) * cos(rise)), 0.).rgb, 1.);
}`;
const dark = () => Array.from({ length: 9 }, () => new THREE.Vector3());

export interface Shot {
  width: number;
  height: number;
  /** Where the picture lies in the image; left out it is all of it. */
  area?: Area;
  /** Left out everything is sharp. */
  lens?: Lens | null;
}

/** What a picture needs of the graphics card, counted by three.js. */
export interface Cost {
  calls: number;
  triangles: number;
  /** Looks from lamps that were drawn. */
  views: number;
  /** Bytes of the targets and of the pictures of the set. */
  bytes: number;
}

/**
 * The picture of a scene: its set around it, its light on everything that is in it, and what the camera makes of that.
 * The view, the stills and the thumbnails all draw through here, so they show the same. The way of it:
 * depth, dark corners, scene, effects over it, lens, curve.
 */
export function createPicture(renderer: THREE.WebGLRenderer, scene: THREE.Scene, first: Quality = "fine") {
  let quality = first, set: LoadedSet | null = null, lamps: Lamps | null = null;
  let around: THREE.WebGLRenderTarget | null = null;
  const passes = createPasses(renderer);
  // The first layer is looked at alone, so its edges have to be smooth. Those that follow smooth each other.
  // One sample is still kept apart from the texture, which effects read while they are drawn over the same scene.
  const main = lightTarget({ depthBuffer: true, depthTexture: new THREE.DepthTexture(1, 1) }), later = lightTarget({ samples: 1, depthBuffer: true, depthTexture: new THREE.DepthTexture(1, 1) });
  const unshaded = new THREE.DataTexture(new Float32Array([1, 1e4, 0, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);
  unshaded.needsUpdate = true;
  const corners = createCornerShade(renderer, passes), finish = createFinish(passes);
  const uniforms: SurfaceUniforms = {
    skyPicture: { value: null }, skyLight: { value: 0 }, hazeColor: { value: new THREE.Color() }, hazeSky: { value: 0 }, hazeDensity: { value: 0 }, hazeFalloff: { value: 0 },
    cornerShade: { value: unshaded }, cornerScale: { value: 1 }, grainTurn: { value: 0 },
    lightAround: { value: dark() },
  };
  const settings: SurfaceSettings = { ...QUALITY[first], views: 0, cascades: CASCADES };
  const dressed = new Set<THREE.Material>();
  const sky = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.ShaderMaterial({ uniforms, vertexShader: SKY_VERTEX, fragmentShader: SKY_FRAGMENT, depthWrite: false, toneMapped: false }));
  sky.geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 3, -1, 0, -1, 3, 0]), 3));
  sky.frustumCulled = false;
  // After everything solid, so that only what is seen of it is computed.
  sky.renderOrder = 9;
  /** Light from all around at the middle of the set, for gas. */
  const meanLight = new THREE.Color();
  // Brings the depth of the scene to the screen, for what is drawn over the picture.
  const depth = passes.make({ depthPicture: { value: null as THREE.Texture | null } }, `uniform highp sampler2D depthPicture; varying vec2 vUv;
void main() { gl_FragDepth = textureLod(depthPicture, vUv, 0.).r; gl_FragColor = vec4(0.); }`,
    { depthTest: true, depthFunc: THREE.AlwaysDepth, depthWrite: true, colorWrite: false });

  function dressAll() {
    scene.traverseVisible((o) => {
      if (!(o instanceof THREE.Mesh || o instanceof THREE.Points || o instanceof THREE.Line) || o === sky) return;
      for (const material of [o.material].flat() as THREE.Material[]) {
        if (dressed.has(material) || material instanceof THREE.ShaderMaterial || (o.renderOrder >= BEND_ORDER && material.transparent && !(material instanceof THREE.MeshStandardMaterial))) continue;
        dress(material, uniforms, settings);
        dressed.add(material);
        material.addEventListener("dispose", () => dressed.delete(material));
      }
    });
  }

  function light() {
    if (lamps) {
      scene.remove(lamps.group);
      lamps.dispose();
    }
    lamps = null;
    if (set) {
      lamps = createLamps(set.about.lights, exposureOf(set.about.finish.exposure), QUALITY[quality].edge, uniforms);
      scene.add(lamps.group);
    }
    Object.assign(settings, QUALITY[quality], { views: lamps?.views ?? 0 });
    for (const material of dressed) material.needsUpdate = true;
  }

  /** The room that everything with a shadow takes up. */
  function room(): THREE.Box3 {
    const box = new THREE.Box3(), one = new THREE.Box3(), ball = new THREE.Sphere();
    if (set) box.set(new THREE.Vector3(...set.about.bounds[0]), new THREE.Vector3(...set.about.bounds[1]));
    for (const top of scene.children) if (top !== set?.model) top.traverseVisible((o) => {
      if (!(o instanceof THREE.Mesh) || !o.castShadow || o.renderOrder >= BEND_ORDER) return;
      if (o instanceof THREE.SkinnedMesh) ball.copy(o.boundingSphere!).applyMatrix4(o.matrixWorld).getBoundingBox(one);
      else one.setFromObject(o);
      if (one.isEmpty() || !Number.isFinite(one.max.x + one.min.x)) return;
      box.union(one);
    });
    return box.isEmpty() ? box.set(new THREE.Vector3(-1, 0, -1), new THREE.Vector3(1, 2, 1)) : box;
  }

  /** Light from all around: the sky, and what the ground and the walls send back of it and of the lamps. */
  function surround() {
    around?.dispose();
    around = null;
    scene.environment = null;
    uniforms.lightAround.value = dark();
    if (!set) return;
    const maker = new THREE.PMREMGenerator(renderer), others = scene.children.filter((o) => o.visible && o !== set!.model && o !== sky && o !== lamps!.group);
    const { shadowMap } = renderer, auto = shadowMap.autoUpdate;
    for (const o of others) o.visible = false;
    let light = maker.fromEquirectangular(set.sky);
    try {
      scene.environment = light.texture;
      scene.environmentIntensity = 0;
      dressAll();
      uniforms.cornerShade.value = unshaded;
      lamps!.fit({ eye: MIDDLE, ahead: new THREE.Vector3(0, 0, -1), focus: 0.01, half: 400, aspect: 1 }, room());
      lamps!.order(scene);
      shadowMap.autoUpdate = false;
      shadowMap.needsUpdate = true;
      const reach = new THREE.Box3(new THREE.Vector3(...set.about.bounds[0]), new THREE.Vector3(...set.about.bounds[1])).getSize(new THREE.Vector3()).length(), far = Math.max(100, reach * 2);
      for (let round = 0; round < ROUNDS; round++) {
        const next = maker.fromScene(scene, 0, 0.05, far, { position: MIDDLE }), { terms } = measure(far);
        light.dispose();
        light = next;
        uniforms.lightAround.value = terms;
        scene.environment = light.texture;
        scene.environmentIntensity = 1;
        shadowMap.needsUpdate = false;
      }
      around = light;
      meanLight.copy(measure(far).mean);
    } finally {
      shadowMap.autoUpdate = auto;
      for (const o of others) o.visible = true;
      maker.dispose();
    }
  }

  /** What arrives in the middle of the set, with the light that goes around in it by now: its mean, and as it falls on a surface. */
  function measure(far: number) {
    const edge = 16, faces = new THREE.WebGLCubeRenderTarget(edge, { type: THREE.FloatType }), eye = new THREE.CubeCamera(0.05, far, faces);
    eye.position.copy(MIDDLE);
    eye.update(renderer, scene);
    const seen = new Float32Array(edge * edge * 4), terms = dark(), mean = new THREE.Color(0, 0, 0), light = new THREE.Vector3();
    let all = 0;
    for (let face = 0; face < 6; face++) {
      renderer.readRenderTargetPixels(faces, 0, 0, edge, edge, seen, face);
      for (let i = 0; i < edge * edge; i++) {
        const x = (2 * ((i % edge) + 0.5)) / edge - 1, y = (2 * (Math.floor(i / edge) + 0.5)) / edge - 1, long = Math.sqrt(1 + x * x + y * y), wide = long ** -3;
        const way = FACES[face](x, y).map((v) => v / long) as Vec3;
        light.fromArray(seen, i * 4);
        lightTerms(way).forEach((share, k) => terms[k].addScaledVector(light, share * wide * (2 / edge) ** 2));
        mean.r += light.x * wide;
        mean.g += light.y * wide;
        mean.b += light.z * wide;
        all += wide;
      }
    }
    faces.dispose();
    return { mean: mean.multiplyScalar(1 / all), terms };
  }

  function setSet(next: LoadedSet | null) {
    if (set) scene.remove(set.model, sky);
    set = next;
    if (set) {
      const { about } = set, shown = about.scale * exposureOf(about.finish.exposure);
      scene.add(set.model, sky);
      uniforms.skyPicture.value = set.sky;
      uniforms.skyLight.value = shown;
      uniforms.hazeColor.value.setRGB(...(about.haze?.color ?? [0, 0, 0])).multiplyScalar(shown);
      uniforms.hazeSky.value = about.haze?.sky ? 1 : 0;
      uniforms.hazeDensity.value = about.haze?.density ?? 0;
      uniforms.hazeFalloff.value = about.haze?.falloff ?? 0;
    }
    light();
    surround();
  }

  function setDetail() {
    const { samples, slices, steps, taps } = QUALITY[quality];
    main.samples = samples;
    main.dispose();
    corners.setDetail(slices, steps);
    finish.setDetail(taps);
  }
  setDetail();

  let camera = new THREE.PerspectiveCamera(), shot: Shot = { width: 1, height: 1 }, layer = 0;
  const cost: Cost = { calls: 0, triangles: 0, views: 0, bytes: 0 };
  const over: THREE.Object3D[] = [];

  /** Sub-pixel places spread evenly, the first one in the middle. */
  const aside = (n: number): [number, number] => (n ? [((n * 0.7548776662466927) % 1) - 0.5, ((n * 0.5698402909980532) % 1) - 0.5] : [0, 0]);

  function draw() {
    const { width, height } = shot, { info, shadowMap } = renderer, target = layer ? later : main;
    const [x, y] = aside(layer);
    if (layer) camera.setViewOffset(width, height, x, y, width, height);
    uniforms.grainTurn.value = layer;
    const kept = { auto: shadowMap.autoUpdate, clear: renderer.autoClear, reset: info.autoReset, into: renderer.getRenderTarget() };
    info.autoReset = false;
    info.reset();
    corners.render(scene, camera, layer, (shot.area?.height ?? height) / height);
    uniforms.cornerShade.value = corners.texture;
    uniforms.cornerScale.value = corners.texture.image.width / width;
    scene.traverseVisible((o) => {
      const { material } = o as THREE.Mesh;
      if (material && o.renderOrder >= BEND_ORDER && [material].flat().some((m) => m.transparent)) over.push(o);
    });
    for (const o of over) o.visible = false;
    // Clear bodies among them are lit as well.
    if (over.length) scene.traverseVisible((o) => o instanceof THREE.Light && o.layers.enable(OVER));
    setGrain(layer);
    shadowMap.autoUpdate = layer === 0;
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.autoClear = false;
    try {
      renderer.render(scene, camera);
      if (over.length) {
        for (const o of over) {
          o.visible = true;
          o.layers.enable(OVER);
        }
        shadowMap.autoUpdate = false;
        camera.layers.set(OVER);
        lendScene(camera, target.texture, target.depthTexture!);
        renderer.render(scene, camera);
      }
    } finally {
      lendScene();
      camera.layers.set(0);
      for (const o of over) o.visible = true;
      over.length = 0;
    }
    finish.add(renderer, target.texture, target.depthTexture!, camera, shot.area ?? { left: 0, top: 0, width, height }, shot.lens ?? null,
      set?.about.finish ?? { bloom: 0, vignette: 0 }, layer);
    Object.assign(cost, { calls: info.render.calls, triangles: info.render.triangles, views: layer ? 0 : lamps?.views ?? 0 });
    shadowMap.autoUpdate = kept.auto;
    renderer.autoClear = kept.clear;
    info.autoReset = kept.reset;
    renderer.setRenderTarget(kept.into);
    if (layer) camera.clearViewOffset();
    layer++;
  }

  function begin(from: THREE.PerspectiveCamera, next: Shot) {
    if (next.width !== main.width || next.height !== main.height) {
      main.setSize(next.width, next.height);
      later.setSize(next.width, next.height);
      corners.setSize(next.width, next.height);
      finish.setSize(next.width, next.height);
    }
    shot = next;
    camera.copy(from, false);
    camera.aspect = next.width / next.height;
    camera.updateProjectionMatrix();
    camera.updateMatrixWorld();
    layer = 0;
    scene.updateMatrixWorld();
    dressAll();
    const ahead = camera.getWorldDirection(new THREE.Vector3()), half = Math.tan((camera.fov * Math.PI) / 360) * ((next.area?.height ?? next.height) / next.height);
    const area = next.area ?? next;
    lamps?.fit({ eye: camera.position, ahead, focus: next.lens?.focus ?? 6, half, aspect: area.width / area.height }, room());
    lamps?.order(scene);
    readSceneLight(scene, set ? meanLight : undefined, (sun) => lamps?.shadowOf(sun) ?? null);
    draw();
  }

  return {
    setSet,
    setQuality(next: Quality) {
      if (next === quality) return;
      quality = next;
      setDetail();
      light();
      surround();
    },
    /** Draws the scene as it is now through a camera. `more` adds another layer to the same moment, `show` brings what there is so far to a target. */
    begin,
    more: draw,
    show: (into: THREE.WebGLRenderTarget | null) => finish.show(into),
    /** Draws unlit things on the screen, hidden where the picture that was shown there has something in front of them. */
    over(things: THREE.Scene) {
      depth.uniforms.depthPicture.value = main.depthTexture;
      passes.run(depth, null);
      const clear = renderer.autoClear, shadows = renderer.shadowMap.autoUpdate;
      renderer.autoClear = renderer.shadowMap.autoUpdate = false;
      renderer.render(things, camera);
      renderer.autoClear = clear;
      renderer.shadowMap.autoUpdate = shadows;
    },
    /** Light from all around as `surround` found it, red, green, blue and 1 for every pixel of a picture twice as wide as high, from below
     * upwards. For engines, which have nothing that finds the same. */
    around(height: number): Float32Array {
      if (!around) throw new Error("No set");
      // As three.js itself tells its shaders how such a picture is laid out (WebGLProgram.js).
      const most = Math.log2(around.height) - 2, width = 2 * height;
      const into = lightTarget({ type: THREE.FloatType }), all = passes.make({ light: { value: around.texture } }, ALL_WAYS, {
        defines: { ENVMAP_TYPE_CUBE_UV: "", CUBEUV_TEXEL_WIDTH: 1 / (3 * Math.max(2 ** most, 112)), CUBEUV_TEXEL_HEIGHT: 1 / around.height, CUBEUV_MAX_MIP: most.toFixed(1) },
      });
      into.setSize(width, height);
      passes.run(all, into);
      const seen = new Float32Array(width * height * 4);
      renderer.readRenderTargetPixels(into, 0, 0, width, height, seen);
      into.dispose();
      return seen;
    },
    get layers() {
      return layer;
    },
    get cost(): Cost {
      const bytesOf = (target: THREE.WebGLRenderTarget) => target.width * target.height * 8;
      const maps = new Set<THREE.Texture>();
      set?.model.traverse((o) => {
        if (o instanceof THREE.Mesh) for (const m of [o.material].flat()) for (const v of Object.values(m)) if (v instanceof THREE.Texture) maps.add(v);
      });
      const pictures = [...maps].reduce((n, { image }) => n + (image.width * image.height * 4 * 4) / 3, set ? (set.sky.image.width * set.sky.image.height * 8 * 4) / 3 : 0);
      const targets = finish.targets.reduce((n, t) => n + bytesOf(t), 0) + main.width * main.height * (8 + 4 + main.samples * 12 + 8 + 4 + 10);
      return { ...cost, bytes: Math.round(pictures + targets + (lamps?.bytes ?? 0) + (around ? bytesOf(around) : 0)) };
    },
    dispose() {
      if (set) scene.remove(set.model, sky);
      set = null;
      light();
      around?.dispose();
      corners.dispose();
      finish.dispose();
      passes.dispose();
      for (const target of [main, later]) {
        target.depthTexture?.dispose();
        target.dispose();
      }
      unshaded.dispose();
      sky.geometry.dispose();
      sky.material.dispose();
    },
  };
}
export type Picture = ReturnType<typeof createPicture>;
