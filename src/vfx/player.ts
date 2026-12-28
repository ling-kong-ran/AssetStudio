import * as THREE from "three";
import { ASIDE, BEND_ORDER, bindScene } from "./behind";
import {
  phasesAt,
  pointAt,
  previewed,
  readEffect,
  standInAt,
  travelAt,
  type CompiledEffect,
  type Draw,
  type InstancesDraw,
  type LightDraw,
  type Look,
  type PhaseState,
  type ShakeDraw,
  type SkinDraw,
  type StripsDraw,
  type Vec4,
  type Way,
} from "./effect";
import { holdGas, type GasSource } from "./gas";
import {
  clearHead,
  DATA_WIDTH,
  drawFragment,
  instanceVertex,
  litFragmentHead,
  litVertexCall,
  litVertexHead,
  skinVertex,
  stripVertex,
  volumeFragment,
  volumeVertex,
  type Lies,
} from "./shaders";
import { createBirths, surfaceOf, type Body, type Sown, type Surface } from "./skin";

const HISTORY = 128;
const BLEND = { add: 0, mix: 1, lit: 2, refract: 3 } as const;
const COLOR_BY = { life: 0, value: 1, along: 2, across: 3, grazing: 4 } as const;
const FIELD = { recorded: 0, ellipsoid: 1, column: 2, slab: 3, torus: 4 } as const;
const ROW = { instances: 3, skin: 3, strips: 3, volume: 7, light: 2, shake: 2 } as const;

const BLENDING = { transparent: true, premultipliedAlpha: true, depthWrite: false, toneMapped: false } as const;

type Uniforms = Record<string, THREE.IUniform>;
type Part = {
  draw: Draw;
  phase: number;
  /** `now`: the frame since the effect began; `moved`: what was found out about earlier frames no longer holds. */
  show(state: PhaseState | undefined, intensity: number, counting: boolean, now: number, moved: boolean): void;
  dispose(): void;
};

/** What stands in for a model of the game. */
const CLOTH = { color: 0x8d8a86, roughness: 0.75 };

/** Pictures that the shadow of the key may have, KEY_VIEWS in shaders.ts. */
const KEY_VIEWS = 3;
/** Metres around a lamp of an effect of its own size in which nothing throws a shadow. */
const NEAR = 0.05;
/** Where nothing throws a shadow. A texture that was never sent would keep the gas from being drawn at all. */
const NO_SHADOW: THREE.DepthTexture = Object.assign(new THREE.DepthTexture(1, 1), { compareFunction: THREE.LessEqualCompare, needsUpdate: true });
/** Light that gas catches from the scene, taken from the scene's own lamps by `readSceneLight`. */
const sceneLight = {
  keyDirection: { value: new THREE.Vector3(0, 1, 0) },
  keyColor: { value: new THREE.Color(0, 0, 0) },
  ambient: { value: new THREE.Color(0, 0, 0) },
  keyShadow: { value: NO_SHADOW },
  keyInto: { value: Array.from({ length: KEY_VIEWS }, () => new THREE.Matrix4()) },
  keyTiles: { value: Array.from({ length: KEY_VIEWS }, () => new THREE.Vector4()) },
  keyViews: { value: 0 },
  grainTurn: { value: 0 },
};
/** Gas is looked at in steps that begin elsewhere in every pixel. The layers of one picture (scene/picture) begin them elsewhere again. */
export const setGrain = (layer: number) => void (sceneLight.grainTurn.value = layer);
/** The shadow of a lamp as depth seen from it: pictures of growing size around the camera, each in its tile (left, bottom, width, height,
 * as shares) of one texture. `into` leads from the scene to a place in a tile and the depth there. */
export interface KeyShadow {
  picture: THREE.DepthTexture;
  into: readonly THREE.Matrix4[];
  tiles: readonly THREE.Vector4[];
}

/** Before a scene is drawn: gas takes the strongest of its suns as its key, and what fills the shadows as ambient. `around` is
 * the mean radiance of what is around and not one of the lamps, `shadowOf` the shadow of a sun if it has one. */
export function readSceneLight(scene: THREE.Scene, around?: THREE.Color, shadowOf?: (sun: THREE.DirectionalLight) => KeyShadow | null) {
  let key: THREE.DirectionalLight | undefined;
  const { keyDirection, keyColor, ambient, keyShadow, keyInto, keyTiles, keyViews } = sceneLight;
  if (around) ambient.value.copy(around);
  else ambient.value.setRGB(0, 0, 0);
  scene.traverseVisible((o) => {
    if (o instanceof THREE.DirectionalLight) {
      if (!key || o.intensity > key.intensity) key = o;
    } else if (o instanceof THREE.HemisphereLight) {
      // Gas is lit from all around: half of what comes from above and half of what comes from below.
      add(o.color, o.intensity / 2);
      add(o.groundColor, o.intensity / 2);
    } else if (o instanceof THREE.AmbientLight) add(o.color, o.intensity);
  });
  function add(color: THREE.Color, intensity: number) {
    const k = intensity / Math.PI;
    ambient.value.r += color.r * k;
    ambient.value.g += color.g * k;
    ambient.value.b += color.b * k;
  }
  const shadow = key && shadowOf?.(key);
  keyShadow.value = shadow?.picture ?? NO_SHADOW;
  keyViews.value = shadow?.into.length ?? 0;
  shadow?.into.forEach((into, i) => keyInto.value[i].copy(into));
  shadow?.tiles.forEach((tile, i) => keyTiles.value[i].copy(tile));
  if (!key) return void keyColor.value.setRGB(0, 0, 0);
  key.getWorldPosition(keyDirection.value).sub(key.target.getWorldPosition(new THREE.Vector3())).normalize();
  keyColor.value.copy(key.color).multiplyScalar(key.intensity / Math.PI);
}

function dataTexture(floats: Float32Array) {
  const height = Math.max(1, Math.ceil(floats.length / 4 / DATA_WIDTH));
  const full = new Float32Array(DATA_WIDTH * height * 4);
  full.set(floats);
  const texture = new THREE.DataTexture(full, DATA_WIDTH, height, THREE.RGBAFormat, THREE.FloatType);
  texture.needsUpdate = true;
  return texture;
}

async function picture(bytes: Uint8Array<ArrayBuffer>, repeat: boolean) {
  const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/png" }), {
    premultiplyAlpha: "none",
    colorSpaceConversion: "none",
  });
  const texture = new THREE.Texture(bitmap);
  texture.flipY = false;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.anisotropy = 8;
  if (repeat) texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/** 32 cells in each direction and four channels, packed as one grey picture. */
async function lattice(bytes: Uint8Array<ArrayBuffer>) {
  const bitmap = await createImageBitmap(new Blob([bytes], { type: "image/png" }), { colorSpaceConversion: "none" });
  const canvas = document.createElement("canvas");
  canvas.width = 1024;
  canvas.height = 128;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();
  const grey = ctx.getImageData(0, 0, 1024, 128).data;
  const out = new Uint8Array(32 ** 3 * 4);
  for (let z = 0; z < 32; z++)
    for (let y = 0; y < 32; y++)
      for (let x = 0; x < 32; x++)
        for (let c = 0; c < 4; c++) out[((z * 32 + y) * 32 + x) * 4 + c] = grey[((c * 32 + y) * 1024 + z * 32 + x) * 4];
  const texture = new THREE.Data3DTexture(out, 32, 32, 32);
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.wrapS = texture.wrapT = texture.wrapR = THREE.RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/** three's own lit material, with its vertices read from the tables and its colours from the look. */
function litMaterial(look: Look, uniforms: Uniforms, lies: Lies) {
  const clear = look.clear > 0;
  // What is behind a clear body is drawn into it. Any other stays among what is solid in the scene, before every layer that lets something
  // through, and is blended with what is solid behind it while it comes or goes.
  const material = new THREE.MeshStandardMaterial({
    roughness: look.roughness, metalness: look.metallic, side: THREE.DoubleSide, transparent: clear, forceSinglePass: true,
    ...(!clear && { blending: THREE.CustomBlending, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor }),
  });
  const defines = lies === "skin" ? { ON_BODY: "" } : {};
  Object.assign((material as unknown as THREE.ShaderMaterial).defines, defines);
  const vertex = (source: string, view = "viewMatrix") =>
    // What is read has the bones and shapes of a body in it already.
    (lies === "skin" ? source.replace(/#include <(skinbase|skinnormal|skinning|morphinstance|morphnormal|morphtarget)_vertex>/g, "") : source)
      .replace("void main() {", () => `${litVertexHead(lies)}\nvoid main() {\n  ${litVertexCall(lies)}`)
      .replace("#include <beginnormal_vertex>", "vec3 objectNormal = instanceNormal;")
      .replace("#include <defaultnormal_vertex>", "vec3 transformedNormal = (viewMatrix * vec4(instanceNormal, 0.)).xyz;")
      .replace("#include <begin_vertex>", "vec3 transformed = instancePoint;")
      .replace(
        "#include <project_vertex>",
        `vec4 mvPosition = ${view} * vec4(transformed, 1.);\n  gl_Position = projectionMatrix * mvPosition;`,
      )
      .replace("#include <worldpos_vertex>", "vec4 worldPosition = vec4(transformed, 1.);");
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = vertex(shader.vertexShader);
    shader.fragmentShader = shader.fragmentShader
      .replace("void main() {", `${litFragmentHead}${clear ? clearHead : ""}\nvoid main() {`)
      .replace(
        "#include <color_fragment>",
        `vec3 pigment;
  vec2 warped;
  vec3 worn = sampleSurface(HERE, pigment, warped);
  vec4 finish = materialResponse(worn.x, pigment);
  finish.yz *= materialFactors(warped);
  float mappedAO = surfaceOcclusion(warped);
  vec4 state = lut(lutBase, 1, vLife);
  float solid = surfaceOpacity(worn.z) * worn.y * state.y * vShow;
  diffuseColor.a = solid;`,
      )
      .replace("#include <roughnessmap_fragment>", "$&\nroughnessFactor *= finish.y;")
      .replace("#include <metalnessmap_fragment>", "$&\nmetalnessFactor *= finish.z;")
      .replace("#include <normal_fragment_maps>", "normal = surfaceNormal(bumped(normal, -vViewPosition, finish.x), -vViewPosition, warped);\nif (solid < .004) discard;")
      .replace("#include <aomap_fragment>", "$&\nreflectedLight.indirectDiffuse *= mappedAO; reflectedLight.indirectSpecular *= mappedAO;")
      .replace(
        "#include <emissivemap_fragment>",
        `vec3 toEye = isOrthographic ? vec3(0., 0., 1.) : normalize(vViewPosition);
  float away = 1. - abs(dot(normal, toEye));
  diffuseColor.rgb = pigment * paint(worn.x * worn.y, away);
  totalEmissiveRadiance += diffuseColor.rgb * (state.x * finish.w + rim * away * away * away) * intensity;${clear ? `
  totalEmissiveRadiance += clear * through(normal, toEye, diffuseColor.rgb, roughnessFactor, vViewPosition.z);
  diffuseColor.rgb *= 1. - clear;` : ""}`,
      );
  };
  material.customProgramCacheKey = () => `effect-lit-${lies}-${clear}`;
  const shadow = <M extends THREE.Material>(m: M) => {
    Object.assign(m, { defines: { FOR_SHADOW: "", ...defines } });
    m.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, uniforms);
      // For the six looks of a point lamp three.js turns one camera and does not always send its viewMatrix again.
      shader.vertexShader = vertex(shader.vertexShader, "modelViewMatrix * inverse(modelMatrix)");
      shader.fragmentShader = shader.fragmentShader.replace(/void main ?\(\) \{/, `${litFragmentHead}
uniform float clear;
void main() {
  vec3 worn = pattern(HERE);
  if (surfaceOpacity(worn.z) * worn.y * lut(lutBase, 1, vLife).y * vShow < .5) discard;
  // Light comes through a clear body, so only some of its shadow is there.
  ivec2 cell = ivec2(gl_FragCoord.xy) & 3, fine = cell & 1, wide = cell >> 1;
  float order = float(4 * ((fine.x ^ fine.y) * 2 + fine.y) + (wide.x ^ wide.y) * 2 + wide.y);
  if ((order + .5) / 16. < clear * .85) discard;`);
    };
    m.customProgramCacheKey = () => `effect-shadow-${lies}`;
    return m;
  };
  return {
    material,
    depth: shadow(new THREE.MeshDepthMaterial({ depthPacking: THREE.RGBADepthPacking })),
    distance: shadow(new THREE.MeshDistanceMaterial()),
  };
}

export type EffectView = {
  intensity: number;
  // Draws only this layer at full strength and leaves the others out.
  only?: string | null;
  // Draws everything but this layer.
  without?: string | null;
  // Shows what every pixel costs instead of the picture (READS in shaders.ts). Bodies lit by the scene are left out.
  counting?: boolean;
  // The ways of outside points in the world. A point that is not named moves as the design's preview says.
  outside?: Record<string, Way>;
  // The models that its layers lie on or leave. One that is not named has the shape of the design's preview, which is drawn as well.
  bodies?: Record<string, Body>;
};

/** A body of the design and what is there for it now. */
type Guest = {
  body: Body;
  // What stands in for it, and puts that where it is at a frame.
  own: { body: Body; mesh: THREE.Mesh; stand(frame: number): void };
};

/**
 * Replays one compiled effect. Nothing is simulated here: every frame is a function of the frame number, so scrubbing,
 * recording and the engines all show the same thing.
 */
export function createEffectPlayer(gas: GasSource, onChange?: () => void) {
  const group = new THREE.Group();
  group.name = "Effect";
  // Two rows for where the effect was, place and turn, and one for each outside place.
  let history = historyTexture(0);
  const box = new THREE.BoxGeometry(1, 1, 1);
  let effect: CompiledEffect | undefined;
  let parts: Part[] = [];
  let owned: { dispose(): void }[] = [];
  let gases: { release(): void }[] = [];
  let guests: Guest[] = [];
  let historySpan = 1;
  let generation = 0;
  let loading = false;
  let awaitsGas = false;
  let errors: string[] = [];

  function clear() {
    for (const p of parts) p.dispose();
    for (const o of owned) o.dispose();
    for (const g of gases) g.release();
    parts = [];
    owned = [];
    gases = [];
    guests = [];
    group.clear();
  }

  async function load(bytes: ArrayBuffer) {
    const mine = ++generation;
    const next = readEffect(bytes);
    loading = true;
    errors = [];
    const pictures: Record<string, THREE.Texture> = {};
    let cells: THREE.Data3DTexture | undefined;
    await Promise.all(
      Object.keys(next.header.pictures).map(async (name) => {
        if (name === "lattice") cells = await lattice(next.picture(name));
        else pictures[name] = await picture(next.picture(name), name === "noise");
      }),
    );
    const drop = () => [...Object.values(pictures), ...(cells ? [cells] : [])].forEach((t) => t.dispose());
    if (mine !== generation) return drop();
    // Held before the old ones are let go, so gas that both use is not fetched again.
    const holds = next.header.gases.map((name) => ({ name, hold: holdGas(name, gas) }));
    clear();
    effect = next;
    gases = holds.map((h) => h.hold);
    build(next, pictures, cells);
    owned.push({ dispose: drop });
    // Gas arrives later; until then its layers are not drawn and `awaitsGas` says so.
    awaitsGas = holds.length > 0;
    onChange?.();
    await Promise.all(
      holds.map(async ({ name, hold }) => {
        try {
          const frames = await hold.frames;
          if (mine !== generation) return;
          for (const p of parts)
            if (p.draw.type === "volume" && p.draw.gas === name) (p as Part & { gas?: THREE.Data3DTexture[] }).gas = frames;
        } catch (error) {
          if (mine === generation) errors.push(error instanceof Error ? error.message : String(error));
        }
      }),
    );
    if (mine !== generation) return;
    loading = awaitsGas = false;
    onChange?.();
  }

  function build(source: CompiledEffect, pictures: Record<string, THREE.Texture>, cells?: THREE.Data3DTexture) {
    const { header, floats, indices } = source;
    const table = dataTexture(floats);
    owned.push(table);
    const shapes = header.geometries.map((g) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute("position", new THREE.BufferAttribute(floats.subarray(g.positions, g.positions + g.vertices * 3), 3));
      geometry.setAttribute("normal", new THREE.BufferAttribute(floats.subarray(g.normals, g.normals + g.vertices * 3), 3));
      geometry.setAttribute("uv", new THREE.BufferAttribute(floats.subarray(g.uvs, g.uvs + g.vertices * 2), 2));
      geometry.setIndex(new THREE.BufferAttribute(indices.subarray(g.indices, g.indices + g.count), 1));
      owned.push(geometry);
      return geometry;
    });
    const instanced = (shape: THREE.BufferGeometry, count: number) => {
      const geometry = new THREE.InstancedBufferGeometry();
      for (const [name, attribute] of Object.entries(shape.attributes)) geometry.setAttribute(name, attribute);
      geometry.setIndex(shape.index);
      geometry.instanceCount = count;
      return geometry;
    };
    historySpan = header.memory;
    history.dispose();
    history = historyTexture(header.points.length);
    if (header.bodies) {
      const cloth = new THREE.MeshStandardMaterial(CLOTH);
      owned.push(cloth);
      guests = header.bodies.map(({ geometry }, i) => {
        const mesh = new THREE.Mesh(shapes[geometry], cloth);
        mesh.castShadow = mesh.receiveShadow = true;
        group.add(mesh);
        let now = 0;
        const stand = (frame: number) => {
          standInAt(source, i, frame, mesh.position, mesh.quaternion);
          mesh.position.sub(group.position);
          mesh.updateWorldMatrix(true, false);
        };
        const body: Body = {
          meshes: [mesh],
          root: mesh,
          during(frames, look) {
            for (const frame of frames) {
              if (frame !== null) stand(frame);
              look(frame);
            }
            stand(now);
          },
        };
        return { body, own: { body, mesh, stand: (frame) => stand((now = frame)) } };
      });
    }
    header.phases.forEach((phase, index) => {
      for (const draw of phase.draws) {
        if (draw.type === "light") parts.push(lightPart(draw, index, floats));
        else if (draw.type === "skin") parts.push(skinPart(draw, index));
        else if (draw.type !== "shake") parts.push(meshPart(draw, index));
      }
    });

    /** What every drawn layer has in its shaders. */
    function common(draw: Exclude<Draw, LightDraw | ShakeDraw>, index: number): Uniforms {
      const phase = header.phases[index];
      return {
        data: { value: table },
        history: { value: history },
        historyStep: { value: 1 },
        rowBase: { value: draw.rows },
        rowCount: { value: draw.count },
        rowTexels: { value: draw.type === "instances" && draw.births !== undefined ? 4 : ROW[draw.type] },
        frameA: { value: 0 },
        frameB: { value: 0 },
        fraction: { value: 0 },
        entered: { value: 0 },
        left: { value: -1 },
        fade: { value: phase.fade },
        bodyLength: { value: draw.length },
        wraps: { value: draw.body && phase.loop && draw.length === phase.frames },
        body: { value: draw.body },
        attached: { value: draw.attached },
        seconds: { value: 0 },
        intensity: { value: 1 },
        counting: { value: false },
        sceneDepth: { value: null },
        depthClip: { value: false },
        cameraNear: { value: 0.1 },
        cameraFar: { value: 100 },
      };
    }
    function show(u: Uniforms, state: PhaseState, at: { a: number; b: number; f: number }, intensity: number, counting: boolean) {
      u.frameA.value = at.a;
      u.frameB.value = at.b;
      u.fraction.value = at.f;
      u.entered.value = state.entered;
      u.left.value = state.left;
      u.seconds.value = state.frame / header.fps;
      u.intensity.value = intensity;
      u.counting.value = counting;
      u.historyStep.value = historySpan / (HISTORY - 2);
    }
    /** The appearance of a layer, for its shaders. */
    function painted(look: Look): Uniforms {
      const mask = pictures[look.mask];
      return {
        mask: { value: mask },
        metalRough: { value: look.metalRough ? pictures[look.metalRough] : mask },
        metalRoughU: { value: look.metalRoughU ?? [0, 0, 0, 0] },
        metalRoughV: { value: look.metalRoughV ?? [0, 0, 0, 0] },
        detailNormal: { value: look.detailNormal ? pictures[look.detailNormal] : mask },
        detailNormalU: { value: look.detailNormalU ?? [0, 0, 0, 0] },
        detailNormalV: { value: look.detailNormalV ?? [0, 0, 0, 0] },
        occlusion: { value: look.occlusion ? pictures[look.occlusion] : mask },
        occlusionU: { value: look.occlusionU ?? [0, 0, 0, 0] },
        occlusionV: { value: look.occlusionV ?? [0, 0, 0, 0] },
        originalColor: { value: look.rgba === true },
        noise: { value: pictures.noise ?? mask },
        lutBase: { value: look.lut },
        mapping: { value: look.mapping ?? 0 },
        colorBy: { value: COLOR_BY[look.colorBy] },
        noiseChannel: { value: look.noise },
        noiseScale: { value: look.scale },
        noiseFlow: { value: look.flow },
        sheet: { value: look.sheet },
        noiseAmount: { value: look.amount },
        noiseWarp: { value: look.warp },
        edge: { value: look.edge },
        rim: { value: look.rim },
        bump: { value: look.bump },
        responseChannel: { value: look.response ?? 0 },
        clear: { value: look.clear },
        blend: { value: BLEND[look.blend] },
      };
    }
    type Dress = { material: THREE.Material; depth?: THREE.Material; distance?: THREE.Material };
    /** What a layer with this appearance is drawn with. */
    function dress(look: Look, u: Uniforms, lies: Lies, side: THREE.Side = THREE.DoubleSide): Dress {
      // Layers share programs, and a sampler that nobody sets still points to where the layer before had its picture, whatever lies there now.
      u.scenePicture = { value: null };
      if (look.blend === "lit") return litMaterial(look, u, lies);
      return {
        material: new THREE.ShaderMaterial({
          ...BLENDING,
          uniforms: u,
          vertexShader: { instances: instanceVertex, strips: stripVertex, skin: skinVertex }[lies],
          fragmentShader: drawFragment,
          side,
          defines: lies === "skin" ? { ON_BODY: "" } : {},
        }),
      };
    }
    function take(mesh: THREE.Mesh, draw: Draw, uniforms: Uniforms, order: number) {
      mesh.frustumCulled = false;
      mesh.renderOrder = order;
      Object.assign(mesh.userData, { uniforms, layer: draw.layer });
      group.add(mesh);
    }
    function finish(mesh: THREE.Mesh, draw: InstancesDraw | SkinDraw | StripsDraw, { depth, distance }: Dress, u: Uniforms) {
      const { blend, clear } = draw.look;
      if (depth) mesh.customDepthMaterial = depth;
      if (distance) mesh.customDistanceMaterial = distance;
      if (blend === "lit") {
        mesh.castShadow = draw.type !== "instances" || draw.facing === "none";
        mesh.receiveShadow = true;
      }
      if (blend === "refract" || clear || (blend !== "lit" && draw.type === "instances" && draw.facing === "camera"))
        mesh.onBeforeRender = bindScene as THREE.Mesh["onBeforeRender"];
      take(mesh, draw, u, blend === "refract" || clear ? BEND_ORDER : 10 + draw.order);
    }

    function meshPart(draw: Exclude<Draw, LightDraw | ShakeDraw | SkinDraw>, index: number): Part {
      const phase = header.phases[index], u = common(draw, index);
      let mesh: THREE.Mesh, births: ReturnType<typeof createBirths> | undefined;
      const throwaway: { dispose(): void }[] = [];
      if (draw.type === "volume") {
        Object.assign(u, {
          gasA: { value: null },
          gasB: { value: null },
          gasMix: { value: 0 },
          lattice: { value: cells },
          field: { value: FIELD[draw.field] },
          param: { value: draw.param },
          skin: { value: draw.skin },
          scenePicture: { value: null },
          detail: { value: draw.detail },
          detailScale: { value: draw.detailScale },
          drift: { value: draw.drift },
          rampBase: { value: draw.ramp },
          loopSeconds: { value: phase.loop ? phase.frames / header.fps : 0 },
          ...sceneLight,
        });
        const geometry = instanced(box, draw.count);
        const material = new THREE.ShaderMaterial({
          ...BLENDING,
          uniforms: u,
          vertexShader: volumeVertex,
          fragmentShader: volumeFragment,
          side: THREE.BackSide,
          // The march itself stops at solid things, which may stand in front of the far side.
          depthTest: false,
        });
        throwaway.push(geometry, material);
        mesh = new THREE.Mesh(geometry, material);
        mesh.onBeforeRender = bindScene as THREE.Mesh["onBeforeRender"];
        take(mesh, draw, u, 10 + draw.order);
      } else {
        const look = draw.look;
        Object.assign(u, painted(look));
        let geometry: THREE.BufferGeometry;
        if (draw.type === "strips") {
          geometry = stripGeometry(draw.strips, draw.points, draw.count);
          Object.assign(u, {
            lineBase: { value: draw.lines },
            lineSets: { value: draw.sets },
            lineStrips: { value: draw.strips },
            linePoints: { value: draw.points },
            lineTexels: { value: draw.texels },
            hold: { value: draw.hold },
            trail: { value: draw.rows < 0 },
            facing: { value: draw.facing === "flat" ? 0 : 1 },
            normalAxis: { value: draw.normal },
            held: { value: draw.held },
            heldStep: { value: draw.held.map((i) => (i < 0 ? 1 : header.points[i].memory / (HISTORY - 2))) },
            chord: { value: draw.chord },
            metres: { value: draw.metres },
            tile: { value: draw.tile },
            curved: { value: false },
          });
        } else {
          const shape = header.geometries[draw.geometry];
          geometry = instanced(shapes[draw.geometry], draw.count);
          if (draw.births !== undefined) {
            births = createBirths(floats.subarray(draw.births * 4, draw.births * 4 + draw.born! * 8), draw.born!, DATA_WIDTH);
            throwaway.push(births.texture);
          }
          Object.assign(u, {
            facing: { value: draw.facing === "none" ? 0 : draw.facing === "camera" ? 1 : 2 },
            poses: { value: [shape.poseBase ?? 0, shape.vertices, shape.poseCount ?? 0] },
            relief: { value: !!draw.relief },
            sown: { value: !!births },
            births: { value: births?.texture ?? null },
            smear: { value: draw.smear ?? 0 },
            tile: { value: 0 },
            curved: { value: draw.curved },
          });
        }
        const worn = dress(look, u, draw.type);
        throwaway.push(geometry, ...Object.values(worn));
        mesh = new THREE.Mesh(geometry, worn.material);
        finish(mesh, draw, worn, u);
        // Sheets share the requested world height even after regrouping. Bias only the
        // depth test against opaque geometry. Transparent sheets draw in declared order.
        if (draw.type === "instances" && draw.relief !== undefined)
          Object.assign(worn.material, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
      }
      let body: Body | undefined;
      const part: Part & { gas?: THREE.Data3DTexture[] } = {
        draw,
        phase: index,
        show(state, intensity, counting, now, moved) {
          const at = state ? place(draw, phase.loop, state) : undefined;
          mesh.visible = !!at && (draw.type !== "volume" || !draw.gas || !!part.gas);
          if (!at || !state || !mesh.visible) return;
          show(u, state, at, intensity, counting);
          if (draw.type === "volume" && part.gas) {
            // Every copy of a volume plays the same moment of its recording as the first one that is alive.
            const row = (draw.rows + at.a * draw.count * ROW.volume + 3) * 4;
            const later = (draw.rows + at.b * draw.count * ROW.volume + 3) * 4;
            const moment = floats[row] + Math.max(0, floats[later] - floats[row]) * at.f;
            const i = Math.min(part.gas.length - 1, Math.floor(moment));
            u.gasA.value = part.gas[i];
            u.gasB.value = part.gas[Math.min(part.gas.length - 1, i + 1)];
            u.gasMix.value = moment - i;
          }
          if (draw.type === "instances" && births) {
            const guest = guests[draw.on!], sown: Sown[] = [];
            for (let i = 0; i < draw.born!; i++) {
              const [born, lives] = floats.subarray((draw.births! + i * 2) * 4, (draw.births! + i * 2) * 4 + 2);
              const age = phase.loop ? (((state.frame - born) % phase.frames) + phase.frames) % phase.frames : state.frame - born;
              // Those that are over at this frame may still be seen on the way to it, and those of the next one already.
              if (age > -1 && age < lives + 1 && age < state.entered + 1) sown.push({ number: i, since: now - age });
            }
            births.update(guest.body, sown, draw.offset! * group.getWorldScale(scratch).x, draw.attached, moved || body !== guest.body);
            body = guest.body;
          }
        },
        dispose: () => throwaway.forEach((o) => o.dispose()),
      };
      return part;
    }

    /** A layer that lies on a body: each mesh of that once more, with the same corners, bones and shapes. */
    function skinPart(draw: SkinDraw, index: number): Part {
      const phase = header.phases[index], guest = () => guests[draw.on].body;
      const u: Uniforms = {
        ...common(draw, index),
        ...painted(draw.look),
        effect: { value: new THREE.Matrix4() },
        bodyPlace: { value: new THREE.Vector3() },
        restLow: { value: new THREE.Vector3() },
        restSize: { value: new THREE.Vector3() },
        standOff: { value: draw.offset },
        tile: { value: 0 },
        curved: { value: true },
      };
      // The far side of one that stands off is behind the body, save for a rim around it, and over small hollows it is inside out.
      const worn = dress(draw.look, u, "skin", draw.offset > 0 ? THREE.FrontSide : THREE.DoubleSide);
      // Without a distance it lies exactly in the surface of the body, which would be seen through it here and there.
      Object.assign(worn.material, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
      let meshes: THREE.Mesh[] = [], lies: Surface | undefined;
      const strip = () => {
        for (const mesh of meshes) {
          group.remove(mesh);
          // The corners and bones belong to the body.
          for (const name of Object.keys(mesh.geometry.attributes)) mesh.geometry.deleteAttribute(name);
          mesh.geometry.setIndex(null);
          mesh.geometry.dispose();
        }
        meshes = [];
      };
      const put = (surface: Surface) => {
        strip();
        lies = surface;
        u.restLow.value.copy(surface.box.min);
        surface.box.getSize(u.restSize.value);
        meshes = surface.hides.map(({ mesh: under, rest, restNormal, away, normal }) => {
          const geometry = instanced(under.geometry, draw.count);
          for (const [name, values] of Object.entries({ normal, rest, restNormal, away })) geometry.setAttribute(name, values);
          geometry.morphAttributes = under.geometry.morphAttributes;
          geometry.morphTargetsRelative = under.geometry.morphTargetsRelative;
          let mesh = new THREE.Mesh(geometry, worn.material);
          if (under instanceof THREE.SkinnedMesh) {
            const skinned = new THREE.SkinnedMesh(geometry, worn.material);
            skinned.bindMode = under.bindMode;
            skinned.bind(under.skeleton, under.bindMatrix);
            // Kept right for every pose by who moves the body.
            skinned.boundingSphere = under.boundingSphere;
            mesh = skinned;
          }
          mesh.morphTargetInfluences = under.morphTargetInfluences;
          mesh.morphTargetDictionary = under.morphTargetDictionary;
          // It is where the body is, whatever moves that and whenever.
          mesh.matrixAutoUpdate = mesh.matrixWorldAutoUpdate = false;
          const update = mesh.updateMatrixWorld;
          mesh.updateMatrixWorld = function (force) {
            under.updateWorldMatrix(true, false);
            this.matrixWorld.copy(under.matrixWorld);
            u.effect.value.copy(group.matrixWorld);
            u.bodyPlace.value.setFromMatrixPosition(guest().root.matrixWorld);
            update.call(this, force);
          };
          finish(mesh, draw, worn, u);
          return mesh;
        });
      };
      return {
        draw,
        phase: index,
        show(state, intensity, counting) {
          const at = state ? place(draw, phase.loop, state) : undefined;
          if (at) {
            const surface = surfaceOf(guest());
            if (surface !== lies) put(surface);
          }
          for (const mesh of meshes) {
            mesh.visible = !!at;
            if (at) mesh.updateMatrixWorld(true);
          }
          if (at && state) show(u, state, at, intensity, counting);
        },
        dispose() {
          strip();
          Object.values(worn).forEach((material) => material.dispose());
        },
      };
    }

    function lightPart(draw: LightDraw, index: number, values: Float32Array): Part {
      const phase = header.phases[index];
      const lamps = Array.from({ length: draw.count }, () => {
        const lamp = new THREE.PointLight(0xffffff, 0, 1, 2);
        lamp.castShadow = draw.shadows;
        lamp.shadow.mapSize.set(1024, 1024);
        lamp.shadow.bias = -0.002;
        lamp.shadow.radius = 4;
        // For copies in a set (scene/picture/levels.ts): what is finer than the blur is not seen.
        lamp.shadow.camera.userData.pixels = 256;
        group.add(lamp);
        return lamp;
      });
      return {
        draw,
        phase: index,
        show(state, intensity) {
          const at = state ? place(draw, phase.loop, state) : undefined;
          let k = intensity;
          if (state && phase.fade)
            k *= Math.min(1, state.entered / phase.fade) * (state.left < 0 ? 1 : Math.max(0, 1 - state.left / phase.fade));
          // In a small effect the lamp stays as near to its place as the body around it is thin.
          const scale = group.getWorldScale(scratch).x, aside = ASIDE.clone().divideScalar(Math.max(1, scale)).applyQuaternion(group.getWorldQuaternion(new THREE.Quaternion()).invert());
          lamps.forEach((lamp, i) => {
            // Dark lamps stay in the scene: adding one would rebuild every material. Only their shadows are not drawn.
            lamp.intensity = 0;
            lamp.shadow.autoUpdate = false;
            if (!at) return;
            const a = (draw.rows + (at.a * draw.count + i) * 2) * 4,
              b = (draw.rows + (at.b * draw.count + i) * 2) * 4;
            const mix = (o: number) => values[a + o] + (values[b + o] - values[a + o]) * at.f;
            const r = mix(4), g = mix(5), blue = mix(6), top = Math.max(r, g, blue);
            if (top <= 0) return;
            lamp.position.set(mix(0), mix(1), mix(2)).add(aside);
            const view = lamp.shadow.camera;
            lamp.distance = mix(3) * scale;
            // A thin body around the lamp keeps its light in, however large the effect stands there.
            if (view.near !== NEAR * scale) {
              view.near = NEAR * scale;
              view.updateProjectionMatrix();
            }
            lamp.color.setRGB(r / top, g / top, blue / top);
            lamp.intensity = top * k;
            lamp.shadow.autoUpdate = lamp.intensity > 0;
          });
        },
        dispose: () => lamps.forEach((lamp) => lamp.dispose()),
      };
    }
  }

  const scratch = new THREE.Vector3();
  type Seat = { frame: number; at: THREE.Vector3; turn: THREE.Quaternion; size: number; matrix: THREE.Matrix4 };
  let seats: Seat[] = [];
  /** Remembers where the effect was, so that what it leaves behind stays there. After a jump it stood here all the time. Says whether
   * something else is remembered now than before. */
  function remember(frame: number, outside: Record<string, Way>): boolean {
    const span = historySpan * effect!.header.fps;
    const base = group.parent ?? group;
    base.updateWorldMatrix(true, false);
    const passed = seats.length ? frame - seats[0].frame : -1;
    const jumped = passed < 0 || passed > 8, moved = jumped || (passed === 0 && !seats[0].matrix.equals(base.matrixWorld));
    if (jumped) seats = [];
    if (seats.length > 1 && seats[0].matrix.equals(base.matrixWorld) && seats[1].matrix.equals(base.matrixWorld)) seats[0].frame = frame;
    else {
      if (passed === 0) seats.shift();
      const seat: Seat = { frame, at: new THREE.Vector3(), turn: new THREE.Quaternion(), size: 1, matrix: base.matrixWorld.clone() };
      const size = new THREE.Vector3();
      base.matrixWorld.decompose(seat.at, seat.turn, size);
      seat.size = size.x;
      seats.unshift(seat);
    }
    while (seats.length > 2 && frame - seats[seats.length - 2].frame > span) seats.pop();
    const values = history.image.data as unknown as Float32Array;
    const at = new THREE.Vector3(), turn = new THREE.Quaternion();
    /** Goes back in time from now: `each` gets the frame, and the size the effect had; `at` and `turn` are set. */
    const back = (seconds: number, each: (i: number, then: number, size: number) => void) => {
      for (let i = 0, k = 0; i < HISTORY; i++) {
        const then = frame - (i / (HISTORY - 2)) * seconds * effect!.header.fps;
        while (k + 1 < seats.length && seats[k + 1].frame > then) k++;
        const a = seats[k], b = seats[Math.min(k + 1, seats.length - 1)];
        const f = a.frame > b.frame ? Math.min(1, Math.max(0, (a.frame - then) / (a.frame - b.frame))) : 0;
        at.lerpVectors(a.at, b.at, f);
        turn.slerpQuaternions(a.turn, b.turn, f);
        each(i, then, a.size + (b.size - a.size) * f);
      }
    };
    back(historySpan, (i, then, size) => {
      travelAt(effect!.header, then, scratch);
      scratch.multiplyScalar(size).applyQuaternion(turn).add(at);
      values.set([scratch.x, scratch.y, scratch.z, size], i * 4);
      values.set([turn.x, turn.y, turn.z, turn.w], (HISTORY + i) * 4);
    });
    const place: Vec4 = [0, 0, 0, 0];
    effect!.header.points.forEach((point, row) => {
      const way = outside[point.name] ?? previewed(effect!, row);
      const own = !outside[point.name];
      back(point.memory, (i, then, size) => {
        pointAt(way, then, place);
        if (!own) return values.set(place, (HISTORY * (2 + row) + i) * 4);
        scratch.set(place[0], place[1], place[2]).multiplyScalar(size).applyQuaternion(turn).add(at);
        values.set([scratch.x, scratch.y, scratch.z, place[3] * size], (HISTORY * (2 + row) + i) * 4);
      });
    });
    history.needsUpdate = true;
    return moved;
  }

  return {
    group,
    load,
    get header() {
      return effect?.header;
    },
    get loading() {
      return loading;
    },
    /** Everything but the gas is shown. */
    get awaitsGas() {
      return awaitsGas;
    },
    get errors(): readonly string[] {
      return errors;
    },
    update(frame: number, view: EffectView) {
      if (!effect) return;
      const states = phasesAt(effect.header, frame);
      travelAt(effect.header, frame, group.position);
      const moved = remember(frame, view.outside ?? {});
      guests.forEach((guest, i) => {
        guest.body = view.bodies?.[effect!.header.bodies![i].name] ?? guest.own.body;
        guest.own.stand(frame);
        guest.own.mesh.visible = guest.body === guest.own.body && !view.counting;
      });
      for (const part of parts) {
        const state = states.find((s) => s.index === part.phase);
        const hidden = (view.only && view.only !== part.draw.layer) || view.without === part.draw.layer;
        const { type } = part.draw, uncounted = type === "light" || ((type === "instances" || type === "skin") && part.draw.look.blend === "lit");
        part.show(hidden || (view.counting && uncounted) ? undefined : state, view.intensity, !!view.counting, frame, moved);
      }
    },
    /** Camera offset in metres and tilt in degrees for someone standing at `eye`. */
    shake(frame: number, eye: THREE.Vector3, out: THREE.Vector4) {
      out.set(0, 0, 0, 0);
      if (!effect) return out;
      for (const state of phasesAt(effect.header, frame))
        for (const draw of effect.header.phases[state.index].draws) {
          if (draw.type !== "shake") continue;
          const at = place(draw, effect.header.phases[state.index].loop, state);
          if (!at) continue;
          const a = (draw.rows + at.a * 2) * 4, b = (draw.rows + at.b * 2) * 4;
          const mix = (o: number) => effect!.floats[a + o] + (effect!.floats[b + o] - effect!.floats[a + o]) * at.f;
          const away = group.localToWorld(scratch.set(mix(4), mix(5), mix(6))).distanceTo(eye);
          const felt = Math.max(0, 1 - away / mix(7)) ** 2;
          out.x += mix(0) * felt;
          out.y += mix(1) * felt;
          out.z += mix(2) * felt;
          out.w += mix(3) * felt;
        }
      return out;
    },
    dispose() {
      generation++;
      clear();
      history.dispose();
      box.dispose();
      effect = undefined;
    },
  };
}
export type EffectPlayer = ReturnType<typeof createEffectPlayer>;

/** The two rows around a moment of a draw, or nothing when it is over or has not begun. */
function place(draw: Draw, loop: boolean, state: PhaseState) {
  const at = state.frame - draw.first;
  if (loop) {
    const a = Math.floor(at) % draw.frames;
    return { a, b: (a + 1) % draw.frames, f: at - Math.floor(at) };
  }
  if (at < 0 || at > draw.frames - 1) return undefined;
  const a = Math.floor(at);
  return { a, b: Math.min(a + 1, draw.frames - 1), f: at - a };
}

function historyTexture(points: number) {
  const rows = 2 + points;
  return new THREE.DataTexture(new Float32Array(HISTORY * rows * 4), HISTORY, rows, THREE.RGBAFormat, THREE.FloatType);
}

function stripGeometry(strips: number, points: number, count: number) {
  const geometry = new THREE.InstancedBufferGeometry();
  const station = new Float32Array(strips * points * 2 * 3);
  const index: number[] = [];
  let k = 0;
  for (let s = 0; s < strips; s++)
    for (let p = 0; p < points; p++) {
      const at = (s * points + p) * 2;
      station.set([s, p, 0, s, p, 1], k);
      k += 6;
      if (p) index.push(at - 2, at - 1, at, at - 1, at + 1, at);
    }
  geometry.setAttribute("station", new THREE.BufferAttribute(station, 3));
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(strips * points * 2 * 3), 3));
  geometry.setIndex(index);
  geometry.instanceCount = count;
  return geometry;
}
