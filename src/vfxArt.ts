import * as T from "three";
import { t } from "./i18n";
import {
  evaluateParam,
  integratedRate,
  type VfxGraph,
  type VfxLayer,
} from "./vfx";
import { blade, crystal, disc, gate, rock, shieldPlates, throat } from "./vfxArt/geometry";
import { MOTES, debrisTrail, moteSprites, pieceSprites } from "./vfxArt/particles";
import { createRibbons, ribbonMaterial } from "./vfxForms";
import { selectFlowFrame } from "./vfxFlow";
import { resolveVfxTexture } from "./vfxTextureCache";
import {
  EFFECT_FRAGMENT,
  EFFECT_VERTEX,
  effectSettings,
  effectUniforms,
  type EffectPass,
} from "./vfxArt/material";

// Surface passes draw with the effect material (docs/VFX_EFFECT_MATERIAL.md); these are
// sprites and ribbons (src/vfxArt/particles.ts).
const particlePasses = new Set(["orbit", "star", "dust", "trail"]);

const tau = 2 * Math.PI;
const flat = new T.Quaternion().setFromAxisAngle(
  new T.Vector3(1, 0, 0),
  -Math.PI / 2,
);

export function role(layer: VfxLayer, _graph: VfxGraph) {
  if (layer.texture) return;
  return layer.solid ?? layer.art;
}

export function artLayer(layer: VfxLayer, graph: VfxGraph) {
  return !!role(layer, graph);
}

/** Art layers that every engine package receives as real meshes (core_daemon/vfx_art.py MESH_ROLES). */
export function meshLayer(layer: VfxLayer, graph: VfxGraph) {
  return !!role(layer, graph);
}

type Field = "cleavage" | "current";
type Sample = {
  texture: T.Texture;
  pending: boolean;
  failed: boolean;
  listeners: Set<() => void>;
};
const fields = new Map<Field, Sample>();
function acquire(name: Field, redraw: () => void) {
  let sample = fields.get(name);
  if (!sample) {
    const image = new Image();
    const texture = new T.Texture(image);
    texture.name = name;
    texture.colorSpace = T.NoColorSpace;
    texture.wrapS = texture.wrapT = T.RepeatWrapping;
    texture.anisotropy = 4;
    const item: Sample = {
      texture,
      pending: true,
      failed: false,
      listeners: new Set(),
    };
    fields.set(name, item);
    const finish = (ok: boolean) => {
      image.onload = image.onerror = null;
      item.failed = !ok;
      item.pending = false;
      if (ok) texture.needsUpdate = true;
      for (const f of item.listeners) f();
    };
    image.onload = () => finish(image.width === 512 && image.height === 512);
    image.onerror = () => finish(false);
    image.src = "./vfx/art/" + name + ".png";
    sample = item;
  }
  sample.listeners.add(redraw);
  return sample;
}

type Pass =
  | "lens"
  | "air"
  | "plates"
  | "cluster"
  | "ice"
  | "throat"
  | "gate"
  | "outer"
  | "orbit"
  | "aura"
  | "ground"
  | "frost"
  | "disc"
  | "ribbons"
  | "horizon"
  | "debris"
  | "rock"
  | "blade"
  | "trail"
  | "dust"
  | "star";

type Batch = ReturnType<typeof makePass>;
// A pass is an ordinary InstancedMesh. Its instanceMatrix, geometry attributes,
// ShaderMaterial source and uniforms remain accessible for game exporters.
function makePass(pass: Pass, frequency: number, field: T.Texture) {
  return makeEffectPass(pass as EffectPass, field, frequency);
}

// Instance transform of one art piece from its design quad's matrix (same rules in
// core_daemon/vfx_art.py instance(), pinned by tests/vfx-art-golden.mjs).
const pos = new T.Vector3(),
  scale = new T.Vector3(),
  q = new T.Quaternion(),
  angle = new T.Euler(),
  spin = new T.Quaternion(),
  axis = new T.Vector3(0, 1, 0),
  offsetY = new T.Vector3();
export function artInstance(
  pass: string,
  source: T.Matrix4,
  i: number,
  seed: number,
  size: number,
  phase: number,
  out: T.Matrix4,
) {
  source.decompose(pos, q, scale);
  // The design quad lives in XZ, with -Z pointing toward its top.
  // Rotate into XY, restoring the missing thickness from its width.
  q.multiply(flat);
  scale.set(scale.x, scale.z, scale.x);
  const offset = (i * 0.754877666 + seed * 0.175) % 1;
  if (pass === "plates") {
    // The first sample of a front-facing grid is its centre.
    scale.setScalar(0.661 * size);
    pos.y -= 0.009;
  } else if (pass === "cluster") {
    // An eruption leans out in all azimuths. Keep the authored
    // radial anchors and rising envelope of each individual shard.
    const azimuth = Math.atan2(pos.x, pos.z);
    const lean = 0.12 + offset * 0.49;
    const radius = Math.hypot(pos.x, pos.z);
    const root = Math.max(0, radius - (0.46 - 0.35 * offset) * scale.y);
    pos.set(Math.sin(azimuth) * root, 0.015, Math.cos(azimuth) * root);
    scale.y *= 1.26 - 0.47 * offset;
    q.setFromEuler(angle.set(lean, azimuth, 0, "YXZ"));
    q.multiply(spin.setFromAxisAngle(axis, offset * tau));
  } else if (pass === "ice") {
    pos.add(offsetY.set(0, -0.5 * scale.y, 0).applyQuaternion(q));
  } else if (
    pass === "disc" ||
    pass === "horizon" ||
    pass === "ribbons"
  ) {
    pos.y += pass === "ribbons" ? 0.29 : 0.37;
  } else if (pass === "rock") {
    // A chunk as big as the quad's area (a streak's length counts), uneven per piece. It
    // tumbles with the distance it has travelled, so a chunk that has landed lies still.
    const size = 1.2 * Math.sqrt(scale.x * scale.y) * (0.75 + 0.5 * offset);
    scale.set(
      size * (0.8 + 0.4 * Math.abs(Math.sin(i * 2.44))),
      size * (0.8 + 0.4 * Math.abs(Math.sin(i * 5.6))),
      size * (0.8 + 0.4 * Math.abs(Math.cos(i * 4.27))),
    );
    q.setFromEuler(
      angle.set(
        offset * tau + 3.1 * pos.y + 1.7 * pos.x,
        offset * 19 + 2.3 * pos.z - 1.3 * pos.x,
        2.9 * pos.z + 1.1 * pos.y,
        "XYZ",
      ),
    );
  } else if (pass === "debris" || pass === "trail" || pass === "dust") {
    pos.x *= 1.39;
    pos.z *= 1.39;
    if (pass !== "dust") {
      scale.multiplyScalar(0.16 + 0.57 * offset * offset);
      scale.x *= 0.61 + 0.58 * Math.abs(Math.sin(i * 2.44));
      scale.z *= 0.52 + 0.55 * Math.abs(Math.cos(i * 4.27));
      scale.y *= 0.76 + 0.62 * Math.abs(Math.sin(i * 5.6));
      q.setFromEuler(
        angle.set(
          offset * tau + phase * tau,
          offset * 19 + phase * tau * 2,
          phase * tau,
          "XYZ",
        ),
      );
      if (pass === "debris")
        pos.add(offsetY.set(0, -0.5 * scale.y, 0).applyQuaternion(q));
    } else {
      scale.multiplyScalar(1.72);
    }
  }
  return out.compose(pos, q, scale);
}


/** The mesh of each art pass (core_daemon/vfx_art.py GEOMETRY builds the same). */
function passGeometry(pass: string, frequency: number): T.BufferGeometry {
  switch (pass) {
    case "cluster":
      return crystal(true);
    case "ice":
    case "debris":
      return crystal(false);
    case "rock":
      return rock();
    case "blade":
      return blade();
    case "throat":
      return throat();
    case "disc":
    case "ribbons":
      return disc();
    case "aura":
      return new T.SphereGeometry(0.7, 48, 24).scale(1, 1, 0.45);
    case "lens":
      return new T.SphereGeometry(0.5, 56, 36);
    case "air":
      return new T.SphereGeometry(0.595, 56, 36);
    case "horizon":
      return new T.SphereGeometry(0.157, 56, 36);
    case "plates":
      return shieldPlates(frequency);
    case "frost":
    case "ground":
      return new T.PlaneGeometry(1, 1);
    default:
      return gate(pass === "outer");
  }
}

function makeEffectPass(pass: EffectPass, field: T.Texture, frequency = 0) {
  const geometry = passGeometry(pass, frequency);
  if (!geometry.hasAttribute("detail"))
    geometry.setAttribute("detail", new T.Float32BufferAttribute(new Float32Array(geometry.getAttribute("position").count * 3), 3));
  // Solid pieces write depth; closed ones show only their front faces (data).
  const settings = effectSettings(pass);
  const material = new T.ShaderMaterial({
    name: "VFX effect " + pass,
    transparent: true,
    toneMapped: false,
    depthWrite: !!settings.depth,
    side: settings.frontOnly ? T.FrontSide : T.DoubleSide,
    vertexShader: EFFECT_VERTEX,
    fragmentShader: EFFECT_FRAGMENT,
    uniforms: effectUniforms(pass, field),
  });
  material.forceSinglePass = true;
  const mesh = new T.InstancedMesh(geometry, material, 64);
  mesh.name = material.name;
  mesh.frustumCulled = false;
  mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
  return mesh;
}

export function createArt(onReady?: () => void) {
  const group = new T.Group();
  group.name = "VfxArt";
  group.userData.loading = false;
  const samples = new Map<Field, Sample>();
  const meshes = new Map<string, Batch>();
  const required = new Set<Field>();
  function status() {
    group.userData.loading = false;
    delete group.userData.error;
    for (const name of required) {
      const sample = samples.get(name)!;
      if (sample.failed)
        group.userData.error = t("无法加载立体特效材质 {name}.png", { name });
      if (sample.pending) group.userData.loading = true;
    }
    if (picturesPending) group.userData.loading = true;
    // A sprite picture that cannot load is reported like a field; it never keeps the
    // view loading (its sprites draw nothing).
    const missing = [...picturesFailed][0];
    if (missing) group.userData.error = t("无法加载立体特效材质 {name}.png", { name: missing });
  }
  const redraw = () => {
    status();
    onReady?.();
  };
  const matrix = new T.Matrix4();
  const base = new T.Color(),
    normal = new T.Vector3();
  const SHELLS = [
    [-2, 0.35],
    [-1, 0.6],
    [1, 0.6],
    [2, 0.35],
  ] as const;
  function remove(mesh: Batch) {
    group.remove(mesh);
    mesh.geometry.dispose();
    mesh.material.dispose();
    mesh.dispose();
  }
  // Particle passes (grains, sparkles, dust, debris trails): sprites and ribbons with the
  // same formulas as the export (src/vfxArt/particles.ts).
  const extras = new Map<
    string,
    { object: T.Mesh<T.BufferGeometry, T.MeshBasicMaterial>; strip?: ReturnType<typeof createRibbons> }
  >();
  const pieces: T.Matrix4[] = [];
  let picturesPending = false;
  const picturesFailed = new Set<string>();
  function drawParticles(
    layer: VfxLayer,
    pass: string,
    source: T.InstancedMesh,
    src: T.MeshBasicMaterial,
    phase: number,
    design: NonNullable<VfxGraph["design"]>,
    graph: VfxGraph,
  ) {
    const key = layer.id + "/" + pass;
    let item = extras.get(key);
    const picture = pass === "orbit" ? "mote" : pass;
    if (!item) {
      const material = new T.MeshBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false, side: T.DoubleSide });
      material.map = resolveVfxTexture("./vfx/art/" + picture + ".png", redraw).texture;
      let object: T.Mesh<T.BufferGeometry, T.MeshBasicMaterial>;
      let strip: ReturnType<typeof createRibbons> | undefined;
      if (pass === "trail") {
        strip = createRibbons(64 * 15);
        ribbonMaterial(material, 0, { value: 0 });
        object = new T.Mesh(strip.geometry, material);
      } else {
        const plane = new T.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
        plane.setAttribute("shellFade", new T.InstancedBufferAttribute(new Float32Array(MOTES * 4).fill(1), 1));
        object = new T.InstancedMesh(plane, material, MOTES * 4);
        selectFlowFrame(material, -1, 2);
      }
      object.frustumCulled = false;
      object.userData.vfxLayerId = layer.id;
      group.add(object);
      item = { object, strip };
      extras.set(key, item);
    }
    const object = item.object;
    const ready = resolveVfxTexture("./vfx/art/" + picture + ".png", redraw);
    if (ready.failed) picturesFailed.add(picture);
    else if (!ready.ready) picturesPending = true;
    if (object.material.map !== ready.texture) {
      object.material.map = ready.texture;
      object.material.needsUpdate = true;
    }
    object.visible = true;
    object.userData.vfxMeshExport = meshLayer(layer, graph);
    object.renderOrder = source.renderOrder + (pass === "orbit" ? 0.1 : 0);
    // Colours of the old programs: grains near white, sparkles whitened, dust and
    // trails between the deep and the layer colour.
    const paint = object.material.color.copy(src.color);
    if (layer.tone === "light") paint.lerp(base, 0.66);
    const deep = paint.clone().multiply(new T.Color(0.59, 0.46, 0.43).lerp(new T.Color(0.23, 0.32, 1), Math.min(1, paint.b * 2)));
    if (pass === "orbit") paint.lerp(white, 0.64);
    else if (pass === "star") paint.lerp(white, 0.35);
    else paint.lerp(deep, 0.5);
    object.material.opacity = src.opacity * (pass === "trail" ? 0.34 : 1);
    pieces.length = 0;
    for (let i = 0; i < source.count; i++) {
      const m = (pieces[i] ??= new T.Matrix4());
      source.getMatrixAt(i, m);
      artInstance(pass === "orbit" ? "gate" : pass, m, i, design.seed, 1, phase, m);
    }
    pieces.length = source.count;
    if (item.strip) {
      item.strip.begin();
      pieces.forEach((m, i) => item!.strip!.add(debrisTrail(m, i, design.seed, design.radius)));
      item.strip.end();
      return;
    }
    const sprites =
      pass === "orbit" ? moteSprites(phase, pieces) : pieceSprites(pass as "star" | "dust", pieces, phase, design.seed);
    const batch = object as T.InstancedMesh<T.BufferGeometry, T.MeshBasicMaterial>;
    const fades = batch.geometry.getAttribute("shellFade") as T.InstancedBufferAttribute;
    batch.count = Math.min(sprites.length, MOTES * 4);
    for (let i = 0; i < batch.count; i++) {
      const [x, y, z, w, h, a] = sprites[i];
      spriteMatrix.makeScale(Math.max(1e-5, w), 1, Math.max(1e-5, h)).setPosition(x, y, z);
      batch.setMatrixAt(i, spriteMatrix);
      fades.setX(i, a);
    }
    batch.instanceMatrix.needsUpdate = true;
    fades.needsUpdate = true;
  }
  const spriteMatrix = new T.Matrix4(),
    white = new T.Color(1, 1, 1);

  function update(
    graph: VfxGraph,
    frame: number,
    color: string,
    _power: number,
    _focus: string | null | undefined,
    batches: readonly T.InstancedMesh[],
  ) {
    const design = graph.design!;
    const total = design.frames;
    const f = design.loop ? frame % total : Math.min(frame, total);
    const t = f / total;
    const event = design.event ?? 0;
    const sinceHit = design.event === undefined ? -1 : design.loop ? (f - event + total) % total : f - event;
    const duration = design.loop
      ? total * 0.52
      : Math.min(total * 0.52, total - event);
    const pulse = sinceHit < 0 ? 1 : Math.min(1, sinceHit / duration);
    const replaced: string[] = [];
    required.clear();
    const motesVisible = !design.excludeParticles;
    base.set(color);
    for (const mesh of meshes.values()) mesh.visible = false;
    for (const item of extras.values()) item.object.visible = false;
    picturesPending = false;
    picturesFailed.clear();
    graph.layers.forEach((layer, index) => {
      const source = batches[index];
      const action = role(layer, graph);
      if (!action || !layer.visible || !source?.visible || !source.count)
        return;
      const name =
        action === "ice" ||
        action === "cluster" ||
        action === "frost" ||
        action === "rock"
          ? "cleavage"
          : "current";
      required.add(name);
      if (!samples.has(name)) samples.set(name, acquire(name, redraw));
      const sample = samples.get(name)!;
      if (sample.failed || sample.pending) return;
      const node = layer.nodes[0];
      const src = source.material as T.MeshBasicMaterial;
      // The source already includes focus attenuation, the current opacity
      // curve and overall power. Preserve all three exactly once.
      let phase = (integratedRate(node, "speed", f) * 30) / total;
      if (design.loop) {
        const turns = (integratedRate(node, "speed", total) * 30) / total;
        phase += (Math.round(turns) - turns) * (t - Math.sin(tau * t) / tau);
      }
      const fade = design.loop ? 0 : T.MathUtils.smoothstep(t, 0.77, 1);
      const passes: Pass[] =
        action === "lens"
          ? ["air", "lens"]
          : action === "gate"
            ? motesVisible
              ? ["aura", "gate", "orbit"]
              : ["aura", "gate"]
            : action === "disc"
              ? ["horizon", "disc"]
              : action === "debris"
                ? ["trail", "debris"]
                : [action];
      for (const pass of passes) {
        if (particlePasses.has(pass)) {
          drawParticles(layer, pass, source, src, phase, design, graph);
          continue;
        }
        const freq =
          pass === "plates"
            ? Math.max(1, Math.round(Math.sqrt(source.count * 0.5)))
            : 0;
        const key = [layer.id, pass, freq].join("/");
        let mesh = meshes.get(key);
        if (!mesh) {
          mesh = makePass(pass, freq, sample.texture);
          mesh.userData.vfxLayerId = layer.id;
          group.add(mesh);
          meshes.set(key, mesh);
        }
        mesh.visible = true;
        mesh.userData.vfxMeshExport = meshLayer(layer, graph);
        mesh.renderOrder =
          source.renderOrder +
          (pass === "air" || pass === "aura" || pass === "horizon"
            ? -0.1
            : pass === "orbit"
              ? 0.1
              : 0);
        const uniforms = mesh.material.uniforms;
        const paint = uniforms.paint.value as T.Color;
        paint.copy(src.color);
        if (layer.tone === "light") paint.lerp(base, 0.66);
        uniforms.alpha.value = src.opacity;
        uniforms.phase.value = phase;
        uniforms.seed.value = design.seed;
        uniforms.fade.value = fade;
        uniforms.pulse.value = pulse;
        mesh.count = pass === "plates" ? 1 : source.count;
        for (let i = 0; i < mesh.count; i++) {
          source.getMatrixAt(i, matrix);
          artInstance(pass, matrix, i, design.seed, evaluateParam(node, "size", f), phase, matrix);
          mesh.setMatrixAt(i, matrix);
        }
        mesh.instanceMatrix.needsUpdate = true;
        // A standing core (a portal's throat) in front of the viewer: four copies along
        // the opening's normal, 2% of its size apart and fading outward, like the design
        // path's shells (src/vfxDesign.ts), so it keeps a slab from oblique views. Seen
        // exactly edge-on only the design path's centre glow remains: the throat clips
        // itself to its opening. The solid gate ring is not copied (it would ghost).
        if (layer.motion === "front" && pass === "throat") {
          for (const [k, fade] of SHELLS) {
            const shellKey = key + "/shell" + k;
            let copy = meshes.get(shellKey);
            if (!copy) {
              copy = makePass(pass, freq, sample.texture);
              copy.userData.vfxLayerId = layer.id;
              group.add(copy);
              meshes.set(shellKey, copy);
            }
            copy.visible = true;
            copy.userData.vfxMeshExport = mesh.userData.vfxMeshExport;
            copy.renderOrder = mesh.renderOrder;
            const target = copy.material.uniforms;
            for (const name of ["phase", "seed", "fade", "pulse"]) target[name].value = uniforms[name].value;
            (target.paint.value as T.Color).copy(paint);
            target.alpha.value = uniforms.alpha.value * fade;
            copy.count = mesh.count;
            for (let i = 0; i < mesh.count; i++) {
              mesh.getMatrixAt(i, matrix);
              matrix.decompose(pos, q, scale);
              normal.set(0, 0, 1).applyQuaternion(q);
              pos.addScaledVector(normal, 0.02 * Math.max(scale.x, scale.y) * k);
              copy.setMatrixAt(i, matrix.compose(pos, q, scale));
            }
            copy.instanceMatrix.needsUpdate = true;
          }
        }
      }
      replaced.push(layer.id);
    });
    for (const [key, mesh] of meshes) {
      if (mesh.visible) continue;
      remove(mesh);
      meshes.delete(key);
    }
    for (const [key, item] of extras) {
      if (item.object.visible) continue;
      group.remove(item.object);
      item.object.geometry.dispose();
      item.object.material.dispose();
      extras.delete(key);
    }
    status();
    return replaced;
  }
  return {
    group,
    update,
    dispose() {
      meshes.forEach(remove);
      meshes.clear();
      for (const [name, sample] of samples) {
        sample.listeners.delete(redraw);
        if (sample.listeners.size) continue;
        const image = sample.texture.image as HTMLImageElement;
        image.onload = image.onerror = null;
        sample.texture.dispose();
        fields.delete(name);
      }
      samples.clear();
    },
  };
}
