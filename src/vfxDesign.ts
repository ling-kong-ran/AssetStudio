import { createMaterialAtlas } from "./vfxMaterialAtlas";
import { createAtmosphere, particleRole } from "./vfxAtmosphere";
import { createArt, artLayer } from "./vfxArt";
import { createVolume, volumeLayer } from "./vfxVolume";
import { vertical } from "./vfxMotion";
import { pose } from "./vfxPose";
export { pose } from "./vfxPose";
import * as T from "three";
import { materialFraming } from "./vfxFraming";
import { toneColor } from "./vfxTone";
import forms from "../core_daemon/data/vfx_forms.json" with { type: "json" };
import {
  evaluateParam,
  integratedRate,
  type VfxGraph,
  type VfxLayer,
} from "./vfx";
import { resolveVfxTexture } from "./vfxTextureCache";
import { createLinearOutput } from "./postProcess";
import {
  axisOf,
  bolt,
  createRibbons,
  faceMotions,
  layerForm,
  ribbonMaterial,
  slashArc,
  stripKind,
  stripTexture,
  trail,
  type Point,
  type Polyline,
} from "./vfxForms";
import {
  createFlowLibrary,
  flowFrame,
  flowStamp,
  selectFlowFrame,
} from "./vfxFlow";

const tau = Math.PI * 2;
const volumetric = new Set([
  "billow",
  "updraft",
  "wisp",
  "plume",
  "eruption",
  "burn",
]);
const up = new T.Vector3(0, 1, 0);
type Design = NonNullable<VfxGraph["design"]>;
export type LayerClock = { t: number; elapsed: number; spin: number; size: number };

/** A layer's motion clock at a whole frame (earlier frames for trails), with the loop join. */
function layerClock(d: Design, layer: VfxLayer) {
  const node = layer.nodes[0];
  return (at: number): LayerClock => {
    const t = at / d.frames;
    let elapsed = (integratedRate(node, "speed", at) * 30) / d.frames;
    let spin = integratedRate(node, "spin", at);
    if (d.loop && !(layer.motion === "advect" && layer.emitter?.mode === "burst")) {
      const end = integratedRate(node, "spin", d.frames);
      const turns = (integratedRate(node, "speed", d.frames) * 30) / d.frames;
      // Preserve movement for slow rotations while joining the cycle at the original velocity.
      const correction = t - Math.sin(tau * t) / tau;
      if (layer.motion === "chase" && Math.abs(end) > 0.0001)
        spin *= (Math.max(1, Math.round(Math.abs(end) / tau)) * tau) / Math.abs(end);
      else spin += (Math.round(end / tau) * tau - end) * correction;
      elapsed += (Math.round(turns) - turns) * correction;
    }
    return { t, elapsed, spin, size: evaluateParam(node, "size", at) };
  };
}

/**
 * Ribbon polylines of one layer at frame f (bolt, slash or trail; see src/vfxForms.ts),
 * in design radii. The viewport draws these and core_daemon/vfx_forms.py exports the same
 * numbers to the engines (pinned by tests/vfx-forms-golden.mjs). The returned function
 * takes an instance and its current pose (opacity gain already applied to w and h).
 */
export function ribbonLines(
  path: "bolt" | "slash" | "trail",
  d: Design,
  layer: VfxLayer,
  count: number,
  f: number,
  at: (i: number, c: LayerClock) => number[],
  clock: (at: number) => LayerClock,
) {
  const upright = vertical.has(layer.motion!);
  // Earlier clocks for trails: the previous 24 whole frames.
  const history =
    path === "trail"
      ? Array.from({ length: 24 }, (_, k) => {
          const back = f - (k + 1);
          return clock(d.loop ? ((back % d.frames) + d.frames) % d.frames : Math.max(0, back));
        })
      : [];
  // A strike holds for four frames; several bolts re-roll at staggered frames and stand
  // apart (any that the motion leaves at the centre go on a small ring), so they read as
  // separate strikes.
  const strike = (i: number) => Math.floor((f + (4 * i) / count) / 4);
  return (i: number, [x, y, z, yaw, w, h]: number[]): Polyline[] => {
    if (!(w > 1e-5 && h > 1e-5)) return [];
    const center: Point = [x, y, z];
    if (path === "bolt") {
      const apart = count > 1 && Math.hypot(x, z) < 0.05 ? 1 : 0;
      const turn = tau * (i / count + 0.37 * d.seed);
      const ring: Point = [x + apart * 0.22 * h * Math.sin(turn), y, z + apart * 0.22 * h * Math.cos(turn)];
      return bolt(ring, axisOf(yaw, upright), h, 0.6 * w, d.seed, i, strike(i), layer.bolt);
    }
    if (path === "slash") return [slashArc(center, axisOf(yaw, upright), h, 0.22 * w, i)];
    const past = history.map((c) => at(i, c).slice(0, 3) as Point);
    return [trail([center, ...past], h, w, 0.3)];
  };
}

/** Every ribbon layer's polylines per frame 0..frames (export golden vectors). */
export function designRibbons(graph: VfxGraph) {
  const d = graph.design!;
  const out: Record<string, Polyline[][]> = {};
  graph.layers.forEach((layer, index) => {
    const form = layerForm(layer);
    if (!layer.visible || !layer.shape || form.kind !== "ribbon" || form.path === "straight") return;
    const node = layer.nodes[0];
    const clock = layerClock(d, layer);
    const maxOpacity = Math.max(
      node.params.opacity,
      ...(node.keys.opacity ?? []).filter((k) => k.frame <= d.frames).map((k) => k.value),
      evaluateParam(node, "opacity", d.frames),
    );
    out[layer.id] = Array.from({ length: d.frames + 1 }, (_, frame) => {
      const f = d.loop ? frame % d.frames : Math.min(frame, d.frames);
      const count = evaluateParam(node, "count", f);
      const gain =
        d.surface === "flow" ? 1 : Math.sqrt(evaluateParam(node, "opacity", f) / Math.max(0.0001, maxOpacity));
      const at = (i: number, c: LayerClock) =>
        pose(layer, d.seed, i, count, c.t, c.elapsed, c.spin, c.size, 0.015 + 0.009 * index, d.loop, d);
      const lines = ribbonLines(form.path as "bolt", d, layer, count, f, at, clock);
      const c = clock(f);
      return Array.from({ length: count }, (_, i) => {
        const p = at(i, c);
        return lines(i, [p[0], p[1], p[2], p[3], p[4] * gain, p[5] * gain]);
      }).flat();
    });
  });
  return out;
}

/** Fire and smoke that every engine package ray-marches as a volume. */
export function hasVolume(graph: VfxGraph) {
  return (
    graph.design?.spatial &&
    graph.design.surface === "flow" &&
    graph.layers.some((l) => l.visible && volumeLayer(l))
  );
}

const DEG = Math.PI / 180;
/** A layer's placement (layer.place, core_daemon/vfx_design.py PLACE): Ry(yaw) Rx(pitch)
 * Rz(roll), then lifted by `lift` radii; the identity without one. */
export function placeMatrix(place: VfxLayer["place"], out = new T.Matrix4()) {
  if (!place) return out.identity();
  const turn = new T.Euler((place.pitch ?? 0) * DEG, (place.yaw ?? 0) * DEG, (place.roll ?? 0) * DEG, "YXZ");
  return out.makeRotationFromEuler(turn).setPosition(0, place.lift ?? 0, 0);
}

export function createDesignView(onReady?: () => void, webgl = true) {
  let atmosphere: ReturnType<typeof createAtmosphere> | undefined;
  let volume: ReturnType<typeof createVolume> | undefined;
  let art: ReturnType<typeof createArt> | undefined;
  let materials: ReturnType<typeof createMaterialAtlas> | undefined;
  const group = new T.Group();
  const flow = createFlowLibrary(onReady);
  group.name = "VfxDesign";
  const plane = new T.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const batches: T.InstancedMesh<T.PlaneGeometry, T.MeshBasicMaterial>[] = [];
  // Ribbon layers (bolt, trail, slash) draw a strip mesh; their instanced quads stay
  // posed but unrendered, because scene contacts read those matrices.
  const ribbons: {
    mesh: T.Mesh<T.BufferGeometry, T.MeshBasicMaterial>;
    strip: ReturnType<typeof createRibbons>;
    white: number;
    face: { value: number };
  }[] = [];
  const transform = new T.Object3D();
  const facing = new T.Quaternion();
  // Standing surfaces (ring, cell, wave in front): five shells along the normal over 8%
  // of the size, fading outward, plus a soft camera-facing glow at the centre, so a disc
  // keeps a visible slab edge-on and parallax from oblique views. The first `count`
  // instances are the middle shells (scene contacts and art read those matrices).
  const SHELLS = [
    [-2, 0.35],
    [-1, 0.6],
    [1, 0.6],
    [2, 0.35],
  ] as const;
  const glows: T.InstancedMesh<T.PlaneGeometry, T.MeshBasicMaterial>[] = [];
  const shellGeometry = () => {
    const geometry = plane.clone();
    geometry.setAttribute("shellFade", new T.InstancedBufferAttribute(new Float32Array(64 * 5).fill(1), 1));
    return geometry;
  };
  const normal = new T.Vector3(),
    shell = new T.Matrix4();
  function render(
    graph: VfxGraph,
    frame: number,
    color: string,
    power: number,
    focus?: string | null,
  ) {
    const d = graph.design!;
    const dynamic = d.surface === "flow";
    const f = d.loop ? frame % d.frames : Math.min(frame, d.frames);
    group.scale.setScalar(d.radius);
    let pending = false;
    batches.forEach((b) => {
      b.visible = false;
    });
    glows.forEach((g) => {
      if (g) g.visible = false;
    });
    ribbons.forEach((r) => {
      if (r) r.mesh.visible = false;
    });
    graph.layers.forEach((layer, index) => {
      const node = layer.nodes[0];
      const count = evaluateParam(node, "count", f);
      if (!layer.visible || !count || !layer.shape || (webgl && graph.materialAtlas && layer.medium)) return;
      let batch = batches[index];
      if (!batch) {
        const mat = new T.MeshBasicMaterial({
          transparent: true,
          depthWrite: false,
          side: T.DoubleSide,
          toneMapped: false,
        });
        mat.forceSinglePass = true;
        batch = new T.InstancedMesh(shellGeometry(), mat, 64 * 5);
        batch.instanceMatrix.setUsage(T.DynamicDrawUsage);
        batch.frustumCulled = false;
        batch.renderOrder = index + 4;
        batches[index] = batch;
        group.add(batch);
      }
      const field =
        dynamic && !layer.texture ? flow.resolve(layer.shape) : null;
      const { texture, ready } =
        field ??
        resolveVfxTexture(
          layer.texture?.url ?? forms[layer.shape as keyof typeof forms],
          onReady,
        );
      batch.userData.vfxLayerId = layer.id;
      batch.visible = ready;
      if (!ready) {
        pending = true;
        return;
      }
      batch.material.map = texture;
      toneColor(batch.material.color.set(layer.tint ?? color), layer.tone);
      const opacity = evaluateParam(node, "opacity", f);
      const maxOpacity = dynamic
        ? opacity
        : Math.max(
            node.params.opacity,
            ...(node.keys.opacity ?? [])
              .filter((k) => k.frame <= d.frames)
              .map((k) => k.value),
            evaluateParam(node, "opacity", d.frames),
          );
      batch.material.opacity =
        T.MathUtils.clamp(power * maxOpacity, 0, 1) *
        (focus && focus !== layer.id ? 0.25 : 1);
      const gain = dynamic
        ? 1
        : Math.sqrt(opacity / Math.max(0.0001, maxOpacity));
      batch.count = count;
      const clock = layerClock(d, layer);
      const { t, elapsed, spin, size } = clock(f);
      const at = (i: number, c: LayerClock) =>
        pose(layer, d.seed, i, count, c.t, c.elapsed, c.spin, c.size, 0.015 + 0.009 * index, d.loop, d);
      // How this layer is drawn (src/vfxForms.ts). Without WebGL every layer keeps the
      // world-fixed quad of the canvas renderer.
      const form = webgl ? layerForm(layer) : ({ kind: "ground" } as const);
      const ribbon = form.kind === "ribbon" && form.path !== "straight" ? form.path : null;
      // Upright faces of separate pieces (front) turn with the camera as a whole.
      const face = (form.kind === "sprite" || form.kind === "ribbon") && faceMotions.has(layer.motion!);
      selectFlowFrame(
        batch.material,
        field && !ribbon ? flowFrame(elapsed, index) : -1,
        form.kind === "particle" || (form.kind === "ribbon" && form.path === "straight")
          ? 1
          : form.kind === "sprite"
            ? 2
            : 0,
        face,
      );
      batch.material.visible = !ribbon;
      let strip = ribbons[index];
      if (ribbon) {
        if (!strip) {
          const mat = new T.MeshBasicMaterial({
            transparent: true,
            depthWrite: false,
            side: T.DoubleSide,
            toneMapped: false,
          });
          // One buffer per layer: 64 instances x 52 points with caps (a 48-sample trail).
          const buffers = createRibbons(64 * 52);
          strip = { mesh: new T.Mesh(buffers.geometry, mat), strip: buffers, white: -1, face: { value: 0 } };
          strip.mesh.frustumCulled = false;
          strip.mesh.userData.vfxRibbonOf = layer.id;
          strip.mesh.renderOrder = index + 4;
          ribbons[index] = strip;
          group.add(strip.mesh);
        }
        // Trails use a streak (bright head, fading tail), not the shape's mask picture.
        const kind = layer.texture ? null : ribbon === "trail" ? "streak" : stripKind(layer.shape) ?? "core";
        const white = ribbon === "bolt" ? 0.8 : 0.5;
        if (strip.white !== white) {
          ribbonMaterial(strip.mesh.material, white, strip.face);
          strip.white = white;
        }
        const mask = kind
          ? { texture: stripTexture(kind), ready: true }
          : resolveVfxTexture(layer.texture?.url ?? forms[layer.shape as keyof typeof forms], onReady);
        // The mask loads separately from the flow atlas the quads would have used.
        if (!mask.ready) pending = true;
        const map = mask.texture;
        if (strip.mesh.material.map !== map) {
          strip.mesh.material.map = map;
          strip.mesh.material.needsUpdate = true;
        }
        strip.mesh.material.color.copy(batch.material.color);
        strip.face.value = Number(face);
        strip.strip.begin();
      }
      const upright = vertical.has(layer.motion!);
      // Mesh-path layers (art: halo, coil, lens in spatial designs) read these matrices
      // and count, so they keep one instance per piece: their shells are made by vfxArt
      // from its own meshes. Both get the centre glow.
      const standing = form.kind === "upright";
      const shells = standing && !(dynamic && d.spatial && artLayer(layer, graph));
      let glow = glows[index];
      if (standing && !glow) {
        const mat = new T.MeshBasicMaterial({
          transparent: true,
          depthWrite: false,
          side: T.DoubleSide,
          toneMapped: false,
        });
        glow = new T.InstancedMesh(shellGeometry(), mat, 64);
        glow.frustumCulled = false;
        glow.userData.vfxLayerId = layer.id;
        glow.renderOrder = index + 4;
        glows[index] = glow;
        group.add(glow);
      }
      if (standing && glow) {
        const halo = resolveVfxTexture(forms.glow, onReady);
        if (!halo.ready) pending = true;
        if (glow.material.map !== halo.texture) {
          glow.material.map = halo.texture;
          glow.material.needsUpdate = true;
        }
        selectFlowFrame(glow.material, -1, 2);
        glow.material.color.copy(batch.material.color);
        glow.material.opacity = 0.3 * batch.material.opacity;
        glow.count = count;
        glow.visible = true;
      }
      const fades = batch.geometry.getAttribute("shellFade") as T.InstancedBufferAttribute;
      const lines = ribbon ? ribbonLines(ribbon, d, layer, count, f, at, clock) : null;
      const spread = dynamic && volumetric.has(layer.motion!);
      for (let i = 0; i < count; i++) {
        const [x, y, z, yaw, w0, h0, direction] = at(i, { t, elapsed, spin, size });
        // Ribbons take the same opacity gain as the quads (classic surface).
        const w = w0 * gain,
          h = h0 * gain;
        if (lines && strip) for (const line of lines(i, [x, y, z, yaw, w, h])) strip.strip.add(line);
        transform.position.set(x, y, z);
        transform.rotation.set(
          vertical.has(layer.motion!) && form.kind !== "sprite" ? Math.PI / 2 : 0,
          yaw,
          0,
          "XYZ",
        );
        if (form.kind === "sprite") {
          // Faces the camera in the shader; keep only the in-plane angle (yaw).
        } else if (direction !== undefined) {
          transform.quaternion.premultiply(
            facing.setFromAxisAngle(up, direction),
          );
        } else if (spread) {
          // Fan upright quads around world Y, preserving their local tilt.
          const azimuth =
            layer.motion === "burn" && count === 1
              ? index % 2 === 0
                ? -0.24
                : 0.24
              : (((i * 2.399963 + index * 1.73) % Math.PI) - Math.PI / 2) *
                0.73;
          transform.quaternion.premultiply(
            facing.setFromAxisAngle(up, azimuth),
          );
        }
        transform.scale.set(
          Math.max(0.00001, w),
          1,
          Math.max(0.00001, h),
        );
        transform.updateMatrix();
        batch.setMatrixAt(i, transform.matrix);
        fades.setX(i, 1);
        if (shells) {
          // Normal of the quad (its local Y) and the shell spacing: 2% of its size.
          normal.setFromMatrixColumn(transform.matrix, 1).normalize();
          const step = 0.02 * Math.max(w, h);
          SHELLS.forEach(([k, fade], m) => {
            shell.copy(transform.matrix);
            shell.elements[12] += normal.x * step * k;
            shell.elements[13] += normal.y * step * k;
            shell.elements[14] += normal.z * step * k;
            batch.setMatrixAt(count + m * count + i, shell);
            fades.setX(count + m * count + i, fade);
          });
        }
        if (standing && glow) {
          shell.makeScale(0.55 * Math.max(w, h), 1, 0.55 * Math.max(w, h)).setPosition(x, y, z);
          glow.setMatrixAt(i, shell);
        }
      }
      batch.count = shells ? count * 5 : count;
      fades.needsUpdate = true;
      batch.instanceMatrix.needsUpdate = true;
      batch.boundingSphere = null;
      if (standing && glow) glow.instanceMatrix.needsUpdate = true;
      if (ribbon && strip) {
        strip.strip.end();
        strip.mesh.material.opacity = batch.material.opacity;
        strip.mesh.visible = true;
      }
    });
    const spatial = webgl && dynamic && d.spatial && !graph.materialAtlas;
    const needsVolume =
      spatial && graph.layers.some((l) => l.visible && volumeLayer(l));
    const needsArt =
      spatial && graph.layers.some((l) => l.visible && artLayer(l, graph));
    const needsAtmosphere =
      spatial &&
      graph.layers.some(
        (l) =>
          l.visible &&
          (particleRole(l, graph) ||
            (l.motion === "fall" && l.shape === "drop" && !l.texture)),
      );
    const replaced = new Set<string>();
    if (needsAtmosphere && !atmosphere) {
      atmosphere = createAtmosphere();
      group.add(atmosphere.group);
    }
    if (atmosphere) {
      atmosphere.group.visible = !!needsAtmosphere;
      if (needsAtmosphere)
        for (const id of atmosphere.update(graph, f, color, batches))
          replaced.add(id);
    }
    if (needsVolume && !volume) {
      volume = createVolume(onReady);
      group.add(volume.group);
    }
    if (needsArt && !art) {
      art = createArt(onReady);
      group.add(art.group);
    }
    if (volume && !needsVolume) {
      volume.group.removeFromParent();
      volume.dispose();
      volume = undefined;
    }
    const marched: string[] = [];
    if (volume) {
      volume.group.visible = !!needsVolume;
      if (needsVolume)
        for (const id of volume.update(graph, f, color, power, focus)) {
          replaced.add(id);
          marched.push(id);
        }
    }
    // Art cores keep the design path's centre glow (see the shells in vfxArt).
    const drawnByArt = new Set<string>();
    if (art) {
      art.group.visible = !!needsArt;
      if (needsArt)
        for (const id of art.update(graph, f, color, power, focus, batches)) {
          replaced.add(id);
          drawnByArt.add(id);
        }
    }
    for (const [index, batch] of batches.entries()) {
      if (batch && replaced.has(batch.userData.vfxLayerId)) {
        batch.visible = false;
        if (ribbons[index]) ribbons[index].mesh.visible = false;
        if (glows[index] && !drawnByArt.has(batch.userData.vfxLayerId)) glows[index].visible = false;
      }
    }
    // Placement: every object a layer draws (quads, glow, ribbon, art, ambient particles,
    // volume boxes) carries the layer id and gets the layer's turn and lift.
    const places = new Map(graph.layers.map((l) => [l.id, l.place]));
    group.traverse((o) => {
      const id = o.userData.vfxLayerId ?? o.userData.vfxRibbonOf;
      if (o === group || id === undefined) return;
      o.matrixAutoUpdate = false;
      placeMatrix(places.get(id), o.matrix);
      o.matrixWorldNeedsUpdate = true;
    });
    if (materials && (!graph.materialAtlas || d.seed !== materials.seed)) {
      materials.dispose();
      group.remove(materials.root);
      materials = undefined;
    }
    let missingMaterial = false;
    if (webgl && graph.materialAtlas) {
      if (!materials) {
        materials = createMaterialAtlas(d.seed, onReady);
        group.add(materials.root);
      }
      const state = materials.update(graph, f, color, power, focus);
      pending ||= !state.ready && !state.failed;
      missingMaterial = state.failed;
    }
    group.userData.spatialLayers = [...replaced];
    group.userData.volumeLayers = marched;
    group.userData.loading = !!(
      pending ||
      (needsArt && art?.group.userData.loading) ||
      (needsVolume && volume?.group.userData.loading)
    );
    group.userData.spatialError =
      (missingMaterial && "MATERIAL_ATLAS_MISSING") ||
      (needsArt && art?.group.userData.error) ||
      (needsVolume && volume?.group.userData.error) ||
      "";
    // A volume the account cannot load is drawn as the basic one; this says which and why.
    group.userData.spatialNotice = (needsVolume && volume?.group.userData.notice) || "";
  }
  return {
    group,
    render,
    dispose() {
      materials?.dispose();
      atmosphere?.dispose();
      volume?.dispose();
      art?.dispose();
      flow.dispose();
      plane.dispose();
      batches.forEach((b) => {
        b.material.dispose();
        b.geometry.dispose();
        b.dispose();
      });
      ribbons.forEach((r) => {
        if (!r) return;
        r.mesh.geometry.dispose();
        r.mesh.material.dispose();
      });
      glows.forEach((g) => {
        if (!g) return;
        g.geometry.dispose();
        g.material.dispose();
        g.dispose();
      });
      group.clear();
    },
  };
}

// The software renderer and library thumbnail use the same instance transforms.
// Project the local quad axes, retaining the per-instance height and rotation.
export function drawDesignCanvas(
  ctx: CanvasRenderingContext2D,
  group: T.Object3D,
  project: (
    x: number,
    y: number,
    z: number,
    m: T.Matrix4,
  ) => { x: number; y: number; distance: number },
) {
  const mat = new T.Matrix4();
  const stamps = new Map<string, HTMLCanvasElement>();
  for (const b of group.children) {
    if (!(b instanceof T.InstancedMesh) || !b.visible || !b.material.map?.image)
      continue;
    const key = b.material.map.uuid + b.material.color.getHexString();
    let stamp = flowStamp(b.material) ?? stamps.get(key);
    if (!stamp) {
      stamp = document.createElement("canvas");
      stamp.width = stamp.height = 256;
      const c = stamp.getContext("2d")!;
      c.drawImage(b.material.map.image, 0, 0, 256, 256);
      c.globalCompositeOperation = "source-in";
      c.fillStyle = "#" + b.material.color.getHexString();
      c.fillRect(0, 0, 256, 256);
      stamps.set(key, stamp);
    }
    for (let i = 0; i < b.count; i++) {
      b.getMatrixAt(i, mat);
      mat.premultiply(b.matrixWorld);
      const p = project(-0.5, 0, -0.5, mat),
        u = project(0.5, 0, -0.5, mat),
        v = project(-0.5, 0, 0.5, mat);
      if (Math.min(p.distance, u.distance, v.distance) <= 0.01) continue;
      ctx.save();
      ctx.transform(u.x - p.x, u.y - p.y, v.x - p.x, v.y - p.y, p.x, p.y);
      ctx.globalAlpha = b.material.opacity;
      ctx.drawImage(stamp, 0, 0, 1, 1);
      ctx.restore();
    }
  }
}

// One offscreen renderer for the library. Copy the final image to each
// tile so a long list never retains one WebGL context per effect.
let iconRenderer: T.WebGLRenderer | undefined;
let iconUsers = 0;
function spatialIcon(
  ctx: CanvasRenderingContext2D,
  graph: VfxGraph,
  color: string,
  w: number,
  h: number,
) {
  try {
    iconRenderer ??= new T.WebGLRenderer({ antialias: true });
  } catch {
    return;
  }
  const renderer = iconRenderer;
  iconUsers++;
  let done = false;
  const d = graph.design!;
  const scene = new T.Scene(),
    cam = new T.PerspectiveCamera(materialFraming(graph)?.fov ?? 40, w / h, 0.02, 500);
  const view = createDesignView(draw);
  scene.add(view.group);
  const frame = d.event ?? Math.floor(d.frames / 2);
  const shot=materialFraming(graph);
  if(shot){
    const {range,el,az,height}=shot;
    cam.position.set(range*Math.cos(el)*Math.sin(az),height+range*Math.sin(el),range*Math.cos(el)*Math.cos(az));
    cam.lookAt(0,height,0);
  }else{
    cam.position.set(0.59, 1.58, 3.02);
    cam.lookAt(0, 0.68, 0);
  }
  function finish() {
    if (done) return;
    done = true;
    view.dispose();
    scene.clear();
    iconUsers--;
    if (!iconUsers)
      window.setTimeout(() => {
        if (!iconUsers && iconRenderer === renderer) {
          renderer.dispose();
          renderer.forceContextLoss();
          iconRenderer = undefined;
        }
      }, 10000);
  }
  function draw() {
    if (done) return;
    view.render(graph, frame, color, 1);
    if (view.group.userData.loading) return;
    view.group.scale.setScalar(1);
    renderer.setSize(2 * w, 2 * h, false);
    renderer.setClearColor(0x0c1721);
    // Same output as the workshop viewport: linear blending, sRGB at the end.
    const output = createLinearOutput(renderer);
    output.setSize(2 * w, 2 * h, 1);
    output.render(scene, cam);
    output.dispose();
    ctx.drawImage(renderer.domElement, 0, 0, w, h);
    finish();
  }
  draw();
  return finish;
}

export function paintDesignThumb(
  ctx: CanvasRenderingContext2D,
  graph: VfxGraph,
  color: string,
  w: number,
  h: number,
) {
  if (graph.design?.spatial && graph.design.surface === "flow") {
    const finish = spatialIcon(ctx, graph, color, w, h);
    if (finish) return finish;
  }
  let disposed = false;
  const view = createDesignView(draw, false);
  function draw() {
    if (disposed) return;
    view.render(graph, Math.round(graph.design!.frames * 0.6), color, 1);
    view.group.updateMatrixWorld();
    ctx.fillStyle = "#0c1721";
    ctx.fillRect(0, 0, w, h);
    const scale = (h * 0.59) / graph.design!.radius;
    const pt = new T.Vector3();
    drawDesignCanvas(ctx, view.group, (x, y, z, m) => {
      pt.set(x, y, z).applyMatrix4(m);
      return {
        x: w / 2 + pt.x * scale,
        y: h / 2 + (pt.z * 0.74 - pt.y * 0.53) * scale,
        distance: 1,
      };
    });
  }
  draw();
  return () => {
    disposed = true;
    view.dispose();
  };
}
