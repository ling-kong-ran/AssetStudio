import * as T from "three";
import { evaluateParam, integratedRate, type VfxGraph, type VfxLayer } from "./vfx";
import { pose } from "./vfxPose";

const up = new T.Vector3(0, 1, 0);
const tau = Math.PI * 2;
type Hit = { point: T.Vector3; normal: T.Vector3; fraction: number };

// Raycasting a skinned mesh once per drop skins the same vertices hundreds of
// times. Capture the posed vertices once, culling blocks of nearby triangles
// before testing the actual faces. Never change the model's render geometry.
const blockSize = 48 * 3;
function buildSurface(mesh: T.Mesh) {
  const geo = mesh.geometry;
  const pos = geo.getAttribute("position");
  const index = geo.index;
  const version = pos instanceof T.InterleavedBufferAttribute ? pos.data.version : pos.version;
  const bones: T.Matrix4[] = mesh instanceof T.SkinnedMesh
    ? [mesh.bindMatrix, mesh.bindMatrixInverse, ...mesh.skeleton.bones.map((b) => b.matrixWorld)]
    : [];
  const previous = bones.map(() => new T.Matrix4());
  const weights: number[] = [];
  const vertices = bones.length || mesh.morphTargetInfluences?.length
    ? new Float32Array(pos.count * 3) : null;
  const first = geo.drawRange.start;
  const end = Math.min(index?.count ?? pos.count, first + geo.drawRange.count);
  const blocks: T.Box3[] = [];
  const bounds = new T.Box3();
  const point = new T.Vector3();
  const at = (i: number, out: T.Vector3) => {
    const k = index ? index.getX(i) : i;
    return vertices ? out.fromArray(vertices, k * 3) : out.fromBufferAttribute(pos, k);
  };
  function refit() {
    // Several effects can share one actor, and the camera can move while its
    // animation is paused. Only reskin when the actual pose changed.
    if (blocks.length && !bones.some((m, i) => !m.equals(previous[i])) &&
        !mesh.morphTargetInfluences?.some((w, i) => w !== weights[i])) return;
    if (vertices) {
      bones.forEach((m, i) => previous[i].copy(m));
      mesh.morphTargetInfluences?.forEach((w, i) => weights[i] = w);
      for (let i = 0; i < pos.count; i++) mesh.getVertexPosition(i, point).toArray(vertices, i * 3);
    }
    bounds.makeEmpty();
    for (let i = first, b = 0; i < end; i += blockSize, b++) {
      const box = (blocks[b] ??= new T.Box3()).makeEmpty();
      for (let k = i; k < Math.min(i + blockSize, end); k++) box.expandByPoint(at(k, point));
      bounds.union(box);
    }
  }
  const revision = index?.version;
  return {
    refit, at, bounds, blocks, first, end,
    valid: () => mesh.geometry === geo && geo.index === index && index?.version === revision &&
      geo.getAttribute("position") === pos && geo.drawRange.start === first &&
      Math.min(index?.count ?? pos.count, first + geo.drawRange.count) === end &&
      version === (pos instanceof T.InterleavedBufferAttribute ? pos.data.version : pos.version),
  };
}

type Surface = ReturnType<typeof buildSurface>;
const surfaces = new WeakMap<T.Mesh, Surface>();

// Queries enter and leave in design units. Mapping both ends of a segment
// preserves hit fractions through nested transforms and non-uniform scale.
function sceneQuery(root: T.Group, colliders: T.Object3D[]) {
  const targets: { surface: Surface; toMesh: T.Matrix4; normal: T.Matrix3 }[] = [];
  root.updateWorldMatrix(true, false);
  for (const object of colliders) {
    if (!object.visible) continue;
    object.parent?.updateWorldMatrix(true, false);
    object.updateMatrixWorld(true);
    object.traverseVisible((mesh) => {
      if (!(mesh instanceof T.Mesh) || !mesh.geometry.attributes.position) return;
      const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      if (!materials.some((m) => m.visible && (!m.transparent || m.opacity > 0))) return;
      let surface = surfaces.get(mesh);
      if (!surface?.valid()) {
        surface = buildSurface(mesh);
        surfaces.set(mesh, surface);
      }
      surface.refit();
      const copies = mesh instanceof T.InstancedMesh ? mesh.count : 1;
      for (let i = 0; i < copies; i++) {
        const toMesh = new T.Matrix4();
        if (mesh instanceof T.InstancedMesh) mesh.getMatrixAt(i, toMesh);
        toMesh.premultiply(mesh.matrixWorld).invert().multiply(root.matrixWorld);
        targets.push({ surface, toMesh, normal: new T.Matrix3().setFromMatrix4(toMesh).transpose() });
      }
    });
  }
  if (!targets.length) return null;
  const ray = new T.Ray();
  const a = new T.Vector3(), b = new T.Vector3(), c = new T.Vector3(), p = new T.Vector3();
  const segment = new T.Box3();
  return (start: T.Vector3, end: T.Vector3): Hit | null => {
    let hit: Hit | null = null;
    for (const target of targets) {
      const { surface, toMesh } = target;
      ray.origin.copy(start).applyMatrix4(toMesh);
      p.copy(end).applyMatrix4(toMesh);
      segment.makeEmpty().expandByPoint(ray.origin).expandByPoint(p);
      if (!segment.intersectsBox(surface.bounds)) continue;
      const length = ray.direction.subVectors(p, ray.origin).length();
      if (length < 1e-9) continue;
      ray.direction.divideScalar(length);
      for (let j = 0; j < surface.blocks.length; j++) {
        const box = surface.blocks[j];
        if (!segment.intersectsBox(box) || !ray.intersectsBox(box)) continue;
        const first = surface.first + j * blockSize;
        const last = Math.min(surface.end, first + blockSize);
        for (let k = first; k + 2 < last; k += 3) {
          surface.at(k, a); surface.at(k + 1, b); surface.at(k + 2, c);
          if (!ray.intersectTriangle(a, b, c, false, p)) continue;
          const fraction = p.distanceTo(ray.origin) / length;
          if (fraction > 1 || (hit && fraction >= hit.fraction)) continue;
          const normal = T.Triangle.getNormal(a, b, c, new T.Vector3());
          if (normal.dot(ray.direction) > 0) normal.negate();
          normal.applyNormalMatrix(target.normal);
          hit = { point: start.clone().lerp(end, fraction), normal, fraction };
        }
      }
    }
    return hit;
  };
}
type Query = NonNullable<ReturnType<typeof sceneQuery>>;
type Design = NonNullable<VfxGraph["design"]>;

// Follow the same wind as vfxMotion. A shortened flight still ends on the
// authored splash frame. No hit leaves every authored matrix untouched.
function landing(query: Query, origin: T.Vector3, wet: boolean, phase: number) {
  const wind = (f: number) => wet ? 0.17 * (1 - f) : 0.1 * Math.sin(tau * f + phase);
  const path = (f: number) => new T.Vector3(
    origin.x + wind(f), T.MathUtils.lerp(1.75, origin.y, f), origin.z,
  );
  const steps = wet ? 1 : 6;
  let a = path(0);
  for (let i = 1; i <= steps; i++) {
    const b = path(i / steps);
    const hit = query(a, b);
    if (hit) {
      hit.fraction = (i - 1 + hit.fraction) / steps;
      return hit.point.y > origin.y + 1e-5 ? hit : null;
    }
    a = b;
  }
  return null;
}

function weather(
  batch: T.InstancedMesh, layer: VfxLayer, index: number, d: Design,
  query: Query, landings: Map<string, Hit | null>,
  spray: (hit: Hit, i: number, elapsed: number, opacity: number) => void, frame: number,
) {
  const splash = layer.motion === "splash";
  const wet = splash || layer.shape === "drop" || layer.shape === "wave";
  const target = { ...layer, motion: "splash", shape: "wave" };
  const lift = 0.015 + 0.009 * index;
  const elapsed = splash ? phaseAt(layer, d, frame) : 0;
  const matrix = new T.Matrix4();
  const p = new T.Vector3(), q = new T.Quaternion(), scale = new T.Vector3();
  for (let i = 0; i < batch.count; i++) {
    const [x, y, z] = pose(target, d.seed, i, batch.count, 0, 0, 0, 1, 0.015, d.loop, d);
    const floor = y - 0.015;
    const phase = ((d.seed + 31 * i) * 0.61803398875 % 1) * 5;
    const key = [wet ? "rain" : phase, x, floor, z].join(",");
    if (!landings.has(key)) {
      landings.set(key, landing(query, new T.Vector3(x, floor, z), wet, phase));
    }
    const hit = landings.get(key);
    if (!hit) continue;
    batch.getMatrixAt(i, matrix);
    matrix.decompose(p, q, scale);
    if (splash) {
      p.copy(hit.point).addScaledVector(hit.normal, 0.004);
      q.premultiply(new T.Quaternion().setFromUnitVectors(up, hit.normal));
      scale.multiplyScalar(1.32);
      if (!d.excludeParticles && scale.x > 0.001) {
        const age = (i * 0.754877666 + d.seed * 0.175 + elapsed * 3) % 1;
        spray(hit, i, age, (batch.material as T.MeshBasicMaterial).opacity);
      }
    } else {
      const t = T.MathUtils.clamp((1.75 + lift - p.y) / (1.75 - floor), 0, 1);
      p.y = T.MathUtils.lerp(1.75, hit.point.y, t) + lift;
      p.x = wet ? T.MathUtils.lerp(x + 0.17, hit.point.x, t)
        : x + 0.1 * Math.sin(tau * t * hit.fraction + phase);
      // Keep the lower edge of a streak from continuing through the surface.
      const clearance = Math.max(0, p.clone().sub(hit.point).dot(hit.normal));
      scale.z = Math.min(scale.z, 2 * clearance);
      if (!wet) scale.x = Math.min(scale.x, 2 * clearance);
    }
    batch.setMatrixAt(i, matrix.compose(p, q, scale));
  }
  batch.instanceMatrix.needsUpdate = true;
  batch.boundingSphere = null;
}

function phaseAt(layer: VfxLayer, d: Design, frame: number) {
  const node = layer.nodes[0];
  const t = frame / d.frames;
  const turns = integratedRate(node, "speed", d.frames) * 30 / d.frames;
  const elapsed = integratedRate(node, "speed", frame) * 30 / d.frames;
  return d.loop ? elapsed + (Math.round(turns) - turns) * (t - Math.sin(tau * t) / tau) : elapsed;
}

// Reconstruct the sampled leading point, so direct seeks, reverse scrubs,
// dropped frames and loop boundaries all resolve the same first impact.
function sweep(query: Query, d: Design, layer: VfxLayer, index: number, f: number) {
  const node = layer.nodes[0];
  const head = (at: number) => {
    const t = at / d.frames;
    const elapsed = phaseAt(layer, d, at);
    const [x, y, z] = pose(layer, d.seed, 0, 1, t, elapsed, 0,
      evaluateParam(node, "size", at), 0.015 + 0.009 * index, d.loop, d);
    return new T.Vector3(x, y, z);
  };
  let start = head(0);
  for (let i = 0; i < f; i++) {
    const end = head(Math.min(i + 1, f));
    const hit = query(start, end);
    if (hit) return { ...hit, age: f - i - hit.fraction * Math.min(1, f - i) };
    start = end;
  }
  return null;
}

// Constant draw calls independent of the number of sparks. Canvas maps also work
// with drawDesignCanvas, the CPU fallback used on machines without WebGL.
function impactView(root: T.Group) {
  const plane = new T.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  const transform = new T.Object3D();
  function make(name: string, count: number, stops: [number, number][]) {
    const material = new T.MeshBasicMaterial({
      transparent: true, depthWrite: false, side: T.DoubleSide,
      toneMapped: false, blending: T.AdditiveBlending,
    });
    if (typeof document !== "undefined") {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 128;
      const ctx = canvas.getContext("2d")!;
      const gradient = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
      for (const [r, alpha] of stops) gradient.addColorStop(r, `rgba(255,255,255,${alpha})`);
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 128, 128);
      material.map = new T.CanvasTexture(canvas);
    }
    material.forceSinglePass = true;
    const mesh = new T.InstancedMesh(plane, material, count);
    mesh.name = name;
    mesh.renderOrder = 20;
    mesh.frustumCulled = false;
    mesh.raycast = () => {};
    root.add(mesh);
    return mesh;
  }
  const wave = make("VfxContactWave", 1, [[0, 0], [0.56, 0.05], [0.75, 0.32], [0.8, 1], [0.84, 0.2], [1, 0]]);
  const glow = make("VfxContactFlash", 66, [[0, 1], [0.12, 0.98], [0.29, 0.66], [0.56, 0.16], [1, 0]]);
  const drops = make("VfxSplashSpray", 192, [[0, 1], [0.35, 1], [0.6, 0.35], [1, 0]]);
  wave.visible = glow.visible = drops.visible = false;
  drops.count = 0;
  const axis = new T.Vector3(), tangent = new T.Vector3(), bitangent = new T.Vector3();
  const orientation = new T.Matrix4();
  function stamp(i: number, width: number, length: number) {
    transform.scale.set(width, 1, length);
    transform.updateMatrix();
    glow.setMatrixAt(i, transform.matrix);
  }
  return {
    hide() {
      wave.visible = glow.visible = drops.visible = false;
      drops.count = 0;
    },
    spray(hit: Hit, i: number, age: number, opacity: number, color: string) {
      if (age > 0.31 || opacity <= 0 || drops.count + 4 > 192) return;
      drops.visible = true;
      drops.material.color.set(color).lerp(new T.Color(1, 1, 1), 0.67);
      drops.material.opacity = Math.min(1, opacity * 1.4);
      const t = age / 0.31;
      const face = transform.quaternion.setFromUnitVectors(up, hit.normal);
      tangent.set(1, 0, 0).applyQuaternion(face);
      bitangent.set(0, 0, 1).applyQuaternion(face);
      for (let k = 0; k < 4; k++) {
        const a = i * 2.4 + k * 1.57;
        const out = 0.013 + t * (0.045 + 0.012 * k);
        transform.position.copy(hit.point)
          .addScaledVector(hit.normal, 0.011 + (0.12 + 0.061 * k) * t * (1 - t))
          .addScaledVector(tangent, out * Math.cos(a))
          .addScaledVector(bitangent, out * Math.sin(a));
        transform.rotation.set(Math.PI / 2, -Math.cos(a) * (1.21 - t), 0);
        transform.scale.set(0.024 * (1 - 0.55 * t), 1, 0.06 * (1 - t));
        transform.updateMatrix();
        drops.setMatrixAt(drops.count++, transform.matrix);
      }
      drops.instanceMatrix.needsUpdate = true;
    },
    draw(hit: Hit, t: number, color: string, power: number, sparks: boolean) {
      wave.visible = glow.visible = true;
      const face = new T.Quaternion().setFromUnitVectors(up, hit.normal);
      const fade = Math.min(1, power) * (1 - t) ** 1.2;
      wave.material.color.set(color);
      wave.material.opacity = fade;
      glow.material.color.copy(wave.material.color).lerp(new T.Color(1, 1, 1), 0.13);
      glow.material.opacity = fade;
      transform.position.copy(hit.point).addScaledVector(hit.normal, 0.009);
      transform.quaternion.copy(face);
      transform.scale.setScalar(0.24 + 0.89 * (1 - (1 - t) ** 3));
      transform.updateMatrix();
      wave.setMatrixAt(0, transform.matrix);
      wave.instanceMatrix.needsUpdate = true;
      transform.position.addScaledVector(hit.normal, 0.032);
      const flare = 0.12 + 0.39 * Math.exp(-5 * t);
      for (let i = 0; i < 3; i++) {
        transform.rotation.set(i === 0 ? 0 : Math.PI / 2, 0, i === 2 ? Math.PI / 2 : 0, "ZXY");
        stamp(i, flare, flare);
      }
      glow.count = sparks ? 66 : 3;
      for (let i = 0; i < (sparks ? 24 : 0); i++) {
        const angle = i * 2.399963;
        axis.set(Math.cos(angle), 0.22 + (i % 7) * 0.19, Math.sin(angle)).normalize().applyQuaternion(face);
        tangent.crossVectors(axis, hit.normal).normalize();
        bitangent.crossVectors(axis, tangent);
        const dist = (0.18 + (i % 5) * 0.136) * (1 - (1 - t) ** 3) + 0.069 + (i % 6) * 0.026;
        transform.position.copy(hit.point).addScaledVector(axis, dist);
        transform.position.y -= 0.14 * t * t;
        transform.quaternion.setFromRotationMatrix(orientation.makeBasis(tangent, bitangent, axis));
        const length = (0.15 + i % 5 * 0.065) * (1 - t) ** 2 + 0.041;
        stamp(3 + 2 * i, 0.031, length);
        transform.rotateZ(Math.PI / 2);
        stamp(4 + 2 * i, 0.031, length);
      }
      // Short-lived molten fragments cling to the surface as the fast
      // particles separate from it, giving the impact a persistent origin.
      for (let i = 0; i < (sparks ? 15 : 0); i++) {
        const angle = i * 2.4;
        axis.set(Math.cos(angle), 0, Math.sin(angle)).applyQuaternion(face);
        transform.position.copy(hit.point)
          .addScaledVector(axis, (0.04 + 0.14 * t) * (1 + (i % 3) * 0.43))
          .addScaledVector(hit.normal, 0.02 + 0.011 * (i % 4));
        transform.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), axis);
        transform.rotateZ(i);
        stamp(51 + i, 0.049, 0.08 + (i % 5) * 0.023);
      }
      glow.instanceMatrix.needsUpdate = true;
    },
    dispose() {
      for (const mesh of [glow, wave, drops]) {
        mesh.removeFromParent();
        mesh.material.map?.dispose();
        mesh.material.dispose();
        mesh.dispose();
      }
      plane.dispose();
    },
  };
}

export function createContacts() {
  let feedback: ReturnType<typeof impactView> | undefined;
  const responses = new Map<string, ReturnType<typeof impactView>>();
  let owner: T.Group | undefined;
  function dispose() {
    feedback?.dispose();
    for (const response of responses.values()) response.dispose();
    responses.clear();
    if (owner) delete owner.userData.vfxImpacts;
    if (owner) delete owner.userData.vfxImpact;
    owner = feedback = undefined;
  }
  // Call immediately after designView.render, which restores every instance
  // from its source before we project it onto the current scene.
  function update(root: T.Group, graph: VfxGraph, frame: number, colliders: T.Object3D[], color: string, power: number) {
    if (owner && root !== owner) dispose();
    owner = root;
    root.userData.vfxImpact = null;
    feedback?.hide();
    for (const response of responses.values()) response.hide();
    const hits = new Map<string, Hit & {age:number}>();
    root.userData.vfxImpacts = hits;
    const d = graph.design;
    if (d?.spatial !== true || d.surface !== "flow" || frame < 0 || power <= 0) return;
    const layers = graph.layers.filter((l) => l.visible &&
      (l.motion === "fall" || l.motion === "splash" || l.motion === "stream"));
    if (!layers.length) return;
    const query = sceneQuery(root, colliders);
    if (!query) return;
    const landings = new Map<string, Hit | null>();
    const f = d.loop ? frame % d.frames : Math.min(frame, d.frames);
    function spray(hit: Hit, i: number, age: number, opacity: number) {
      feedback ??= impactView(root);
      feedback.spray(hit, i, age, opacity, color);
    }
    const streams: { layer: VfxLayer; batch: T.InstancedMesh }[] = [];
    for (const batch of root.children) {
      if (!(batch instanceof T.InstancedMesh) || !batch.visible) continue;
      const layer = layers.find((l) => l.id === batch.userData.vfxLayerId);
      if (!layer) continue;
      if (layer.motion === "stream") streams.push({ layer, batch });
      else weather(batch, layer, graph.layers.indexOf(layer), d, query, landings, spray, f);
    }
    for (const {layer, batch} of streams) {
      const hit = sweep(query, d, layer, graph.layers.indexOf(layer), f);
      if (!hit) continue;
      if (!d.loop && frame >= d.frames) hit.age = Math.max(13, hit.age);
      hits.set(layer.id, hit);
      batch.visible = false;
      if (layer.impactResponse !== "burst" || hit.age >= 13) continue;
      // The viewport's single point light tracks only the most recent authored burst.
      if (!root.userData.vfxImpact || hit.age < root.userData.vfxImpact.age) root.userData.vfxImpact = hit;
      if (!responses.has(layer.id)) responses.set(layer.id, impactView(root));
      const alpha = (batch.material as T.MeshBasicMaterial).opacity;
      responses.get(layer.id)!.draw(hit, hit.age / 13, layer.tint ?? color, Math.min(power, alpha), !d.excludeParticles);
    }
    if (!hits.size) return;
    const hidden = new Set(hits.keys());
    for (const layer of graph.layers) {
      const source = layer.emitter?.followStream;
      if (source && hits.has(source)) hidden.add(layer.id);
    }
    for (const child of root.children)
      if (hidden.has(child.userData.vfxLayerId) || hidden.has(child.userData.vfxRibbonOf)) child.visible = false;
  }
  return { update, dispose };
}
