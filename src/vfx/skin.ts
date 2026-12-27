import * as THREE from "three";

/** A model outside an effect that the game gives. */
export type Body = {
  /** All of it that is drawn. The same list as long as it is the same model. */
  meshes: readonly THREE.Mesh[];
  /** Its place is the place of the body, and its axes are those of the pattern. */
  root: THREE.Object3D;
  /** Calls `look` with the model as it was at each of these frames since the effect began, null for how it stands without a motion.
   * Afterwards it is as it was before. */
  during(frames: readonly (number | null)[], look: (frame: number | null) => void): void;
};

/** One mesh of a body for the layers that lie on it. */
export type Hide = {
  mesh: THREE.Mesh;
  // For every corner of the mesh: its place without a motion along the axes of the body, the direction away from the surface there, the same
  // for all corners in one place, or a layer that stands off would tear, and that direction in the axes of the mesh.
  rest: THREE.BufferAttribute;
  restNormal: THREE.BufferAttribute;
  away: THREE.BufferAttribute;
  /** The normals the mesh is lit with. */
  normal: THREE.BufferAttribute | THREE.InterleavedBufferAttribute;
};

/** A place on the surface of a body, which stays the same while the body moves. */
export type Spot = {
  hide: Hide;
  corners: [number, number, number];
  share: [number, number, number];
  /** The direction away from the surface, in the axes that the triangle has without a motion. */
  up: THREE.Vector3;
};

export type Surface = {
  hides: Hide[];
  /** The room it takes up without a motion. */
  box: THREE.Box3;
  /** The place that three numbers from 0 to 1 choose: the first one the triangle, by area, the others the place in it. Sown in
   * core_daemon/vfx/particles.py does the same. */
  spot(one: number, two: number, three: number): Spot;
};

const surfaces = new WeakMap<Body["meshes"], Surface>();

/** What there is to know about the surface of a body whatever its pose. Worked out once for a model. */
export function surfaceOf(body: Body): Surface {
  let known = surfaces.get(body.meshes);
  if (!known) {
    body.during([null], () => (known = measured(body)));
    surfaces.set(body.meshes, known!);
  }
  return known!;
}

const corner = (mesh: THREE.Mesh, i: number) => (mesh.geometry.index ? mesh.geometry.index.getX(i) : i);
const corners = ({ geometry }: THREE.Mesh) => (geometry.index ?? geometry.attributes.position).count;

/** From the axes of a mesh to those its bones have moved a corner to. */
function bent(mesh: THREE.Mesh, i: number, out: THREE.Matrix4) {
  if (!(mesh instanceof THREE.SkinnedMesh)) return out.identity();
  const { skinIndex, skinWeight } = mesh.geometry.attributes, { bones, boneInverses } = mesh.skeleton, one = new THREE.Matrix4();
  out.elements.fill(0);
  for (let c = 0; c < 4; c++) {
    const weight = skinWeight.getComponent(i, c), bone = skinIndex.getComponent(i, c);
    if (!weight) continue;
    one.multiplyMatrices(bones[bone].matrixWorld, boneInverses[bone]);
    for (let k = 0; k < 16; k++) out.elements[k] += one.elements[k] * weight;
  }
  return out.multiply(mesh.bindMatrix).premultiply(mesh.bindMatrixInverse);
}

/** The axes of a triangle: y leaves its surface, x runs along its first side. */
function axesOf(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, out: THREE.Matrix3) {
  const x = b.clone().sub(a), y = x.clone().cross(c.clone().sub(a)).normalize();
  x.normalize();
  const z = x.clone().cross(y);
  return out.set(x.x, y.x, z.x, x.y, y.y, z.y, x.z, y.z, z.z);
}

function measured({ meshes, root }: Body): Surface {
  root.updateMatrixWorld(true);
  const inside = root.matrixWorld.clone().invert(), box = new THREE.Box3(), at = new THREE.Vector3(), way = new THREE.Vector3();
  const to = new THREE.Matrix4(), bend = new THREE.Matrix4(), turn = new THREE.Matrix3();
  const seen = meshes.filter((mesh) => mesh.geometry.attributes.position?.count);
  const parts = seen.map((mesh) => {
    const { position } = mesh.geometry.attributes, count = position.count, rest = new Float32Array(count * 3), turns: THREE.Matrix3[] = [];
    to.multiplyMatrices(inside, mesh.matrixWorld);
    for (let i = 0; i < count; i++) {
      mesh.getVertexPosition(i, at).applyMatrix4(to).toArray(rest, i * 3);
      box.expandByPoint(at);
      turns.push(new THREE.Matrix3().setFromMatrix4(bent(mesh, i, bend).premultiply(to)));
    }
    let { normal } = mesh.geometry.attributes as { normal?: THREE.BufferAttribute | THREE.InterleavedBufferAttribute };
    const flat = !normal; // A model without normals is one of flat faces.
    if (!normal) {
      const plain = new THREE.BufferGeometry();
      plain.setAttribute("position", position);
      plain.setIndex(mesh.geometry.index);
      plain.computeVertexNormals();
      normal = plain.attributes.normal as THREE.BufferAttribute;
    }
    return { mesh, rest, turns, normal, flat, normals: new Float32Array(count * 3) };
  });
  // Every triangle adds to its three places the normals it has there, each as much as its angle.
  const size = box.isEmpty() ? 1 : Math.max(...box.getSize(new THREE.Vector3()).toArray()), sums = new Map<string, THREE.Vector3>();
  const named = (rest: Float32Array, i: number) => [0, 1, 2].map((k) => Math.round((rest[i * 3 + k] / size) * 1e5)).join();
  const triangle = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], areas: number[] = [];
  let area = 0;
  for (const { mesh, rest, turns, normal, normals } of parts) {
    const names = turns.map((_, i) => named(rest, i));
    turns.forEach((matrix, i) => way.fromBufferAttribute(normal, i).applyMatrix3(turn.copy(matrix).invert().transpose()).normalize().toArray(normals, i * 3));
    for (let i = 0; i + 2 < corners(mesh); i += 3) {
      const ids = [0, 1, 2].map((k) => corner(mesh, i + k));
      ids.forEach((id, k) => triangle[k].fromArray(rest, id * 3));
      ids.forEach((id, k) => {
        const [here, next, last] = [0, 1, 2].map((n) => triangle[(k + n) % 3]);
        const angle = at.subVectors(next, here).angleTo(way.subVectors(last, here));
        if (!sums.has(names[id])) sums.set(names[id], new THREE.Vector3());
        if (Number.isFinite(angle)) sums.get(names[id])!.addScaledVector(way.fromArray(normals, id * 3), angle);
      });
      area += at.subVectors(triangle[1], triangle[0]).cross(way.subVectors(triangle[2], triangle[0])).length();
      areas.push(area);
    }
  }
  const hides = parts.map(({ mesh, rest, turns, normal, normals }): Hide => {
    const restNormal = new Float32Array(normals.length), away = new Float32Array(normals.length);
    turns.forEach((matrix, i) => {
      const sum = sums.get(named(rest, i));
      // Two sheets back to back have none in common.
      if (sum && sum.length() > 1e-3) way.copy(sum).normalize();
      else way.fromArray(normals, i * 3);
      way.toArray(restNormal, i * 3);
      way.applyMatrix3(turn.copy(matrix).transpose()).normalize().toArray(away, i * 3);
    });
    const kept = (values: Float32Array) => new THREE.BufferAttribute(values, 3);
    return { mesh, rest: kept(rest), restNormal: kept(restNormal), away: kept(away), normal };
  });
  const starts: number[] = [];
  hides.reduce((n, { mesh }) => (starts.push(n), n + Math.floor(corners(mesh) / 3)), 0);
  return {
    hides,
    box,
    spot(one, two, three) {
      if (!areas.length) throw new Error("A body without a surface");
      let low = 0, high = areas.length - 1;
      while (low < high) {
        const middle = (low + high) >> 1;
        if (areas[middle] > one * area) high = middle;
        else low = middle + 1;
      }
      let part = starts.length - 1;
      while (starts[part] > low) part--;
      const hide = hides[part], ids = [0, 1, 2].map((k) => corner(hide.mesh, (low - starts[part]) * 3 + k)) as Spot["corners"];
      const root = Math.sqrt(two), share: Spot["share"] = [1 - root, root * (1 - three), root * three];
      ids.forEach((id, k) => triangle[k].fromBufferAttribute(hide.rest, id));
      const up = new THREE.Vector3(0, 1, 0);
      if (parts[part].flat) return { hide, corners: ids, share, up };
      up.set(0, 0, 0);
      ids.forEach((id, k) => up.addScaledVector(way.fromArray(parts[part].normals, id * 3), share[k]));
      if (up.length() < 1e-6) up.fromArray(parts[part].normals, ids[0] * 3);
      up.normalize().applyMatrix3(axesOf(...(triangle as [THREE.Vector3, THREE.Vector3, THREE.Vector3]), turn).transpose());
      return { hide, corners: ids, share, up };
    },
  };
}

const here = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()] as const, axes = new THREE.Matrix3();
const along = new THREE.Vector3(), away = new THREE.Vector3(), across = new THREE.Vector3();
/** Where a spot is in the scene as the body stands now, `offset` metres from the surface, and a direction from it: x, y and z of `lean` are along
 * the first side of its triangle, away from the surface, and across both. */
export function spotAt({ hide: { mesh }, corners: ids, share, up }: Spot, offset: number, lean: THREE.Vector3, place: THREE.Vector3, way: THREE.Vector3) {
  for (let k = 0; k < 3; k++) mesh.getVertexPosition(ids[k], here[k]).applyMatrix4(mesh.matrixWorld);
  axesOf(here[0], here[1], here[2], axes);
  place.set(0, 0, 0);
  for (let k = 0; k < 3; k++) place.addScaledVector(here[k], share[k]);
  away.copy(up).applyMatrix3(axes).normalize();
  place.addScaledVector(away, offset);
  along.setFromMatrix3Column(axes, 0);
  along.addScaledVector(away, -along.dot(away)).normalize();
  across.crossVectors(along, away);
  way.copy(along).multiplyScalar(lean.x).addScaledVector(away, lean.y).addScaledVector(across, lean.z);
}

/** A particle that is to be seen now: its number, and the frame since the effect began in which it started. */
export type Sown = { number: number; since: number };

/** Where the particles of one layer started on a body and in which direction, two texels for each in a texture that is `wide`. `rows`: what the
 * design says about each of them (sowing in core_daemon/vfx/particles.py). */
export function createBirths(rows: Float32Array, count: number, wide: number) {
  const values = new Float32Array(wide * Math.ceil((count * 2) / wide) * 4);
  const texture = new THREE.DataTexture(values, wide, values.length / 4 / wide, THREE.RGBAFormat, THREE.FloatType);
  const since = new Float64Array(count).fill(NaN), spots = new Array<Spot | undefined>(count), lean = new THREE.Vector3();
  const place = new THREE.Vector3(), way = new THREE.Vector3();
  let meshes: Body["meshes"] | undefined, surface: Surface | undefined, offset = 0;
  /** Adds `share` of where a particle would start as the body stands now. */
  const add = (number: number, share: number) => {
    const row = number * 8;
    spots[number] ??= surface!.spot(rows[row + 2], rows[row + 3], rows[row + 4]);
    spotAt(spots[number]!, offset, lean.fromArray(rows, row + 5), place, way);
    for (let k = 0; k < 3; k++) {
      values[row + k] += place.getComponent(k) * share;
      values[row + 4 + k] += way.getComponent(k) * share;
    }
  };
  return {
    texture,
    /** `apart`: metres in the scene from the surface. `attached`: each stays at its place on the body. Otherwise what was found before holds,
     * unless `anew`. */
    update(body: Body, sown: readonly Sown[], apart: number, attached: boolean, anew: boolean) {
      offset = apart;
      if (meshes !== body.meshes) {
        meshes = body.meshes;
        surface = surfaceOf(body);
        spots.fill(undefined);
        since.fill(NaN);
      }
      const wanted = attached ? sown : sown.filter((one) => anew || since[one.number] !== one.since);
      if (!wanted.length) return;
      for (const one of wanted) {
        values.fill(0, one.number * 8, one.number * 8 + 8);
        since[one.number] = one.since;
      }
      if (attached) wanted.forEach((one) => add(one.number, 1));
      else {
        const starts = new Map<number, [number, number][]>();
        const at = (frame: number, number: number, share: number) => {
          if (!share) return;
          if (!starts.has(frame)) starts.set(frame, []);
          starts.get(frame)!.push([number, share]);
        };
        for (const one of wanted) {
          const before = Math.floor(one.since), part = one.since - before;
          at(before, one.number, 1 - part);
          at(before + 1, one.number, part);
        }
        body.during([...starts.keys()].sort((a, b) => a - b), (frame) => starts.get(frame!)!.forEach(([number, share]) => add(number, share)));
      }
      texture.needsUpdate = true;
    },
  };
}
