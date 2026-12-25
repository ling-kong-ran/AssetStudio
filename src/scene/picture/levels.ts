import * as THREE from "three";

// Every picture and every look of a lamp sees only a part of a set, so its large models are drawn in parts that lie
// together. What stands around in many copies is mostly small in the picture and smaller still in the shadow picture. Such
// copies are drawn with fewer triangles: points that lie in one cell of a grid become one of them, so that the levels share
// the points of the model and only its list of triangles grows.

/** Cells along the longest edge of the model, from one level to the next. */
const CELLS = [32, 22, 16, 11, 8, 6, 4];
/** Pixels that a cell may cover. */
const COVER = 2;
/** Share of the surface that a level has to keep. Leaves and blades would be gone long before they are too small to see. */
const KEPT = 0.85;
/** Copies that are drawn together, and triangles of a model that stands there once. */
const TOGETHER = 12, FACES = 8000;

interface Level {
  /** Edge of a cell in the model, 0 for the model as it is. */
  cell: number;
  start: number;
  count: number;
}

/** The triangles of a model whose points have moved together, and how much of its surface that leaves. */
function joined(at: THREE.BufferAttribute | THREE.InterleavedBufferAttribute, faces: ArrayLike<number>, low: THREE.Vector3, cell: number) {
  const cells = new Map<number, { sum: THREE.Vector3; count: number; point: number; off: number }>(), of = new Array(at.count), p = new THREE.Vector3();
  for (let i = 0; i < at.count; i++) {
    p.fromBufferAttribute(at, i);
    const [x, y, z] = (["x", "y", "z"] as const).map((axis) => Math.floor((p[axis] - low[axis]) / cell)), key = x + 64 * (y + 64 * z);
    if (!cells.has(key)) cells.set(key, { sum: new THREE.Vector3(), count: 0, point: i, off: Infinity });
    const one = (of[i] = cells.get(key)!);
    one.sum.add(p);
    one.count++;
  }
  for (const one of cells.values()) one.sum.divideScalar(one.count);
  for (let i = 0; i < at.count; i++) {
    const one = of[i], off = p.fromBufferAttribute(at, i).distanceToSquared(one.sum);
    if (off < one.off) Object.assign(one, { point: i, off });
  }
  const kept: number[] = [], triangle = new THREE.Triangle();
  let before = 0, after = 0;
  for (let i = 0; i < faces.length; i += 3) {
    const old = [faces[i], faces[i + 1], faces[i + 2]], [a, b, c] = old.map((point) => of[point].point as number);
    before += triangle.setFromAttributeAndIndices(at, old[0], old[1], old[2]).getArea();
    if (a === b || b === c || c === a) continue;
    after += triangle.setFromAttributeAndIndices(at, a, b, c).getArea();
    kept.push(a, b, c);
  }
  return { faces: kept, share: before ? after / before : 1 };
}

/** Appends the levels of a model to its list of triangles. */
function levelsOf(geometry: THREE.BufferGeometry): Level[] {
  const at = geometry.getAttribute("position"), full = geometry.index?.array ?? upTo(at.count);
  const all = [Array.from(full)], levels: Level[] = [{ cell: 0, start: 0, count: full.length }];
  geometry.computeBoundingBox();
  const box = geometry.boundingBox!, size = box.getSize(new THREE.Vector3()), edge = Math.max(size.x, size.y, size.z);
  for (const cells of CELLS) {
    const { faces, share } = joined(at, full, box.min, edge / cells), last = levels[levels.length - 1];
    if (share < KEPT) break;
    if (faces.length > last.count * 0.7) continue;
    levels.push({ cell: edge / cells, start: last.start + last.count, count: faces.length });
    all.push(faces);
  }
  if (levels.length > 1) geometry.setIndex(new THREE.BufferAttribute((at.count > 65535 ? Uint32Array : Uint16Array).from(all.flat()), 1));
  return levels;
}

const upTo = (count: number) => Array.from({ length: count }, (_, i) => i);

/** Groups of at most `most` things that lie together, by the places of the things. */
function parted(things: number[], most: number, along: (thing: number, axis: number) => number): number[][] {
  if (things.length <= most) return [things];
  const reach = [0, 1, 2].map((axis) => things.reduce((high, one) => Math.max(high, along(one, axis)), -Infinity) - things.reduce((low, one) => Math.min(low, along(one, axis)), Infinity));
  const axis = reach.indexOf(Math.max(...reach)), sorted = [...things].sort((a, b) => along(a, axis) - along(b, axis)), half = sorted.length >> 1;
  return [...parted(sorted.slice(0, half), most, along), ...parted(sorted.slice(half), most, along)];
}

/** Puts a part of a model where the whole of it stands. */
function putBeside(part: THREE.Mesh, all: THREE.Mesh) {
  const { name, userData, castShadow, receiveShadow } = all;
  Object.assign(part, { name, userData, castShadow, receiveShadow });
  part.position.copy(all.position);
  part.quaternion.copy(all.quaternion);
  part.scale.copy(all.scale);
  all.parent!.add(part);
}

/** Parts a model that stands there once into groups of triangles, so that a group that is not seen is not drawn. */
export function partFaces(all: THREE.Mesh) {
  const { geometry } = all, at = geometry.getAttribute("position"), faces = geometry.index?.array ?? upTo(at.count);
  if (faces.length / 3 <= 2 * FACES) return;
  const Few = at.count > 65535 ? Uint32Array : Uint16Array, point = new THREE.Vector3();
  const middle = (face: number, axis: number) => at.getComponent(faces[face * 3], axis) + at.getComponent(faces[face * 3 + 1], axis) + at.getComponent(faces[face * 3 + 2], axis);
  for (const own of parted(upTo(faces.length / 3), FACES, middle)) {
    const shape = new THREE.BufferGeometry(), points = own.sort((a, b) => a - b).flatMap((face) => [faces[face * 3], faces[face * 3 + 1], faces[face * 3 + 2]]);
    for (const [name, values] of Object.entries(geometry.attributes)) shape.setAttribute(name, values);
    shape.setIndex(new THREE.BufferAttribute(Few.from(points), 1));
    shape.boundingBox = points.reduce((box, i) => box.expandByPoint(point.fromBufferAttribute(at, i)), new THREE.Box3());
    shape.boundingSphere = shape.boundingBox.getBoundingSphere(new THREE.Sphere());
    putBeside(new THREE.Mesh(shape, all.material), all);
  }
  all.removeFromParent();
}

/**
 * Parts the copies of a model into groups, so that a group that is not seen is not drawn and every other one is as fine
 * as it has to be. A look from a lamp that says in `userData.pixels` how many pixels it is high gets no more either.
 */
export function partCopies(all: THREE.InstancedMesh) {
  const { array } = all.instanceMatrix, { geometry } = all, levels = levelsOf(geometry);
  const matrix = new THREE.Matrix4(), size = new THREE.Vector2(), eye = new THREE.Vector3();
  geometry.computeBoundingSphere();
  const wide = geometry.boundingSphere!.center.length() + geometry.boundingSphere!.radius;
  for (const copies of parted(upTo(all.count), TOGETHER, (copy, axis) => array[copy * 16 + 12 + axis])) {
    const some = new THREE.InstancedMesh(geometry, all.material, copies.length);
    let largest = 0;
    const places = copies.map((copy, i) => {
      all.getMatrixAt(copy, matrix);
      some.setMatrixAt(i, matrix);
      largest = Math.max(largest, matrix.getMaxScaleOnAxis());
      return new THREE.Vector3().setFromMatrixPosition(matrix);
    });
    some.computeBoundingSphere();
    const choose = (camera: THREE.Camera, pixels: number | undefined) => {
      const scale = some.matrixWorld.getMaxScaleOnAxis(), lens = camera as THREE.PerspectiveCamera;
      let away = 1;
      if (lens.isPerspectiveCamera) {
        some.worldToLocal(eye.setFromMatrixPosition(camera.matrixWorld));
        const nearest = Math.sqrt(places.reduce((least, place) => Math.min(least, place.distanceToSquared(eye)), Infinity));
        away = Math.max(lens.near, (nearest - wide * largest) * scale);
      }
      // The cameras of a cube picture have it upside down.
      const tall = Math.abs(camera.projectionMatrix.elements[5]), most = pixels ? (COVER * away) / ((pixels / 2) * tall * largest * scale) : 0;
      const { start, count } = levels.filter(({ cell }) => cell <= most).at(-1)!;
      geometry.setDrawRange(start, count);
    };
    some.onBeforeRender = (renderer, _scene, camera) => choose(camera, renderer.getRenderTarget()?.height ?? renderer.getDrawingBufferSize(size).y);
    some.onBeforeShadow = (_renderer, _object, _camera, look) => choose(look, look.userData.pixels);
    putBeside(some, all);
  }
  all.removeFromParent();
  all.dispose();
}
