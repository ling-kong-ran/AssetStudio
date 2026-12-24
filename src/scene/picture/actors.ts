import * as THREE from "three";
import type { GLTF } from "three/addons/loaders/GLTFLoader.js";
import { fileNodeName } from "../../gltfNames";
import type { SceneActor, Vec3 } from "../../types";
import { offsetFrom } from "../../vfx/effect";

/** What of an actor of a scene decides how it is seen. */
export type ActorRow = Pick<SceneActor, "id" | "x" | "y" | "z" | "rotation" | "scale" | "pivot" | "visible" | "clipIndex" | "startFrame" | "speed" | "loop">;
/** Stands for the actor itself where a bone is named. */
export const WHOLE = "Root";

/** Puts something where a row of a scene has it. */
export function stand(root: THREE.Object3D, row: Pick<ActorRow, "x" | "y" | "z" | "rotation" | "scale">) {
  root.position.set(row.x, row.y, row.z);
  root.rotation.set(0, (row.rotation * Math.PI) / 180, 0);
  root.scale.setScalar(row.scale);
}

/**
 * Keeps the ball around a mesh that bones move right for every pose, so that lamps and cameras that do not see it do not
 * draw it. A point lies between the places where its bones alone would have it, and each of those has its distance to the bone.
 */
function ballAround(mesh: THREE.SkinnedMesh) {
  const { skeleton, geometry, bindMatrix } = mesh, { position, skinIndex, skinWeight } = geometry.attributes, shapes = geometry.morphAttributes.position ?? [];
  const reach = new Array<number>(skeleton.bones.length).fill(-1), at = new THREE.Vector3(), one = new THREE.Vector3();
  for (let i = 0; i < position.count; i++) {
    const moved = shapes.reduce((n, shape) => n + one.fromBufferAttribute(shape, i).length(), 0);
    at.fromBufferAttribute(position, i).applyMatrix4(bindMatrix);
    for (let c = 0; c < 4; c++) {
      if (!skinWeight.getComponent(i, c)) continue;
      const bone = skinIndex.getComponent(i, c), inverse = skeleton.boneInverses[bone];
      reach[bone] = Math.max(reach[bone], one.copy(at).applyMatrix4(inverse).length() + moved * bindMatrix.getMaxScaleOnAxis() * inverse.getMaxScaleOnAxis());
    }
  }
  const used = reach.flatMap((far, i) => (far < 0 ? [] : [{ bone: skeleton.bones[i], far, place: new THREE.Vector3() }]));
  const ball = (mesh.boundingSphere = new THREE.Sphere());
  return () => {
    const box = new THREE.Box3();
    for (const { bone, place } of used) box.expandByPoint(place.setFromMatrixPosition(bone.matrixWorld));
    box.getCenter(ball.center);
    ball.radius = used.reduce((most, { bone, far, place }) => Math.max(most, place.distanceTo(ball.center) + far * bone.matrixWorld.getMaxScaleOnAxis()), 0);
    ball.applyMatrix4(mesh.matrixWorld.clone().invert());
  };
}

/** A model that plays its motion below `root`, which stands where the actor stands. */
export function createActorBody(root: THREE.Object3D, { scene: body, animations }: Pick<GLTF, "scene" | "animations">) {
  const model = new THREE.Group(), meshes: THREE.Mesh[] = [], balls: (() => void)[] = [];
  model.add(body);
  root.add(model);
  body.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    o.castShadow = o.receiveShadow = true;
    if (o instanceof THREE.SkinnedMesh) balls.push(ballAround(o));
    meshes.push(o);
  });
  const named = new Map<string, THREE.Object3D>(), bones: string[] = [];
  body.traverse((o) => {
    const name = fileNodeName(o);
    if (!name || named.has(name)) return;
    named.set(name, o);
    if (o instanceof THREE.Bone) bones.push(name);
  });
  const mixer = new THREE.AnimationMixer(body);
  let action: THREE.AnimationAction | null = null, shown = "";

  const self = {
    model,
    meshes,
    clips: animations,
    /** Where something can be held: the bones, or all parts of a model without any. */
    bones: bones.length ? bones : [...named.keys()].filter((name) => named.get(name) !== body),
    pose(row: ActorRow, frame: number, fps: number) {
      model.position.fromArray(row.pivot).negate();
      const clip = animations[row.clipIndex];
      if (clip) {
        const seconds = (Math.max(0, frame - row.startFrame) / fps) * row.speed;
        const at = row.loop && clip.duration ? seconds % clip.duration : Math.min(seconds, clip.duration), key = `${row.clipIndex} ${at}`;
        if (key !== shown) {
          if (action?.getClip() !== clip) {
            action?.stop();
            action = mixer.clipAction(clip).play();
          }
          // Set on the action: a mixer that is moved to the end of a clip begins it again.
          action.time = at;
          mixer.update(0);
          shown = key;
        }
      }
      root.updateWorldMatrix(true, true);
      for (const update of balls) update();
    },
    has: (bone: string) => bone === WHOLE || named.has(bone),
    /** Where a bone is at a frame, `offset` metres along its axes. Leaves the actor in that pose. */
    placeAt(row: ActorRow, bone: string, offset: Vec3, frame: number, fps: number): Vec3 | null {
      const node = bone === WHOLE ? root : named.get(bone);
      if (!node) return null;
      stand(root, row);
      self.pose(row, frame, fps);
      return offsetFrom(node.matrixWorld, offset);
    },
    /** The room the posed model takes up, in its own units. Leaves the actor in that pose. */
    extent(row: ActorRow, frame: number, fps: number): THREE.Box3 | null {
      self.pose(row, frame, fps);
      const inside = model.matrixWorld.clone().invert(), to = new THREE.Matrix4(), box = new THREE.Box3(), at = new THREE.Vector3();
      for (const mesh of meshes) {
        to.multiplyMatrices(inside, mesh.matrixWorld);
        for (let i = 0; i < mesh.geometry.attributes.position.count; i++) box.expandByPoint(mesh.getVertexPosition(i, at).applyMatrix4(to));
      }
      return box.isEmpty() ? null : box;
    },
    stop: () => void mixer.stopAllAction(),
  };
  return self;
}
export type ActorBody = ReturnType<typeof createActorBody>;
