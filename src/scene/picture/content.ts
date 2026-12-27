import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import type { GasSource } from "../../vfx/gas";
import { createEffectPlayer, type EffectPlayer, type EffectView } from "../../vfx/player";
import { createActorBody, stand, type ActorBody, type ActorRow } from "./actors";
import { createEffectPlaces, effectFrame, type EffectRow } from "./effects";

/** Actors and effects whose files are all at hand, for pictures that are taken one after the other. Whatever is missing is an error. */
export function createContent(scene: THREE.Object3D, gas: GasSource, fps: number) {
  const actors = new Map<string, { row: ActorRow; body: ActorBody; root: THREE.Object3D }>();
  const effects: { row: EffectRow; player: EffectPlayer; root: THREE.Object3D }[] = [];
  const places = createEffectPlaces((id) => actors.get(id) ?? null);
  const seat = () => {
    const root = new THREE.Group();
    scene.add(root);
    return root;
  };
  const found = <T,>(id: string, { is, not }: { is?: T; not?: { reason: string; bone?: string } }): T => {
    if (not) throw new Error(`${id}: no ${not.reason} ${not.bone ?? ""}`);
    return is!;
  };
  return {
    async addActor(bytes: ArrayBuffer, row: ActorRow) {
      const root = seat(), body = createActorBody(root, await new GLTFLoader().parseAsync(bytes, ""));
      if (body.clips.length && !body.clips[row.clipIndex]) throw new Error(`${row.id}: no motion ${row.clipIndex}`);
      actors.set(row.id, { row, body, root });
    },
    /** The actors it is held by have to be there first. */
    async addEffect(bytes: ArrayBuffer, row: EffectRow) {
      const player = createEffectPlayer(gas), root = seat();
      root.add(player.group);
      effects.push({ row, player, root });
      await player.load(bytes);
      if (player.errors.length) throw new Error(player.errors.join("; "));
      return player;
    },
    /** Another design of an effect that is there, in its place. Gas that both show is not fetched again. */
    async changeEffect(id: string, bytes: ArrayBuffer) {
      const effect = effects.find((one) => one.row.id === id);
      if (!effect) throw new Error(`no effect ${id}`);
      await effect.player.load(bytes);
      if (effect.player.errors.length) throw new Error(effect.player.errors.join("; "));
    },
    /** Everything as it is at a frame, and how far the effects throw a camera at `eye`: metres, the last in degrees. */
    show(frame: number, eye: THREE.Vector3, layers: Pick<EffectView, "only" | "without" | "counting"> = {}): THREE.Vector4 {
      // Places and ways pose the actors at other moments, so they come first.
      const seen = effects.map((one) => ({ ...one, at: found(one.row.id, places.placeOf(one.row, frame, fps)), outside: found(one.row.id, places.pointsOf(one.row, frame, fps)), bodies: found(one.row.id, places.bodiesOf(one.row, frame, fps)) }));
      for (const { row, body, root } of actors.values()) {
        root.visible = row.visible;
        stand(root, row);
        body.pose(row, frame, fps);
      }
      const thrown = new THREE.Vector4(0, 0, 0, 0), one = new THREE.Vector4();
      for (const { row, player, root, at, outside, bodies } of seen) {
        const now = effectFrame(row, frame, fps);
        root.visible = row.visible && now >= 0 && row.intensity > 0;
        stand(root, row);
        root.position.set(...at);
        root.updateMatrixWorld(true);
        player.update(now, { intensity: row.intensity, outside, bodies, ...layers });
        if (root.visible) thrown.add(player.shake(now, eye, one));
      }
      return thrown;
    },
    dispose: () => effects.forEach(({ player }) => player.dispose()),
  };
}
export type Content = ReturnType<typeof createContent>;

/** Throws a camera, as an effect that shakes the ground does. */
export function throwCamera(camera: THREE.Camera, by: THREE.Vector4) {
  camera.translateX(by.x);
  camera.translateY(by.y);
  camera.rotateZ((by.w * Math.PI) / 180);
  camera.updateMatrixWorld();
}
