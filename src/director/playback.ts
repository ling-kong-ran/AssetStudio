import { PerspectiveCamera, Vector3 } from "three";
import type { PlayerAction, Scene, SceneControls, ScenePlayer, SceneActor } from "../types";
import type { ViewportScene } from "../Viewport";
import { SENSOR } from "../scene/lens";

export const defaultKeys = { forward: "KeyW", left: "KeyA", backward: "KeyS", right: "KeyD" };
export const buttons = ["MouseLeft", "MouseMiddle", "MouseRight"];
export const keyboard = [
  ...Array.from("ABCDEFGHIJKLMNOPQRSTUVWXYZ", c => "Key" + c),
  ...Array.from("0123456789", c => "Digit" + c),
  "Space", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
];
export const initialPlayer = (actorId: string): ScenePlayer => ({
  actorId, metresPerSecond: 3, cameraPosition: [0, 2, -4], cameraTarget: [0, 1, 0], actions: [],
});
export const newAction = (scene: Scene, key: string): PlayerAction => ({
  key, itemIds: [], interfaceIds: [], audioIds: [], actionFrom: 0, actionTo: scene.frames, actionSpeed: 1,
});

export function bindingProblem(scene: Scene, bindings: SceneControls): string | null {
  const keys = Object.values(bindings.keys);
  if (new Set(keys).size !== keys.length) return "keys";
  if (!bindings.players.some(p => p.actorId === bindings.actorId)) return "actor";
  for (const p of bindings.players) {
    if (!scene.actors.some(a => a.id === p.actorId && a.visible)) return "actor";
    if (!(p.metresPerSecond > 0)) return "speed";
    const all = [...keys, ...p.actions.map(a => a.key)];
    if (new Set(all).size !== all.length) return "keys";
    for (const a of p.actions) {
      if (a.clipIndex == null && !a.itemIds.length && !a.audioIds.length && !a.interfaceIds.length) return "action";
      if (a.actionFrom < 0 || a.actionTo > scene.frames || a.actionFrom >= a.actionTo || !(a.actionSpeed > 0)) return "range";
      if (a.itemIds.some(id => !scene.items.some(row => row.id === id)) ||
          a.audioIds.some(id => !scene.audioClips.some(row => row.id === id)) ||
          a.interfaceIds.some(id => bindings.hudIds.includes(id) || !scene.ui.some(row => row.id === id))) return "reference";
    }
  }
  if (bindings.hudIds.some(id => !scene.ui.some(row => row.id === id))) return "reference";
  return null;
}

/** Positions and clocks belong to a play session. Never modify editorial scene rows. */
export function rehearsal(scene: Scene, bindings: SceneControls) {
  const positions = new Map(scene.actors.map(row => [row.id, { ...row }]));
  const held = new Set<string>();
  let player = bindings.players.find(p => p.actorId === bindings.actorId)!;
  let action: PlayerAction | undefined;
  let phase = 0, running = false;
  const camera = new PerspectiveCamera();
  const forward = new Vector3(), right = new Vector3(), velocity = new Vector3();
  const select = (id: string) => {
    player = bindings.players.find(p => p.actorId === id)!;
    action = undefined;
    held.clear();
    phase = 0;
    running = false;
    forward.fromArray(player.cameraTarget).sub(new Vector3(...player.cameraPosition));
    forward.y = 0;
    forward.normalize();
    right.crossVectors(forward, camera.up);
  };
  select(bindings.actorId);
  const press = (code: string) => {
    held.add(code);
    if (action) return;
    const trigger = player.actions.find(a => a.key === code);
    if (trigger) {
      action = trigger;
      phase = 0;
      return trigger;
    }
  };
  function step(delta: number) {
    const actor = positions.get(player.actorId)!;
    if (action && action.actionFrom + (phase + delta) * scene.fps * action.actionSpeed >= action.actionTo) {
      action = undefined;
      phase = 0;
      running = false;
    }
    if (!action) {
      const key = (k: keyof SceneControls["keys"]) => Number(held.has(bindings.keys[k]));
      velocity.copy(forward).multiplyScalar(key("forward") - key("backward")).addScaledVector(right, key("right") - key("left"));
      const moves = velocity.lengthSq() > 0;
      if (moves !== running) phase = 0;
      running = moves;
      if (moves) {
        velocity.normalize().multiplyScalar(player.metresPerSecond * delta);
        actor.x += velocity.x;
        actor.z += velocity.z;
        actor.rotation = Math.atan2(velocity.x, velocity.z) * 180 / Math.PI;
      }
    }
    phase += delta;
    const frame = action ? action.actionFrom + phase * scene.fps * action.actionSpeed : phase * scene.fps;
    const actors = scene.actors.map((base): SceneActor => {
      const row = positions.get(base.id)!;
      const binding = bindings.players.find(p => p.actorId === base.id);
      if (!binding) return { ...row, speed: 0 };
      if (actor === row && action?.clipIndex != null) return { ...row, clipIndex: action.clipIndex };
      const index = actor === row && running ? binding.moveClip : binding.idleClip;
      return { ...row, clipIndex: index ?? row.clipIndex, startFrame: 0, loop: true, speed: index == null ? 0 : 1 };
    });
    const from = scene.actors.find(a => a.id === player.actorId)!;
    const turn = actor.rotation - from.rotation, rad = turn * Math.PI / 180;
    const items = scene.items.map(row => {
      if (!action?.itemIds.includes(row.id) || !row.visible) return { ...row, visible: false };
      if (row.socketBinding) return row;
      const x = row.x - from.x, z = row.z - from.z;
      return { ...row, x: actor.x + x * Math.cos(rad) + z * Math.sin(rad), y: row.y - from.y + actor.y,
        z: actor.z + z * Math.cos(rad) - x * Math.sin(rad), rotation: row.rotation + turn };
    });
    const ui = scene.ui.flatMap(row => bindings.hudIds.includes(row.id) ? [{ ...row, from: 0, to: Infinity }]
      : action?.interfaceIds.includes(row.id) ? [row] : []);
    const at = new Vector3(actor.x, actor.y, actor.z);
    const target = new Vector3(...player.cameraTarget).add(at);
    camera.position.fromArray(player.cameraPosition).add(at);
    camera.lookAt(target);
    const playCamera: ViewportScene["playCamera"] = {
      position: camera.position.toArray(), rotation: camera.quaternion.toArray(), fov: 50,
      lens: { focus: camera.position.distanceTo(target), fStop: null, sensor: SENSOR },
    };
    return { actors, items, frame, ui, playCamera, actorId: actor.id, player, running, action };
  }
  return { select, held, press, step };
}
