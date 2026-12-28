import * as THREE from "three";
import { t } from "../i18n";
import { openAccountDialog, openPlansDialog } from "../presets";
import { clearActorBytesCache, createActorRuntime, type ActorMeta, type ActorRuntime } from "../sceneActors";
import { createSceneEffect, type SceneEffect } from "../sceneEffect";
import { createEffectPlaces, effectFrame, type Unplaced } from "../scene/picture/effects";
import type { SceneActor, SceneItem, Vec3 } from "../types";
import type { Notice, Socket } from "./labels";

export interface Shown {
  items: SceneItem[];
  actors: SceneActor[];
  frame: number;
  fps: number;
  /** One effect at a frame of its own. */
  replay: { id: string; frame: number } | null;
  selectedId: string | null;
  selectedActorId: string | null;
  soloLayerId: string | null;
}
export type Target = { kind: "item" | "actor"; id: string };

const retryItem = (item: SceneItem, assetId: string | undefined) =>
  window.dispatchEvent(new CustomEvent("studio-retry-vfx-item", { detail: { itemId: item.id, assetId } }));

/** Why an effect of the library is not there, and what can be done about it. */
function unavailable(item: SceneItem): Pick<Notice, "status" | "action"> {
  const { code, assetId, subscriptionLapsed } = item.unavailable!;
  const retry = { label: t("重试"), run: () => retryItem(item, item.originPreset || assetId || item.assetId) };
  if (code === "PRESET_WITHDRAWN") return { status: t("已下架") };
  if (code === "ONLINE_REQUIRED" || code === "OFFLINE_NOT_CACHED") return { status: t("需要联网"), action: retry };
  if (code === "AUTH_REQUIRED" || code === "LICENCE_EXPIRED") return { status: t("需登录"), action: { label: t("登录"), run: openAccountDialog } };
  return { status: subscriptionLapsed ? t("订阅已到期") : t("需要商业授权"), action: { label: t("商业授权"), run: openPlansDialog } };
}

/** The actors and effects of a scene as the app has them: loaded one by one, each of them saying what it waits for. */
export function createStageContent(scene: THREE.Object3D, onChange: () => void, onActorMeta: (id: string, meta: ActorMeta) => void) {
  const effects = new Map<string, SceneEffect>(), actors = new Map<string, ActorRuntime>();
  let now: Shown = { items: [], actors: [], frame: 0, fps: 30, replay: null, selectedId: null, selectedActorId: null, soloLayerId: null };
  let anchor: Vec3 = [0, 0, 0];
  const rowOf = (id: string) => now.actors.find((actor) => actor.id === id);
  const places = createEffectPlaces((id) => {
    const row = rowOf(id), runtime = actors.get(id);
    return row && runtime ? { row, body: runtime.body } : null;
  });
  const frameOf = (item: SceneItem) => (now.replay?.id === item.id ? now.replay.frame : effectFrame(item, now.frame, now.fps));
  const pose = () => {
    for (const actor of now.actors) actors.get(actor.id)!.update(actor, now.frame, now.fps);
  };
  /** Asks where something is, which moves the actors, and poses them again. */
  const asked = <T,>(ask: () => T): T => {
    const answer = ask();
    pose();
    return answer;
  };

  function sync() {
    const items = new Set(now.items.map(({ id }) => id)), assets = new Map(now.actors.map((actor) => [actor.id, actor.assetId]));
    for (const [id, effect] of effects) {
      if (items.has(id)) continue;
      scene.remove(effect.group);
      effect.dispose();
      effects.delete(id);
    }
    places.keep(items);
    for (const [id, runtime] of actors) {
      if (assets.get(id) === runtime.assetId) continue;
      scene.remove(runtime.root);
      runtime.dispose();
      actors.delete(id);
    }
    for (const { id, assetId } of now.actors) {
      if (actors.has(id)) continue;
      const runtime = createActorRuntime(id, assetId, (meta) => onActorMeta(id, meta), onChange);
      actors.set(id, runtime);
      scene.add(runtime.root);
    }
    for (const item of now.items) {
      if (effects.has(item.id) || (item.unavailable && !item.vfx)) continue;
      const effect = createSceneEffect(onChange);
      effects.set(item.id, effect);
      scene.add(effect.group);
    }
  }

  function said(not: Unplaced | undefined): string | null {
    if (!not || not.reason === "loading") return null;
    if (not.reason === "bone") return t("当前角色不含骨骼「{bone}」，请重新选择已加载骨骼", { bone: not.bone });
    if (not.body !== undefined) return t("外部模型 {body} 关联的角色不存在", { body: not.body });
    return not.point === undefined ? t("绑定的角色不在场景里") : t("外部点 {point} 关联的角色不存在", { point: not.point });
  }

  function actorNotice(actor: SceneActor): Notice[] {
    const runtime = actors.get(actor.id)!, why = runtime.unavailable;
    if (!actor.visible || !why) return [];
    const action = { retry: { label: t("重试"), run: runtime.retry }, plans: { label: t("商业授权"), run: openPlansDialog }, login: { label: t("登录"), run: openAccountDialog } };
    return [{ key: `actor:${actor.id}`, at: new THREE.Vector3(actor.x, actor.y + 1.85 * actor.scale, actor.z), name: actor.name, status: why.label, action: why.action ? action[why.action as keyof typeof action] : undefined }];
  }

  const self = {
    /** Shows everything as it is at a frame, and says what of it is not as it should be. */
    show(next: Shown, anchorAt: Vec3): Notice[] {
      now = next;
      anchor = anchorAt;
      sync();
      const notices: Notice[] = now.actors.flatMap(actorNotice);
      const seen = asked(() => now.items.map((item) => {
        const own: Vec3 = item.anchor === "preview" && !item.socketBinding ? [item.x + anchor[0], item.y + anchor[1], item.z + anchor[2]] : [item.x, item.y, item.z];
        const replayed = now.replay?.id === item.id, at = replayed ? item.startFrame + (now.replay!.frame * now.fps) / 30 : now.frame;
        return { item, place: places.placeOf(item, now.frame, now.fps, own), outside: places.pointsOf(item, at, now.fps), bodies: places.bodiesOf(item, now.frame, now.fps, replayed) };
      }));
      for (const { item, place, outside, bodies } of seen) {
        const effect = effects.get(item.id), above = 0.9 * item.scale;
        if (!effect) {
          if (item.visible) notices.push({ key: `item:${item.id}`, at: new THREE.Vector3(item.x, item.y + above, item.z), name: item.name, ...unavailable(item) });
          continue;
        }
        effect.update(item, frameOf(item), place.is ?? null, item.id === now.selectedId ? now.soloLayerId : null, outside.is && bodies.is ? { outside: outside.is, bodies: bodies.is } : null);
        if (!item.visible) continue;
        const held = said(place.not) ?? said(outside.not) ?? said(bodies.not);
        const notice = held ? { status: held }
          : effect.problem ? { status: effect.problem, action: { label: t("重试"), run: effect.retry } }
          : effect.awaitsGas ? { status: t("正在准备流体，第一次模拟需要几秒到几分钟") } : null;
        if (notice) notices.push({ key: `item:${item.id}`, at: effect.group.position.clone().setY(effect.group.position.y + above), name: item.name, ...notice });
      }
      return notices;
    },
    /** What is selected and can be moved: where it stands, and the circle on the ground that it takes up. */
    selection(): (Target & { row: SceneItem | SceneActor; at: THREE.Vector3; circle: { x: number; z: number; radius: number } }) | null {
      const item = now.items.find(({ id }) => id === now.selectedId), effect = item && effects.get(item.id);
      if (now.selectedId) {
        if (!item?.visible || !effect) return null;
        const at = effect.group.position;
        return { kind: "item", id: item.id, row: item, at, circle: { x: at.x, z: at.z, radius: 0.8 * item.scale } };
      }
      const actor = now.selectedActorId ? rowOf(now.selectedActorId) : undefined;
      if (!actor?.visible) return null;
      const runtime = actors.get(actor.id)!, at = runtime.root.position, box = footprint(actor, runtime);
      return { kind: "actor", id: actor.id, row: actor, at, circle: { x: at.x + box.x, z: at.z + box.z, radius: box.radius } };
    },
    /** The bones that hold effects of the selection. */
    sockets(): Socket[] {
      const found = new Map<string, Socket>();
      for (const item of now.items) {
        const held = item.socketBinding;
        if (!held || found.has(held.boneName) || !effects.get(item.id)?.group.visible) continue;
        if (item.id !== now.selectedId && (now.selectedId || held.actorId !== now.selectedActorId)) continue;
        const { is } = asked(() => places.placeOf(item, now.frame, now.fps, [0, 0, 0]));
        if (is) found.set(held.boneName, { name: held.boneName, at: new THREE.Vector3(...is) });
      }
      return [...found.values()];
    },
    /** The axes of the bone that holds an effect, in the scene; null when nothing holds it. */
    axesOf(item: SceneItem): THREE.Vector3[] | null {
      if (!item.socketBinding) return null;
      const ends = asked(() => ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]] as Vec3[]).map((aside) => places.placeOf(item, now.frame, now.fps, aside).is));
      if (ends.some((end) => !end)) return null;
      const [middle, ...tips] = ends.map((end) => new THREE.Vector3(...end!));
      return tips.map((tip) => tip.sub(middle));
    },
    /** The nearest thing a ray meets. */
    pick(raycaster: THREE.Raycaster): Target | null {
      raycaster.params.Points.threshold = 0.095;
      let picked: Target | null = null, distance = Infinity;
      const meet = (target: Target, at: number) => {
        if (at < distance) [picked, distance] = [target, at];
      };
      for (const [id, effect] of effects) meet({ kind: "item", id }, effect.pick(raycaster));
      for (const [id, runtime] of actors) meet({ kind: "actor", id }, runtime.pick(raycaster));
      return picked;
    },
    /** The effect at the anchor that is seen and lies on top. */
    anchored: () => [...now.items].reverse().find((item) => item.anchor === "preview" && item.visible && item.intensity > 0 && frameOf(item) >= 0)?.id,
    /** The room everything visible takes up. */
    room(): THREE.Box3 {
      const all = new THREE.Box3(), one = new THREE.Box3();
      for (const actor of now.actors) {
        const body = actor.visible && actors.get(actor.id)?.body, room = body && body.extent(actor, now.frame, now.fps);
        if (room) all.union(one.copy(room).applyMatrix4(body.model.matrixWorld));
      }
      for (const item of now.items) {
        const effect = effects.get(item.id), extent = effect?.header?.extent;
        if (!item.visible || !effect || !extent) continue;
        const [wide, high] = extent.map((v) => v * item.scale), at = effect.group.position;
        all.union(one.set(new THREE.Vector3(at.x - wide, at.y, at.z - wide), new THREE.Vector3(at.x + wide, at.y + high, at.z + wide)));
      }
      return all;
    },
    extent(actorId: string, frame: number) {
      const actor = rowOf(actorId), body = actors.get(actorId)?.body;
      const box = actor && body ? asked(() => body.extent(actor, frame, now.fps)) : null;
      return box ? { min: box.min.toArray(), max: box.max.toArray() } : null;
    },
    /** How far the effects throw a camera at `eye`: metres, the last in degrees. */
    thrown(eye: THREE.Vector3): THREE.Vector4 {
      const out = new THREE.Vector4(0, 0, 0, 0);
      for (const item of now.items) effects.get(item.id)?.shake(frameOf(item), eye, out);
      return out;
    },
    get replayBusy() {
      return !!now.replay && effects.get(now.replay.id)?.busy === true;
    },
    get busy() {
      return [...effects.values()].some((effect) => effect.busy) || [...actors.values()].some((actor) => !actor.body && !actor.unavailable);
    },
    /** What a picture of this moment lacks, for a person. */
    problems: () => [
      ...now.actors.flatMap((actor) => {
        const { body, unavailable: why } = actors.get(actor.id)!;
        return actor.visible && !body ? [`${actor.name}: ${why?.label ?? t("还在准备")}`] : [];
      }),
      ...now.items.flatMap((item) => {
        const effect = effects.get(item.id), reason = item.visible && (!effect ? unavailable(item).status : effect.busy ? t("还在准备") : effect.problem);
        return reason ? [`${item.name}: ${reason}`] : [];
      }),
    ],
    /** Asks again for what could not be had: something about the account or the library has changed. */
    retry() {
      clearActorBytesCache();
      for (const runtime of actors.values()) if (runtime.unavailable) runtime.retry();
      for (const item of now.items) {
        const from = item.unavailable && (item.originPreset || item.unavailable.assetId);
        if (from) retryItem(item, from);
      }
    },
    dispose() {
      for (const effect of effects.values()) effect.dispose();
      for (const runtime of actors.values()) runtime.dispose();
    },
  };

  // The box around a model costs a look at all its points, so it is kept until something about its size changes.
  const footprints = new Map<string, { key: string; x: number; z: number; radius: number }>();
  function footprint(actor: SceneActor, { root, body }: ActorRuntime) {
    if (!body) return { x: 0, z: 0, radius: 0.6 };
    const key = `${actor.scale}|${actor.rotation}|${body.model.uuid}`, cached = footprints.get(actor.id);
    if (cached?.key === key) return cached;
    const box = new THREE.Box3().setFromObject(body.model), size = box.getSize(new THREE.Vector3()), middle = box.getCenter(new THREE.Vector3());
    const made = box.isEmpty() ? { key, x: 0, z: 0, radius: 0.6 } : { key, x: middle.x - root.position.x, z: middle.z - root.position.z, radius: Math.max(0.05, Math.max(size.x, size.z) * 0.62) };
    footprints.set(actor.id, made);
    return made;
  }
  return self;
}
export type StageContent = ReturnType<typeof createStageContent>;
