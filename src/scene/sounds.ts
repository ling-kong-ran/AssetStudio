import { t } from "../i18n";
import { shorten } from "../sfx/model";
import type { AudioCategory, RowSound, Scene, SceneActor, SceneAudioClip, SceneItem } from "../types";
import type { SceneProblem } from "./format";

/** A sound of an actor or effect, the way clips name it in `by`. */
export type SoundPlace = { row: string; sound: string };
export const placeKey = (place: SoundPlace) => JSON.stringify([place.row, place.sound]);

/** What is wrong with sounds that each fit the format (`rule_problems` in scene_design/schema.py). */
export function wrongSounds(part: "actors" | "items", row: SceneActor | SceneItem): SceneProblem[] {
  const events = "events" in row ? row.events ?? [] : [];
  return (row.sounds ?? []).flatMap(({ audioIds, request, when }, i) => {
    const found: [boolean, string, string][] = [
      [!audioIds.length && !request, "request", t("没有 audioIds 时，用文字写明缺的是什么声音")],
      [new Set(audioIds).size < audioIds.length, "audioIds", t("同一个声音写了两次")],
      [part === "actors" && when.type === "marker" && !events.some((one) => one.name === when.name), "when.name",
        when.type === "marker" ? t("角色 {id} 没有事件 {name}", { id: row.id, name: when.name }) : ""],
    ];
    return found.flatMap(([wrong, field, message]) => (wrong ? [{ path: `${part}.sounds[${i}].${field}`, message }] : []));
  });
}

type Sounding = Pick<Scene, "actors" | "items">;
const placesOf = (scene: Sounding) => new Set([...scene.actors, ...scene.items].flatMap((row) => (row.sounds ?? []).map((sound) => placeKey({ row: row.id, sound: sound.id }))));

/** What is wrong with where clips say they were dealt from. */
export function wrongOrigins(scene: Sounding, clips: readonly SceneAudioClip[]): SceneProblem[] {
  const places = placesOf(scene);
  return clips.flatMap(({ by }) => (by && !places.has(placeKey(by)) ? [{ path: "audioClips.by", message: t("{row} 没有声音 {sound}", by) }] : []));
}

/** Without the clips whose sound is gone. */
export function withoutStrays<S extends Sounding & Pick<Scene, "audioClips">>(scene: S): S {
  if (!scene.audioClips.some((clip) => clip.by)) return scene;
  const places = placesOf(scene), audioClips = scene.audioClips.filter(({ by }) => !by || places.has(placeKey(by)));
  return audioClips.length === scene.audioClips.length ? scene : { ...scene, audioClips };
}

/** The clip as a sound of an actor or effect, at the same moment as now. */
export const asRowSound = (clip: SceneAudioClip, row: SceneActor | SceneItem, id: string, seed: number): RowSound => ({
  id, name: clip.name, audioIds: [clip.audioId], when: { type: "start" }, delay: clip.startFrame - row.startFrame, volume: clip.volume, spread: 0, seed,
});

/** A sound of the library, as far as a scene needs it. */
export interface LibrarySound {
  id: string;
  name: string;
  url: string;
  durationSec: number;
  category: AudioCategory;
  prompt?: string;
  waveform: number[];
  projectId?: string;
}
/** A sound as the daemon lists it or as it is dragged here. Throws, naming the field, when a scene could not use it. */
export function readSound(raw: object): LibrarySound {
  const { id, name, url, durationSec, category, prompt, waveform, projectId } = raw as Record<string, unknown>;
  const text = (field: string, value: unknown): string => {
    if (typeof value !== "string" || !value.trim()) throw new Error(t("音效数据缺少 {field}", { field }));
    return value.trim();
  };
  if (typeof durationSec !== "number" || !(durationSec > 0)) throw new Error(t("音效数据缺少 {field}", { field: "durationSec" }));
  if (category !== "sfx" && category !== "ambient" && category !== "voice") throw new Error(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
  return {
    id: text("id", id), name: text("name", name), url: text("url", url), durationSec, category,
    prompt: typeof prompt === "string" ? prompt : undefined,
    waveform: Array.isArray(waveform) ? waveform.filter((one) => Number.isFinite(one)) : [],
    projectId: typeof projectId === "string" ? projectId : undefined,
  };
}

/** A sound of the library as a clip of the time line. */
export const clipOf = ({ id, name, url, durationSec, category, prompt, waveform }: LibrarySound) => ({ audioId: id, name, url, durationSec, category, prompt, waveform, volume: 1 });

/** What a sound is called that so far is only wanted. */
export const shortName = (words: string) => shorten(words.trim().split("\n")[0], 40);
