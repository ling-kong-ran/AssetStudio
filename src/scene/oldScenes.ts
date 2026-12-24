import { olderScene, isObject, nameOf } from "../commandBus";
import { apiJson, post } from "../coreApi";
import { parseDraft } from "../draftTextures";
import { t } from "../i18n";
import type { SavedSceneSummary, Scene } from "../types";

/** A scene of an earlier format as the daemon writes it today, and what a person has to know about it. */
export function convertScene(scene: unknown): Promise<{ scene: Scene; notes: string[]; unread: string[] }> {
  return apiJson("/scenes/convert", post({ scene }));
}

/**
 * Compositions that earlier versions kept in this browser go into the scene library of the project, once. What does not
 * go in stays where it is and is named.
 */
async function moveCompositions(prefix: string): Promise<string[]> {
  const keys = Object.keys(localStorage).filter((key) => key.startsWith(prefix));
  if (!keys.length) return [];
  const { scenes } = await apiJson<{ scenes: SavedSceneSummary[] }>("/scenes");
  // Saving used to put the same scene into both places under one id.
  const there = new Set(scenes.map((row) => row.id));
  const failed: string[] = [], said: string[] = [];
  for (const key of keys) {
    let name = key.slice(prefix.length);
    try {
      if (!there.has(name)) {
        const old: unknown = parseDraft(localStorage.getItem(key) ?? "");
        if (!isObject(old) || !nameOf(old.name)) throw new Error(t("无效场景。"));
        name = nameOf(old.name);
        const { scene, notes } = await convertScene(olderScene(old));
        await apiJson("/scenes", post({ name, scene }));
        if (notes.length) said.push(`${name}: ${notes.join(" ")}`);
      }
      localStorage.removeItem(key);
    } catch (error) {
      failed.push(t("{name}（{reason}）", { name, reason: error instanceof Error ? error.message : String(error) }));
    }
  }
  return [
    ...(failed.length ? [t("有 {n} 个旧组合没能搬进场景库，它们还留在浏览器里，下次打开时再试：{list}", { n: failed.length, list: failed.join(" · ") })] : []),
    ...said,
  ];
}

const moving = new Map<string, Promise<string[]>>();
/** Every workshop asks; one of them moves. */
export function importCompositions(prefix: string): Promise<string[]> {
  const running = moving.get(prefix) ?? moveCompositions(prefix);
  moving.set(prefix, running);
  running.catch(() => moving.delete(prefix));
  return running;
}
