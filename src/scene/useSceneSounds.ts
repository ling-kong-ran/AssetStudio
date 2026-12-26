import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { pictureFile, toAttachmentPayloads, uploadAgentAttachment } from "../agentAttachments";
import { apiJson, post } from "../coreApi";
import { tcName, useT } from "../i18n";
import type { SceneActor, SceneAudioClip, SceneItem } from "../types";
import type { useStudio } from "../useStudio";
import { workflowApi } from "../workflow/api";
import { workflowWithoutForm } from "../workflow/definitions";
import { startStudioRun } from "../workflow/start";
import { clipOf, placeKey, readSound, type LibrarySound, type SoundPlace } from "./sounds";

/** Why a sound could not be dealt, or not as it was asked for. */
export interface DealNote extends SoundPlace { code: string; text: string; assetId?: string; missing?: string[] }
interface SoundEvent extends SoundPlace {
  clip: string; frame: number; eventFrame: number; slot: string | null; motionSeconds: number | null;
}
interface Dealt { audioClips: SceneAudioClip[]; timeline: SoundEvent[]; open: (SoundPlace & { frames: number[] })[]; notes: DealNote[] }

/** Where a sound that is being made goes when it is done: a sound of a row, or an open place of the time line. */
export type Goal = SoundPlace | { cue: string };
export const goalKey = (goal: Goal) => ("cue" in goal ? goal.cue : placeKey(goal));
export interface Making { run: string; goal: Goal; state: "making" | "waiting" | "failed"; error?: string }
/** A frame of the time line at which a sound is still missing. */
export interface OpenSound { key: string; goal: Goal; frame: number; name: string; request: string; making?: Making }

const REST = 250; // ms without a change before the sounds are dealt again
const LOOK = 2500; // ms between two looks at what is being made
/** Revisions that bring another state of the scene instead of a change to it. */
const ARRIVED = ["root", "scene.load", "scene.new"];

/** Why the clips of a scene are looked at although nothing in it was changed. */
type Look = "opened" | "undone";

const GOALS_KEY = "asset-studio.v1.sounds-being-made";
type Goals = Record<string, Goal>;
function storedGoals(): Goals {
  try { return JSON.parse(localStorage.getItem(GOALS_KEY) ?? "{}") as Goals; } catch { return {}; }
}
function storeGoals(goals: Goals) {
  try { localStorage.setItem(GOALS_KEY, JSON.stringify(goals)); } catch { /* private mode: they are known until the window closes */ }
}

const soundsOf = (row: SceneActor | SceneItem) => row.sounds ?? [];
/** What the moments of a row and its sounds hang on. */
function timing(row: SceneActor | SceneItem): unknown {
  const motion = "speed" in row ? [row.clipIndex, row.speed, row.loop, row.events] : [row.vfx?.design.markers, row.vfx?.design.phases];
  return [row.assetId, row.startFrame, row.sounds, motion];
}

/**
 * The sounds of the scene in step with its rows. Whenever a change moves the moments of a row that has sounds, the daemon
 * deals them again (`/production/scene/sounds/deal`), and a sound that was asked for in words goes to its place when it
 * has been made and kept.
 */
export function useSceneSounds({ studio, view, shown, onNotice, onError }: {
  studio: ReturnType<typeof useStudio>;
  /** The scene at a frame as a PNG data URL, null when there is no picture of it. */
  view: (frame: number) => Promise<string | null>;
  /** The scene is on the screen. */
  shown: boolean;
  onNotice: (message: string) => void;
  onError: (message: string) => void;
}) {
  const t = useT();
  const { actors, items, audioCues, fps, frames, revisions, currentRevision, editingId } = studio;
  const live = useRef({ studio, view, onNotice, onError, t });
  live.current = { studio, view, onNotice, onError, t };

  /* ---------- dealing ---------- */
  const [found, setFound] = useState<{ open: Record<string, number[]>; notes: DealNote[]; timeline: SoundEvent[] }>({ open: {}, notes: [], timeline: [] });
  const [dealing, setDealing] = useState(false);
  const due = useRef({ rows: new Set<string>(), look: null as Look | null, busy: false, timer: 0 });

  /** Asks for the clips of one row or of all, and puts them in place. A `look` only finds what is missing; in a scene that was just
   * `opened` it also deals the rows whose sounds never got a clip, because the window closed before they were dealt. */
  const ask = useCallback(async (row: string | null, look: Look | null): Promise<boolean> => {
    const { studio, onError } = live.current, { scene, currentRevision: at } = studio.readWorkspace();
    const answer = await apiJson<Dealt>("/production/scene/sounds/deal", post(row === null ? { scene } : { scene, row }));
    // A response from a replaced revision must not supply the preview of the current one.
    if (studio.readWorkspace().currentRevision !== at) return false;
    const others = <T extends SoundPlace>(list: T[]) => (row === null ? [] : list.filter((one) => one.row !== row));
    setFound((old) => ({
      open: { ...Object.fromEntries(Object.entries(old.open).filter(([key]) => row !== null && (JSON.parse(key) as string[])[0] !== row)), ...Object.fromEntries(answer.open.map((one) => [placeKey(one), one.frames])) },
      notes: [...others(old.notes), ...answer.notes],
      timeline: [...others(old.timeline), ...answer.timeline],
    }));
    if (look === "opened") {
      const has = (clips: readonly SceneAudioClip[], place: SoundPlace) => clips.some((clip) => clip.by && placeKey(clip.by) === placeKey(place));
      for (const { by } of answer.audioClips) if (by && !has(scene.audioClips, by)) due.current.rows.add(by.row);
    }
    if (look) return true;
    const put = studio.dispatchCommand({ type: "audio.deal", clips: answer.audioClips, follows: true, expectedRevision: at });
    if (!put.ok && put.code !== "CONFLICT" && put.code !== "EDIT_ACTIVE") onError(put.error!);
    return put.ok || (put.code !== "CONFLICT" && put.code !== "EDIT_ACTIVE");
  }, []);

  const work = useCallback(async () => {
    const now = due.current;
    if (now.busy) return;
    now.busy = true;
    setDealing(true);
    let left: (SceneActor | SceneItem)[] = [];
    try {
      while (now.rows.size || now.look) {
        const { scene, editingId } = live.current.studio.readWorkspace();
        // While something is held it is not where it will be.
        if (editingId) break;
        const all = [...scene.actors, ...scene.items].filter((row) => soundsOf(row).length), sounding = all.map((row) => row.id);
        const rows = sounding.filter((id) => now.rows.has(id)), look = now.look;
        now.rows.clear();
        now.look = null;
        left = look ? all : all.filter((row) => rows.includes(row.id));
        // Put back what changed again under the way.
        for (const row of rows.length > 1 && rows.length === sounding.length ? [null] : rows) {
          if (!(await ask(row, null))) for (const id of row === null ? rows : [row]) now.rows.add(id);
          if (!look) left = row === null ? [] : left.filter((one) => one.id !== row);
        }
        if (look && sounding.length) await ask(null, look);
        left = [];
      }
    } catch (error) {
      const { onError, t } = live.current, text = t("场景的声音没有排好：{reason}", { reason: error instanceof Error ? error.message : String(error) });
      onError(text);
      // Every sound that was not dealt says so in its place, where it can be tried again.
      const notes = left.flatMap((row) => soundsOf(row).map((one): DealNote => ({ row: row.id, sound: one.id, code: "NOT_DEALT", text })));
      setFound((old) => ({ ...old, notes: [...old.notes.filter((note) => !left.some((row) => row.id === note.row)), ...notes] }));
    } finally {
      now.busy = false;
      setDealing(false);
      if (now.rows.size || now.look) now.timer = window.setTimeout(() => void work(), REST);
    }
  }, [ask]);
  const later = useCallback((rows: readonly string[], look: Look | null = null) => {
    const now = due.current;
    rows.forEach((id) => now.rows.add(id));
    now.look = look ?? now.look;
    clearTimeout(now.timer);
    now.timer = window.setTimeout(() => void work(), REST);
  }, [work]);
  useEffect(() => () => clearTimeout(due.current.timer), []);

  const timings = useMemo(
    () => new Map([...actors, ...items].filter((row) => soundsOf(row).length).map((row) => [row.id, JSON.stringify([fps, frames, timing(row)])])),
    [actors, items, fps, frames],
  );
  const seen = useRef<{ timings: Map<string, string>; root: string; head: string; count: number } | null>(null);
  const unseen = useRef<Look | null>("opened");
  useEffect(() => {
    if (editingId) return;
    const old = seen.current, last = revisions[revisions.length - 1];
    seen.current = { timings, root: revisions[0].id, head: currentRevision, count: revisions.length };
    const changed = [...timings].filter(([id, now]) => old?.timings.get(id) !== now).map(([id]) => id);
    // Undone, or opened: the clips are already those of that state, only what is missing has to be found.
    const opened = old?.root !== revisions[0].id || (last.id === currentRevision && ARRIVED.includes(last.type));
    if (!changed.length) return;
    if (!opened && revisions.length > old!.count && last.id === currentRevision) later(changed);
    else unseen.current = opened ? "opened" : "undone";
  }, [timings, revisions, currentRevision, editingId, later]);
  useEffect(() => {
    if (!shown || !unseen.current || editingId) return;
    const look = unseen.current;
    unseen.current = null;
    if (timings.size) later([], look);
  }, [shown, timings, editingId, later]);

  /** Deals the sounds of one row again, or of all: after something outside of the scene has changed. */
  const dealAgain = useCallback((row?: string) => later(row === undefined ? [...timings.keys()] : [row]), [later, timings]);
  const eventsOf = useCallback((place: SoundPlace) => found.timeline.filter((event) => placeKey(place) === placeKey(event)), [found.timeline]);
  const notesOf = useCallback((place: SoundPlace) => found.notes.filter((note) => placeKey(note) === placeKey(place)), [found.notes]);

  /* ---------- making ---------- */
  const [making, setMaking] = useState<Record<string, Making>>(() =>
    Object.fromEntries(Object.entries(storedGoals()).map(([run, goal]) => [run, { run, goal, state: "making" }])));
  const forget = useCallback((run: string) => {
    storeGoals(Object.fromEntries(Object.entries(storedGoals()).filter(([id]) => id !== run)));
    setMaking((old) => Object.fromEntries(Object.entries(old).filter(([id]) => id !== run)));
  }, []);

  /** The first frame at which the sound of a goal is heard, or would be. */
  const heardAt = useCallback((goal: Goal): number => {
    const { audioCues, audioClips, actors, items } = live.current.studio;
    if ("cue" in goal) return audioCues.find((one) => one.id === goal.cue)!.startFrame;
    return found.open[placeKey(goal)]?.[0]
      ?? audioClips.find((clip) => clip.by && placeKey(clip.by) === placeKey(goal))?.startFrame
      ?? [...actors, ...items].find((row) => row.id === goal.row)!.startFrame;
  }, [found.open]);
  /** Has a sound made from words and from what is seen at its moment. Where the approval settings stop the run, its takes are listened to
   *  in the sound workshop first. `at`: the frame of a place that was only just made. */
  const make = useCallback(async (goal: Goal, words: string, at?: number): Promise<boolean> => {
    const { view, onError, t } = live.current;
    try {
      const frame = at ?? heardAt(goal), seen = await view(frame);
      if (!seen) throw new Error(t("没有截到场景的画面，请等画面显示出来再试。"));
      const picture = await uploadAgentAttachment(pictureFile(seen, `F${frame}.png`));
      const run = await startStudioRun(await workflowWithoutForm("sfx", "prompt"), { prompt: words.trim(), attachments: toAttachmentPayloads([picture]) });
      const before = Object.entries(storedGoals()).filter(([, one]) => goalKey(one) !== goalKey(goal));
      storeGoals({ ...Object.fromEntries(before), [run.id]: goal });
      setMaking((old) => ({ ...Object.fromEntries(Object.entries(old).filter(([, one]) => goalKey(one.goal) !== goalKey(goal))), [run.id]: { run: run.id, goal, state: "making" } }));
      return true;
    } catch (error) {
      onError(t("声音没有开始做：{reason}", { reason: error instanceof Error ? error.message : String(error) }));
      return false;
    }
  }, [heardAt]);

  /** The kept takes go where they were wanted. */
  const settle = useCallback((goal: Goal, sounds: LibrarySound[]) => {
    const { studio, onNotice, onError, t } = live.current;
    const gone = () => onNotice(t("「{name}」做好了，但它在场景里的位置已经没有了。声音在音效库里。", { name: tcName(sounds[0].name) }));
    if ("cue" in goal) {
      const cue = studio.audioCues.find((one) => one.id === goal.cue);
      if (!cue) return gone();
      if (!studio.fillAudioCue(cue.id, clipOf(sounds[0]))) return onError(t("「{name}」没有放进场景，声音在音效库里。", { name: tcName(sounds[0].name) }));
      return onNotice(sounds.length > 1
        ? t("「{name}」放到了第 {frame} 帧，另外 {n} 条在音效库里。", { name: tcName(sounds[0].name), frame: cue.startFrame, n: sounds.length - 1 })
        : t("「{name}」放到了第 {frame} 帧。", { name: tcName(sounds[0].name), frame: cue.startFrame }));
    }
    const actor = studio.actors.find((row) => row.id === goal.row), row = actor ?? studio.items.find((one) => one.id === goal.row);
    const rule = row?.sounds?.find((one) => one.id === goal.sound);
    if (!row || !rule) return gone();
    const audioIds = [...new Set([...rule.audioIds, ...sounds.map((one) => one.id)])], patch = { sounds: soundsOf(row).map((one) => (one === rule ? { ...rule, audioIds } : one)) };
    const result = actor ? studio.updateActor(row.id, patch) : studio.update(row.id, patch);
    if (!result.ok) return onError(result.error!);
    onNotice(t("「{row}」有声音了：{name}", { row: tcName(row.name), name: tcName(sounds[0].name) }));
  }, []);

  const runs = Object.keys(making).sort().join(" ");
  useEffect(() => {
    if (!runs) return;
    let live_ = true, busy = false;
    const look = async () => {
      if (busy) return;
      busy = true;
      for (const id of runs.split(" ")) {
        try {
          const run = await workflowApi.run(id), goal = storedGoals()[id];
          if (!live_) return;
          // Another window has taken care of it.
          if (!goal) forget(id);
          else if (run.status === "completed") {
            const ids = (run.digest?.audioIds as string[] | undefined) ?? [];
            const { items } = ids.length ? await apiJson<{ items: { id: string }[] }>("/production/sfx/library") : { items: [] };
            if (!live_) return;
            forget(id);
            const { onNotice, onError, t } = live.current;
            let sounds: LibrarySound[];
            try {
              sounds = ids.flatMap((one) => items.filter((item) => item.id === one)).map(readSound);
            } catch (error) {
              onError((error as Error).message);
              continue;
            }
            if (sounds.length) settle(goal, sounds);
            else onNotice(t("「{name}」没有留下声音，场景里的位置还空着。", { name: run.title }));
            window.dispatchEvent(new Event("studio-audio-changed"));
          } else if (run.status === "cancelled") forget(id);
          else {
            const state = run.status === "failed" || run.status === "interrupted" ? "failed" : run.pending > 0 ? "waiting" : "making";
            setMaking((old) => (!old[id] || (old[id].state === state && old[id].error === (run.error ?? undefined)) ? old : { ...old, [id]: { ...old[id], state, error: run.error ?? undefined } }));
          }
        } catch (error) {
          // Deleted. Anything else is asked again.
          if (live_ && (error as { status?: number }).status === 404) forget(id);
        }
      }
      busy = false;
    };
    void look();
    const timer = setInterval(() => void look(), LOOK);
    return () => {
      live_ = false;
      clearInterval(timer);
    };
  }, [runs, forget, settle]);

  const makingOf = useCallback((goal: Goal) => Object.values(making).find((one) => goalKey(one.goal) === goalKey(goal)), [making]);

  /* ---------- what is still missing ---------- */
  const open = useMemo<OpenSound[]>(() => {
    const at = (goal: Goal, frame: number, name: string, request: string): OpenSound => ({ key: `${goalKey(goal)} ${frame}`, goal, frame, name, request, making: makingOf(goal) });
    const ofRows = [...actors, ...items].flatMap((row) => soundsOf(row).filter((one) => !one.audioIds.length).flatMap((one) => {
      const goal = { row: row.id, sound: one.id }, begin = one.when.type === "start" ? [row.startFrame + (one.delay ?? 0)] : [];
      return (found.open[placeKey(goal)] ?? begin).map((frame) => at(goal, frame, one.name ?? row.name, one.request ?? ""));
    }));
    return [...audioCues.map((cue) => at({ cue: cue.id }, cue.startFrame, cue.name, cue.request)), ...ofRows];
  }, [actors, items, audioCues, found.open, makingOf]);

  return { open, dealing, dealAgain, notesOf, eventsOf, make, makingOf, forget };
}

export type SceneSounds = ReturnType<typeof useSceneSounds>;
