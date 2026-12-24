import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { apiJson, errorPayload, post } from "../coreApi";
import { projectDraftKey } from "../projects";
import type { Clips, Rendered, SoundCategory, SoundDesign } from "./model";

/** The sound on the desk: a design with everything that is needed to render and to save it. */
export interface Sound {
  name: string;
  category: SoundCategory;
  prompt: string;
  design: SoundDesign;
  clips: Clips;
  seed: number;
  take: number;
  /** The entry of the library it was opened from, or the finished sound. */
  entry: string | null;
  preset: string | null;
}
export interface Refused { text: string; places: Record<string, string> }
interface Made extends Rendered { key: string }
interface Desk { sound: Sound; opened: Sound }

const WAIT = 250; // ms after the last change before it is rendered
const STEPS = 60; // that can be undone
const draftKey = () => projectDraftKey("sfx:desk");

const usedClips = (design: SoundDesign, clips: Clips): Clips => {
  const used = new Set(design.layers.map((layer) => layer.source.clip));
  return Object.fromEntries(Object.entries(clips).filter(([name]) => used.has(name)));
};
const requestOf = (sound: Sound, design = sound.design) => ({ design, clips: usedClips(design, sound.clips), seed: sound.seed, take: sound.take });
const keyOf = (sound: Sound) => JSON.stringify(requestOf(sound));

function kept(): Desk | null {
  try {
    return JSON.parse(sessionStorage.getItem(draftKey()) ?? "null") as Desk | null;
  } catch {
    return null; // An unreadable draft of this window is as good as none.
  }
}

/** The sound that is worked on. Every change is rendered by the daemon a moment later and nothing is stored: `made` is what
 * can be heard, which is not the design as it stands while `stale`. */
export function useSound() {
  const [desk, setDesk] = useState<Desk | null>(kept);
  const [past, setPast] = useState<Sound[]>([]);
  const [future, setFuture] = useState<Sound[]>([]);
  const [muted, setMuted] = useState<string[]>([]);
  const [solo, setSolo] = useState<string[]>([]);
  const [made, setMade] = useState<Made | null>(null);
  const [first, setFirst] = useState<Made | null>(null);
  const [refused, setRefused] = useState<(Refused & { key: string }) | null>(null);
  const [busy, setBusy] = useState(false);
  const sound = desk?.sound ?? null;

  useEffect(() => {
    try {
      if (desk) sessionStorage.setItem(draftKey(), JSON.stringify(desk));
      else sessionStorage.removeItem(draftKey());
    } catch { /* The draft only spares work when the window is reloaded. */ }
  }, [desk]);

  /** Layers that sound now. */
  const active = useMemo(() => {
    const layers = sound?.design.layers ?? [], alone = layers.filter((layer) => solo.includes(layer.name));
    return (alone.length ? alone : layers.filter((layer) => !muted.includes(layer.name))).map((layer) => layer.name);
  }, [muted, solo, sound]);
  const whole = !!sound && active.length === sound.design.layers.length;
  const wanted = useMemo(() => {
    if (!sound || !active.length) return null;
    return whole ? keyOf(sound) : JSON.stringify(requestOf(sound, { ...sound.design, layers: sound.design.layers.filter((layer) => active.includes(layer.name)) }));
  }, [active, sound, whole]);
  const openedKey = useMemo(() => desk && keyOf(desk.opened), [desk]);
  // Another take of the same sound is no change to it.
  const changed = !!desk && keyOf({ ...desk.sound, take: desk.opened.take }) !== openedKey;

  const latest = useRef(wanted);
  latest.current = wanted;
  const running = useRef(false), alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => { alive.current = false; };
  }, []);
  // One at a time: what was changed meanwhile comes next, what lies between is never rendered.
  const render = useCallback(async () => {
    if (running.current) return;
    running.current = true;
    setBusy(true);
    while (alive.current && latest.current) {
      const key: string = latest.current;
      try {
        const got = await apiJson<Rendered>("/production/sfx/render", { method: "POST", body: key });
        if (latest.current === key) {
          setMade({ ...got, key });
          setRefused(null);
        }
      } catch (e) {
        if (latest.current === key) {
          const places = (errorPayload(e)?.problems ?? []) as { path: string; message: string }[];
          setRefused({ key, text: e instanceof Error ? e.message : String(e), places: Object.fromEntries(places.map((one) => [one.path, one.message])) });
        }
      }
      if (latest.current === key) break;
    }
    running.current = false;
    if (alive.current) setBusy(false);
  }, []);
  useEffect(() => {
    if (!wanted || made?.key === wanted || refused?.key === wanted) return;
    const timer = setTimeout(() => void render(), WAIT);
    return () => clearTimeout(timer);
  }, [made, refused, render, wanted]);
  useEffect(() => {
    if (made && made.key === openedKey) setFirst(made);
  }, [made, openedKey]);

  const put = useCallback((next: Sound) => setDesk((cur) => cur && { ...cur, sound: next }), []);
  const change = useCallback((next: Sound) => {
    if (!sound) return;
    setPast((all) => [...all.slice(1 - STEPS), sound]);
    setFuture([]);
    put(next);
  }, [put, sound]);

  return {
    sound,
    /** As it was when it was opened: to compare with, and to go back to. */
    before: first?.key === openedKey ? first : null,
    changed,
    /** The entry of the library that sounds exactly like this, if there is one. */
    entry: desk && !changed && desk.sound.take === desk.opened.take ? desk.sound.entry : null,
    made,
    /** What can be heard is not the design as it stands. */
    stale: !!wanted && made?.key !== wanted,
    /** Every layer sounds. */
    whole,
    active, muted, solo,
    busy,
    refused: refused && refused.key === wanted ? refused : null,
    open(next: Sound) {
      setDesk({ sound: next, opened: next });
      setPast([]);
      setFuture([]);
      setMuted([]);
      setSolo([]);
      setMade(null);
      setRefused(null);
    },
    close() { setDesk(null); setPast([]); setFuture([]); setMade(null); setRefused(null); },
    /** The sound as it stands is this entry now. Its recordings are the copies that were kept with it (`clips`) from here on, and in
     * what can be undone too: the entries of the library they came from may be deleted. */
    stored(entry: string, name: string, category: SoundCategory, take: number, clips: Clips) {
      if (!sound) return;
      const now = (one: Sound): Sound => ({
        ...one,
        clips: Object.fromEntries(Object.entries(one.clips).map(([clip, source]) => [clip, clips[clip] && JSON.stringify(source) === JSON.stringify(sound.clips[clip]) ? clips[clip] : source])),
      });
      const next = { ...now(sound), entry, preset: null, name, category, take };
      setDesk({ sound: next, opened: next });
      setPast(past.map(now));
      setFuture(future.map(now));
      // It sounds as before, so what was rendered still holds.
      setMade((cur) => cur && (cur.key === keyOf(sound) ? { ...cur, key: keyOf(now(sound)) } : cur));
    },
    named: (name: string) => setDesk((cur) => cur && { sound: { ...cur.sound, name }, opened: { ...cur.opened, name } }),
    edit: (design: SoundDesign, clips?: Clips) => sound && change({ ...sound, design, clips: clips ?? sound.clips }),
    pick: (take: number) => sound && put({ ...sound, take }),
    reseed: (seed: number) => sound && change({ ...sound, seed }),
    undo: past.length ? () => { setPast(past.slice(0, -1)); setFuture([sound!, ...future]); put(past[past.length - 1]); } : null,
    redo: future.length ? () => { setFuture(future.slice(1)); setPast([...past, sound!]); put(future[0]); } : null,
    revert: () => desk && change(desk.opened),
    mute: (name: string) => setMuted((all) => (all.includes(name) ? all.filter((one) => one !== name) : [...all, name])),
    alone: (name: string) => setSolo((all) => (all.includes(name) ? all.filter((one) => one !== name) : [...all, name])),
    unmute: () => { setMuted([]); setSolo([]); },
    retry: () => { setRefused(null); void render(); },
    request: () => sound && requestOf(sound),
  };
}
export type SoundDesk = ReturnType<typeof useSound>;
export const saveBody = (sound: Sound, name: string, category: SoundCategory, takes: number[]) =>
  post({ ...requestOf(sound), take: undefined, name, category, prompt: sound.prompt, takes });
