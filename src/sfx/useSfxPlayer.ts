import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { apiBytes } from "../coreApi";
import { useT } from "../i18n";
import { envelopeOf, linearToMeterRatio, type Envelope, type VuTelemetry } from "./model";

const IDLE: VuTelemetry = { l: 0, r: 0, peakL: 0, peakR: 0, clipL: false, clipR: false };
export const BANDS = 32;
export const LOWEST = 40, HIGHEST = 18000; // Hz of the spectrum
const KEPT = 8; // decoded sounds; one of 30 s takes about 12 MB

/** Something that can be played: a file of the daemon or a WAV that came as data. */
export interface Playable { key: string; route?: string; data?: string; sha256?: string }
export interface Audition extends Playable { gain: number; distance?: number }

export interface PlaybackFrame { progress: number; vu: VuTelemetry }
/** What changes with every picture (play position, meter) lives here instead of in React's state, so only the stage and the
 * desk follow a sound that plays. */
export class PlaybackStore {
  private frame: PlaybackFrame = { progress: 0, vu: IDLE };
  private listeners = new Set<() => void>();
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  };
  get = () => this.frame;
  set(patch: Partial<PlaybackFrame>) {
    this.frame = { ...this.frame, ...patch };
    this.listeners.forEach((fn) => fn());
  }
}
export const usePlayback = (store: PlaybackStore) => useSyncExternalStore(store.subscribe, store.get, store.get);

function bytesOf(dataUrl: string): ArrayBuffer {
  const raw = atob(dataUrl.slice(dataUrl.indexOf(",") + 1)), bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return bytes.buffer;
}

interface Voice { source: AudioBufferSourceNode; left: AnalyserNode; right: AnalyserNode; spectrum: AnalyserNode; from: number; at: number; seconds: number }

/** Plays the sounds of the workshop, and measures them while they play: position, both meters and the spectrum. */
export function useSfxPlayer({ loop, onError }: { loop: boolean; onError?: (message: string) => void }) {
  const t = useT();
  const [playing, setPlaying] = useState<string | null>(null);
  const [envelopes, setEnvelopes] = useState<Record<string, Envelope>>({});
  const store = useRef<PlaybackStore>(null!);
  store.current ??= new PlaybackStore();
  const context = useRef<AudioContext | null>(null);
  const buffers = useRef(new Map<string, AudioBuffer>());
  const voice = useRef<Voice | null>(null);
  const spectrum = useRef<Float32Array | null>(null);
  const frame = useRef(0), asked = useRef(0), looping = useRef(loop);

  const load = useCallback(async (what: Playable): Promise<AudioBuffer> => {
    const known = buffers.current.get(what.key);
    if (known) return known;
    context.current ??= new AudioContext();
    const bytes = what.data ? bytesOf(what.data) : await apiBytes(what.route!);
    if (what.sha256) {
      const digest = await crypto.subtle.digest("SHA-256", bytes);
      const actual = Array.from(new Uint8Array(digest), (n) => n.toString(16).padStart(2, "0")).join("");
      if (actual !== what.sha256) throw new Error("SHA-256");
    }
    const buffer = await context.current.decodeAudioData(bytes);
    buffers.current.set(what.key, buffer);
    const old = [...buffers.current.keys()].slice(0, -KEPT);
    old.forEach((key) => buffers.current.delete(key));
    setEnvelopes((all) => ({ ...Object.fromEntries(Object.entries(all).filter(([key]) => !old.includes(key))), [what.key]: envelopeOf(buffer, 480) }));
    return buffer;
  }, []);

  /** Lets the meters sink to the bottom. */
  const sink = useCallback(() => {
    cancelAnimationFrame(frame.current);
    const step = () => {
      const { l, r, peakL, peakR } = store.current.get().vu;
      const next = { l: l * 0.78, r: r * 0.78, peakL: Math.max(l * 0.78, peakL - 0.035), peakR: Math.max(r * 0.78, peakR - 0.035), clipL: false, clipR: false };
      const still = next.peakL < 0.01 && next.peakR < 0.01;
      store.current.set({ vu: still ? IDLE : next });
      if (!still) frame.current = requestAnimationFrame(step);
    };
    frame.current = requestAnimationFrame(step);
  }, []);

  const batch = useRef<AudioBufferSourceNode[]>([]);
  const silence = useCallback(() => {
    for (const source of batch.current) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    batch.current = [];
    const now = voice.current;
    voice.current = null;
    spectrum.current = null;
    if (!now) return;
    now.source.onended = null;
    now.source.stop();
    now.source.disconnect();
  }, []);
  const stop = useCallback(() => {
    asked.current++;
    silence();
    setPlaying(null);
    store.current.set({ progress: 0 });
    sink();
  }, [silence, sink]);

  const follow = useCallback(() => {
    const time = [new Float32Array(256), new Float32Array(256)], tones = new Uint8Array(1024), hold = [0, 0], clip = [0, 0], peak = [0, 0];
    const rate = context.current!.sampleRate;
    const edges = Array.from({ length: BANDS + 1 }, (_, i) => Math.min(1023, Math.round((LOWEST * (HIGHEST / LOWEST) ** (i / BANDS) * 2048) / rate)));
    const step = () => {
      const now = voice.current;
      if (!now) return;
      const passed = context.current!.currentTime - now.at + now.from;
      const progress = Math.min(1, (now.source.loop ? passed % now.seconds : passed) / now.seconds);
      const level = [now.left, now.right].map((side, i) => {
        side.getFloatTimeDomainData(time[i]);
        let most = 0, sum = 0;
        for (const sample of time[i]) {
          most = Math.max(most, Math.abs(sample));
          sum += sample * sample;
        }
        const shown = linearToMeterRatio(Math.max(Math.sqrt(sum / 256) * 1.45, most * 0.85));
        if (shown >= peak[i]) { peak[i] = shown; hold[i] = 22; } else if (hold[i] > 0) hold[i]--; else peak[i] = Math.max(shown, peak[i] - 0.018);
        clip[i] = most >= 0.999 ? 28 : Math.max(0, clip[i] - 1);
        return shown;
      });
      now.spectrum.getByteFrequencyData(tones);
      spectrum.current = Float32Array.from({ length: BANDS }, (_, b) => {
        const from = edges[b], to = Math.max(from + 1, edges[b + 1]);
        let sum = 0;
        for (let i = from; i < to; i++) sum += tones[i] ** 2;
        return Math.sqrt(sum / (to - from)) / 255;
      });
      store.current.set({ progress, vu: { l: level[0], r: level[1], peakL: peak[0], peakR: peak[1], clipL: clip[0] > 0, clipR: clip[1] > 0 } });
      frame.current = requestAnimationFrame(step);
    };
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(step);
  }, []);

  /** `from`: seconds to begin at. A sound that is asked for later wins. */
  const play = useCallback(async (what: Playable, from = 0) => {
    const mine = ++asked.current;
    try {
      const buffer = await load(what);
      if (asked.current !== mine) return;
      const audio = context.current!;
      // Before anything on the page was clicked, the browser holds sound back; it goes on with the next click.
      if (audio.state === "suspended") await audio.resume();
      if (asked.current !== mine) return;
      silence();
      const source = audio.createBufferSource(), split = audio.createChannelSplitter(2);
      source.buffer = buffer;
      source.loop = looping.current;
      const [left, right, whole] = [256, 256, 2048].map((size) => {
        const analyser = audio.createAnalyser();
        analyser.fftSize = size;
        analyser.smoothingTimeConstant = size > 256 ? 0.76 : 0.65;
        return analyser;
      });
      source.connect(audio.destination);
      source.connect(whole);
      source.connect(split);
      split.connect(left, 0);
      split.connect(right, buffer.numberOfChannels > 1 ? 1 : 0);
      const start = from < buffer.duration * 0.97 ? Math.max(0, from) : 0;
      voice.current = { source, left, right, spectrum: whole, from: start, at: audio.currentTime, seconds: buffer.duration };
      source.onended = stop;
      source.start(0, start);
      setPlaying(what.key);
      follow();
    } catch (e) {
      if (asked.current === mine) stop();
      onError?.(t("播放不了这个声音：{reason}", { reason: e instanceof Error ? e.message : String(e) }));
    }
  }, [follow, load, onError, silence, stop, t]);

  /** Review-only playback. A single sample clock schedules the entire comparison, including overlapping starts.
   *  A null interval plays consecutive full files. Zero starts them together. Nothing changes the original buffers. */
  const audition = useCallback(async (entries: Audition[], interval: number | null, from = 0) => {
    stop();
    const mine = ++asked.current;
    setPlaying(entries[0].key);
    try {
      const loaded: AudioBuffer[] = [];
      for (const entry of entries) {
        loaded.push(await load(entry));
        if (mine !== asked.current) return;
      }
      const audio = context.current!;
      await audio.resume();
      if (mine !== asked.current) return;
      let cursor = audio.currentTime;
      const schedule = loaded.map((buffer) => {
        const start = cursor;
        cursor += interval ?? buffer.duration;
        return { start, end: start + buffer.duration - from };
      });
      // Leave headroom for the greatest number of simultaneously active sources.
      let overlap = 1;
      const ends = schedule.map((one) => one.end).sort((a, b) => a - b);
      let done = 0;
      schedule.forEach(({ start }, i) => {
        while (ends[done] <= start) done++;
        overlap = Math.max(overlap, i + 1 - done);
      });
      let remaining = entries.length;
      const sources = loaded.map((buffer, i) => {
        const source = audio.createBufferSource(), gain = audio.createGain(), entry = entries[i];
        source.buffer = buffer;
        gain.gain.value = entry.gain / overlap;
        source.connect(gain);
        if (entry.distance !== undefined) {
          const spatial = new PannerNode(audio, { positionZ: -entry.distance, distanceModel: "inverse", refDistance: 1 });
          gain.connect(spatial).connect(audio.destination);
        } else gain.connect(audio.destination);
        source.onended = () => { if (!--remaining && mine === asked.current) stop(); };
        return source;
      });
      batch.current = sources;
      sources.forEach((source, i) => source.start(schedule[i].start, from));
      const follow = () => {
        if (mine !== asked.current) return;
        let i = schedule.length - 1;
        while (i >= 0 && (schedule[i].start > audio.currentTime || audio.currentTime >= schedule[i].end)) i--;
        if (i >= 0) {
          setPlaying(entries[i].key);
          store.current.set({ progress: (audio.currentTime - schedule[i].start + from) / loaded[i].duration });
        }
        frame.current = requestAnimationFrame(follow);
      };
      follow();
    } catch (error) {
      if (mine !== asked.current) return;
      stop();
      onError?.(t("播放不了这个声音：{reason}", { reason: error instanceof Error ? error.message : String(error) }));
    }
  }, [load, onError, stop, t]);

  useEffect(() => {
    looping.current = loop;
    if (voice.current) voice.current.source.loop = loop;
  }, [loop]);
  useEffect(() => () => {
    asked.current++;
    cancelAnimationFrame(frame.current);
    silence();
    void context.current?.close();
    context.current = null;
  }, [silence]);

  return { playing, play, stop, load, audition, envelopes, spectrum, playback: store.current };
}
