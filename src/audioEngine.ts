/** Synchronized Web Audio timeline playback and instant SFX audition engine. */
import { FPS } from "./sceneLimits";
import type { SceneAudioClip } from "./types";

class SceneAudioEngine {
  private ctx: AudioContext | null = null;
  private bufferCache = new Map<string, AudioBuffer>();
  private loading = new Map<string, Promise<AudioBuffer | null>>();
  private activeSources = new Set<AudioBufferSourceNode>();
  private auditionSource: AudioBufferSourceNode | null = null;

  private ensureContext(): AudioContext | null {
    if (typeof window === "undefined") return null;
    const Ctor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;
    if (!Ctor) return null;
    if (!this.ctx) {
      this.ctx = new Ctor();
    }
    return this.ctx;
  }

  async loadBuffer(url: string): Promise<AudioBuffer | null> {
    const cached = this.bufferCache.get(url);
    if (cached) return cached;
    const inflight = this.loading.get(url);
    if (inflight) return inflight;
    const ctx = this.ensureContext();
    if (!ctx) return null;
    const promise = (async () => {
      try {
        const headers: Record<string, string> = {};
        if (url.startsWith("/__studio/api/")) {
          headers["X-Studio-Client"] = "workspace";
        }
        const res = await fetch(url, { headers });
        if (!res.ok) throw new Error(`Audio request failed (${res.status})`);
        const raw = await res.arrayBuffer();
        const decoded = await ctx.decodeAudioData(raw.slice(0));
        this.bufferCache.set(url, decoded);
        return decoded;
      } finally {
        this.loading.delete(url);
      }
    })();
    this.loading.set(url, promise);
    return promise;
  }

  stopTimeline(): void {
    for (const src of this.activeSources) {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // already ended
      }
    }
    this.activeSources.clear();
  }

  async audition(url: string, volume = 0.85): Promise<void> {
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (this.auditionSource) {
      try {
        this.auditionSource.stop();
        this.auditionSource.disconnect();
      } catch {
        // ignore
      }
      this.auditionSource = null;
    }
    const buf = await this.loadBuffer(url);
    if (!buf) return;
    const src = ctx.createBufferSource();
    src.buffer = buf;
    const gain = ctx.createGain();
    gain.gain.value = Math.max(0, Math.min(1.5, volume));
    src.connect(gain);
    gain.connect(ctx.destination);
    src.onended = () => {
      if (this.auditionSource === src) this.auditionSource = null;
    };
    this.auditionSource = src;
    src.start(0);
  }

  scheduleFromFrame(frame: number, clips: SceneAudioClip[], onError?: (err: Error) => void): void {
    this.stopTimeline();
    const ctx = this.ensureContext();
    if (!ctx || !clips.length) return;
    if (ctx.state === "suspended") {
      void ctx.resume().catch((err) => onError?.(err instanceof Error ? err : new Error(String(err))));
    }
    const playheadSec = frame / FPS;
    const anchorTime = ctx.currentTime + 0.015;

    for (const clip of clips) {
      if (clip.muted || clip.volume <= 0.001) continue;
      const startSec = clip.startFrame / FPS;
      const endSec = startSec + Math.max(0.1, clip.durationSec);
      if (endSec <= playheadSec) continue;

      void this.loadBuffer(clip.url).then((buf) => {
        if (!buf || !this.ctx) return;
        const elapsedSinceAnchor = Math.max(0, this.ctx.currentTime - anchorTime);
        const nowPlayhead = playheadSec + elapsedSinceAnchor;
        const src = this.ctx.createBufferSource();
        src.buffer = buf;
        const gain = this.ctx.createGain();
        gain.gain.value = Math.max(0, Math.min(1.5, clip.volume));
        src.connect(gain);
        gain.connect(this.ctx.destination);
        src.onended = () => {
          this.activeSources.delete(src);
        };
        this.activeSources.add(src);
        if (startSec >= nowPlayhead) {
          const delay = startSec - nowPlayhead;
          src.start(this.ctx.currentTime + delay, 0);
        } else {
          const offset = nowPlayhead - startSec;
          if (offset < buf.duration - 0.02) {
            src.start(this.ctx.currentTime, offset);
          } else {
            this.activeSources.delete(src);
          }
        }
      }).catch((err) => {
        onError?.(err instanceof Error ? err : new Error(String(err)));
      });
    }
  }
}

export const sceneAudioEngine = new SceneAudioEngine();
