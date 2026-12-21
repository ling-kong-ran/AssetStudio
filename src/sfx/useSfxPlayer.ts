import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { apiBytes } from "../coreApi";
import { sceneAudioEngine } from "../audioEngine";
import { useT } from "../i18n";
import { computePcmEnvelope, linearToMeterRatio, toApiRoute, toPlayableUrl, type SfxRecord, type VuTelemetry } from "./model";

const IDLE_VU: VuTelemetry = { l: 0, r: 0, peakL: 0, peakR: 0, clipL: false, clipR: false };

export interface PlaybackFrame {
  progress: number;
  vu: VuTelemetry;
}

/**
 * The values that change every animation frame (play position, meter) live in this small store instead of React
 * state, so only the stage and the desk re-render while a sound plays, not the whole workshop.
 */
export class PlaybackStore {
  private frame: PlaybackFrame = { progress: 0, vu: IDLE_VU };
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

export function usePlayback(store: PlaybackStore): PlaybackFrame {
  return useSyncExternalStore(store.subscribe, store.get, store.get);
}

/**
 * Preview playback of the SFX workshop: decodes clips (cached), plays them through analysers, and reports the
 * play position, the stereo peak/RMS meter and a live 32-band spectrum.
 */
export function useSfxPlayer({ loopEnabled, onError }: { loopEnabled: boolean; onError?: (msg: string) => void }) {
  const t = useT();
  const [isPlaying, setIsPlaying] = useState(false);
  const playback = useRef<PlaybackStore | null>(null);
  if (!playback.current) playback.current = new PlaybackStore();
  const store = playback.current;
  const setPlayProgress = useCallback((progress: number) => store.set({ progress }), [store]);
  const [pcmRev, setPcmRev] = useState(0);

  const audioCtxRef = useRef<AudioContext | null>(null);
  const bufferMapRef = useRef<Map<string, AudioBuffer>>(new Map());
  const pcmEnvelopeMapRef = useRef<Map<string, { max: number[]; rms: number[] }>>(new Map());
  const activeSourceRef = useRef<AudioBufferSourceNode | null>(null);
  const analyserLRef = useRef<AnalyserNode | null>(null);
  const analyserRRef = useRef<AnalyserNode | null>(null);
  const analyserFftRef = useRef<AnalyserNode | null>(null);
  const liveFftRef = useRef<Float32Array | null>(null);
  const vuHoldRef = useRef({ peakL: 0, peakR: 0, holdL: 0, holdR: 0, clipL: 0, clipR: 0 });

  const rafRef = useRef<number>(0);
  const decayRafRef = useRef<number>(0);
  const playStartRef = useRef<number>(0);
  const playOffsetRef = useRef<number>(0);
  const playDurRef = useRef<number>(1);
  const playLoopRef = useRef<boolean>(false);
  const playRequest = useRef(0);

  const stopPlayback = useCallback((resetProgress = true) => {
    playRequest.current++;
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    if (activeSourceRef.current) {
      try {
        activeSourceRef.current.onended = null;
        activeSourceRef.current.stop();
        activeSourceRef.current.disconnect();
      } catch {
        // already stopped
      }
      activeSourceRef.current = null;
    }
    analyserLRef.current = null;
    analyserRRef.current = null;
    analyserFftRef.current = null;
    liveFftRef.current = null;
    setIsPlaying(false);
    if (resetProgress) {
      setPlayProgress(0);
    }

    // Smooth VU meter decay to zero
    if (decayRafRef.current) cancelAnimationFrame(decayRafRef.current);
    const decayStep = () => {
      const prev = store.get().vu;
      const nl = prev.l * 0.78;
      const nr = prev.r * 0.78;
      const npl = Math.max(nl, prev.peakL - 0.035);
      const npr = Math.max(nr, prev.peakR - 0.035);
      if (nl < 0.01 && nr < 0.01 && npl < 0.01 && npr < 0.01) {
        vuHoldRef.current = { peakL: 0, peakR: 0, holdL: 0, holdR: 0, clipL: 0, clipR: 0 };
        decayRafRef.current = 0;
        store.set({ vu: IDLE_VU });
        return;
      }
      decayRafRef.current = requestAnimationFrame(decayStep);
      store.set({ vu: { l: nl, r: nr, peakL: npl, peakR: npr, clipL: false, clipR: false } });
    };
    decayRafRef.current = requestAnimationFrame(decayStep);
  }, [setPlayProgress, store]);

  const ensureAudioCtx = useCallback((): AudioContext | null => {
    if (typeof window === "undefined") return null;
    const Ctor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!Ctor) return null;
    if (!audioCtxRef.current) {
      audioCtxRef.current = new Ctor();
    }
    if (audioCtxRef.current.state === "suspended") {
      void audioCtxRef.current.resume().catch((err) => {
        onError?.(err instanceof Error ? err.message : t("音频解码或加载失败"));
      });
    }
    return audioCtxRef.current;
  }, [onError, t]);

  const loadDecodedBuffer = useCallback(
    async (clip: SfxRecord, reportError = true): Promise<AudioBuffer | null> => {
      const key = clip.id;
      const cached = bufferMapRef.current.get(key);
      if (cached) return cached;
      const ctx = ensureAudioCtx();
      if (!ctx) return null;
      const playableUrl = toPlayableUrl(clip.url, clip.id);
      try {
        const route = toApiRoute(clip.url, clip.id);
        const raw = await apiBytes(route);
        const decoded = await ctx.decodeAudioData(raw.slice(0));
        bufferMapRef.current.set(key, decoded);
        pcmEnvelopeMapRef.current.set(key, computePcmEnvelope(decoded, 240));
        setPcmRev((r) => r + 1);
        return decoded;
      } catch {
        try {
          const fallback = await sceneAudioEngine.loadBuffer(playableUrl);
          if (fallback) {
            bufferMapRef.current.set(key, fallback);
            pcmEnvelopeMapRef.current.set(key, computePcmEnvelope(fallback, 240));
            setPcmRev((r) => r + 1);
            return fallback;
          }
        } catch (fallbackErr) {
          if (reportError) {
            onError?.(fallbackErr instanceof Error ? fallbackErr.message : t("音频解码或加载失败"));
          }
          return null;
        }
        return null;
      }
    },
    [ensureAudioCtx, onError, t],
  );

  const playClip = useCallback(
    async (clip: SfxRecord, startOffsetSec = 0, shouldLoop = loopEnabled) => {
      if (decayRafRef.current) {
        cancelAnimationFrame(decayRafRef.current);
        decayRafRef.current = 0;
      }
      stopPlayback(false);

      const ctx = ensureAudioCtx();
      if (!ctx) return;
      const request = playRequest.current;
      const buf = await loadDecodedBuffer(clip, false);
      if (playRequest.current !== request) return;
      if (!buf) {
        onError?.(t("音频解码或加载失败"));
        return;
      }

      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = shouldLoop;

      const gain = ctx.createGain();
      gain.gain.value = 0.92;

      const anL = ctx.createAnalyser();
      anL.fftSize = 256;
      anL.smoothingTimeConstant = 0.65;

      const anR = ctx.createAnalyser();
      anR.fftSize = 256;
      anR.smoothingTimeConstant = 0.65;

      const anFft = ctx.createAnalyser();
      anFft.fftSize = 2048;
      anFft.smoothingTimeConstant = 0.76;

      src.connect(gain);
      gain.connect(ctx.destination);
      gain.connect(anFft);

      if (buf.numberOfChannels >= 2) {
        const splitter = ctx.createChannelSplitter(2);
        gain.connect(splitter);
        splitter.connect(anL, 0);
        splitter.connect(anR, 1);
      } else {
        gain.connect(anL);
        gain.connect(anR);
      }

      activeSourceRef.current = src;
      analyserLRef.current = anL;
      analyserRRef.current = anR;
      analyserFftRef.current = anFft;
      liveFftRef.current = new Float32Array(32);

      const dur = Math.max(0.05, buf.duration);
      const safeOffset = startOffsetSec >= dur * 0.97 ? 0 : Math.max(0, startOffsetSec);

      playStartRef.current = ctx.currentTime;
      playOffsetRef.current = safeOffset;
      playDurRef.current = dur;
      playLoopRef.current = shouldLoop;
      vuHoldRef.current = { peakL: 0, peakR: 0, holdL: 0, holdR: 0, clipL: 0, clipR: 0 };
      setIsPlaying(true);
      setPlayProgress(safeOffset / dur);

      src.onended = () => {
        if (activeSourceRef.current === src) {
          stopPlayback(true);
        }
      };

      src.start(0, safeOffset);

      const timeBufL = new Float32Array(anL.fftSize);
      const timeBufR = new Float32Array(anR.fftSize);
      const freqBuf = new Uint8Array(anFft.frequencyBinCount);
      const freqEdges = Array.from({ length: 33 }, (_, i) =>
        Math.min(freqBuf.length, Math.round(40 * (18000 / 40) ** (i / 32) * anFft.fftSize / ctx.sampleRate)),
      );

      const tick = () => {
        if (!activeSourceRef.current || !audioCtxRef.current) return;
        const elapsed = audioCtxRef.current.currentTime - playStartRef.current + playOffsetRef.current;
        const pos = playLoopRef.current ? elapsed % playDurRef.current : Math.min(playDurRef.current, elapsed);
        const pct = Math.max(0, Math.min(1, pos / playDurRef.current));
        setPlayProgress(pct);

        // Stereo L/R RMS & peak from the analysers
        let lvlL = 0;
        let lvlR = 0;
        let peakSampleL = 0;
        let peakSampleR = 0;

        if (analyserLRef.current && analyserRRef.current) {
          analyserLRef.current.getFloatTimeDomainData(timeBufL);
          analyserRRef.current.getFloatTimeDomainData(timeBufR);
          let sumL = 0;
          let sumR = 0;
          for (let i = 0; i < timeBufL.length; i++) {
            const aL = Math.abs(timeBufL[i]);
            const aR = Math.abs(timeBufR[i]);
            sumL += aL * aL;
            sumR += aR * aR;
            if (aL > peakSampleL) peakSampleL = aL;
            if (aR > peakSampleR) peakSampleR = aR;
          }
          const rmsL = Math.sqrt(sumL / timeBufL.length);
          const rmsR = Math.sqrt(sumR / timeBufR.length);
          lvlL = linearToMeterRatio(Math.max(rmsL * 1.45, peakSampleL * 0.85));
          lvlR = linearToMeterRatio(Math.max(rmsR * 1.45, peakSampleR * 0.85));
        }

        // Peak hold & clip lights
        const hold = vuHoldRef.current;
        if (lvlL >= hold.peakL) {
          hold.peakL = lvlL;
          hold.holdL = 22;
        } else if (hold.holdL > 0) {
          hold.holdL--;
        } else {
          hold.peakL = Math.max(lvlL, hold.peakL - 0.018);
        }

        if (lvlR >= hold.peakR) {
          hold.peakR = lvlR;
          hold.holdR = 22;
        } else if (hold.holdR > 0) {
          hold.holdR--;
        } else {
          hold.peakR = Math.max(lvlR, hold.peakR - 0.018);
        }

        if (peakSampleL >= 0.999) hold.clipL = 28;
        else if (hold.clipL > 0) hold.clipL--;
        if (peakSampleR >= 0.999) hold.clipR = 28;
        else if (hold.clipR > 0) hold.clipR--;

        store.set({ vu: {
          l: lvlL,
          r: lvlR,
          peakL: hold.peakL,
          peakR: hold.peakR,
          clipL: hold.clipL > 0,
          clipR: hold.clipR > 0,
        } });

        // Live 32-band FFT
        if (analyserFftRef.current && liveFftRef.current) {
          analyserFftRef.current.getByteFrequencyData(freqBuf);
          for (let b = 0; b < 32; b++) {
            const start = Math.min(freqBuf.length - 1, freqEdges[b]);
            const end = Math.max(start + 1, freqEdges[b + 1]);
            let sum = 0;
            for (let i = start; i < end; i++) sum += freqBuf[i] ** 2;
            liveFftRef.current[b] = Math.sqrt(sum / (end - start)) / 255;
          }
        }

        if (playLoopRef.current || pct < 1) {
          rafRef.current = requestAnimationFrame(tick);
        }
      };

      rafRef.current = requestAnimationFrame(tick);
    },
    [ensureAudioCtx, loadDecodedBuffer, loopEnabled, onError, setPlayProgress, stopPlayback, store, t],
  );

  // Toggling the loop during playback updates the running source.
  useEffect(() => {
    playLoopRef.current = loopEnabled;
    if (activeSourceRef.current) {
      activeSourceRef.current.loop = loopEnabled;
    }
  }, [loopEnabled]);

  const cancelDecay = useCallback(() => {
    if (decayRafRef.current) cancelAnimationFrame(decayRafRef.current);
  }, []);

  return {
    isPlaying,
    playback: store,
    pcmRev,
    liveFftRef,
    bufferMapRef,
    pcmEnvelopeMapRef,
    stopPlayback,
    playClip,
    loadDecodedBuffer,
    cancelDecay,
  };
}

export type SfxPlayer = ReturnType<typeof useSfxPlayer>;
