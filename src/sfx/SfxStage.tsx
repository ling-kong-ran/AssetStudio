import { WorkflowSlot } from "../workflow/WorkflowLayer";
import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type MutableRefObject, type ReactNode } from "react";
import { AudioWaveform, Download, Import, Play, Repeat, Send, Square } from "lucide-react";
import { formatFixed, useT } from "../i18n";
import { VU_SEGMENTS, formatTimecode, tokenOf, type LayerTone, type SfxRecord, type VuTelemetry } from "./model";
import { usePlayback, type PlaybackStore } from "./useSfxPlayer";

/** Horizontal insets of the waveform and spectrum plots; click-to-seek uses the same numbers. */
export const PLOT_PAD_L = 40;
export const PLOT_PAD_R = 12;

function useElementSize<T extends HTMLElement>(fallback: { w: number; h: number }) {
  const ref = useRef<T | null>(null);
  const [size, setSize] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 40 && rect.height > 20) setSize({ w: Math.round(rect.width), h: Math.round(rect.height) });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, size] as const;
}

/** Prepare a canvas for the device pixel ratio and return its 2D context, already scaled. */
function prepare(canvas: HTMLCanvasElement, w: number, h: number) {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return ctx;
}

const MONO = "11px 'IBM Plex Mono', ui-monospace, monospace";

/**
 * Stage plate of the SFX workshop (SPEC §3): the sound is the subject. Header 40 with the clip name, its meta and
 * the secondary actions; a 36 px transport row; then the picture: the waveform large, the measured spectrum under
 * it and a stereo peak meter at the side. Colours come from the stage and content tokens only.
 */
export default function SfxStage({
  clip,
  title,
  meta,
  loopEnabled,
  onToggleLoop,
  busy,
  busyText,
  isPlaying,
  playback,
  onPlayToggle,
  durationSec,
  layerMarks,
  totalDurationMs,
  pcm,
  pcmRev,
  themeRev,
  liveFftRef,
  onSeek,
  onWaveMenu,
  onExportWav,
  onSendToScene,
  empty,
}: {
  clip: SfxRecord | null;
  title: string;
  meta?: ReactNode;
  loopEnabled: boolean;
  onToggleLoop: () => void;
  busy: boolean;
  busyText: string;
  isPlaying: boolean;
  playback: PlaybackStore;
  onPlayToggle: () => void;
  durationSec: number;
  layerMarks: ReadonlyArray<{ ms: number; tone: LayerTone }>;
  totalDurationMs: number;
  pcm?: { max: number[]; rms: number[] };
  pcmRev: number;
  themeRev: number;
  liveFftRef: MutableRefObject<Float32Array | null>;
  onSeek: (ratio: number) => void;
  onWaveMenu: (e: ReactMouseEvent, ratio: number) => void;
  onExportWav: () => void;
  onSendToScene: () => void;
  empty: ReactNode;
}) {
  const t = useT();
  const { progress: playProgress, vu } = usePlayback(playback);
  const [waveRef, waveSize] = useElementSize<HTMLDivElement>({ w: 680, h: 240 });
  const [specRef, specSize] = useElementSize<HTMLDivElement>({ w: 680, h: 80 });
  const waveCanvas = useRef<HTMLCanvasElement | null>(null);
  const litCanvas = useRef<HTMLCanvasElement | null>(null);
  const specCanvas = useRef<HTMLCanvasElement | null>(null);
  const activeDurationSec = clip?.durationSec ?? durationSec;
  const showPlayhead = isPlaying || playProgress > 0;

  // Waveform: time ruler, dBFS grid, layer start marks, mirrored peak + RMS envelope, playhead.
  useEffect(() => {
    const canvas = waveCanvas.current;
    if (!canvas) return;
    const { w, h } = waveSize;
    const first = prepare(canvas, w, h);
    if (!first) return;
    let ctx: CanvasRenderingContext2D = first;
    const grid = tokenOf(canvas, "--stage-grid");
    const gridAxis = tokenOf(canvas, "--stage-grid-axis");
    const textDim = tokenOf(canvas, "--stage-text-dim");
    const wave = tokenOf(canvas, "--track-sfx");

    const rulerH = 22;
    const wfTop = rulerH + 8;
    const wfBottom = h - 10;
    const wfH = Math.max(40, wfBottom - wfTop);
    const wfMid = wfTop + wfH / 2;
    const maxAmp = wfH * 0.46;
    const usableW = Math.max(40, w - PLOT_PAD_L - PLOT_PAD_R);

    // time ruler: ticks on real boundaries, labels in mono
    const durSec = Math.max(0.1, activeDurationSec);
    const stepSec = durSec <= 0.6 ? 0.1 : durSec <= 1.5 ? 0.25 : durSec <= 3.5 ? 0.5 : 1.0;
    const subSteps = 4;
    ctx.font = MONO;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    for (let s = 0; s <= durSec + 0.0001; s += stepSec / subSteps) {
      const ratio = s / durSec;
      if (ratio > 1.001) break;
      const x = Math.round(PLOT_PAD_L + ratio * usableW) + 0.5;
      const isMajor = Math.abs(s / stepSec - Math.round(s / stepSec)) < 0.02;
      ctx.strokeStyle = isMajor ? gridAxis : grid;
      ctx.beginPath();
      ctx.moveTo(x, isMajor ? rulerH - 9 : rulerH - 4);
      ctx.lineTo(x, rulerH);
      ctx.stroke();
      if (isMajor) {
        ctx.strokeStyle = grid;
        ctx.beginPath();
        ctx.moveTo(x, rulerH + 1);
        ctx.lineTo(x, h);
        ctx.stroke();
        const label = `${formatFixed(s, 2)} s`;
        if (x + ctx.measureText(label).width + 4 < w - PLOT_PAD_R) {
          ctx.fillStyle = textDim;
          ctx.fillText(label, x + 4, rulerH / 2);
        }
      }
    }

    // dBFS grid
    const dbLevels: ReadonlyArray<{ amp: number; label: string }> = [
      { amp: 1.0, label: "0 dB" },
      { amp: 0.5, label: "−6" },
      { amp: 0.16, label: "−18" },
      { amp: 0, label: "−∞" },
    ];
    for (const lvl of dbLevels) {
      const ys = lvl.amp === 0 ? [wfMid] : [wfMid - lvl.amp * maxAmp, wfMid + lvl.amp * maxAmp];
      ctx.strokeStyle = lvl.amp === 0 ? gridAxis : grid;
      ctx.setLineDash(lvl.amp === 0 ? [] : [3, 4]);
      for (const y of ys) {
        const py = Math.round(y) + 0.5;
        ctx.beginPath();
        ctx.moveTo(PLOT_PAD_L, py);
        ctx.lineTo(w - PLOT_PAD_R, py);
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.fillStyle = textDim;
      ctx.fillText(lvl.label, 6, ys[0]);
    }

    // layer start marks in the layers' identity colours
    layerMarks.forEach((m) => {
      const ratio = Math.max(0, Math.min(0.98, m.ms / totalDurationMs));
      const mx = Math.round(PLOT_PAD_L + ratio * usableW) + 0.5;
      const color = tokenOf(canvas, `--track-${m.tone}`);
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.55;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(mx, wfTop - 4);
      ctx.lineTo(mx, wfBottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(mx, wfTop - 4, 3, 0, Math.PI * 2);
      ctx.fill();
    });

    // envelope: decoded PCM when available, else the clip's stored peaks
    let peakPts: number[];
    let rmsPts: number[];
    if (pcm && pcm.max.length > 10) {
      peakPts = pcm.max;
      rmsPts = pcm.rms;
    } else {
      peakPts = clip?.waveform?.length ? clip.waveform : [0, 0];
      rmsPts = peakPts.map(() => 0);
    }
    const n = peakPts.length;
    const outline = (pts: number[], sign: 1 | -1) => {
      for (let i = 0; i < n; i++) {
        const x = PLOT_PAD_L + (i / (n - 1)) * usableW;
        const y = wfMid - sign * pts[i] * maxAmp;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
    };
    const body = (pts: number[]) => {
      ctx.beginPath();
      outline(pts, 1);
      for (let i = n - 1; i >= 0; i--) {
        ctx.lineTo(PLOT_PAD_L + (i / (n - 1)) * usableW, wfMid + pts[i] * maxAmp);
      }
      ctx.closePath();
      ctx.fill();
    };
    const pass = (strength: number) => {
      ctx.save();
      ctx.fillStyle = wave;
      ctx.globalAlpha = 0.26 * strength;
      body(peakPts);
      ctx.globalAlpha = 0.5 * strength;
      body(rmsPts);
      ctx.globalAlpha = Math.min(1, 0.8 * strength);
      ctx.strokeStyle = wave;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      outline(peakPts, 1);
      ctx.stroke();
      ctx.beginPath();
      outline(peakPts, -1);
      ctx.stroke();
      ctx.restore();
    };
    pass(showPlayhead ? 0.75 : 1);

    // The played part is a second, brighter copy of the envelope, revealed by a clip-path that follows the
    // playhead; the canvases are not redrawn while the sound plays.
    const lit = litCanvas.current;
    const litCtx = lit && prepare(lit, w, h);
    if (litCtx && showPlayhead) {
      const base = ctx;
      ctx = litCtx;
      pass(1.25);
      ctx = base;
    }
  }, [activeDurationSec, clip, layerMarks, pcm, pcmRev, showPlayhead, themeRev, totalDurationMs, waveSize]);

  // Spectrum: 32 log bands, live while playing, else the measured spectrum of the last render.
  useEffect(() => {
    const canvas = specCanvas.current;
    if (!canvas) return;
    const { w, h } = specSize;
    const ctx = prepare(canvas, w, h);
    if (!ctx) return;
    const grid = tokenOf(canvas, "--stage-grid");
    const textDim = tokenOf(canvas, "--stage-text-dim");
    const wave = tokenOf(canvas, "--track-sfx");
    const padTop = 8;
    const axisH = 18;
    const plotH = Math.max(18, h - padTop - axisH);
    const usableW = Math.max(40, w - PLOT_PAD_L - PLOT_PAD_R);

    ctx.font = MONO;
    ctx.textBaseline = "middle";
    ctx.fillStyle = textDim;
    ctx.fillText("FFT", 6, padTop + 6);
    ctx.strokeStyle = grid;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(PLOT_PAD_L, padTop + plotH + 0.5);
    ctx.lineTo(w - PLOT_PAD_R, padTop + plotH + 0.5);
    ctx.stroke();

    const staticSpec = clip?.spectrum ?? [];
    const liveFft = isPlaying ? liveFftRef.current : null;
    const bandCount = 32;
    const step = usableW / bandCount;
    const barW = Math.max(3, step * 0.68);
    for (let i = 0; i < bandCount; i++) {
      const val = liveFft ? liveFft[i] : staticSpec[i] ?? 0;
      if (val <= 0) continue;
      const bh = Math.min(1, val) * plotH;
      const bx = PLOT_PAD_L + i * step + (step - barW) * 0.5;
      const by = padTop + plotH - bh;
      ctx.fillStyle = wave;
      ctx.globalAlpha = 0.42;
      ctx.fillRect(bx, by, barW, bh);
      ctx.globalAlpha = 1;
      ctx.fillRect(bx, by, barW, 1.5);
    }

    const logMin = Math.log10(40);
    const logMax = Math.log10(18000);
    const freqTicks: ReadonlyArray<[number, string]> = [
      [60, "60 Hz"],
      [250, "250 Hz"],
      [1000, "1 kHz"],
      [4000, "4 kHz"],
      [16000, "16 kHz"],
    ];
    ctx.fillStyle = textDim;
    for (const [hz, label] of freqTicks) {
      const ratio = (Math.log10(hz) - logMin) / (logMax - logMin);
      const x = PLOT_PAD_L + ratio * usableW;
      const lw = ctx.measureText(label).width;
      ctx.fillText(label, Math.max(PLOT_PAD_L, Math.min(w - PLOT_PAD_R - lw, x - lw / 2)), h - axisH / 2);
    }
  }, [clip, isPlaying, liveFftRef, playProgress, specSize, themeRev]);

  const ratioAt = (e: ReactMouseEvent<HTMLElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const usableW = Math.max(40, rect.width - PLOT_PAD_L - PLOT_PAD_R);
    return Math.max(0, Math.min(1, (e.clientX - rect.left - PLOT_PAD_L) / usableW));
  };

  return (
    <section className="plate stage-plate sfx-stage-plate" aria-label={t("主波形示波器与频谱分析")}>
      <div className="stage-head">
        <span className="title" title={title}>{title}</span>
        {meta && <span className="meta">{meta}</span>}
        {loopEnabled && <span className="tag">{t("循环")}</span>}
        <span className="spacer" />
        <button type="button" className="btn btn-quiet has-icon sfx-head-act" disabled={!clip || busy}
          title={t("导出 16-bit PCM WAV 文件")} aria-label={t("导出 WAV")} onClick={onExportWav}>
          <Download className="i" /><span className="lbl">{t("导出 WAV")}</span>
        </button>
        <button type="button" className="btn btn-secondary has-icon" disabled={!clip || busy} onClick={onSendToScene}>
          <Send className="i" />{t("发送到场景")}
        </button>
      </div>
      <div className="stage-head sub sfx-transport" role="toolbar" aria-label={t("播放控制")}>
        <button type="button" className="btn btn-secondary has-icon" disabled={!clip || busy} onClick={onPlayToggle}
          title={t("播放 / 停止 ({shortcut})", { shortcut: "Space" })}>
          {isPlaying ? <Square className="i" /> : <Play className="i" />}
          {isPlaying ? t("停止") : t("播放")}
        </button>
        <button type="button" className={"ibtn" + (loopEnabled ? " is-on" : "")} aria-pressed={loopEnabled}
          title={t("循环试听，合成时衔接首尾")} aria-label={t("循环")} onClick={onToggleLoop}>
          <Repeat className="i" />
        </button>
        <span className="timecode" title={t("当前播放时间码 / 总时长")}>
          <span className="f">{formatTimecode(playProgress * activeDurationSec)}</span>
          <span className="d">/ {formatTimecode(activeDurationSec)}</span>
        </span>
        <span className="spacer" />
        {busy ? (
          <span className="sfx-progress" role="status">
            <span className="spinner sm is-spinning" aria-hidden="true" />
            <span className="trunc">{busyText}</span>
          </span>
        ) : (
          clip && <span className="sfx-hint trunc"><span className="kbd">Space</span> {t("播放")} · {t("点击波形定位试听")}</span>
        )}
      </div>
      <WorkflowSlot name="stepper" />
      <div className="stage sfx-stage">
        <div className="sfx-plots">
          <div
            ref={waveRef}
            className="sfx-wave"
            onClick={(e) => { if (clip && !busy) onSeek(ratioAt(e)); }}
            onContextMenu={(e) => onWaveMenu(e, ratioAt(e))}
            title={clip ? t("点击波形任意位置即时定位并试听 · 右键更多操作") : undefined}
          >
            <canvas ref={waveCanvas} />
            <canvas ref={litCanvas} hidden={!showPlayhead}
              style={{ clipPath: `inset(0 calc(100% - ${PLOT_PAD_L}px - (100% - ${PLOT_PAD_L + PLOT_PAD_R}px) * ${playProgress}) 0 0)` }} />
            {showPlayhead && (
              <span className="playhead sfx-wave-ph" style={{ left: `calc(${PLOT_PAD_L}px + (100% - ${PLOT_PAD_L + PLOT_PAD_R}px) * ${playProgress})` }} />
            )}
          </div>
          <div ref={specRef} className="sfx-spec" title={t("32 频段频谱，播放时按实时信号更新")}>
            <canvas ref={specCanvas} />
          </div>
        </div>
        <VuMeter vu={vu} />
        {!clip && !busy && empty}
        {busy && (
          <div className="sfx-veil" role="status">
            <span className="stage-chip"><span className="spinner sm is-spinning" aria-hidden="true" />{busyText}</span>
          </div>
        )}
        <WorkflowSlot name="overlay" />
      </div>
    </section>
  );
}

function VuMeter({ vu }: { vu: VuTelemetry }) {
  const t = useT();
  const column = (level: number, peak: number) =>
    Array.from({ length: VU_SEGMENTS }, (_, revIdx) => {
      const idx = VU_SEGMENTS - 1 - revIdx;
      const lit = level >= (idx + 0.5) / VU_SEGMENTS;
      const isPeak = peak > 0.04 && Math.floor(peak * (VU_SEGMENTS - 1)) === idx;
      const zone = idx >= 16 ? "bad" : idx >= 12 ? "warn" : "ok";
      return <i key={idx} className={`seg-${zone}${lit ? " is-lit" : ""}${isPeak ? " is-peak" : ""}`} />;
    });
  return (
    <div className="sfx-vu" aria-label={t("立体声实时峰值表")} role="img">
      <div className="sfx-vu-head">
        <span className={vu.clipL ? "is-hot" : undefined}>L</span>
        <span className={vu.clipR ? "is-hot" : undefined}>R</span>
      </div>
      <div className="sfx-vu-cols">
        <div className="sfx-vu-col">{column(vu.l, vu.peakL)}</div>
        <div className="sfx-vu-col">{column(vu.r, vu.peakR)}</div>
      </div>
      <span className="sfx-vu-db readout">dBFS</span>
    </div>
  );
}

/** Stage empty state: what the stage is for and the first sounds to hear; without any sound source, one honest line. */
export function SfxEmpty({ samples, canGenerate, onImport }: {
  samples: Array<{ id: string; name: string; onPlay: () => void }>;
  canGenerate: boolean;
  onImport: () => void;
}) {
  const t = useT();
  return (
    <div className="empty sfx-empty">
      <div className="glyph"><AudioWaveform className="i" /></div>
      <div className="t">{t("先听一段声音")}</div>
      <div className="b">{canGenerate ? t("选一个声音类别生成，或导入 WAV。") : t("音效库正在重建，将由服务器下发；现在可以导入 WAV 文件。")}</div>
      {canGenerate && samples.length > 0 ? (
        <div className="chips sfx-samples">
          {samples.map((s) => (
            <button type="button" key={s.id} className="chip" onClick={s.onPlay}>
              <Play className="i sm" />{s.name}
            </button>
          ))}
        </div>
      ) : (
        <button type="button" className="btn btn-secondary has-icon" onClick={onImport}>
          <Import className="i" />{t("导入 WAV")}
        </button>
      )}
    </div>
  );
}
