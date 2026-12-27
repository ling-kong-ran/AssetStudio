import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type MutableRefObject, type ReactNode } from "react";
import { AudioWaveform, Image as ImageIcon, PackageCheck, Play, Redo2, Repeat, Send, Square, Undo2, Volume2 } from "lucide-react";
import { formatFixed, formatNumber, useT } from "../i18n";
import { WorkflowSlot } from "../workflow/WorkflowLayer";
import { VU_SEGMENTS, formatTimecode, tokenOf, type Envelope, type Heard, type VuTelemetry } from "./model";
import { BANDS, HIGHEST, LOWEST, usePlayback, type PlaybackStore } from "./useSfxPlayer";

/** Horizontal insets of the waveform and the spectrum; a click on them uses the same numbers. */
const PAD_L = 40;
const PAD_R = 12;
const MONO = "11px 'IBM Plex Mono', ui-monospace, monospace";

export interface StageMark { t: number; label: string }

/** How large an element is, from when it is there. */
export function useElementSize<T extends HTMLElement>(fallback: { w: number; h: number }) {
  const [el, ref] = useState<T | null>(null);
  const [size, setSize] = useState(fallback);
  useEffect(() => {
    if (!el) return;
    const update = () => {
      const { width, height } = el.getBoundingClientRect();
      if (width > 40 && height > 20) setSize({ w: Math.round(width), h: Math.round(height) });
    };
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, [el]);
  return [ref, size] as const;
}

/** The 2D context of a canvas, cleared and scaled to the device's pixels. */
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

/** Steps of a time ruler: labelled lines that are at least `apart` pixels from each other. */
export function timeStep(seconds: number, width: number, apart = 100): number {
  const wide = (seconds * apart) / Math.max(100, width);
  return [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10].find((step) => step >= wide) ?? 20;
}

const PEAKS: ReadonlyArray<[number, string]> = [[1, "0 dB"], [0.5, "−6"], [0.16, "−16"]];
const TICKS: ReadonlyArray<[number, string]> = [[60, "60 Hz"], [250, "250 Hz"], [1000, "1 kHz"], [4000, "4 kHz"], [16000, "16 kHz"]];
const QUIET = 48; // dB below the loudest octave that are drawn

/**
 * The stage of the sound workshop: the sound itself, as its waveform with the moments that carry it and the spectrum below,
 * or as the picture the daemon draws of it. Transport and meter are beside it.
 */
export default function SfxStage({
  title, meta, tags, ready, seconds, envelope, marks, heard, picture, themeRev, playback, spectrum, playing, loop, onLoop, autoplay, onAutoplay,
  onPlayToggle, onSeek, onMenu, compare, onUndo, onRedo, busyText, onDeliver, onSend, banner, empty,
}: {
  title: string;
  meta?: ReactNode;
  tags?: ReactNode;
  /** Something can be played. */
  ready: boolean;
  seconds: number;
  envelope?: Envelope;
  marks: StageMark[];
  heard: Heard | null;
  picture: string | null;
  themeRev: number;
  playback: PlaybackStore;
  spectrum: MutableRefObject<Float32Array | null>;
  playing: boolean;
  loop: boolean;
  onLoop: () => void;
  autoplay: boolean;
  onAutoplay: () => void;
  onPlayToggle: () => void;
  onSeek: (seconds: number) => void;
  onMenu: (e: ReactMouseEvent, seconds: number) => void;
  /** Plays the sound as it was opened, when it was changed since. */
  compare: { on: boolean; onToggle: () => void } | null;
  onUndo: (() => void) | null;
  onRedo: (() => void) | null;
  busyText: string;
  onDeliver: () => void;
  onSend: () => void;
  banner?: ReactNode;
  empty: ReactNode;
}) {
  const t = useT();
  const { progress, vu } = usePlayback(playback);
  const [asPicture, setAsPicture] = useState(false);
  const [waveRef, waveSize] = useElementSize<HTMLDivElement>({ w: 680, h: 240 });
  const [specRef, specSize] = useElementSize<HTMLDivElement>({ w: 680, h: 80 });
  const waveCanvas = useRef<HTMLCanvasElement | null>(null);
  const litCanvas = useRef<HTMLCanvasElement | null>(null);
  const specCanvas = useRef<HTMLCanvasElement | null>(null);
  const showHead = playing || progress > 0;
  const length = Math.max(0.01, seconds);
  const drawn = asPicture && !!picture;

  useEffect(() => {
    const canvas = waveCanvas.current;
    if (!canvas) return;
    const { w, h } = waveSize;
    const ctx = prepare(canvas, w, h);
    if (!ctx) return;
    const grid = tokenOf(canvas, "--stage-grid"), axis = tokenOf(canvas, "--stage-grid-axis"), dim = tokenOf(canvas, "--stage-text-dim"), wave = tokenOf(canvas, "--track-sfx");
    const top = 22 + 24, bottom = h - 10, middle = (top + bottom) / 2, tall = Math.max(20, bottom - top) * 0.48, wide = Math.max(40, w - PAD_L - PAD_R);
    const line = (x1: number, y1: number, x2: number, y2: number, color: string) => {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    };
    ctx.font = MONO;
    ctx.textBaseline = "middle";
    ctx.lineWidth = 1;
    const step = timeStep(length, wide), digits = step < 0.1 ? 2 : step < 1 ? 1 : 0;
    for (let i = 0; i * step <= length + 1e-6; i++) {
      const x = Math.round(PAD_L + ((i * step) / length) * wide) + 0.5, label = `${formatFixed(i * step, digits)} s`;
      line(x, 13, x, 22, axis);
      line(x, 23, x, h, grid);
      if (x + ctx.measureText(label).width + 4 < w - PAD_R) {
        ctx.fillStyle = dim;
        ctx.fillText(label, x + 4, 11);
      }
    }
    line(PAD_L, Math.round(middle) + 0.5, w - PAD_R, Math.round(middle) + 0.5, axis);
    ctx.setLineDash([3, 4]);
    for (const [level, label] of PEAKS) {
      for (const y of [middle - level * tall, middle + level * tall]) line(PAD_L, Math.round(y) + 0.5, w - PAD_R, Math.round(y) + 0.5, grid);
      ctx.fillStyle = dim;
      ctx.fillText(label, 6, middle - level * tall);
    }
    ctx.setLineDash([]);

    const pass = (on: CanvasRenderingContext2D, strength: number) => {
      if (!envelope) return;
      const n = envelope.max.length, x = (i: number) => PAD_L + (i / (n - 1)) * wide;
      const body = (points: number[]) => {
        on.beginPath();
        points.forEach((v, i) => (i ? on.lineTo(x(i), middle - v * tall) : on.moveTo(x(i), middle - v * tall)));
        for (let i = n - 1; i >= 0; i--) on.lineTo(x(i), middle + points[i] * tall);
        on.closePath();
      };
      on.save();
      on.fillStyle = on.strokeStyle = wave;
      body(envelope.max);
      on.globalAlpha = 0.26 * strength;
      on.fill();
      on.globalAlpha = Math.min(1, 0.8 * strength);
      on.lineWidth = 1.2;
      on.stroke();
      body(envelope.rms);
      on.globalAlpha = 0.5 * strength;
      on.fill();
      on.restore();
    };
    pass(ctx, showHead ? 0.75 : 1);

    // The moments: a line each, and its words where they do not run into those before.
    let free = 0;
    for (const mark of [...marks].sort((a, b) => a.t - b.t)) {
      const x = Math.round(PAD_L + Math.min(1, mark.t / length) * wide) + 0.5, words = ctx.measureText(mark.label).width;
      ctx.setLineDash([2, 3]);
      line(x, 30, x, bottom, axis);
      ctx.setLineDash([]);
      if (x + 4 < free || x + 4 + words > w - 4) continue;
      ctx.fillStyle = tokenOf(canvas, "--stage-text");
      ctx.fillText(mark.label, x + 4, 33);
      free = x + words + 14;
    }

    // What was played is a brighter copy that is uncovered behind the playhead, so nothing is drawn again while it plays.
    const lit = litCanvas.current && prepare(litCanvas.current, w, h);
    if (lit && showHead) pass(lit, 1.25);
  }, [drawn, envelope, length, marks, showHead, themeRev, waveSize]);

  // The spectrum as it sounds now, or the loudness of the octaves over the whole sound.
  useEffect(() => {
    const canvas = specCanvas.current;
    if (!canvas) return;
    const { w, h } = specSize;
    const ctx = prepare(canvas, w, h);
    if (!ctx) return;
    const top = 8, tall = Math.max(18, h - top - 18), wide = Math.max(40, w - PAD_L - PAD_R), dim = tokenOf(canvas, "--stage-text-dim");
    const across = (hz: number) => PAD_L + (Math.log(hz / LOWEST) / Math.log(HIGHEST / LOWEST)) * wide;
    ctx.font = MONO;
    ctx.textBaseline = "middle";
    ctx.fillStyle = tokenOf(canvas, "--stage-grid");
    ctx.fillRect(PAD_L, top + tall, wide, 1);
    ctx.fillStyle = dim;
    let free = 0; // a label that would run into the one before it is left out
    for (const [hz, label] of TICKS) {
      const words = ctx.measureText(label).width, x = Math.max(PAD_L, Math.min(w - PAD_R - words, across(hz) - words / 2));
      if (x < free) continue;
      ctx.fillText(label, x, h - 9);
      free = x + words + 10;
    }
    ctx.fillStyle = tokenOf(canvas, "--track-sfx");
    const bar = (from: number, to: number, share: number) => {
      const left = Math.max(PAD_L, from), right = Math.min(w - PAD_R, to), high = Math.max(0, Math.min(1, share)) * tall;
      if (high < 0.5 || right <= left) return;
      ctx.globalAlpha = 0.42;
      ctx.fillRect(left, top + tall - high, right - left, high);
      ctx.globalAlpha = 1;
      ctx.fillRect(left, top + tall - high, right - left, 1.5);
    };
    const live = playing ? spectrum.current : null, step = wide / BANDS;
    if (live) live.forEach((share, i) => bar(PAD_L + i * step + 2, PAD_L + (i + 1) * step - 2, share));
    else for (const [name, db] of Object.entries(heard?.octaves ?? {})) {
      const hz = parseFloat(name);
      bar(across(hz / Math.SQRT2) + 2, across(hz * Math.SQRT2) - 2, 1 + db / QUIET);
    }
  }, [drawn, heard, playing, progress, specSize, spectrum, themeRev]);

  const secondsAt = (e: ReactMouseEvent<HTMLElement>) => {
    const area = e.currentTarget.getBoundingClientRect();
    return Math.max(0, Math.min(1, (e.clientX - area.left - PAD_L) / Math.max(40, area.width - PAD_L - PAD_R))) * length;
  };
  const head = `(${PAD_L}px + (100% - ${PAD_L + PAD_R}px) * ${progress})`;

  return (
    <section className="plate stage-plate sfx-stage-plate" aria-label={t("当前声音")}>
      <div className="stage-head">
        <span className="title" title={title}>{title}</span>
        {meta && <span className="meta">{meta}</span>}
        {tags}
        <span className="spacer" />
        <button type="button" className="btn btn-quiet has-icon sfx-head-act" disabled={!ready} title={t("下载文件，或放进游戏引擎工程")} aria-label={t("导出与发送")} onClick={onDeliver}>
          <PackageCheck className="i" /><span className="lbl">{t("导出与发送")}</span>
        </button>
        <button type="button" className="btn btn-secondary has-icon" disabled={!ready} onClick={onSend}>
          <Send className="i" />{t("发送到场景")}
        </button>
      </div>
      <div className="stage-head sub sfx-transport" role="toolbar" aria-label={t("播放控制")}>
        <button type="button" className="btn btn-secondary has-icon" disabled={!ready && !playing} onClick={onPlayToggle} title={t("播放 / 停止 ({shortcut})", { shortcut: "Space" })}>
          {playing ? <Square className="i" /> : <Play className="i" />}
          {playing ? t("停止") : t("播放")}
        </button>
        <button type="button" className={"ibtn" + (loop ? " is-on" : "")} aria-pressed={loop} title={t("循环试听，不改变声音本身")} aria-label={t("循环试听")} onClick={onLoop}>
          <Repeat className="i" />
        </button>
        <button type="button" className={"ibtn" + (autoplay ? " is-on" : "")} aria-pressed={autoplay} title={t("改动后自动播放")} aria-label={t("改动后自动播放")} onClick={onAutoplay}>
          <Volume2 className="i" />
        </button>
        <span className="timecode" title={t("当前播放时间码 / 总时长")}>
          <span className="f">{formatTimecode(progress * seconds)}</span>
          <span className="d">/ {formatTimecode(seconds)}</span>
        </span>
        <button type="button" className="ibtn" disabled={!onUndo} title={t("撤销")} aria-label={t("撤销")} onClick={() => onUndo?.()}><Undo2 className="i" /></button>
        <button type="button" className="ibtn" disabled={!onRedo} title={t("重做")} aria-label={t("重做")} onClick={() => onRedo?.()}><Redo2 className="i" /></button>
        {compare && (
          <button type="button" className={"btn btn-quiet sfx-compare" + (compare.on ? " is-on" : "")} aria-pressed={compare.on} title={t("在修改前后之间切换试听")} onClick={compare.onToggle}>{t("听修改前")}</button>
        )}
        <span className="spacer" />
        {busyText && (
          <span className="sfx-progress" role="status"><span className="spinner sm is-spinning" aria-hidden="true" /><span className="trunc">{busyText}</span></span>
        )}
        <span className="seg sfx-views" role="group" aria-label={t("显示方式")}>
          <button type="button" className={drawn ? "" : "is-active"} aria-pressed={!drawn} title={t("波形")} aria-label={t("波形")} onClick={() => setAsPicture(false)}><AudioWaveform className="i sm" /></button>
          <button type="button" className={drawn ? "is-active" : ""} aria-pressed={drawn} disabled={!picture} title={t("声谱和每一层")} aria-label={t("声谱和每一层")} onClick={() => setAsPicture(true)}><ImageIcon className="i sm" /></button>
        </span>
      </div>
      <WorkflowSlot name="stepper" />
      {banner}
      <div className={"stage sfx-stage" + (!ready && !busyText ? " is-empty" : "")}>
        <div className="sfx-plots">
          {drawn ? (
            <div className="sfx-picture"><img src={picture} alt={t("这个声音的响度、声谱和每一层的画面")} /></div>
          ) : (
            <>
              <div ref={waveRef} className="sfx-wave" onClick={(e) => ready && onSeek(secondsAt(e))} onContextMenu={(e) => ready && onMenu(e, secondsAt(e))}
                title={ready ? t("点击从这里开始播放") : undefined}>
                <canvas ref={waveCanvas} />
                <canvas ref={litCanvas} hidden={!showHead} style={{ clipPath: `inset(0 calc(100% - ${head}) 0 0)` }} />
                {showHead && <span className="playhead sfx-wave-ph" style={{ left: `calc${head}` }} />}
              </div>
              <div ref={specRef} className="sfx-spec" title={t("各频段的强弱，播放时实时变化")}><canvas ref={specCanvas} /></div>
            </>
          )}
        </div>
        <VuMeter vu={vu} heard={heard} />
        {!ready && !busyText && empty}
        <WorkflowSlot name="overlay" />
      </div>
    </section>
  );
}

function VuMeter({ vu, heard }: { vu: VuTelemetry; heard: Heard | null }) {
  const t = useT();
  const column = (level: number, peak: number) => Array.from({ length: VU_SEGMENTS }, (_, i) => {
    const n = VU_SEGMENTS - 1 - i, zone = n >= 16 ? "bad" : n >= 12 ? "warn" : "ok";
    const isPeak = peak > 0.04 && Math.floor(peak * (VU_SEGMENTS - 1)) === n;
    return <i key={n} className={`seg-${zone}${level >= (n + 0.5) / VU_SEGMENTS ? " is-lit" : ""}${isPeak ? " is-peak" : ""}`} />;
  });
  return (
    <div className="sfx-vu" aria-label={t("左右声道的电平")} role="img">
      <div className="sfx-vu-head"><span className={vu.clipL ? "is-hot" : undefined}>L</span><span className={vu.clipR ? "is-hot" : undefined}>R</span></div>
      <div className="sfx-vu-cols"><div className="sfx-vu-col">{column(vu.l, vu.peakL)}</div><div className="sfx-vu-col">{column(vu.r, vu.peakR)}</div></div>
      <span className="sfx-vu-db readout">{heard ? formatNumber(heard.loudness, { maximumFractionDigits: 1 }) : "–"}<br />LUFS</span>
    </div>
  );
}

/** Nothing is open: what to do first, and a few sounds to hear at once. */
export function SfxEmpty({ samples, onLibrary, onImport }: { samples: { id: string; name: string; onPlay: () => void }[]; onLibrary: () => void; onImport: () => void }) {
  const t = useT();
  return (
    <div className="empty sfx-empty">
      <div className="glyph"><AudioWaveform className="i" /></div>
      <div className="t">{t("想要什么声音？")}</div>
      <div className="b">{t("在下面用一句话写出来，会得到几条来挑。也可以从现成声音改起，或导入自己的录音。")}</div>
      {samples.length > 0 && (
        <div className="chips sfx-samples">
          {samples.map((one) => <button type="button" key={one.id} className="chip" onClick={one.onPlay}><Play className="i sm" />{one.name}</button>)}
        </div>
      )}
      <div className="sfx-empty-acts">
        <button type="button" className="btn btn-secondary" onClick={onLibrary}>{t("全部现成声音")}</button>
        <button type="button" className="btn btn-secondary" onClick={onImport}>{t("导入录音")}</button>
      </div>
    </div>
  );
}
