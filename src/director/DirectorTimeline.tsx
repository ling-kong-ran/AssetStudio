import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  AudioWaveform,
  ChevronDown,
  ChevronFirst,
  ChevronLast,
  ChevronUp,
  Crosshair,
  Eye,
  EyeOff,
  Flag,
  Focus,
  Footprints,
  Headphones,
  Link2,
  Loader2,
  MessageSquarePlus,
  Music,
  Pause,
  Play,
  Plus,
  Repeat2,
  Sparkles,
  StepBack,
  StepForward,
  Trash2,
  Volume2,
  VolumeX,
  ZoomIn,
  X,
  ZoomOut,
} from "lucide-react";
import { openContextMenu } from "../ContextMenu";
import { formatPercent, tc, tcName, useT } from "../i18n";
import { layerSpan, previewLength } from "../vfx";
import { fNum, type TimeScale } from "./model";
import { ShotTrack } from "./ShotTrack";
import { TrackHead } from "./TrackHead";
import type { OpenSound } from "../scene/useSceneSounds";
import { useDirectorContext } from "./useDirector";

const SUB_H = 21;
const SUB_GAP = 2;
const ZOOM_MIN = 1;

interface ClipBox {
  id: string;
  start: number;
  end: number;
}

/** Greedy packing: overlapping clips on one track stack into sub-rows (SPEC §11). */
function pack<T extends ClipBox>(clips: T[]): { rows: number; placed: Array<T & { row: number }> } {
  const ends: number[] = [];
  const placed = [...clips]
    .sort((a, b) => a.start - b.start)
    .map((c) => {
      let row = ends.findIndex((end) => end <= c.start);
      if (row < 0) {
        row = ends.length;
        ends.push(c.end);
      } else {
        ends[row] = c.end;
      }
      return { ...c, row };
    });
  return { rows: Math.max(1, ends.length), placed };
}

function laneHeight(rows: number, base: number): number {
  return rows <= 1 ? base : 4 + rows * (SUB_H + SUB_GAP) + 2;
}

function clipStyle(time: TimeScale, start: number, end: number, row: number, rows: number): CSSProperties {
  const left = time.x(start);
  const style: CSSProperties = { left: `${left}%`, width: `${Math.max(0.4, time.x(end) - left)}%` };
  if (rows > 1) {
    style.top = 4 + row * (SUB_H + SUB_GAP);
    style.bottom = "auto";
    style.height = SUB_H;
  }
  return style;
}

function WaveSvg({ values }: { values: number[] }) {
  const bars = values.length ? values : [0.4];
  const w = 400 / bars.length;
  return (
    <svg className="wave" viewBox="0 0 400 12" preserveAspectRatio="none" aria-hidden="true">
      <path
        d={bars
          .map((amp, i) => {
            const h = Math.max(1, Math.min(12, amp * 12));
            return `M${(i * w).toFixed(1)} ${((12 - h) / 2).toFixed(2)}h${Math.max(1, w * 0.55).toFixed(1)}v${h.toFixed(2)}h-${Math.max(1, w * 0.55).toFixed(1)}z`;
          })
          .join("")}
      />
    </svg>
  );
}

/** Seconds between two labels of the ruler. */
const STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600];

/** Ticks on real frame boundaries: labelled ones as close as they can be read, one a second, one every ten frames and one
 * for each frame once they are wide enough to see. */
function Ruler({ time, pxPerFrame }: { time: TimeScale; pxPerFrame: number }) {
  const ticks: ReactNode[] = [], second = pxPerFrame * time.fps;
  const labelled = STEPS.find((step) => step * second >= 26) ?? STEPS[STEPS.length - 1];
  const by = pxPerFrame >= 6 ? 1 : pxPerFrame * 10 >= 5 ? 10 : 0;
  const at = new Map<number, string>();
  if (by) for (let f = 0; f <= time.frames; f += by) at.set(f, f % 10 ? " fr" : "");
  for (let s = 0; s * time.fps <= time.frames; s += second >= 5 ? 1 : labelled) at.set(s * time.fps, s % labelled ? "" : " maj");
  for (const [f, kind] of at) {
    const left = `${time.x(f)}%`;
    ticks.push(<i key={`t${f}`} className={`tk${kind}`} style={{ left }} />);
    if (kind === " maj" && (time.span - f) * pxPerFrame >= 24) {
      ticks.push(
        <span key={`l${f}`} className="lb" style={{ left }}>
          {f / time.fps}s
        </span>,
      );
    }
  }
  return <>{ticks}</>;
}

/** How far an open place is on its way to a sound. */
function openState(t: ReturnType<typeof useT>, { making }: OpenSound): string {
  if (!making) return t("还没有声音");
  if (making.state === "failed") return making.error ? t("没有做成：{reason}", { reason: making.error }) : t("没有做成");
  return making.state === "waiting" ? t("等你试听") : t("正在做");
}

/** Timeline desk (SPEC §11): transport, timecode, actions, zoom; then a ruler and typed tracks. */
export default function DirectorTimeline() {
  const t = useT();
  const d = useDirectorContext();
  const { studio, frame, compactSplit, time } = d;
  const zoomMost = Math.max(8, Math.ceil(time.span / 60));
  const HEAD_W = compactSplit ? 136 : 176;
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [viewW, setViewW] = useState(800);
  const [cueTip, setCueTip] = useState<{ cue: OpenSound; left: number; top: number } | null>(null);
  const missing = d.sounds.open;

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setViewW(el.clientWidth));
    ro.observe(el);
    setViewW(el.clientWidth);
    const hideTip = () => setCueTip(null);
    el.addEventListener("scroll", hideTip, { passive: true });
    return () => {
      ro.disconnect();
      el.removeEventListener("scroll", hideTip);
    };
  }, [d.timelineCollapsed]);

  useEffect(() => {
    if (cueTip && !missing.some((c) => c.key === cueTip.cue.key)) setCueTip(null);
  }, [cueTip, missing]);

  const showCueTip = (cue: OpenSound, el: HTMLElement) => {
    const r = el.getBoundingClientRect();
    const half = 160;
    const left = Math.max(half + 8, Math.min(window.innerWidth - half - 8, r.left + r.width / 2));
    const top = Math.max(8, r.top - 8);
    setCueTip({ cue, left, top });
  };

  // Keep the playhead in view when the zoom changes.
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const laneW = Math.max(1, (el.clientWidth - HEAD_W) * d.timelineZoom);
    const x = (time.x(frame) / 100) * laneW;
    el.scrollLeft = Math.max(0, x - (el.clientWidth - HEAD_W) / 2);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d.timelineZoom]);

  const laneW = Math.max(1, (viewW - HEAD_W) * d.timelineZoom);
  const pxPerFrame = laneW / time.span;

  // Only actors that carry animation clips have a motion clip; static props have nothing to time.
  const animatedActors = studio.actors.filter((a) => (d.actorMeta[a.id]?.clips?.length ?? 0) > 0);
  const motion = pack(
    animatedActors.map((a) => {
      const start = d.clipStart("actor", a.id, a.startFrame);
      return { id: a.id, start, end: time.frames, actor: a };
    }),
  );
  // Frames of the scene in one frame of an effect, which always runs at 30.
  const step = time.fps / 30;
  const vfx = pack(
    studio.items.map((it) => {
      const start = d.clipStart("vfx", it.id, it.startFrame);
      return { id: it.id, start, end: Math.min(time.frames, start + (it.vfx ? Math.ceil(previewLength(it.vfx.design) * step) : 1)), item: it };
    }),
  );
  const sfx = pack([
    ...studio.audioClips.map((c) => {
      const start = d.clipStart("audio", c.id, c.startFrame);
      return { id: c.id, kind: "clip" as const, start, end: Math.min(time.frames, start + time.length(c.durationSec)), clip: c };
    }),
    ...missing.map((cue) => {
      const start = "cue" in cue.goal ? d.clipStart("cue", cue.goal.cue, cue.frame) : cue.frame;
      return { id: cue.key, kind: "cue" as const, start, end: Math.min(time.frames, start + time.length(0.5)), cue };
    }),
  ]);

  const hMotion = laneHeight(motion.rows, 36);
  const hVfx = laneHeight(vfx.rows, 36);
  const hSfx = laneHeight(sfx.rows, 44);
  const hNote = 28;
  const expandedItems = studio.items.filter((it) => d.expandedVfx[it.id]);
  const subLayers = expandedItems.flatMap((item) =>
    (item.vfx?.layers ?? []).map((layer) => ({ item, layer })),
  );
  const anyVfxExpanded = expandedItems.length > 0;

  const allActorsVisible = studio.actors.every((a) => a.visible);
  const allItemsVisible = studio.items.every((it) => it.visible);
  const allMuted = studio.audioClips.length > 0 && studio.audioClips.every((c) => c.muted);
  const zoomBy = (factor: number) => d.setTimelineZoom((z) => Math.max(ZOOM_MIN, Math.min(zoomMost, Number((z * factor).toFixed(2)))));
  const listNames = (names: string[]) => [...new Set(names)].join(" · ");

  return (
    <section
      className={`plate timeline${d.timelineCollapsed ? " is-collapsed" : ""}`}
      aria-label={t("时间轴")}
    >
      {!d.timelineCollapsed && (
        <div className="tl-resize" onPointerDown={d.beginTimelineResize} title={t("上下拖拽调整 Sequencer 高度")} />
      )}
      <div className="tl-bar">
        <div className="transport">
          {!compactSplit && (
            <button type="button" className="ibtn" title={t("跳至首帧 (F000)")} aria-label={t("跳至首帧")}
              onClick={() => { d.setPlaying(false); d.setFrame(0); }}>
              <ChevronFirst className="i" aria-hidden />
            </button>
          )}
          <button type="button" className="ibtn" title={t("上一帧")} aria-label={t("上一帧")}
            onClick={() => { d.setPlaying(false); d.setFrame((f) => Math.max(0, f - 1)); }}>
            <StepBack className="i" aria-hidden />
          </button>
          <button
            type="button"
            className="btn btn-secondary has-icon"
            onClick={() => d.setPlaying((v) => !v)}
            aria-label={d.playing ? t("暂停播放") : t("开始播放")}
            title={d.playing ? t("暂停 ({shortcut})", { shortcut: "Space" }) : t("播放 ({shortcut})", { shortcut: "Space" })}
          >
            {d.playing ? <Pause className="i" aria-hidden /> : <Play className="i" aria-hidden />}
            {d.playing ? t("暂停") : t("播放")}
          </button>
          <button type="button" className="ibtn" title={t("下一帧")} aria-label={t("下一帧")}
            onClick={() => { d.setPlaying(false); d.setFrame((f) => Math.min(time.last, f + 1)); }}>
            <StepForward className="i" aria-hidden />
          </button>
          {!compactSplit && (
            <button type="button" className="ibtn" title={t("跳至末帧 (F{frame})", { frame: String(time.last) })}
              aria-label={t("跳至末帧 F{frame}", { frame: String(time.last) })}
              onClick={() => { d.setPlaying(false); d.setFrame(time.last); }}>
              <ChevronLast className="i" aria-hidden />
            </button>
          )}
          <button type="button" className={`ibtn${d.loop ? " is-on" : ""}`} title={t("循环播放开关")} aria-label={t("循环播放开关")}
            aria-pressed={d.loop} onClick={() => d.setLoop((v) => !v)}>
            <Repeat2 className="i" aria-hidden />
          </button>
        </div>
        <span className="timecode" title={`F${fNum(frame)} · ${time.clock(frame)} / ${time.clock(time.last)}`}>
          <span className="f">F{fNum(frame)}</span>
          <span className="d">·</span>
          {time.clock(frame)}
          {!compactSplit && <span className="d">/ {time.clock(time.last)}</span>}
        </span>
        <span className="spacer" />
        <button
          type="button"
          className={`${compactSplit ? "ibtn" : "btn btn-quiet has-icon"}${d.soundBoxOpen ? " is-on" : ""}`}
          title={t("在这一帧加一个声音")}
          aria-label={t("在这一帧加一个声音")}
          aria-pressed={d.soundBoxOpen}
          onClick={() => (d.soundBoxOpen ? d.setSoundBoxOpen(false) : d.openSoundBox(frame))}
        >
          <Music className="i" aria-hidden />
          {!compactSplit && <span className="tl-lbl">{t("加声音")}</span>}
        </button>
        <button
          type="button"
          className={compactSplit ? "ibtn" : "btn btn-quiet has-icon"}
          title={t("在当前帧添加批注 / AI 定点修改")}
          aria-label={t("添加当前帧批注")}
          onClick={() => d.openFrameEditAt(frame)}
        >
          <MessageSquarePlus className="i" aria-hidden />
          {!compactSplit && <span className="tl-lbl">{t("帧批注")}</span>}
        </button>
        {!compactSplit && <span className="sep-v" />}
        <div className="zoom">
          <button type="button" className="ibtn cmp" title={t("缩小")} aria-label={t("缩小")} disabled={d.timelineZoom <= ZOOM_MIN} onClick={() => zoomBy(1 / 1.5)}>
            <ZoomOut className="i" aria-hidden />
          </button>
          {!compactSplit && (
            <input
              className="dr-range"
              type="range"
              min={ZOOM_MIN}
              max={zoomMost}
              step={0.25}
              value={d.timelineZoom}
              aria-label={t("缩放时间轴")}
              style={{ ["--p" as string]: `${((d.timelineZoom - ZOOM_MIN) / (zoomMost - ZOOM_MIN)) * 100}%` }}
              onChange={(e) => d.setTimelineZoom(Number(e.target.value))}
            />
          )}
          <button type="button" className="ibtn cmp" title={t("放大")} aria-label={t("放大")} disabled={d.timelineZoom >= zoomMost} onClick={() => zoomBy(1.5)}>
            <ZoomIn className="i" aria-hidden />
          </button>
          {!compactSplit && <span className="pct">{formatPercent(d.timelineZoom * 100)}</span>}
        </div>
        <button
          type="button"
          className="ibtn"
          onClick={() => d.setTimelineCollapsed((v) => !v)}
          aria-label={d.timelineCollapsed ? t("展开时间轴") : t("折叠时间轴")}
          title={d.timelineCollapsed ? t("展开 Sequencer") : t("折叠 Sequencer")}
        >
          {d.timelineCollapsed ? <ChevronUp className="i" aria-hidden /> : <ChevronDown className="i" aria-hidden />}
        </button>
      </div>

      {!d.timelineCollapsed && (
        <div className="tl-scroll" ref={scrollRef}>
          <div className="tl-grid" style={{ gridTemplateColumns: `${HEAD_W}px ${laneW}px`, width: HEAD_W + laneW }}>
            {/* ruler */}
            <div className="tl-corner">
              <button type="button" title={t("修改片长和帧率")} onClick={d.selectNothing}>
                {t("{fps} FPS · {n} 帧", { fps: String(time.fps), n: time.frames })}
              </button>
            </div>
            <div
              ref={d.rulerTrackRef}
              className="tl-ruler"
              onPointerDown={d.beginScrub}
              onContextMenu={d.openRulerContextMenu}
            >
              <Ruler time={time} pxPerFrame={pxPerFrame} />
            </div>

            <ShotTrack />

            {/* motion */}
            <TrackHead
              icon={<Footprints className="i sm" aria-hidden />}
              tone="motion"
              title={t("角色动作")}
              sub={animatedActors.length ? listNames(animatedActors.map((a) => tcName(a.name))) : studio.actors.length ? t("{n} 个片段", { n: 0 }) : t("从内容浏览器添加角色，或从动作工坊拖入动作")}
              height={hMotion}
              onContextMenu={(e) => d.openTrackMenu(e, "motion")}
              trail={
                studio.actors.length > 0 && (
                  <button type="button" className="ibtn cmp" title={t("显示/隐藏")} aria-label={t("显示/隐藏")} aria-pressed={!allActorsVisible}
                    onClick={() => { for (const a of studio.actors) studio.updateActor(a.id, { visible: !allActorsVisible }); }}>
                    {allActorsVisible ? <Eye className="i sm" aria-hidden /> : <EyeOff className="i sm" aria-hidden />}
                  </button>
                )
              }
            />
            <div className="tl-lane" style={{ height: hMotion }} onContextMenu={(e) => d.openTrackMenu(e, "motion")}>
              {motion.placed.map(({ actor, start, end, row }) => {
                const clipName = d.actorMeta[actor.id]?.clips?.[actor.clipIndex] ?? t("动作循环");
                return (
                  <div
                    key={actor.id}
                    className={`clip motion${d.selectedActorId === actor.id ? " is-selected" : ""}${actor.visible ? "" : " is-hidden"}`}
                    style={clipStyle(time, start, end, row, motion.rows)}
                    onPointerDown={(e) => d.beginClipDrag(e, "actor", actor.id, actor.startFrame)}
                    onContextMenu={(e) => d.openActorContextMenu(e, actor)}
                    title={`${tcName(actor.name)} · ${clipName} · F${fNum(start)} (${actor.speed.toFixed(1)}x)\n${t("左右拖拽调整动作起始帧")}`}
                  >
                    <Footprints className="i" aria-hidden />
                    <span className="ct">{`${tcName(actor.name)} · ${clipName}`}</span>
                    <span className="cs">{`${time.clock(start)}–${time.clock(end - 1)}`}</span>
                  </div>
                );
              })}
            </div>

            {/* vfx */}
            <TrackHead
              icon={<Sparkles className="i sm" aria-hidden />}
              tone="vfx"
              title={t("特效")}
              sub={t("{n} 个片段", { n: studio.items.length })}
              height={hVfx}
              onContextMenu={(e) => d.openTrackMenu(e, "vfx")}
              lead={
                <button
                  type="button"
                  className="disc-btn"
                  aria-expanded={anyVfxExpanded}
                  title={anyVfxExpanded ? t("折叠全部特效子图层") : t("展开全部特效子图层")}
                  aria-label={anyVfxExpanded ? t("折叠全部特效子图层") : t("展开全部特效子图层")}
                  disabled={studio.items.length === 0}
                  onClick={(e) => {
                    e.stopPropagation();
                    d.setExpandedVfx(anyVfxExpanded ? {} : Object.fromEntries(studio.items.map((it) => [it.id, true])));
                  }}
                >
                  <ChevronDown className={`i xs${anyVfxExpanded ? "" : " is-closed"}`} aria-hidden />
                </button>
              }
              trail={
                studio.items.length > 0 && (
                  <button type="button" className="ibtn cmp" title={t("显示/隐藏")} aria-label={t("显示/隐藏")} aria-pressed={!allItemsVisible}
                    onClick={() => { for (const it of studio.items) studio.update(it.id, { visible: !allItemsVisible }); }}>
                    {allItemsVisible ? <Eye className="i sm" aria-hidden /> : <EyeOff className="i sm" aria-hidden />}
                  </button>
                )
              }
            />
            <div className="tl-lane" style={{ height: hVfx }} onContextMenu={(e) => d.openTrackMenu(e, "vfx")}>
              {vfx.placed.map(({ item, start, end, row }) => (
                <div
                  key={item.id}
                  className={`clip vfx${studio.selectedId === item.id ? " is-selected" : ""}${item.visible ? "" : " is-hidden"}`}
                  style={clipStyle(time, start, end, row, vfx.rows)}
                  onPointerDown={(e) => d.beginClipDrag(e, "vfx", item.id, item.startFrame)}
                  onContextMenu={(e) => d.openVfxContextMenu(e, item)}
                  title={`${tcName(item.name)} · F${fNum(start)}\n${t("左右拖拽调整特效触发帧")}`}
                >
                  <Sparkles className="i" aria-hidden />
                  <span className="ct">{tcName(item.name)}</span>
                  {item.socketBinding && (
                    <span className="cs bone">
                      <Link2 className="i xs" aria-hidden />
                      {item.socketBinding.boneName}
                    </span>
                  )}
                  <span className="cs">{`${time.clock(start)}–${time.clock(end - 1)}`}</span>
                </div>
              ))}
            </div>

            {/* vfx sub-layers */}
            {subLayers.map(({ item, layer }) => {
              const start = d.clipStart("vfx", item.id, item.startFrame);
              const solo = d.soloLayer?.itemId === item.id && d.soloLayer.layerId === layer.id;
              const visible = layer.visible !== false;
              const span = layerSpan(item.vfx!.design, layer);
              const from = Math.min(time.last, start + Math.round(span.start * step));
              const toggleSolo = () => {
                d.selectVfx(item.id);
                d.setSoloLayer(solo ? null : { itemId: item.id, layerId: layer.id });
              };
              const toggleVisible = () =>
                studio.dispatchCommand({ type: "vfx.layer.set", id: item.id, layerId: layer.id, field: "visible", value: !visible });
              return (
                <SubLayerRow
                  key={`${item.id}-${layer.id}`}
                  name={layer.name}
                  owner={tcName(item.name)}
                  solo={solo}
                  hidden={!visible}
                  locked={!!layer.locked}
                  onHeadClick={toggleSolo}
                  onToggle={toggleVisible}
                  onMenu={(e, lane) => {
                    const clickedF = d.laneFrameAt(e, lane);
                    openContextMenu(e, [
                      { type: "header", label: t("图层 · {name}", { name: layer.name }) },
                      {
                        label: t("跳转播放头到 F{frame}", { frame: fNum(clickedF) }),
                        icon: <Crosshair size={13} />,
                        onClick: () => { d.setPlaying(false); d.setFrame(clickedF); },
                      },
                      {
                        label: solo ? t("恢复显示全部图层") : t("只看图层「{name}」", { name: layer.name }),
                        icon: <Focus size={13} />,
                        onClick: toggleSolo,
                      },
                      {
                        label: visible ? t("隐藏图层 {name}", { name: layer.name }) : t("显示图层 {name}", { name: layer.name }),
                        icon: visible ? <EyeOff size={13} /> : <Eye size={13} />,
                        disabled: !!layer.locked,
                        onClick: toggleVisible,
                      },
                      { type: "divider" },
                      {
                        label: t("在 F{frame} 发起 AI 定点优化", { frame: fNum(clickedF) }),
                        icon: <MessageSquarePlus size={13} />,
                        onClick: () => d.openFrameEditAt(clickedF),
                      },
                    ]);
                  }}
                  from={from}
                  to={Math.min(time.frames, from + Math.ceil(span.length * step))}
                />
              );
            })}

            {/* sfx */}
            <TrackHead
              icon={<AudioWaveform className="i sm" aria-hidden />}
              tone="sfx"
              title={t("音效")}
              sub={
                [
                  studio.audioClips.length ? listNames(studio.audioClips.map((c) => tcName(c.name))) : "",
                  missing.length ? t("{n} 处还缺声音", { n: missing.length }) : "",
                ].filter(Boolean).join(" · ") || t("把音效拖到这里，或点「加声音」写下想听到的")
              }
              height={hSfx}
              onContextMenu={(e) => d.openTrackMenu(e, "sfx")}
              trail={
                studio.audioClips.length > 0 && (
                  <button type="button" className="ibtn cmp" title={allMuted ? t("全部音轨取消静音") : t("全部音轨静音")}
                    aria-label={allMuted ? t("全部音轨取消静音") : t("全部音轨静音")} aria-pressed={allMuted}
                    onClick={() => studio.muteAudio(studio.audioClips, !allMuted)}>
                    {allMuted ? <VolumeX className="i sm" aria-hidden /> : <Volume2 className="i sm" aria-hidden />}
                  </button>
                )
              }
            />
            <div
              className={`tl-lane${d.audioDropActive ? " is-drop" : ""}`}
              style={{ height: hSfx }}
              onDragOver={d.handleAudioLaneDragOver}
              onDragLeave={() => d.setAudioDropActive(false)}
              onDrop={d.handleAudioLaneDrop}
              onContextMenu={(e) => d.openTrackMenu(e, "sfx")}
            >
              {sfx.placed.map((entry) => {
                if (entry.kind === "clip") {
                  const { clip, start, end, row } = entry, owner = clip.by && d.rowOf(clip.by.row), gone = d.soundGone(clip.audioId);
                  return (
                    <div
                      key={clip.id}
                      className={`clip sfx${d.selectedAudioId === clip.id ? " is-selected" : ""}${clip.muted ? " is-hidden" : ""}${gone ? " is-gone" : ""}`}
                      style={clipStyle(time, start, end, row, sfx.rows)}
                      onPointerDown={(e) => d.beginClipDrag(e, "audio", clip.id, clip.startFrame)}
                      onContextMenu={(e) => d.openAudioContextMenu(e, clip)}
                      title={`${[tcName(clip.name), owner && tcName(owner.name)].filter(Boolean).join(" · ")} · F${fNum(start)}\n${gone ? t("这个声音已经不在音效库里，放不出来，也不能导出。换一个，或把它删掉。") : owner ? t("跟着「{name}」走，单独拖动后就留在你放的地方", { name: tcName(owner.name) }) : t("按帧左右拖拽对齐声画卡点")}`}
                    >
                      {sfx.rows <= 1 && <WaveSvg values={clip.waveform?.length ? clip.waveform : []} />}
                      <span className="sfx-chip-in">
                        {gone ? <AlertTriangle className="i" aria-hidden /> : owner ? <Link2 className="i" aria-hidden /> : <AudioWaveform className="i" aria-hidden />}
                        <span className="ct">{tcName(clip.name)}</span>
                      </span>
                    </div>
                  );
                }
                const { cue, start, end, row } = entry, { goal, making } = cue;
                const own = "cue" in goal ? goal.cue : null;
                const show = () => ("cue" in goal ? d.selectCue(goal.cue) : d.showSound(goal.row, goal.sound));
                const jump = () => { d.setPlaying(false); d.setFrame(cue.frame); };
                const StateIcon = !making ? Music : making.state === "making" ? Loader2 : making.state === "waiting" ? Headphones : X;
                return (
                  <div
                    key={cue.key}
                    role="button"
                    tabIndex={0}
                    aria-label={`${cue.name} · F${fNum(cue.frame)} · ${openState(t, cue)}`}
                    className={`clip sfx is-cue${d.cueDropId === cue.key ? " is-drop" : ""}${own && d.selectedCue?.id === own ? " is-selected" : ""}${making ? ` is-${making.state}` : ""}`}
                    style={clipStyle(time, start, end, row, sfx.rows)}
                    onPointerDown={(e) => own && d.beginClipDrag(e, "cue", own, cue.frame)}
                    onClick={show}
                    onKeyDown={(e) => {
                      if (e.key !== "Enter" && e.key !== " ") return;
                      e.preventDefault();
                      show();
                    }}
                    onMouseEnter={(e) => showCueTip(cue, e.currentTarget)}
                    onMouseLeave={() => setCueTip((cur) => (cur?.cue.key === cue.key ? null : cur))}
                    onDragOver={(e) => { setCueTip(null); d.handleOpenDragOver(e, cue.key); }}
                    onDragLeave={() => d.handleOpenDragLeave(cue.key)}
                    onDrop={(e) => { setCueTip(null); d.handleOpenDrop(e, goal); }}
                    onContextMenu={(e) => {
                      setCueTip(null);
                      openContextMenu(e, [
                        { type: "header", label: t("还缺声音 · {name} (F{frame})", { name: cue.name, frame: fNum(cue.frame) }) },
                        { label: t("跳转播放头到 F{frame}", { frame: fNum(cue.frame) }), icon: <Crosshair size={13} />, onClick: jump },
                        making
                          ? { label: making.state === "waiting" ? t("去试听") : t("看进度"), icon: <Headphones size={13} />, onClick: () => d.onOpenSoundRun(making.run) }
                          : { label: t("做这个声音"), icon: <Sparkles size={13} />, onClick: () => void d.sounds.make(goal, cue.request) },
                        ...(own
                          ? [
                              { type: "divider" as const },
                              { label: t("移除这个空位"), icon: <X size={13} />, onClick: () => void studio.removeAudioCue(own) },
                              { label: t("清除全部空位"), icon: <Trash2 size={13} />, danger: true, onClick: () => void studio.clearAudioCues() },
                            ]
                          : []),
                      ]);
                    }}
                  >
                    <span className="sfx-chip-in">
                      <StateIcon className={`i${making?.state === "making" ? " spin" : ""}`} aria-hidden />
                      <span className="ct">{cue.name}</span>
                    </span>
                  </div>
                );
              })}
            </div>

            {/* notes */}
            <TrackHead
              icon={<Flag className="i sm" aria-hidden />}
              tone="note"
              title={t("帧批注")}
              height={hNote}
              onContextMenu={(e) => d.openTrackMenu(e, "notes")}
              trail={
                <>
                  {d.frameNotes.length > 0 && <span className="tag num">{d.frameNotes.length}</span>}
                  <button type="button" className="ibtn cmp" title={t("在当前帧添加批注 / AI 定点修改")} aria-label={t("添加当前帧批注")}
                    onClick={() => d.openFrameEditAt(frame)}>
                    <Plus className="i sm" aria-hidden />
                  </button>
                </>
              }
            />
            <div className="tl-lane" style={{ height: hNote }} onContextMenu={(e) => d.openTrackMenu(e, "notes")}>
              {d.groupedFrameNotes.map((group) => {
                const fCode = `F${fNum(group.frame)}`;
                const multi = group.notes.length > 1;
                return (
                  <div key={group.frame} className="marker" style={{ left: `${time.x(group.frame)}%` }}>
                    <button
                      type="button"
                      className="flag"
                      onClick={() => d.openFrameEditAt(group.frame, group.latest.comment)}
                      onContextMenu={(e) => d.openNoteMenu(e, group)}
                      title={
                        multi
                          ? t("{frame}（共 {n} 条批注，右键管理）\n{notes}", { frame: fCode, n: group.notes.length, notes: group.tooltipLines })
                          : t("{frame} · {comment}（右键更多操作）", { frame: fCode, comment: group.latest.comment })
                      }
                    >
                      <Flag className="i xs" aria-hidden />
                      <span className="flag-text">{group.latest.comment}</span>
                      {multi && <span className="num">×{group.notes.length}</span>}
                    </button>
                  </div>
                );
              })}
            </div>

            {/* scene end, playhead */}
            <div className="tl-overlay" style={{ left: HEAD_W }} aria-hidden="true">
              <div className="lane-end" style={{ left: `${time.x(time.frames)}%` }} />
              <div className="playhead" style={{ left: `${time.x(frame)}%` }} />
            </div>
          </div>
        </div>
      )}
      {cueTip && createPortal(
        <div className="dr">
          <div
            className="tooltip tl-cue-tip"
            role="tooltip"
            style={{ left: cueTip.left, top: cueTip.top }}
          >
            <div className="tl-cue-tip-head">
              <span className="tl-cue-tip-name">{cueTip.cue.name}</span>
              <span className="num dim">F{fNum(cueTip.cue.frame)}</span>
            </div>
            {cueTip.cue.request && cueTip.cue.request !== cueTip.cue.name && <div className="tl-cue-tip-reason">{cueTip.cue.request}</div>}
            <div className="tl-cue-tip-reason">{openState(t, cueTip.cue)}</div>
            <div className="tl-cue-tip-hint">{t("点击打开 · 拖入音效填充 · 右键更多操作")}</div>
          </div>
        </div>,
        document.body,
      )}
    </section>
  );
}

function SubLayerRow({ name, owner, solo, hidden, locked, onHeadClick, onToggle, onMenu, from, to }: {
  name: string;
  owner: string;
  solo: boolean;
  hidden: boolean;
  locked: boolean;
  onHeadClick: () => void;
  onToggle: () => void;
  onMenu: (e: React.MouseEvent<HTMLElement>, lane: HTMLElement | null) => void;
  /** Frames the layer plays from and to, the first time its phase runs. */
  from: number;
  to: number;
}) {
  const t = useT();
  const { time } = useDirectorContext();
  const laneRef = useRef<HTMLDivElement | null>(null);
  const label = hidden ? t("显示图层 {name}", { name }) : t("隐藏图层 {name}", { name });
  return (
    <>
      <TrackHead
        className={`sub${solo ? " is-focus" : ""}${hidden ? " is-hidden" : ""}`}
        icon={<span className="sub-indent" aria-hidden="true" />}
        tone="vfx"
        title={name}
        sub={owner}
        height={24}
        onClick={onHeadClick}
        onContextMenu={(e) => onMenu(e as React.MouseEvent<HTMLElement>, laneRef.current)}
        trail={
          <button type="button" className="ibtn cmp" title={label} aria-label={label} aria-pressed={hidden} disabled={locked} onClick={onToggle}>
            {hidden ? <EyeOff className="i sm" aria-hidden /> : <Eye className="i sm" aria-hidden />}
          </button>
        }
      />
      <div className="tl-lane sub" ref={laneRef} style={{ height: 24 }} onContextMenu={(e) => onMenu(e, laneRef.current)}>
        <span className={`layer-span${solo ? " is-focus" : ""}${hidden ? " is-hidden" : ""}`} style={{ left: `${time.x(from)}%`, width: `${time.x(to) - time.x(from)}%` }} />
      </div>
    </>
  );
}
