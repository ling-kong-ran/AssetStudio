import { useEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";
import {
  AudioWaveform,
  ChevronDown,
  ChevronFirst,
  ChevronLast,
  ChevronUp,
  Crosshair,
  Eye,
  EyeOff,
  Flag,
  Footprints,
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
import { FPS, LAST_FRAME } from "../sceneLimits";
import { emptyGraph } from "../vfx";
import {
  SCENE_FRAMES,
  collectLayerKeyframes,
  durationFrames,
  fNum,
  formatClock,
  frameX,
  framesPerLane,
} from "./model";
import { classLabel } from "../sfx/model";
import { unfilledLabel, type FoleyCue } from "./foleyCues";
import { useDirectorContext } from "./useDirector";

const SUB_H = 21;
const SUB_GAP = 2;
const ZOOM_MIN = 1;
const ZOOM_MAX = 8;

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

function clipStyle(start: number, end: number, row: number, rows: number): CSSProperties {
  const left = frameX(start);
  const style: CSSProperties = { left: `${left}%`, width: `${Math.max(0.4, frameX(end) - left)}%` };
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

function Head({
  icon,
  tone,
  title,
  sub,
  trail,
  lead,
  height,
  onContextMenu,
  onClick,
  className,
}: {
  icon: ReactNode;
  tone: string;
  title: string;
  sub?: string;
  trail?: ReactNode;
  lead?: ReactNode;
  height: number;
  onContextMenu?: (e: React.MouseEvent) => void;
  onClick?: () => void;
  className?: string;
}) {
  return (
    <div className={`tl-head g-${tone}${className ? ` ${className}` : ""}`} style={{ height }} onContextMenu={onContextMenu} onClick={onClick}>
      {lead}
      {icon}
      <span className="txt">
        <span className="t" title={title}>{title}</span>
        {sub && <span className="s" title={sub}>{sub}</span>}
      </span>
      {trail && (
        <span className="trail" onClick={(e) => e.stopPropagation()}>
          {trail}
        </span>
      )}
    </div>
  );
}

/** Ticks on real frame boundaries: a labelled major tick each second, minor ticks every 10 frames,
    and single-frame ticks once a frame is wide enough to see. */
function Ruler({ pxPerFrame }: { pxPerFrame: number }) {
  const ticks: ReactNode[] = [];
  const everyFrame = pxPerFrame >= 6;
  for (let f = 0; f <= SCENE_FRAMES; f++) {
    const major = f % FPS === 0;
    const minor = f % 10 === 0;
    if (!major && !minor && !everyFrame) continue;
    const left = `${frameX(f)}%`;
    ticks.push(<i key={`t${f}`} className={`tk${major ? " maj" : minor ? "" : " fr"}`} style={{ left }} />);
    const roomAfter = (framesPerLane() - f) * pxPerFrame;
    if (major && roomAfter >= 24) {
      ticks.push(
        <span key={`l${f}`} className="lb" style={{ left }}>
          {f / FPS}s
        </span>,
      );
    }
  }
  return <>{ticks}</>;
}

/** Timeline desk (SPEC §11): transport, timecode, actions, zoom; then a ruler and typed tracks. */
export default function DirectorTimeline() {
  const t = useT();
  const d = useDirectorContext();
  const { studio, frame, compactSplit } = d;
  const HEAD_W = compactSplit ? 136 : 176;
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [viewW, setViewW] = useState(800);
  const [cueTip, setCueTip] = useState<{ cue: FoleyCue; left: number; top: number } | null>(null);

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
    if (cueTip && !d.foleyCues.some((c) => c.id === cueTip.cue.id)) setCueTip(null);
  }, [cueTip, d.foleyCues]);

  const showCueTip = (cue: FoleyCue, el: HTMLElement) => {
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
    const x = (frameX(frame) / 100) * laneW;
    el.scrollLeft = Math.max(0, x - (el.clientWidth - HEAD_W) / 2);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [d.timelineZoom]);

  const laneW = Math.max(1, (viewW - HEAD_W) * d.timelineZoom);
  const pxPerFrame = laneW / framesPerLane();

  // Only actors that carry animation clips have a motion clip; static props have nothing to time.
  const animatedActors = studio.actors.filter((a) => (d.actorMeta[a.id]?.clips?.length ?? 0) > 0);
  const motion = pack(
    animatedActors.map((a) => {
      const start = d.clipStart("actor", a.id, a.startFrame);
      return { id: a.id, start, end: SCENE_FRAMES, actor: a };
    }),
  );
  const vfx = pack(
    studio.items.map((it) => {
      const start = d.clipStart("vfx", it.id, it.startFrame);
      return { id: it.id, start, end: SCENE_FRAMES, item: it };
    }),
  );
  const cueSpan = (cue: FoleyCue) => (cue.soundClass === "ambience" ? durationFrames(2.0) : durationFrames(0.5));
  const sfx = pack([
    ...studio.audioClips.map((c) => {
      const start = d.clipStart("audio", c.id, c.startFrame);
      return { id: c.id, kind: "clip" as const, start, end: Math.min(SCENE_FRAMES, start + durationFrames(c.durationSec)), clip: c };
    }),
    ...d.foleyCues.map((cue) => ({
      id: cue.id,
      kind: "cue" as const,
      start: cue.startFrame,
      end: Math.min(SCENE_FRAMES, cue.startFrame + cueSpan(cue)),
      cue,
    })),
  ]);

  const hMotion = laneHeight(motion.rows, 36);
  const hVfx = laneHeight(vfx.rows, 36);
  const hSfx = laneHeight(sfx.rows, 44);
  const hNote = 28;
  const expandedItems = studio.items.filter((it) => d.expandedVfx[it.id]);
  const subLayers = expandedItems.flatMap((item) =>
    (item.vfx ?? emptyGraph()).layers.map((layer) => ({ item, layer })),
  );
  const anyVfxExpanded = expandedItems.length > 0;

  const allActorsVisible = studio.actors.every((a) => a.visible);
  const allItemsVisible = studio.items.every((it) => it.visible);
  const allMuted = studio.audioClips.length > 0 && studio.audioClips.every((c) => c.muted);
  const zoomBy = (factor: number) => d.setTimelineZoom((z) => Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, Number((z * factor).toFixed(2)))));
  const listNames = (names: string[]) => names.join(" · ");

  return (
    <section
      className={`plate timeline${d.timelineCollapsed ? " is-collapsed" : ""}`}
      aria-label={t("统一四轨 {fps} FPS Sequencer", { fps: String(FPS) })}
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
            onClick={() => { d.setPlaying(false); d.setFrame((f) => Math.min(LAST_FRAME, f + 1)); }}>
            <StepForward className="i" aria-hidden />
          </button>
          {!compactSplit && (
            <button type="button" className="ibtn" title={t("跳至末帧 (F{frame})", { frame: String(LAST_FRAME) })}
              aria-label={t("跳至末帧 F{frame}", { frame: String(LAST_FRAME) })}
              onClick={() => { d.setPlaying(false); d.setFrame(LAST_FRAME); }}>
              <ChevronLast className="i" aria-hidden />
            </button>
          )}
          <button type="button" className={`ibtn${d.loop ? " is-on" : ""}`} title={t("循环播放开关")} aria-label={t("循环播放开关")}
            aria-pressed={d.loop} onClick={() => d.setLoop((v) => !v)}>
            <Repeat2 className="i" aria-hidden />
          </button>
        </div>
        <span className="timecode" title={`F${fNum(frame)} · ${formatClock(frame)} / ${formatClock(LAST_FRAME)}`}>
          <span className="f">F{fNum(frame)}</span>
          <span className="d">·</span>
          {formatClock(frame)}
          {!compactSplit && <span className="d">/ {formatClock(LAST_FRAME)}</span>}
        </span>
        <span className="spacer" />
        <button
          type="button"
          className={`ibtn${d.inlineFoleyOpen ? " is-on" : ""}`}
          title={t("在当前帧添加 AI 配音")}
          aria-label={t("当前帧 AI 配音")}
          aria-pressed={d.inlineFoleyOpen}
          onClick={() => {
            d.setFrameEditPopover(null);
            d.setInlineFoleyOpen((v) => !v);
          }}
        >
          <Music className="i" aria-hidden />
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
        <button
          type="button"
          className="btn btn-secondary has-icon"
          disabled={d.autoFoleyBusy}
          title={t("AI 自动卡点配音")}
          onClick={() => void d.runAutoFoley()}
        >
          {d.autoFoleyBusy ? <Loader2 className="i spin" aria-hidden /> : <Sparkles className="i" aria-hidden />}
          <span className="tl-lbl">{compactSplit ? t("AI配音") : t("AI 自动卡点")}</span>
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
              max={ZOOM_MAX}
              step={0.25}
              value={d.timelineZoom}
              aria-label={t("缩放时间轴")}
              style={{ ["--p" as string]: `${((d.timelineZoom - ZOOM_MIN) / (ZOOM_MAX - ZOOM_MIN)) * 100}%` }}
              onChange={(e) => d.setTimelineZoom(Number(e.target.value))}
            />
          )}
          <button type="button" className="ibtn cmp" title={t("放大")} aria-label={t("放大")} disabled={d.timelineZoom >= ZOOM_MAX} onClick={() => zoomBy(1.5)}>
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
              {t("{fps} FPS · {n} 帧", { fps: String(FPS), n: SCENE_FRAMES })}
            </div>
            <div
              ref={d.rulerTrackRef}
              className="tl-ruler"
              onPointerDown={d.beginScrub}
              onContextMenu={d.openRulerContextMenu}
            >
              <Ruler pxPerFrame={pxPerFrame} />
            </div>

            {/* motion */}
            <Head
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
                    style={clipStyle(start, end, row, motion.rows)}
                    onPointerDown={(e) => d.beginClipDrag(e, "actor", actor.id, actor.startFrame)}
                    onContextMenu={(e) => d.openActorContextMenu(e, actor)}
                    title={`${tcName(actor.name)} · ${clipName} · F${fNum(start)} (${actor.speed.toFixed(1)}x)\n${t("左右拖拽调整动作起始帧")}`}
                  >
                    <Footprints className="i" aria-hidden />
                    <span className="ct">{`${tcName(actor.name)} · ${clipName}`}</span>
                    <span className="cs">{`${formatClock(start)}–${formatClock(end - 1)}`}</span>
                  </div>
                );
              })}
            </div>

            {/* vfx */}
            <Head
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
                  style={clipStyle(start, end, row, vfx.rows)}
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
                  <span className="cs">{`${formatClock(start)}–${formatClock(end - 1)}`}</span>
                </div>
              ))}
            </div>

            {/* vfx sub-layers */}
            {subLayers.map(({ item, layer }) => {
              const start = d.clipStart("vfx", item.id, item.startFrame);
              const focused = d.focusedLayer?.itemId === item.id && d.focusedLayer.layerId === layer.id;
              const layerMenu = (e: React.MouseEvent<HTMLElement>, lane: HTMLElement | null) => {
                const clickedF = d.laneFrameAt(e, lane);
                openContextMenu(e, [
                  { type: "header", label: t("特效子层 · {name} (F{frame})", { name: layer.name, frame: fNum(clickedF) }) },
                  {
                    label: t("跳转播放头到 F{frame}", { frame: fNum(clickedF) }),
                    icon: <Crosshair size={13} />,
                    onClick: () => { d.setPlaying(false); d.setFrame(clickedF); },
                  },
                  {
                    label: focused ? t("取消子层聚焦高亮") : t("在舞台高亮查看此子层"),
                    icon: <Sparkles size={13} />,
                    onClick: () => {
                      d.selectVfx(item.id);
                      d.setFocusedLayer(focused ? null : { itemId: item.id, layerId: layer.id });
                    },
                  },
                  {
                    label: layer.visible ? t("隐藏此子层") : t("显示此子层"),
                    icon: layer.visible ? <EyeOff size={13} /> : <Eye size={13} />,
                    onClick: () => studio.dispatchCommand({ type: "vfx.layer.update", id: item.id, layerId: layer.id, visible: !layer.visible }),
                  },
                  { type: "divider" },
                  {
                    label: t("在 F{frame} 发起 AI 定点优化", { frame: fNum(clickedF) }),
                    icon: <MessageSquarePlus size={13} />,
                    onClick: () => d.openFrameEditAt(clickedF),
                  },
                ]);
              };
              return (
                <SubLayerRow
                  key={`${item.id}-${layer.id}`}
                  name={tc(layer.name)}
                  owner={tcName(item.name)}
                  focused={focused}
                  hidden={!layer.visible}
                  onHeadClick={() => {
                    d.selectVfx(item.id);
                    d.setFocusedLayer((cur) => (cur?.itemId === item.id && cur.layerId === layer.id ? null : { itemId: item.id, layerId: layer.id }));
                  }}
                  onToggle={() => studio.dispatchCommand({ type: "vfx.layer.update", id: item.id, layerId: layer.id, visible: !layer.visible })}
                  onMenu={layerMenu}
                  keys={collectLayerKeyframes(layer).map((lf) => Math.min(LAST_FRAME, start + lf))}
                  onKey={(f) => { d.setPlaying(false); d.setFrame(f); }}
                  onKeyMenu={(e, f) =>
                    openContextMenu(e, [
                      { type: "header", label: t("关键帧 · {name} F{frame}", { name: layer.name, frame: fNum(f) }) },
                      { label: t("跳转到关键帧 F{frame}", { frame: fNum(f) }), icon: <Crosshair size={13} />, onClick: () => { d.setPlaying(false); d.setFrame(f); } },
                      { label: t("AI 在 F{frame} 优化此帧效果", { frame: fNum(f) }), icon: <MessageSquarePlus size={13} />, onClick: () => d.openFrameEditAt(f) },
                    ])
                  }
                  keyTitle={(f) => t("关键帧 F{frame}（点击跳转 / 右键更多）", { frame: String(f) })}
                  toggleLabel={t("切换子图层显示")}
                />
              );
            })}

            {/* sfx */}
            <Head
              icon={<AudioWaveform className="i sm" aria-hidden />}
              tone="sfx"
              title={t("音效")}
              sub={
                studio.audioClips.length && d.foleyCues.length
                  ? `${listNames(studio.audioClips.map((c) => tcName(c.name)))} · ${t("{n} 个音效空位等待声音", { n: d.foleyCues.length })}`
                  : studio.audioClips.length
                    ? listNames(studio.audioClips.map((c) => tcName(c.name)))
                    : d.foleyCues.length
                      ? t("{n} 个音效空位等待声音", { n: d.foleyCues.length })
                      : t("从内容浏览器拖拽 SFX 到此处，或点击「AI 自动卡点配音」")
              }
              height={hSfx}
              onContextMenu={(e) => d.openTrackMenu(e, "sfx")}
              trail={
                studio.audioClips.length > 0 && (
                  <button type="button" className="ibtn cmp" title={allMuted ? t("全部音轨取消静音") : t("全部音轨静音")}
                    aria-label={allMuted ? t("全部音轨取消静音") : t("全部音轨静音")} aria-pressed={allMuted}
                    onClick={() => { for (const c of studio.audioClips) studio.updateAudio(c.id, { muted: !allMuted }); }}>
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
                  const { clip, start, end, row } = entry;
                  return (
                    <div
                      key={clip.id}
                      className={`clip sfx${d.selectedAudioId === clip.id ? " is-selected" : ""}${clip.muted ? " is-hidden" : ""}`}
                      style={clipStyle(start, end, row, sfx.rows)}
                      onPointerDown={(e) => d.beginClipDrag(e, "audio", clip.id, clip.startFrame)}
                      onContextMenu={(e) => d.openAudioContextMenu(e, clip)}
                      title={`${tcName(clip.name)} · F${fNum(start)}\n${t("按帧左右拖拽对齐声画卡点")}`}
                    >
                      {sfx.rows <= 1 && <WaveSvg values={clip.waveform?.length ? clip.waveform : []} />}
                      <span className="sfx-chip-in">
                        <AudioWaveform className="i" aria-hidden />
                        <span className="ct">{tcName(clip.name)}</span>
                      </span>
                    </div>
                  );
                }
                const { cue, start, end, row } = entry;
                const label = classLabel(cue.soundClass) || tcName(cue.name);
                return (
                  <div
                    key={cue.id}
                    role="button"
                    tabIndex={0}
                    aria-label={t("{name} · F{frame} · 还没有声音：{reason}", { name: tcName(cue.name), frame: fNum(cue.startFrame), reason: unfilledLabel(cue.unfilledReason) })}
                    className={`clip sfx is-cue${d.cueDropId === cue.id ? " is-drop" : ""}`}
                    style={clipStyle(start, end, row, sfx.rows)}
                    onClick={() => { d.setPlaying(false); d.setFrame(cue.startFrame); }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        d.setPlaying(false);
                        d.setFrame(cue.startFrame);
                      }
                    }}
                    onMouseEnter={(e) => showCueTip(cue, e.currentTarget)}
                    onMouseLeave={() => setCueTip((cur) => (cur?.cue.id === cue.id ? null : cur))}
                    onFocus={(e) => showCueTip(cue, e.currentTarget)}
                    onBlur={() => setCueTip((cur) => (cur?.cue.id === cue.id ? null : cur))}
                    onDragOver={(e) => { setCueTip(null); d.handleCueDragOver(e, cue.id); }}
                    onDragLeave={() => d.handleCueDragLeave(cue.id)}
                    onDrop={(e) => { setCueTip(null); d.handleCueDrop(e, cue); }}
                    onContextMenu={(e) => {
                      setCueTip(null);
                      openContextMenu(e, [
                        { type: "header", label: t("音效空位 · {name} (F{frame})", { name: tcName(cue.name), frame: fNum(cue.startFrame) }) },
                        { label: t("跳转播放头到 F{frame}", { frame: fNum(cue.startFrame) }), icon: <Crosshair size={13} />, onClick: () => { d.setPlaying(false); d.setFrame(cue.startFrame); } },
                        { label: t("重新自动卡点配音"), icon: <Sparkles size={13} />, disabled: d.autoFoleyBusy, onClick: () => void d.runAutoFoley() },
                        { type: "divider" },
                        { label: t("移除这个空位"), icon: <X size={13} />, onClick: () => d.removeAudioCue(cue.id) },
                        { label: t("清除全部空位"), icon: <Trash2 size={13} />, danger: true, onClick: () => d.clearAudioCues() },
                      ]);
                    }}
                  >
                    <span className="sfx-chip-in">
                      <AudioWaveform className="i" aria-hidden />
                      <span className="ct">{label}</span>
                    </span>
                  </div>
                );
              })}
            </div>

            {/* notes */}
            <Head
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
                  <div key={group.frame} className="marker" style={{ left: `${frameX(group.frame)}%` }}>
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
              <div className="lane-end" style={{ left: `${frameX(SCENE_FRAMES)}%` }} />
              <div className="playhead" style={{ left: `${frameX(frame)}%` }} />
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
              <span className="tl-cue-tip-name">{tcName(cueTip.cue.name)}</span>
              <span className="num dim">F{fNum(cueTip.cue.startFrame)}</span>
            </div>
            <div className="tl-cue-tip-reason">
              {t("还没有声音：{reason}", { reason: unfilledLabel(cueTip.cue.unfilledReason) })}
            </div>
            <div className="tl-cue-tip-hint">{t("点击跳转 · 拖入音效填充 · 右键更多操作")}</div>
          </div>
        </div>,
        document.body,
      )}
    </section>
  );
}

function SubLayerRow({
  name,
  owner,
  focused,
  hidden,
  onHeadClick,
  onToggle,
  onMenu,
  keys,
  onKey,
  onKeyMenu,
  keyTitle,
  toggleLabel,
}: {
  name: string;
  owner: string;
  focused: boolean;
  hidden: boolean;
  onHeadClick: () => void;
  onToggle: () => void;
  onMenu: (e: React.MouseEvent<HTMLElement>, lane: HTMLElement | null) => void;
  keys: number[];
  onKey: (f: number) => void;
  onKeyMenu: (e: React.MouseEvent, f: number) => void;
  keyTitle: (f: number) => string;
  toggleLabel: string;
}) {
  const laneRef = useRef<HTMLDivElement | null>(null);
  return (
    <>
      <Head
        className={`sub${focused ? " is-focus" : ""}${hidden ? " is-hidden" : ""}`}
        icon={<span className="sub-indent" aria-hidden="true" />}
        tone="vfx"
        title={name}
        sub={owner}
        height={24}
        onClick={onHeadClick}
        onContextMenu={(e) => onMenu(e as React.MouseEvent<HTMLElement>, laneRef.current)}
        trail={
          <button type="button" className="ibtn cmp" title={toggleLabel} aria-label={toggleLabel} aria-pressed={hidden} onClick={onToggle}>
            {hidden ? <EyeOff className="i sm" aria-hidden /> : <Eye className="i sm" aria-hidden />}
          </button>
        }
      />
      <div className="tl-lane sub" ref={laneRef} style={{ height: 24 }} onContextMenu={(e) => onMenu(e, laneRef.current)}>
        {keys.map((f, i) => (
          <span
            key={`${f}-${i}`}
            className={`key${focused ? " sel" : ""}`}
            style={{ left: `${frameX(f)}%` }}
            title={keyTitle(f)}
            onClick={(e) => {
              e.stopPropagation();
              onKey(f);
            }}
            onContextMenu={(e) => onKeyMenu(e, f)}
          />
        ))}
      </div>
    </>
  );
}
