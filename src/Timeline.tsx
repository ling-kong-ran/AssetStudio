import { Fragment, useEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent } from "react";
import {
  ChevronDown,
  ChevronFirst,
  ChevronLast,
  ChevronRight,
  Columns3,
  Copy,
  Crosshair,
  Eye,
  EyeOff,
  Focus,
  GripVertical,
  Layers2,
  Layers3,
  Link2,
  MessageSquarePlus,
  Pause,
  Play,
  Repeat2,
  RotateCcw,
  StepBack,
  StepForward,
  Timer,
  Trash2,
} from "lucide-react";
import { openContextMenu } from "./ContextMenu";
import type { CommandResult, ItemPatch, WorkspaceCommand } from "./commandBus";
import { tcName, useT } from "./i18n";
import { FPS } from "./sceneLimits";
import type { SceneItem } from "./types";
import type { FrameNote } from "./useFrameNotes";
import { layerSpan, markerFrame, phaseStart, previewLength, type VfxGraph, type VfxLayer } from "./vfx";
import { kindLabel } from "./vfxLabels";

export function timecode(frame: number) {
  return [Math.floor(frame / FPS), frame % FPS]
    .map((value) => String(value).padStart(2, "0"))
    .join(":");
}

interface Props {
  items: SceneItem[];
  selectedId: string | null;
  activeLayerId: string | null;
  soloLayerId: string | null;
  frame: number;
  playing: boolean;
  loop: boolean;
  seek: (frame: number) => void;
  togglePlay: () => void;
  toggleLoop: () => void;
  select: (id: string | null) => void;
  toggleVisible: (item: SceneItem) => void;
  onDispatchCommand: (command: WorkspaceCommand) => CommandResult;
  onSelectLayer: (itemId: string, layerId: string | null) => void;
  /** Shows one layer alone, or everything again. The design stays as it is. */
  onSoloLayer: (itemId: string, layerId: string) => void;
  /** Sets one field of a layer after the design was checked with it. */
  onSetLayer: (itemId: string, layerId: string, field: "start" | "length" | "visible", value: number | boolean) => void;
  onArrangeCompare: () => void;
  onStackCenter: () => void;
  onBeginEdit: (id: string) => void;
  onUpdatePreview: (id: string, patch: ItemPatch) => void;
  onCommitEdit: () => void;
  onNotify: (message: string) => void;
  notes: FrameNote[];
  notesOpen: boolean;
  onToggleNotes: () => void;
  onSelectNote: (note: FrameNote) => void;
  lastFrame: number;
  length: number;
  reviewPause: boolean;
  onReviewPause: (value: boolean) => void;
}

const clamp = (value: number, low: number, high: number) => Math.max(low, Math.min(high, Math.round(value)));
type Playback = Pick<Props, "frame" | "length" | "loop" | "playing" | "seek" | "togglePlay" | "toggleLoop"> & { end: number };

export function PlaybackControls({ frame, length, loop, playing, seek, togglePlay, toggleLoop, end }: Playback) {
  const t = useT();
  return (
    <div className="transport">
      <button
        title={t("跳到开头")}
        aria-label={t("跳到开头")}
        onClick={() => seek(0)}
      >
        <ChevronFirst />
      </button>
      <button
        title={t("上一帧")}
        aria-label={t("上一帧")}
        onClick={() => seek(frame - 1)}
      >
        <StepBack />
      </button>
      <button
        className="transport-play"
        title={playing ? t("暂停场景") : t("播放场景")}
        aria-label={playing ? t("暂停场景") : t("播放场景")}
        disabled={!length}
        onClick={togglePlay}
      >
        {playing ? <Pause /> : <Play />}
      </button>
      <button
        title={t("下一帧")}
        aria-label={t("下一帧")}
        onClick={() => seek(Math.min(end, frame + 1))}
      >
        <StepForward />
      </button>
      <button
        title={t("跳到结尾")}
        aria-label={t("跳到结尾")}
        onClick={() => seek(end)}
      >
        <ChevronLast />
      </button>
      <button
        title={t("循环播放")}
        aria-label={t("循环播放")}
        aria-pressed={loop}
        className={loop ? "active" : ""}
        onClick={toggleLoop}
      >
        <Repeat2 />
      </button>
    </div>
  );
}

const F3 = (frame: number) => String(frame).padStart(3, "0");

/** Follows the pointer from a press to its release; `move` gets the way in frames. */
function track(e: ReactPointerEvent, last: number, lane: Element | null | undefined, move: (frames: number) => void, end: (moved: boolean) => void) {
  const width = lane?.getBoundingClientRect().width || 1;
  const from = e.clientX;
  let moved = false;
  const onMove = (ev: PointerEvent) => {
    if (!moved && Math.abs(ev.clientX - from) <= 4) return;
    moved = true;
    move(Math.round(((ev.clientX - from) / width) * last));
  };
  const onUp = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    end(moved);
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);
}

export default function Timeline({
  items, selectedId, activeLayerId, soloLayerId, frame, playing, loop, seek, togglePlay, toggleLoop, select, toggleVisible,
  onDispatchCommand, onSelectLayer, onSoloLayer, onSetLayer, onArrangeCompare, onStackCenter, onBeginEdit, onUpdatePreview,
  onCommitEdit, onNotify, notes, notesOpen, onToggleNotes, onSelectNote, lastFrame, length, reviewPause, onReviewPause,
}: Props) {
  const t = useT();
  // While an effect is dragged the scale stays, or its bar would run away from the pointer.
  const [held, setHeld] = useState<number | null>(null);
  const last = held ?? lastFrame;
  const end = Math.max(0, length - 1);
  const selectedGraph = items.find((item) => item.id === selectedId)?.vfx;
  const info = [
    length ? timecode(end) : "—", FPS + " fps",
    t("画布 {s} s", { s: ((lastFrame + 1) / FPS).toFixed(2) }),
    selectedGraph && t("选中 {s} s", { s: (previewLength(selectedGraph.design) / FPS).toFixed(2) }),
  ].filter(Boolean).join(" · ");
  const clampFrame = (value: number) => clamp(value, 0, last);
  const at = (value: number) => Math.min(1, value / last) * 100 + "%";
  const clientXToFrame = (clientX: number, rect: DOMRect) => (rect.width <= 0 ? 0 : clampFrame(((clientX - rect.left) / rect.width) * last));
  // The layers of the selected effect are open; any row can be opened and closed by hand.
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [hoverFrame, setHoverFrame] = useState<number | null>(null);
  const [sliding, setSliding] = useState<{ id: string; start: number } | null>(null);
  const [timing, setTiming] = useState<{ itemId: string; layerId: string; start: number; length: number } | null>(null);
  const scrubbing = useRef(false);

  useEffect(() => {
    if (selectedId) setExpanded({ [selectedId]: true });
  }, [selectedId]);
  const isExpanded = (id: string) => expanded[id] ?? id === selectedId;
  const toggleExpand = (id: string) => setExpanded((prev) => ({ ...prev, [id]: !isExpanded(id) }));
  const selectedItem = items.find((it) => it.id === selectedId) ?? null;

  const startLaneScrub = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const go = (x: number) => {
      const next = clientXToFrame(x, rect);
      seek(next);
      setHoverFrame(next);
    };
    scrubbing.current = true;
    go(e.clientX);
    const onMove = (ev: PointerEvent) => go(ev.clientX);
    const onUp = () => {
      scrubbing.current = false;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  };
  const updateLaneHover = (e: ReactMouseEvent<HTMLDivElement>) =>
    setHoverFrame(clientXToFrame(e.clientX, e.currentTarget.getBoundingClientRect()));

  function slideItem(e: ReactPointerEvent<HTMLButtonElement>, item: SceneItem) {
    if (e.button !== 0 || !item.visible) return;
    e.stopPropagation();
    let start = item.startFrame;
    let begun = false;
    track(e, last, e.currentTarget.parentElement, (frames) => {
      if (!begun) {
        onBeginEdit(item.id);
        setHeld(last);
      }
      begun = true;
      start = clampFrame(item.startFrame + frames);
      setSliding({ id: item.id, start });
      onUpdatePreview(item.id, { startFrame: start });
    }, (moved) => {
      setSliding(null);
      setHeld(null);
      if (!moved) return;
      onCommitEdit();
      onNotify(t("已调整起始帧至 F{frame}", { frame: F3(start) }));
    });
  }

  /** Drags the bar of a layer: its start, or with `resize` its length. The design is changed once, at the end. */
  function dragLayer(e: ReactPointerEvent<HTMLElement>, item: SceneItem, graph: VfxGraph, layer: VfxLayer, resize: boolean) {
    if (e.button !== 0) return;
    e.stopPropagation();
    select(item.id);
    onSelectLayer(item.id, layer.id);
    if (layer.locked) return;
    const phase = graph.design.phases.find((p) => p.id === layer.phase)!;
    // First frame of the layer in its phase; it has to lie inside the phase.
    const begin = layerSpan(graph.design, layer).start - phaseStart(graph.design, layer.phase);
    let next = { start: layer.start, length: layer.length };
    track(e, last, e.currentTarget.closest(".sub-track-area"), (frames) => {
      next = resize
        ? { start: layer.start, length: clamp(layer.length + frames, 1, Infinity) }
        : { start: layer.start + clamp(begin + frames, 0, phase.frames - 1) - begin, length: layer.length };
      setTiming({ itemId: item.id, layerId: layer.id, ...next });
    }, () => {
      setTiming(null);
      if (next.start !== layer.start) onSetLayer(item.id, layer.id, "start", next.start);
      else if (next.length !== layer.length) onSetLayer(item.id, layer.id, "length", next.length);
    });
  }

  const cursors = (
    <>
      {hoverFrame !== null && <i className="track-hover-line" style={{ left: at(hoverFrame) }} />}
      <i className="track-cursor" style={{ left: at(frame) }} />
    </>
  );

  return (
    <section className="timeline" aria-label={t("场景时间轴")}>
      <header className="time-head">
        <h2>
          <Timer size={16} /> <span>{t("时间轴")}</span>
        </h2>
        {selectedItem?.vfx && (
          <span className="time-layer-pill" title={t("时间轴")}>
            {t("分层编辑 · {name}（{n} 层）", { name: tcName(selectedItem.name), n: selectedItem.vfx.layers.length })}
          </span>
        )}
        {items.length > 1 && (
          <div className="time-layout-actions">
            <button
              type="button"
              className="time-chip-btn"
              title={t("将场景内多个特效沿 X 轴横向错开，方便并排对比")}
              onClick={onArrangeCompare}
            >
              <Columns3 size={12} /> <span>{t("横向对比")}</span>
            </button>
            <button
              type="button"
              className="time-chip-btn"
              title={t("将多个特效归零叠合在原点，组合成一个复合特效")}
              onClick={onStackCenter}
            >
              <Layers2 size={12} /> <span>{t("居中叠合")}</span>
            </button>
          </div>
        )}
        <button
          type="button"
          className={
            "time-chip-btn time-note-btn " +
            (notesOpen ? "is-open " : "") +
            (notes.some((n) => n.status === "in_progress")
              ? "is-ai-active"
              : notes.some((n) => n.status === "open")
                ? "has-open"
                : "")
          }
          title={t("在当前帧标记 AI 修改留言，或打开逐帧批注面板")}
          aria-label={t("逐帧批注留言")}
          aria-pressed={notesOpen}
          onClick={onToggleNotes}
        >
          <MessageSquarePlus size={12} />
          <span>{t("帧批注")}</span>
          {notes.length > 0 && (
            <b className="time-note-count">{notes.length}</b>
          )}
        </button>
        <PlaybackControls {...{ frame, length, loop, playing, seek, togglePlay, toggleLoop, end }} />
        <output aria-label={t("当前时间码")} className="timecode" title={info}>
          {timecode(frame)} <small>/ {t("{s} s · {n} 帧", { s: (length / FPS).toFixed(2), n: String(length) })}</small>
        </output>
      </header>
      <div
        className="track-list"
        onMouseLeave={() => {
          if (!scrubbing.current) setHoverFrame(null);
        }}
      >
        <div className="timeline-row ruler-row">
          <div className="track-label">
            <Layers3 size={13} /> {t("实例轨道")} <span>{items.length}</span>
          </div>
          <div
            className="ruler"
            onMouseMove={updateLaneHover}
            onContextMenu={(e) => {
              const clickedF = clientXToFrame(
                e.clientX,
                e.currentTarget.getBoundingClientRect(),
              );
              openContextMenu(e, [
                {
                  type: "header",
                  label: t("特效时间轴 · F{frame} ({time})", { frame: F3(clickedF), time: timecode(clickedF) }),
                },
                {
                  label: t("跳转播放头到 F{frame}", { frame: F3(clickedF) }),
                  icon: <Crosshair size={13} />,
                  onClick: () => seek(clickedF),
                },
                {
                  label: playing ? t("暂停播放") : t("开始播放"),
                  icon: playing ? <Pause size={13} /> : <Play size={13} />,
                  shortcut: "Space",
                  disabled: !length,
                  onClick: togglePlay,
                },
                {
                  label: t("评审循环停顿 0.5 s"),
                  icon: reviewPause ? <Pause size={13} /> : <Play size={13} />,
                  onClick: () => onReviewPause(!reviewPause),
                },
                {
                  label: loop ? t("关闭循环播放") : t("开启循环播放"),
                  icon: <Repeat2 size={13} />,
                  onClick: toggleLoop,
                },
                { type: "divider" },
                {
                  label: notesOpen ? t("关闭逐帧批注面板") : t("打开逐帧批注留言"),
                  icon: <MessageSquarePlus size={13} />,
                  onClick: () => {
                    seek(clickedF);
                    onToggleNotes();
                  },
                },
                ...(items.length >= 2
                  ? [
                      {
                        label: t("多特效并排对比"),
                        icon: <Columns3 size={13} />,
                        onClick: onArrangeCompare,
                      },
                    ]
                  : []),
                ...(items.length >= 2
                  ? [
                      {
                        label: t("多特效居中叠合"),
                        icon: <Layers2 size={13} />,
                        onClick: onStackCenter,
                      },
                    ]
                  : []),
                { type: "divider" },
                {
                  label: t("跳到开头 (F000)"),
                  icon: <ChevronFirst size={13} />,
                  onClick: () => seek(0),
                },
                {
                  label: t("跳到结尾 (F{frame})", { frame: String(end) }),
                  icon: <ChevronLast size={13} />,
                  onClick: () => seek(end),
                },
              ]);
            }}
          >
            <div className="ruler-ticks" aria-hidden="true" />
            <div className="ruler-labels">
              {[0, 1, 2, 3, 4, 5].map((part) => (
                <span key={part}>{(part * (last + 1)) / 6 / FPS}s</span>
              ))}
            </div>
            <input
              type="range"
              aria-label={t("时间游标")}
              min="0"
              max={last}
              value={frame}
              onChange={(e) => seek(Number(e.target.value))}
            />
            {hoverFrame !== null && (
              <div
                className="ruler-hover-badge"
                style={{ left: at(hoverFrame) }}
              >
                F{String(hoverFrame).padStart(3, "0")}
              </div>
            )}
            <i
              className="ruler-cursor"
              style={{ left: at(frame) }}
            />
            {notes.map((note) => (
              <button
                key={note.id}
                type="button"
                className={`ruler-note-pin is-${note.status}`}
                style={{ left: at(note.frame) }}
                title={t("F{frame} · {target}：{comment}", { frame: F3(note.frame), target: (note.itemName || t("场景")) + (note.layerName ? " / " + note.layerName : ""), comment: note.comment })}
                aria-label={t("定位到第 {frame} 帧批注", { frame: String(note.frame) })}
                onClick={() => onSelectNote(note)}
                onContextMenu={(e) =>
                  openContextMenu(e, [
                    { type: "header", label: t("帧批注 · F{frame}", { frame: F3(note.frame) }) },
                    {
                      label: t("跳转并查看第 {frame} 帧批注", { frame: String(note.frame) }),
                      icon: <MessageSquarePlus size={13} />,
                      onClick: () => {
                        seek(note.frame);
                        onSelectNote(note);
                      },
                    },
                  ])
                }
              />
            ))}
          </div>
        </div>
        {items.map((item) => {
          const graph = item.vfx;
          const open = !!graph && isExpanded(item.id);
          const name = tcName(item.name);
          const start = sliding?.id === item.id ? sliding.start : item.startFrame;
          const length = graph ? previewLength(graph.design) : 0;
          const end = Math.min(last, start + length);
          return (
            <Fragment key={item.id}>
              <div
                className={"timeline-row " + (item.id === selectedId ? "selected" : "")}
                onContextMenu={(e) => {
                  select(item.id);
                  onSelectLayer(item.id, null);
                  openContextMenu(e, [
                    { type: "header", label: t("特效轨道 · {name}", { name }) },
                    {
                      label: open ? t("收起内部分层") : t("展开内部分层"),
                      icon: open ? <ChevronDown size={13} /> : <ChevronRight size={13} />,
                      onClick: () => toggleExpand(item.id),
                    },
                    {
                      label: t("对齐起始帧到播放头 (F{frame})", { frame: F3(frame) }),
                      icon: <Crosshair size={13} />,
                      onClick: () => onDispatchCommand({ type: "item.update", id: item.id, patch: { startFrame: frame } }),
                    },
                    {
                      label: t("起始帧归零 (F000)"),
                      icon: <RotateCcw size={13} />,
                      disabled: item.startFrame === 0,
                      onClick: () => onDispatchCommand({ type: "item.update", id: item.id, patch: { startFrame: 0 } }),
                    },
                    {
                      label: t("复制此特效轨道"),
                      icon: <Copy size={13} />,
                      onClick: () => onDispatchCommand({ type: "item.duplicate", id: item.id }),
                    },
                    { type: "divider" },
                    {
                      label: item.visible ? t("隐藏此特效") : t("显示此特效"),
                      icon: item.visible ? <EyeOff size={13} /> : <Eye size={13} />,
                      onClick: () => toggleVisible(item),
                    },
                    { type: "divider" },
                    {
                      label: t("删除此特效"),
                      icon: <Trash2 size={13} />,
                      danger: true,
                      onClick: () => onDispatchCommand({ type: "item.remove", id: item.id }),
                    },
                  ]);
                }}
              >
                <div className="track-label">
                  <button
                    type="button"
                    className="track-expand-btn"
                    title={open ? t("收起内部分层") : t("展开内部分层")}
                    aria-label={open ? t("收起分层 {name}", { name }) : t("展开分层 {name}", { name })}
                    aria-expanded={open}
                    onClick={() => toggleExpand(item.id)}
                  >
                    {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                  </button>
                  <button
                    type="button"
                    title={item.visible ? t("隐藏轨道") : t("显示轨道")}
                    aria-label={item.visible ? t("隐藏 {name}", { name }) : t("显示 {name}", { name })}
                    onClick={() => toggleVisible(item)}
                  >
                    {item.visible ? <Eye size={13} /> : <EyeOff size={13} />}
                  </button>
                  <button
                    type="button"
                    className="track-name"
                    onClick={() => {
                      select(item.id);
                      onSelectLayer(item.id, null);
                    }}
                  >
                    {name}
                  </button>
                </div>
                <div
                  className="track-area"
                  onMouseMove={updateLaneHover}
                  onPointerDown={(e) => {
                    if (!(e.target as HTMLElement).closest("button")) startLaneScrub(e);
                  }}
                >
                  <button
                    type="button"
                    disabled={!item.visible}
                    className={"clip " + (sliding?.id === item.id ? "is-sliding" : "")}
                    aria-label={t("选中轨道 {name}", { name })}
                    title={t("点击选中 · 左右拖拽调整起始帧（当前 F{frame}）", { frame: F3(item.startFrame) })}
                    style={{ left: at(start), width: at(end - start), color: item.color }}
                    onPointerDown={(e) => slideItem(e, item)}
                    onClick={(e) => {
                      e.stopPropagation();
                      select(item.id);
                      onSelectLayer(item.id, null);
                    }}
                  >
                    {graph && graph.design.phases.slice(1).map((phase) => (
                      <span key={phase.id} className="clip-phase" aria-hidden="true"
                        style={{ left: (phaseStart(graph.design, phase.id) / Math.max(1, end - start)) * 100 + "%" }}>{phase.id}</span>
                    ))}
                    <GripVertical size={11} className="clip-grip" aria-hidden="true" />
                    <span className="clip-title">{name}</span>
                    {item.socketBinding && (
                      <span className="clip-socket-tag" title={t("已绑定骨骼挂点：{bone}", { bone: item.socketBinding.boneName })}>
                        <Link2 size={9} /> {item.socketBinding.boneName}
                      </span>
                    )}
                    {start > 0 && <span className="clip-start-tag">F{F3(start)}</span>}
                  </button>
                  {sliding?.id === item.id && (
                    <div className="drag-frame-pill" style={{ left: at(start) }}>{t("起始 F{frame}", { frame: F3(start) })}</div>
                  )}
                  {graph && Object.keys(graph.design.markers).map((id) => {
                    const when = start + markerFrame(graph.design, id);
                    return (
                      <button key={id} type="button" className="clip-marker" style={{ left: at(when) }}
                        title={t("触发点 {name} · F{frame}", { name: id, frame: F3(when) })} aria-label={t("跳到触发点 {name}", { name: id })}
                        onClick={() => seek(when)}><span aria-hidden="true" /></button>
                    );
                  })}
                  {cursors}
                </div>
              </div>
              {open && graph.layers.map((layer) => {
                const visible = layer.visible !== false;
                const focused = item.id === selectedId && activeLayerId === layer.id;
                const solo = item.id === selectedId && soloLayerId === layer.id;
                const moved = timing?.itemId === item.id && timing.layerId === layer.id ? timing : null;
                const span = layerSpan(graph.design, moved ? { ...layer, ...moved } : layer);
                const phase = graph.design.phases.find((p) => p.id === layer.phase)!;
                const toggle = () => onSetLayer(item.id, layer.id, "visible", !visible);
                return (
                  <div
                    key={layer.id}
                    className={"timeline-row timeline-subrow " + (visible && item.visible ? "" : "is-muted ") + (focused ? "is-focused" : "")}
                    onContextMenu={(e) => {
                      const lane = e.currentTarget.querySelector(".sub-track-area")!;
                      const clicked = clientXToFrame(e.clientX, lane.getBoundingClientRect());
                      select(item.id);
                      onSelectLayer(item.id, layer.id);
                      openContextMenu(e, [
                        { type: "header", label: t("图层 · {name}", { name: layer.name }) },
                        {
                          label: t("跳转播放头到 F{frame}", { frame: F3(clicked) }),
                          icon: <Crosshair size={13} />,
                          onClick: () => seek(clicked),
                        },
                        {
                          label: solo ? t("恢复显示全部图层") : t("只看图层「{name}」", { name: layer.name }),
                          icon: <Focus size={13} />,
                          onClick: () => onSoloLayer(item.id, layer.id),
                        },
                        {
                          label: visible ? t("隐藏图层 {name}", { name: layer.name }) : t("显示图层 {name}", { name: layer.name }),
                          icon: visible ? <EyeOff size={13} /> : <Eye size={13} />,
                          disabled: !!layer.locked,
                          onClick: toggle,
                        },
                      ]);
                    }}
                  >
                    <div className="track-label sub-label">
                      <span className="sub-branch" aria-hidden="true" />
                      <button type="button" disabled={!!layer.locked} title={visible ? t("隐藏该图层") : t("显示该图层")}
                        aria-label={visible
                          ? t("时间轴隐藏图层 {item} {layer}", { item: name, layer: layer.name })
                          : t("时间轴显示图层 {item} {layer}", { item: name, layer: layer.name })}
                        onClick={toggle}>
                        {visible ? <Eye size={11} /> : <EyeOff size={11} />}
                      </button>
                      <button type="button" className={"sub-solo-btn " + (solo ? "active" : "")} aria-pressed={solo}
                        title={t("只看这个图层，不改变特效")} aria-label={t("只看图层「{name}」", { name: layer.name })}
                        onClick={() => onSoloLayer(item.id, layer.id)}>
                        S
                      </button>
                      <button type="button" className="sub-layer-name" aria-pressed={focused} title={t("在右侧编辑「{name}」", { name: layer.name })}
                        onClick={() => {
                          select(item.id);
                          onSelectLayer(item.id, focused ? null : layer.id);
                        }}>
                        <strong>{layer.name}</strong>
                        <small>{kindLabel(layer.kind)}</small>
                      </button>
                    </div>
                    <div
                      className="track-area sub-track-area"
                      onMouseMove={updateLaneHover}
                      onPointerDown={(e) => {
                        if ((e.target as HTMLElement).closest(".sub-clip, .sub-note-pin")) return;
                        startLaneScrub(e);
                      }}
                    >
                      {Array.from({ length: phase.repeats }, (_, lap) => {
                        const from = item.startFrame + span.start + lap * phase.frames;
                        const width = at(Math.min(last, from + span.length) - from);
                        if (lap) return <div key={lap} className="sub-clip is-repeat" aria-hidden="true" style={{ left: at(from), width, color: item.color }} />;
                        return (
                          <div key={lap} className={"sub-clip" + (moved ? " is-sliding" : "") + (layer.locked ? " is-locked" : "")}
                            style={{ left: at(from), width, color: item.color }}
                            title={layer.locked ? t("已锁定") : t("拖动调整开始时间，拖右边缘调整长度")}
                            onPointerDown={(e) => dragLayer(e, item, graph, layer, false)}>
                            <span className="sub-clip-end" onPointerDown={(e) => dragLayer(e, item, graph, layer, true)} />
                          </div>
                        );
                      })}
                      {moved && (
                        <div className="drag-frame-pill" style={{ left: at(clampFrame(item.startFrame + span.start)) }}>
                          {t("F{from} 起，{length} 帧", { from: String(span.start), length: String(span.length) })}
                        </div>
                      )}
                      {notes.filter((n) => n.itemId === item.id && n.layerId === layer.id).map((note) => (
                        <button
                          key={note.id}
                          type="button"
                          className={`sub-note-pin is-${note.status}`}
                          style={{ left: at(note.frame) }}
                          title={t("F{frame} 批注：{comment}", { frame: F3(note.frame), comment: note.comment })}
                          aria-label={t("{item} {layer} 第{frame}帧批注", { item: name, layer: layer.name, frame: String(note.frame) })}
                          onClick={(e) => {
                            e.stopPropagation();
                            onSelectNote(note);
                          }}
                        />
                      ))}
                      {cursors}
                    </div>
                  </div>
                );
              })}
            </Fragment>
          );
        })}
        {items.length === 0 && <div className="empty-tracks">{t("添加场景实例后，可在此安排播放时间。")}</div>}
      </div>
    </section>
  );
}
