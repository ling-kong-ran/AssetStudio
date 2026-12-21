import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, PointerEvent as ReactPointerEvent } from "react";
import {
  ChevronFirst,
  ChevronLast,
  ChevronDown,
  ChevronRight,
  ChevronLeft,
  Repeat2,
  Play,
  Pause,
  StepBack,
  StepForward,
  Timer,
  Layers3,
  Eye,
  EyeOff,
  Diamond,
  Plus,
  X,
  Trash2,
  Columns3,
  Layers2,
  MessageSquarePlus,
  GripVertical,
  Box,
  Link2,
  Volume2,
  VolumeX,
  Copy,
  Crosshair,
  RotateCcw,
} from "lucide-react";
import { openContextMenu } from "./ContextMenu";
import type { SceneActor, SceneAudioClip, SceneItem } from "./types";
import type { ActorMeta } from "./sceneActors";
import type { AudioPatch, CommandResult, ItemPatch, WorkspaceCommand } from "./commandBus";
import type { FrameNote } from "./useFrameNotes";
import {
  emptyGraph,
  evaluateParam,
  VFX_LAST_FRAME,
  type VfxLayer,
} from "./vfx";
import { FPS, LAST_FRAME } from "./sceneLimits";
import { formatFixed, tc, tcName, useT } from "./i18n";

export function timecode(frame: number) {
  return [Math.floor(frame / FPS), frame % FPS]
    .map((value) => String(value).padStart(2, "0"))
    .join(":");
}

interface SelectedKeyframe {
  itemId: string;
  layerId: string;
  localFrame: number;
}

interface DraggingKeyframe {
  itemId: string;
  layerId: string;
  fromLocalFrame: number;
  toLocalFrame: number;
  startX: number;
  moved: boolean;
  laneRect: DOMRect;
  itemStartFrame: number;
}

interface DraggingClip {
  kind: "item" | "actor" | "audio";
  itemId: string;
  initialStartFrame: number;
  previewStartFrame: number;
  startX: number;
  moved: boolean;
  laneWidth: number;
}

interface Props {
  items: SceneItem[];
  actors?: SceneActor[];
  audioClips?: SceneAudioClip[];
  actorMeta?: Record<string, ActorMeta>;
  selectedId: string | null;
  selectedActorId?: string | null;
  selectedAudioId?: string | null;
  activeLayerId?: string | null;
  frame: number;
  playing: boolean;
  loop: boolean;
  seek: (frame: number) => void;
  togglePlay: () => void;
  toggleLoop: () => void;
  select: (id: string | null) => void;
  onSelectActor?: (id: string | null) => void;
  onSelectAudio?: (id: string | null) => void;
  toggleVisible: (item: SceneItem) => void;
  onToggleActorVisible?: (actor: SceneActor) => void;
  onUpdateAudio?: (id: string, patch: AudioPatch) => void;
  onRemoveAudio?: (id: string) => void;
  onAuditionAudio?: (clip: SceneAudioClip) => void;
  onDispatchCommand?: (command: WorkspaceCommand) => CommandResult;
  onSelectLayer?: (itemId: string, layerId: string | null) => void;
  onArrangeCompare?: () => void;
  onStackCenter?: () => void;
  onBeginEdit?: (id: string) => void;
  onUpdatePreview?: (id: string, patch: ItemPatch) => void;
  onCommitEdit?: () => void;
  onNotify?: (message: string) => void;
  notes?: FrameNote[];
  notesOpen?: boolean;
  onToggleNotes?: () => void;
  onSelectNote?: (note: FrameNote) => void;
}

function clampFrame(value: number, max = LAST_FRAME): number {
  return Math.max(0, Math.min(max, Math.round(value)));
}

function collectLayerKeyframes(layer: VfxLayer): number[] {
  const set = new Set<number>();
  for (const node of layer.nodes) {
    for (const keys of Object.values(node.keys)) {
      for (const k of keys) {
        if (Number.isInteger(k.frame)) set.add(k.frame);
      }
    }
  }
  return Array.from(set).sort((a, b) => a - b);
}

function collectItemKeyframes(item: SceneItem): number[] {
  const graph = item.vfx ?? emptyGraph();
  const set = new Set<number>();
  for (const layer of graph.layers) {
    for (const f of collectLayerKeyframes(layer)) {
      set.add(Math.min(LAST_FRAME, item.startFrame + f));
    }
  }
  return Array.from(set).sort((a, b) => a - b);
}

function findLayerKeyedParams(layer: VfxLayer, localFrame: number): Array<{ nodeId: string; param: string; value: number }> {
  const entries: Array<{ nodeId: string; param: string; value: number }> = [];
  for (const node of layer.nodes) {
    for (const [param, keys] of Object.entries(node.keys)) {
      const match = keys.find((k) => k.frame === localFrame);
      if (match) {
        entries.push({ nodeId: node.id, param, value: match.value });
      }
    }
  }
  return entries;
}

function clientXToFrame(clientX: number, rect: DOMRect): number {
  if (rect.width <= 0) return 0;
  const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
  return clampFrame(ratio * LAST_FRAME);
}

export default function Timeline({
  items,
  actors = [],
  audioClips = [],
  actorMeta = {},
  selectedId,
  selectedActorId = null,
  selectedAudioId = null,
  activeLayerId,
  frame,
  playing,
  loop,
  seek,
  togglePlay,
  toggleLoop,
  select,
  onSelectActor,
  onSelectAudio,
  toggleVisible,
  onToggleActorVisible,
  onUpdateAudio,
  onRemoveAudio,
  onAuditionAudio,
  onDispatchCommand,
  onSelectLayer,
  onArrangeCompare,
  onStackCenter,
  onBeginEdit,
  onUpdatePreview,
  onCommitEdit,
  onNotify,
  notes = [],
  notesOpen = false,
  onToggleNotes,
  onSelectNote,
}: Props) {
  const t = useT();
  // Keep the selected VFX cleanly expanded by default; users can still manually expand/collapse any row.
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [selectedKey, setSelectedKey] = useState<SelectedKeyframe | null>(null);
  const [hoverFrame, setHoverFrame] = useState<number | null>(null);
  const [draggingKey, setDraggingKey] = useState<DraggingKeyframe | null>(null);
  const [draggingClip, setDraggingClip] = useState<DraggingClip | null>(null);
  const scrubRef = useRef<{ rect: DOMRect } | null>(null);

  useEffect(() => {
    if (!selectedId) return;
    setExpanded({ [selectedId]: true });
  }, [selectedId]);

  // Clear stale keyframe selection if the referenced item/layer/frame no longer exists
  useEffect(() => {
    if (!selectedKey) return;
    const item = items.find((it) => it.id === selectedKey.itemId);
    if (!item) {
      setSelectedKey(null);
      return;
    }
    const graph = item.vfx ?? emptyGraph();
    const layer = graph.layers.find((l) => l.id === selectedKey.layerId);
    if (!layer || !collectLayerKeyframes(layer).includes(selectedKey.localFrame)) {
      setSelectedKey(null);
    }
  }, [items, selectedKey]);

  const isExpanded = (id: string) =>
    expanded[id] !== undefined ? expanded[id] : id === selectedId;

  const toggleExpand = (id: string) => {
    setExpanded((prev) => ({ ...prev, [id]: !isExpanded(id) }));
  };

  const selectedItem = items.find((it) => it.id === selectedId) ?? null;
  const selectedGraph = selectedItem
    ? (selectedItem.vfx ?? emptyGraph())
    : null;

  const removeLayerKeyframe = useCallback(
    (itemId: string, layerId: string, localFrame: number) => {
      if (!onDispatchCommand) return false;
      const item = items.find((it) => it.id === itemId);
      if (!item) return false;
      const graph = item.vfx ?? emptyGraph();
      const layer = graph.layers.find((l) => l.id === layerId);
      if (!layer) return false;
      const entries = findLayerKeyedParams(layer, localFrame);
      if (!entries.length) return false;
      for (const entry of entries) {
        onDispatchCommand({
          type: "vfx.key.remove",
          id: itemId,
          layerId,
          nodeId: entry.nodeId,
          param: entry.param,
          frame: localFrame,
        });
      }
      setSelectedKey((prev) =>
        prev &&
        prev.itemId === itemId &&
        prev.layerId === layerId &&
        prev.localFrame === localFrame
          ? null
          : prev,
      );
      onNotify?.(t("已删除 {layer} 第 {frame} 帧关键帧", { layer: tc(layer.name), frame: String(localFrame) }));
      return true;
    },
    [items, onDispatchCommand, onNotify],
  );

  const clearAllLayerKeyframes = useCallback(
    (itemId: string, layerId: string) => {
      if (!onDispatchCommand) return;
      const item = items.find((it) => it.id === itemId);
      if (!item) return;
      const graph = item.vfx ?? emptyGraph();
      const layer = graph.layers.find((l) => l.id === layerId);
      if (!layer) return;
      let removed = 0;
      for (const node of layer.nodes) {
        for (const [param, keys] of Object.entries(node.keys)) {
          for (const k of keys) {
            onDispatchCommand({
              type: "vfx.key.remove",
              id: itemId,
              layerId,
              nodeId: node.id,
              param,
              frame: k.frame,
            });
            removed++;
          }
        }
      }
      if (removed > 0) {
        setSelectedKey((prev) =>
          prev && prev.itemId === itemId && prev.layerId === layerId
            ? null
            : prev,
        );
        onNotify?.(t("已清空 {layer} 全部关键帧", { layer: tc(layer.name) }));
      }
    },
    [items, onDispatchCommand, onNotify],
  );

  const moveLayerKeyframe = useCallback(
    (itemId: string, layerId: string, fromLocalFrame: number, toLocalFrame: number) => {
      if (!onDispatchCommand || fromLocalFrame === toLocalFrame) return;
      const item = items.find((it) => it.id === itemId);
      if (!item) return;
      const graph = item.vfx ?? emptyGraph();
      const layer = graph.layers.find((l) => l.id === layerId);
      if (!layer) return;
      const entries = findLayerKeyedParams(layer, fromLocalFrame);
      if (!entries.length) return;
      for (const entry of entries) {
        onDispatchCommand({
          type: "vfx.node.update",
          id: itemId,
          layerId,
          nodeId: entry.nodeId,
          param: entry.param,
          value: entry.value,
          frame: toLocalFrame,
        });
        onDispatchCommand({
          type: "vfx.key.remove",
          id: itemId,
          layerId,
          nodeId: entry.nodeId,
          param: entry.param,
          frame: fromLocalFrame,
        });
      }
      setSelectedKey({ itemId, layerId, localFrame: toLocalFrame });
      seek(Math.min(LAST_FRAME, item.startFrame + toLocalFrame));
      onNotify?.(t("已移动 {layer} 关键帧 F{from} → F{to}", { layer: tc(layer.name), from: String(fromLocalFrame), to: String(toLocalFrame) }));
    },
    [items, onDispatchCommand, onNotify, seek],
  );

  // Capture-phase Delete / Backspace deletes the selected keyframe without deleting the whole VFX instance
  useEffect(() => {
    if (!selectedKey) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        target.closest("input,textarea,select,[contenteditable=true]")
      ) {
        return;
      }
      if (event.key === "Delete" || event.key === "Backspace") {
        event.preventDefault();
        event.stopImmediatePropagation();
        removeLayerKeyframe(
          selectedKey.itemId,
          selectedKey.layerId,
          selectedKey.localFrame,
        );
      } else if (event.key === "Escape") {
        setSelectedKey(null);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [selectedKey, removeLayerKeyframe]);

  // Global pointer tracking for keyframe dragging
  useEffect(() => {
    if (!draggingKey) return;
    const onMove = (e: PointerEvent) => {
      const moved = draggingKey.moved || Math.abs(e.clientX - draggingKey.startX) > 4;
      if (!moved) return;
      const globalF = clientXToFrame(e.clientX, draggingKey.laneRect);
      const nextLocal = clampFrame(globalF - draggingKey.itemStartFrame, VFX_LAST_FRAME);
      setHoverFrame(globalF);
      setDraggingKey((prev) =>
        prev ? { ...prev, moved: true, toLocalFrame: nextLocal } : null,
      );
    };
    const onUp = () => {
      setDraggingKey((cur) => {
        if (cur) {
          if (cur.moved && cur.toLocalFrame !== cur.fromLocalFrame) {
            moveLayerKeyframe(cur.itemId, cur.layerId, cur.fromLocalFrame, cur.toLocalFrame);
          } else {
            // Simple click: select keyframe & seek playhead
            select(cur.itemId);
            onSelectLayer?.(cur.itemId, cur.layerId);
            setSelectedKey({
              itemId: cur.itemId,
              layerId: cur.layerId,
              localFrame: cur.fromLocalFrame,
            });
            seek(Math.min(LAST_FRAME, cur.itemStartFrame + cur.fromLocalFrame));
          }
        }
        return null;
      });
      setHoverFrame(null);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [draggingKey, moveLayerKeyframe, onSelectLayer, seek, select]);

  // Global pointer tracking for sliding a VFX / Actor / Audio clip bar's startFrame
  useEffect(() => {
    if (!draggingClip) return;
    const onMove = (e: PointerEvent) => {
      const dx = e.clientX - draggingClip.startX;
      if (!draggingClip.moved && Math.abs(dx) <= 4) return;
      if (!draggingClip.moved && draggingClip.kind !== "audio") {
        onBeginEdit?.(draggingClip.itemId);
      }
      const deltaFrames = Math.round((dx / Math.max(1, draggingClip.laneWidth)) * LAST_FRAME);
      const nextStart = clampFrame(draggingClip.initialStartFrame + deltaFrames);
      if (draggingClip.kind !== "audio") {
        onUpdatePreview?.(draggingClip.itemId, { startFrame: nextStart });
      }
      setDraggingClip((prev) =>
        prev ? { ...prev, moved: true, previewStartFrame: nextStart } : null,
      );
    };
    const onUp = () => {
      setDraggingClip((cur) => {
        if (cur?.moved) {
          if (cur.kind === "audio") {
            onUpdateAudio?.(cur.itemId, { startFrame: cur.previewStartFrame });
          } else {
            onCommitEdit?.();
          }
          onNotify?.(t("已调整起始帧至 F{frame}", { frame: String(cur.previewStartFrame).padStart(3, "0") }));
        }
        return null;
      });
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
  }, [draggingClip, onBeginEdit, onCommitEdit, onNotify, onUpdateAudio, onUpdatePreview]);

  const handleSoloLayer = (item: SceneItem, targetLayerId: string) => {
    if (!onDispatchCommand) return;
    const graph = item.vfx ?? emptyGraph();
    const alreadySolo =
      graph.layers.find((l) => l.id === targetLayerId)?.visible === true &&
      graph.layers
        .filter((l) => l.id !== targetLayerId)
        .every((l) => !l.visible);
    for (const layer of graph.layers) {
      const nextVisible = alreadySolo ? true : layer.id === targetLayerId;
      if (layer.visible !== nextVisible) {
        onDispatchCommand({
          type: "vfx.layer.update",
          id: item.id,
          layerId: layer.id,
          visible: nextVisible,
        });
      }
    }
  };

  const handleToggleLayerKeyframe = (
    item: SceneItem,
    layer: VfxLayer,
    overrideLocalFrame?: number,
  ) => {
    if (!onDispatchCommand || !layer.nodes.length) return;
    const localFrame =
      overrideLocalFrame !== undefined
        ? clampFrame(overrideLocalFrame, VFX_LAST_FRAME)
        : clampFrame(frame - item.startFrame, VFX_LAST_FRAME);
    const existing = findLayerKeyedParams(layer, localFrame);
    if (existing.length > 0) {
      removeLayerKeyframe(item.id, layer.id, localFrame);
      return;
    }
    const primaryNode = layer.nodes[0];
    const param =
      "opacity" in primaryNode.params
        ? "opacity"
        : Object.keys(primaryNode.params)[0];
    if (!param) return;
    const val = evaluateParam(primaryNode, param, localFrame);
    onDispatchCommand({
      type: "vfx.node.update",
      id: item.id,
      layerId: layer.id,
      nodeId: primaryNode.id,
      param,
      value: val,
      frame: localFrame,
    });
    select(item.id);
    onSelectLayer?.(item.id, layer.id);
    setSelectedKey({ itemId: item.id, layerId: layer.id, localFrame });
    onNotify?.(t("已在 {layer} 第 {frame} 帧插入关键帧", { layer: tc(layer.name), frame: String(localFrame) }));
  };

  const startLaneScrub = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    const rect = e.currentTarget.getBoundingClientRect();
    scrubRef.current = { rect };
    const nextF = clientXToFrame(e.clientX, rect);
    seek(nextF);
    setHoverFrame(nextF);
    const onMove = (ev: PointerEvent) => {
      if (!scrubRef.current) return;
      const f = clientXToFrame(ev.clientX, scrubRef.current.rect);
      seek(f);
      setHoverFrame(f);
    };
    const onUp = () => {
      scrubRef.current = null;
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  };

  const updateLaneHover = (e: ReactMouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    setHoverFrame(clientXToFrame(e.clientX, rect));
  };

  // Resolve metadata for the currently selected keyframe pill in header
  const selectedKeyMeta = (() => {
    if (!selectedKey) return null;
    const item = items.find((it) => it.id === selectedKey.itemId);
    if (!item) return null;
    const graph = item.vfx ?? emptyGraph();
    const layer = graph.layers.find((l) => l.id === selectedKey.layerId);
    if (!layer) return null;
    const keys = collectLayerKeyframes(layer);
    const idx = keys.indexOf(selectedKey.localFrame);
    if (idx < 0) return null;
    return {
      item,
      layer,
      keys,
      idx,
      prevFrame: idx > 0 ? keys[idx - 1] : null,
      nextFrame: idx < keys.length - 1 ? keys[idx + 1] : null,
    };
  })();

  const jumpSelectedKey = (targetLocalFrame: number) => {
    if (!selectedKeyMeta) return;
    setSelectedKey({
      itemId: selectedKeyMeta.item.id,
      layerId: selectedKeyMeta.layer.id,
      localFrame: targetLocalFrame,
    });
    seek(Math.min(LAST_FRAME, selectedKeyMeta.item.startFrame + targetLocalFrame));
  };

  return (
    <section className="timeline" aria-label={t("场景时间轴")}>
      <header className="time-head">
        <h2>
          <Timer size={16} /> <span>{t("时间轴")}</span>
        </h2>
        {selectedItem && selectedGraph && (
          <span
            className="time-layer-pill"
            title={t("时间轴")}
          >
            {t("分层编辑 · {name}（{n} 层）", { name: tcName(selectedItem.name), n: selectedGraph.layers.length })}
          </span>
        )}
        {selectedKeyMeta && (
          <div
            className="time-key-pill"
            role="group"
            aria-label={t("已选关键帧操作")}
          >
            <Diamond size={10} fill="currentColor" className="time-key-pill-icon" />
            <span className="time-key-pill-text">
              {tc(selectedKeyMeta.layer.name)} · F
              {String(selectedKeyMeta.keys[selectedKeyMeta.idx]).padStart(3, "0")}
            </span>
            {selectedKeyMeta.keys.length > 1 && (
              <div className="time-key-nav">
                <button
                  type="button"
                  disabled={selectedKeyMeta.prevFrame === null}
                  title={t("跳转到上一个关键帧")}
                  aria-label={t("上一个关键帧")}
                  onClick={() =>
                    selectedKeyMeta.prevFrame !== null &&
                    jumpSelectedKey(selectedKeyMeta.prevFrame)
                  }
                >
                  <ChevronLeft size={11} />
                </button>
                <button
                  type="button"
                  disabled={selectedKeyMeta.nextFrame === null}
                  title={t("跳转到下一个关键帧")}
                  aria-label={t("下一个关键帧")}
                  onClick={() =>
                    selectedKeyMeta.nextFrame !== null &&
                    jumpSelectedKey(selectedKeyMeta.nextFrame)
                  }
                >
                  <ChevronRight size={11} />
                </button>
              </div>
            )}
            <button
              type="button"
              className="time-key-del-btn"
              title={t("删除此关键帧（快捷键 {keys}）", { keys: "Delete / Backspace" })}
              aria-label={t("删除选中关键帧")}
              onClick={() =>
                removeLayerKeyframe(
                  selectedKeyMeta.item.id,
                  selectedKeyMeta.layer.id,
                  selectedKeyMeta.keys[selectedKeyMeta.idx],
                )
              }
            >
              <Trash2 size={11} /> {t("删除关键帧")}
            </button>
          </div>
        )}
        {items.length > 1 && onArrangeCompare && onStackCenter && (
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
        {onToggleNotes && (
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
        )}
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
            onClick={togglePlay}
          >
            {playing ? <Pause /> : <Play />}
          </button>
          <button
            title={t("下一帧")}
            aria-label={t("下一帧")}
            onClick={() => seek(frame + 1)}
          >
            <StepForward />
          </button>
          <button
            title={t("跳到结尾")}
            aria-label={t("跳到结尾")}
            onClick={() => seek(LAST_FRAME)}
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
        <output aria-label={t("当前时间码")} className="timecode">
          {timecode(frame)} <small>/ 05:29</small>
        </output>
      </header>
      <div
        className="track-list"
        onMouseLeave={() => {
          if (!scrubRef.current && !draggingKey) setHoverFrame(null);
        }}
      >
        <div className="timeline-row ruler-row">
          <div className="track-label">
            <Layers3 size={13} /> {t("实例轨道")} <span>{items.length + actors.length + audioClips.length}</span>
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
                  label: t("特效时间轴 · F{frame} ({time})", { frame: String(clickedF).padStart(3, "0"), time: timecode(clickedF) }),
                },
                {
                  label: t("跳转播放头到 F{frame}", { frame: String(clickedF).padStart(3, "0") }),
                  icon: <Crosshair size={13} />,
                  onClick: () => seek(clickedF),
                },
                {
                  label: playing ? t("暂停播放") : t("开始播放"),
                  icon: playing ? <Pause size={13} /> : <Play size={13} />,
                  shortcut: "Space",
                  onClick: togglePlay,
                },
                {
                  label: loop ? t("关闭循环播放") : t("开启循环播放"),
                  icon: <Repeat2 size={13} />,
                  onClick: toggleLoop,
                },
                { type: "divider" },
                ...(onToggleNotes
                  ? [
                      {
                        label: notesOpen ? t("关闭逐帧批注面板") : t("打开逐帧批注留言"),
                        icon: <MessageSquarePlus size={13} />,
                        onClick: () => {
                          seek(clickedF);
                          onToggleNotes();
                        },
                      },
                    ]
                  : []),
                ...(items.length >= 2 && onArrangeCompare
                  ? [
                      {
                        label: t("多特效并排对比"),
                        icon: <Columns3 size={13} />,
                        onClick: onArrangeCompare,
                      },
                    ]
                  : []),
                ...(items.length >= 2 && onStackCenter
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
                  label: t("跳到结尾 (F{frame})", { frame: String(LAST_FRAME) }),
                  icon: <ChevronLast size={13} />,
                  onClick: () => seek(LAST_FRAME),
                },
              ]);
            }}
          >
            <div className="ruler-ticks" aria-hidden="true" />
            <div className="ruler-labels">
              {["0s", "1s", "2s", "3s", "4s", "5s"].map((t) => (
                <span key={t}>{t}</span>
              ))}
            </div>
            <input
              type="range"
              aria-label={t("时间游标")}
              min="0"
              max={LAST_FRAME}
              value={frame}
              onChange={(e) => seek(Number(e.target.value))}
            />
            {hoverFrame !== null && (
              <div
                className="ruler-hover-badge"
                style={{ left: (hoverFrame / LAST_FRAME) * 100 + "%" }}
              >
                F{String(hoverFrame).padStart(3, "0")}
              </div>
            )}
            <i
              className="ruler-cursor"
              style={{ left: (frame / LAST_FRAME) * 100 + "%" }}
            />
            {notes.map((note) => (
              <button
                key={note.id}
                type="button"
                className={`ruler-note-pin is-${note.status}`}
                style={{ left: (note.frame / LAST_FRAME) * 100 + "%" }}
                title={t("F{frame} · {target}：{comment}", { frame: String(note.frame).padStart(3, "0"), target: (note.itemName || t("场景")) + (note.layerName ? " / " + note.layerName : ""), comment: note.comment })}
                aria-label={t("定位到第 {frame} 帧批注", { frame: String(note.frame) })}
                onClick={() => onSelectNote?.(note)}
                onContextMenu={(e) =>
                  openContextMenu(e, [
                    { type: "header", label: t("帧批注 · F{frame}", { frame: String(note.frame).padStart(3, "0") }) },
                    {
                      label: t("跳转并查看第 {frame} 帧批注", { frame: String(note.frame) }),
                      icon: <MessageSquarePlus size={13} />,
                      onClick: () => {
                        seek(note.frame);
                        onSelectNote?.(note);
                      },
                    },
                  ])
                }
              />
            ))}
          </div>
        </div>
        {actors.map((actor) => {
          const isActorSel = actor.id === selectedActorId && !selectedId;
          const isSliding = draggingClip?.kind === "actor" && draggingClip.itemId === actor.id && draggingClip.moved;
          const meta = actorMeta[actor.id];
          const clipLabel = meta?.clips?.[actor.clipIndex] || (actor.role === "character" ? t("角色模型") : actor.role === "environment" ? t("场景地编") : t("场景道具"));
          const roleTag = actor.role === "character" ? t("角色") : actor.role === "environment" ? t("地编") : t("道具");
          return (
            <div
              key={actor.id}
              className={"timeline-row timeline-actor-row " + (isActorSel ? "selected" : "")}
              onContextMenu={(e) => {
                select(null);
                onSelectAudio?.(null);
                onSelectActor?.(actor.id);
                openContextMenu(e, [
                  { type: "header", label: t("角色轨道 · {name}", { name: actor.name }) },
                  {
                    label: t("对齐起始帧到播放头 (F{frame})", { frame: String(frame).padStart(3, "0") }),
                    icon: <Crosshair size={13} />,
                    onClick: () =>
                      onDispatchCommand?.({
                        type: "actor.update",
                        id: actor.id,
                        patch: { startFrame: frame },
                      }),
                  },
                  {
                    label: t("起始帧归零 (F000)"),
                    icon: <RotateCcw size={13} />,
                    disabled: actor.startFrame === 0,
                    onClick: () =>
                      onDispatchCommand?.({
                        type: "actor.update",
                        id: actor.id,
                        patch: { startFrame: 0 },
                      }),
                  },
                  {
                    label: actor.visible ? t("隐藏此模型") : t("显示此模型"),
                    icon: actor.visible ? <EyeOff size={13} /> : <Eye size={13} />,
                    onClick: () => onToggleActorVisible?.(actor),
                  },
                  { type: "divider" },
                  {
                    label: t("移除模型轨道"),
                    icon: <Trash2 size={13} />,
                    danger: true,
                    onClick: () =>
                      onDispatchCommand?.({ type: "actor.remove", id: actor.id }),
                  },
                ]);
              }}
            >
              <div className="track-label">
                <Box size={12} className="actor-track-ico" aria-hidden="true" />
                <button
                  type="button"
                  title={actor.visible ? t("隐藏模型") : t("显示模型")}
                  aria-label={actor.visible ? t("隐藏模型 {name}", { name: actor.name }) : t("显示模型 {name}", { name: actor.name })}
                  onClick={() => onToggleActorVisible?.(actor)}
                >
                  {actor.visible ? <Eye size={13} /> : <EyeOff size={13} />}
                </button>
                <button
                  type="button"
                  className="track-name"
                  onClick={() => {
                    select(null);
                    onSelectAudio?.(null);
                    onSelectActor?.(actor.id);
                  }}
                >
                  {tcName(actor.name)}
                </button>
                <span className="actor-role-tag">{roleTag}</span>
              </div>
              <div
                className="track-area"
                onMouseMove={updateLaneHover}
                onPointerDown={(e) => {
                  if ((e.target as HTMLElement).closest(".clip")) return;
                  startLaneScrub(e);
                }}
              >
                <button
                  type="button"
                  disabled={!actor.visible}
                  className={"clip clip-actor " + (isSliding ? "is-sliding" : "")}
                  aria-label={t("选中模型轨道 {name}", { name: actor.name })}
                  style={{
                    left: (actor.startFrame / LAST_FRAME) * 100 + "%",
                    right: 0,
                    color: actor.role === "character" ? "#b78bfa" : "#56cfe1",
                  }}
                  onPointerDown={(e) => {
                    if (e.button !== 0 || !actor.visible) return;
                    e.stopPropagation();
                    const lane = e.currentTarget.parentElement;
                    const laneWidth = lane?.getBoundingClientRect().width ?? 1;
                    setDraggingClip({
                      kind: "actor",
                      itemId: actor.id,
                      initialStartFrame: actor.startFrame,
                      previewStartFrame: actor.startFrame,
                      startX: e.clientX,
                      moved: false,
                      laneWidth,
                    });
                  }}
                  onClick={(e) => {
                    e.stopPropagation();
                    select(null);
                    onSelectAudio?.(null);
                    onSelectActor?.(actor.id);
                  }}
                >
                  <GripVertical size={11} className="clip-grip" aria-hidden="true" />
                  <span className="clip-title">{tcName(actor.name)} · {clipLabel}</span>
                  {actor.startFrame > 0 && (
                    <span className="clip-start-tag">
                      F{String(actor.startFrame).padStart(3, "0")}
                    </span>
                  )}
                </button>
                {isSliding && (
                  <div
                    className="drag-frame-pill"
                    style={{ left: (draggingClip.previewStartFrame / LAST_FRAME) * 100 + "%" }}
                  >
                    {t("起始 F{frame}", { frame: String(draggingClip.previewStartFrame).padStart(3, "0") })}
                  </div>
                )}
                {hoverFrame !== null && (
                  <i
                    className="track-hover-line"
                    style={{ left: (hoverFrame / LAST_FRAME) * 100 + "%" }}
                  />
                )}
                <i
                  className="track-cursor"
                  style={{ left: (frame / LAST_FRAME) * 100 + "%" }}
                />
              </div>
            </div>
          );
        })}
        {items.map((item) => {
          const graph = item.vfx ?? emptyGraph();
          const open = isExpanded(item.id);
          const itemAllKeys = open ? [] : collectItemKeyframes(item);
          const isSliding = draggingClip?.itemId === item.id && draggingClip.moved;
          const progressPct =
            frame >= item.startFrame
              ? Math.min(
                  100,
                  ((frame - item.startFrame) /
                    Math.max(1, LAST_FRAME - item.startFrame)) *
                    100,
                )
              : 0;
          return (
            <Fragment key={item.id}>
              <div
                className={
                  "timeline-row " + (item.id === selectedId ? "selected" : "")
                }
                onContextMenu={(e) => {
                  select(item.id);
                  onSelectLayer?.(item.id, null);
                  const displayName = tcName(item.name);
                  openContextMenu(e, [
                    { type: "header", label: t("特效轨道 · {name}", { name: displayName }) },
                    {
                      label: open ? t("收起内部分层") : t("展开内部分层"),
                      icon: open ? <ChevronDown size={13} /> : <ChevronRight size={13} />,
                      onClick: () => toggleExpand(item.id),
                    },
                    {
                      label: t("对齐起始帧到播放头 (F{frame})", { frame: String(frame).padStart(3, "0") }),
                      icon: <Crosshair size={13} />,
                      onClick: () =>
                        onDispatchCommand?.({
                          type: "item.update",
                          id: item.id,
                          patch: { startFrame: frame },
                        }),
                    },
                    {
                      label: t("起始帧归零 (F000)"),
                      icon: <RotateCcw size={13} />,
                      disabled: item.startFrame === 0,
                      onClick: () =>
                        onDispatchCommand?.({
                          type: "item.update",
                          id: item.id,
                          patch: { startFrame: 0 },
                        }),
                    },
                    {
                      label: t("复制此特效轨道"),
                      icon: <Copy size={13} />,
                      onClick: () =>
                        onDispatchCommand?.({ type: "item.duplicate", id: item.id }),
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
                      onClick: () =>
                        onDispatchCommand?.({ type: "item.remove", id: item.id }),
                    },
                  ]);
                }}
              >
                <div className="track-label">
                  <button
                    type="button"
                    className="track-expand-btn"
                    title={open ? t("收起内部分层") : t("展开内部分层")}
                    aria-label={
                      open ? t("收起分层 {name}", { name: tcName(item.name) }) : t("展开分层 {name}", { name: tcName(item.name) })
                    }
                    aria-expanded={open}
                    onClick={() => toggleExpand(item.id)}
                  >
                    {open ? (
                      <ChevronDown size={12} />
                    ) : (
                      <ChevronRight size={12} />
                    )}
                  </button>
                  <button
                    type="button"
                    title={item.visible ? t("隐藏轨道") : t("显示轨道")}
                    aria-label={item.visible ? t("隐藏 {name}", { name: tcName(item.name) }) : t("显示 {name}", { name: tcName(item.name) })}
                    onClick={() => toggleVisible(item)}
                  >
                    {item.visible ? <Eye size={13} /> : <EyeOff size={13} />}
                  </button>
                  <button
                    type="button"
                    className="track-name"
                    onClick={() => {
                      select(item.id);
                      onSelectLayer?.(item.id, null);
                      setSelectedKey(null);
                    }}
                  >
                    {tcName(item.name)}
                  </button>
                </div>
                <div
                  className="track-area"
                  onMouseMove={updateLaneHover}
                  onPointerDown={(e) => {
                    if ((e.target as HTMLElement).closest(".clip")) return;
                    startLaneScrub(e);
                  }}
                >
                  <button
                    type="button"
                    disabled={!item.visible}
                    className={"clip " + (isSliding ? "is-sliding" : "")}
                    aria-label={t("选中轨道 {name}", { name: tcName(item.name) })}
                    title={t("点击选中 · 左右拖拽调整起始帧（当前 F{frame}）", { frame: String(item.startFrame).padStart(3, "0") })}
                    style={{
                      left: (item.startFrame / LAST_FRAME) * 100 + "%",
                      right: 0,
                      color: item.color,
                    }}
                    onPointerDown={(e) => {
                      if (e.button !== 0 || !item.visible) return;
                      e.stopPropagation();
                      const lane = e.currentTarget.parentElement;
                      const laneWidth = lane?.getBoundingClientRect().width ?? 1;
                      setDraggingClip({
                        kind: "item",
                        itemId: item.id,
                        initialStartFrame: item.startFrame,
                        previewStartFrame: item.startFrame,
                        startX: e.clientX,
                        moved: false,
                        laneWidth,
                      });
                    }}
                    onClick={(e) => {
                      e.stopPropagation();
                      onSelectActor?.(null);
                      onSelectAudio?.(null);
                      select(item.id);
                      onSelectLayer?.(item.id, null);
                      setSelectedKey(null);
                    }}
                  >
                    <span
                      className="clip-progress"
                      style={{ width: progressPct + "%" }}
                      aria-hidden="true"
                    />
                    <GripVertical size={11} className="clip-grip" aria-hidden="true" />
                    <span className="clip-title">{tcName(item.name)}</span>
                    {item.socketBinding && (
                      <span
                        className="clip-socket-tag"
                        title={t("已绑定骨骼挂点：{bone}", { bone: item.socketBinding.boneName })}
                      >
                        <Link2 size={9} /> {item.socketBinding.boneName}
                      </span>
                    )}
                    {item.startFrame > 0 && (
                      <span className="clip-start-tag">
                        F{String(item.startFrame).padStart(3, "0")}
                      </span>
                    )}
                  </button>
                  {isSliding && (
                    <div
                      className="drag-frame-pill"
                      style={{
                        left: (draggingClip.previewStartFrame / LAST_FRAME) * 100 + "%",
                      }}
                    >
                      {t("起始 F{frame}", { frame: String(draggingClip.previewStartFrame).padStart(3, "0") })}
                    </div>
                  )}
                  {itemAllKeys.map((globalF) => (
                    <span
                      key={`sum-${globalF}`}
                      className="parent-key-summary"
                      style={{ left: (globalF / LAST_FRAME) * 100 + "%" }}
                      aria-hidden="true"
                    />
                  ))}
                  {hoverFrame !== null && (
                    <i
                      className="track-hover-line"
                      style={{ left: (hoverFrame / LAST_FRAME) * 100 + "%" }}
                    />
                  )}
                  <i
                    className="track-cursor"
                    style={{ left: (frame / LAST_FRAME) * 100 + "%" }}
                  />
                </div>
              </div>
              {open &&
                graph.layers.map((layer) => {
                  const keyframes = collectLayerKeyframes(layer);
                  const currentLocalFrame = clampFrame(
                    frame - item.startFrame,
                    VFX_LAST_FRAME,
                  );
                  const hasKeyAtPlayhead = keyframes.includes(currentLocalFrame);
                  const isSolo =
                    layer.visible &&
                    graph.layers.length > 1 &&
                    graph.layers
                      .filter((l) => l.id !== layer.id)
                      .every((l) => !l.visible);
                  const isFocused =
                    item.id === selectedId && activeLayerId === layer.id;
                  return (
                    <div
                      key={`${item.id}-${layer.id}`}
                      className={
                        "timeline-row timeline-subrow " +
                        (layer.visible && item.visible ? "" : "is-muted ") +
                        (isFocused ? "is-focused" : "")
                      }
                      onContextMenu={(e) => {
                        const laneEl = e.currentTarget.querySelector<HTMLElement>(".sub-track-area");
                        const clickedGlobalF = laneEl
                          ? clientXToFrame(e.clientX, laneEl.getBoundingClientRect())
                          : frame;
                        const clickedLocalF = clampFrame(
                          clickedGlobalF - item.startFrame,
                          VFX_LAST_FRAME,
                        );
                        const hasKeyAtClicked = keyframes.includes(clickedLocalF);
                        const layerDisplay = tc(layer.name);
                        select(item.id);
                        onSelectLayer?.(item.id, layer.id);
                        openContextMenu(e, [
                          {
                            type: "header",
                            label: t("子图层 · {name} (局部 F{frame})", { name: layerDisplay, frame: String(clickedLocalF) }),
                          },
                          {
                            label: t("跳转播放头到 F{frame}", { frame: String(clickedGlobalF).padStart(3, "0") }),
                            icon: <Crosshair size={13} />,
                            onClick: () => seek(clickedGlobalF),
                          },
                          {
                            label: hasKeyAtClicked
                              ? t("删除局部第 {frame} 帧关键帧", { frame: String(clickedLocalF) })
                              : t("在局部第 {frame} 帧插入关键帧", { frame: String(clickedLocalF) }),
                            icon: <Diamond size={13} />,
                            onClick: () => {
                              seek(clickedGlobalF);
                              handleToggleLayerKeyframe(item, layer, clickedLocalF);
                            },
                          },
                          { type: "divider" },
                          {
                            label: isSolo ? t("取消独奏（恢复全部图层）") : t("独奏查看「{name}」", { name: layerDisplay }),
                            icon: <Layers3 size={13} />,
                            onClick: () => handleSoloLayer(item, layer.id),
                          },
                          {
                            label: isFocused ? t("取消场景高亮") : t("在场景中高亮此图层"),
                            icon: <Eye size={13} />,
                            onClick: () => {
                              select(item.id);
                              onSelectLayer?.(item.id, isFocused ? null : layer.id);
                            },
                          },
                          {
                            label: layer.visible ? t("隐藏此子图层") : t("显示此子图层"),
                            icon: layer.visible ? <EyeOff size={13} /> : <Eye size={13} />,
                            onClick: () =>
                              onDispatchCommand?.({
                                type: "vfx.layer.update",
                                id: item.id,
                                layerId: layer.id,
                                visible: !layer.visible,
                              }),
                          },
                          ...(keyframes.length > 0
                            ? [
                                { type: "divider" as const },
                                {
                                  label: t("清空本层全部关键帧 ({n})", { n: keyframes.length }),
                                  icon: <Trash2 size={13} />,
                                  danger: true,
                                  onClick: () => clearAllLayerKeyframes(item.id, layer.id),
                                },
                              ]
                            : []),
                        ]);
                      }}
                    >
                      <div className="track-label sub-label">
                        <span className="sub-branch" aria-hidden="true" />
                        <button
                          type="button"
                          title={layer.visible ? t("隐藏该图层") : t("显示该图层")}
                          aria-label={
                            layer.visible
                              ? t("时间轴隐藏图层 {item} {layer}", { item: tcName(item.name), layer: tc(layer.name) })
                              : t("时间轴显示图层 {item} {layer}", { item: tcName(item.name), layer: tc(layer.name) })
                          }
                          onClick={() =>
                            onDispatchCommand?.({
                              type: "vfx.layer.update",
                              id: item.id,
                              layerId: layer.id,
                              visible: !layer.visible,
                            })
                          }
                        >
                          {layer.visible ? (
                            <Eye size={11} />
                          ) : (
                            <EyeOff size={11} />
                          )}
                        </button>
                        <button
                          type="button"
                          className={"sub-solo-btn " + (isSolo ? "active" : "")}
                          title={
                            isSolo
                              ? t("取消独奏（恢复全部图层）")
                              : t("独奏查看「{name}」", { name: tc(layer.name) })
                          }
                          aria-label={t("独奏图层 {item} {layer}", { item: tcName(item.name), layer: tc(layer.name) })}
                          aria-pressed={isSolo}
                          onClick={() => handleSoloLayer(item, layer.id)}
                        >
                          S
                        </button>
                        <button
                          type="button"
                          className="sub-layer-name"
                          aria-pressed={isFocused}
                          title={
                            isFocused
                              ? t("点击取消场景高亮，恢复全层显示")
                              : t("点击在场景中高亮查看「{name}」", { name: tc(layer.name) })
                          }
                          onClick={() => {
                            select(item.id);
                            onSelectLayer?.(
                              item.id,
                              isFocused ? null : layer.id,
                            );
                          }}
                        >
                          <strong>{tc(layer.name)}</strong>
                          {keyframes.length > 0 && (
                            <span
                              className="sub-kf-count"
                              title={t("{n} 个关键帧", { n: keyframes.length })}
                            >
                              {keyframes.length}◆
                            </span>
                          )}
                          {layer.texture && (
                            <span
                              className="sub-tex-pill"
                              title={layer.texture.label || t("已替换")}
                            >
                              {t("贴图")}
                            </span>
                          )}
                        </button>
                      </div>
                      <div
                        className="track-area sub-track-area"
                        onMouseMove={updateLaneHover}
                        onPointerDown={(e) => {
                          if (
                            (e.target as HTMLElement).closest(
                              ".sub-keyframe-dot, .sub-add-key-btn, .sub-note-pin",
                            )
                          ) {
                            return;
                          }
                          select(item.id);
                          onSelectLayer?.(item.id, layer.id);
                          setSelectedKey(null);
                          startLaneScrub(e);
                        }}
                      >
                        <div
                          className="sub-clip"
                          style={{
                            left: (item.startFrame / LAST_FRAME) * 100 + "%",
                            right: 0,
                            color: item.color,
                          }}
                        >
                          <span
                            className="sub-clip-progress"
                            style={{ width: progressPct + "%" }}
                            aria-hidden="true"
                          />
                          <span className="sub-clip-caption">
                            {tc(layer.name)}
                          </span>
                        </div>
                        {keyframes.map((localF) => {
                          const isBeingDragged =
                            draggingKey?.itemId === item.id &&
                            draggingKey.layerId === layer.id &&
                            draggingKey.fromLocalFrame === localF &&
                            draggingKey.moved;
                          const displayLocalF = isBeingDragged
                            ? draggingKey.toLocalFrame
                            : localF;
                          const globalF = Math.min(
                            LAST_FRAME,
                            item.startFrame + displayLocalF,
                          );
                          const isKeySelected =
                            selectedKey?.itemId === item.id &&
                            selectedKey.layerId === layer.id &&
                            selectedKey.localFrame === localF;
                          return (
                            <Fragment key={localF}>
                              <button
                                type="button"
                                className={
                                  "sub-keyframe-dot " +
                                  (isKeySelected ? "is-selected " : "") +
                                  (isBeingDragged ? "is-dragging" : "")
                                }
                                title={t("{layer} 第 {frame} 帧关键帧 · 点击选中 / 左右拖动移帧 / 右键或 Delete 删除 / Alt+点击快删", { layer: tc(layer.name), frame: String(localF) })}
                                aria-label={t("{item} {layer} 第{frame}帧关键帧", { item: tcName(item.name), layer: tc(layer.name), frame: String(localF) })}
                                aria-pressed={isKeySelected}
                                style={{
                                  left: (globalF / LAST_FRAME) * 100 + "%",
                                }}
                                onPointerDown={(e) => {
                                  if (e.button !== 0) return;
                                  e.stopPropagation();
                                  if (e.altKey) {
                                    removeLayerKeyframe(item.id, layer.id, localF);
                                    return;
                                  }
                                  const lane = e.currentTarget.parentElement;
                                  if (!lane) return;
                                  setDraggingKey({
                                    itemId: item.id,
                                    layerId: layer.id,
                                    fromLocalFrame: localF,
                                    toLocalFrame: localF,
                                    startX: e.clientX,
                                    moved: false,
                                    laneRect: lane.getBoundingClientRect(),
                                    itemStartFrame: item.startFrame,
                                  });
                                }}
                                onClick={(e) => {
                                  e.stopPropagation();
                                  if (e.detail === 0) {
                                    select(item.id);
                                    onSelectLayer?.(item.id, layer.id);
                                    setSelectedKey({
                                      itemId: item.id,
                                      layerId: layer.id,
                                      localFrame: localF,
                                    });
                                    seek(
                                      Math.min(
                                        LAST_FRAME,
                                        item.startFrame + localF,
                                      ),
                                    );
                                  }
                                }}
                                onContextMenu={(e) => {
                                  select(item.id);
                                  onSelectLayer?.(item.id, layer.id);
                                  setSelectedKey({
                                    itemId: item.id,
                                    layerId: layer.id,
                                    localFrame: localF,
                                  });
                                  const keyGlobalF = Math.min(LAST_FRAME, item.startFrame + localF);
                                  const playheadLocalF = clampFrame(
                                    frame - item.startFrame,
                                    VFX_LAST_FRAME,
                                  );
                                  openContextMenu(e, [
                                    {
                                      type: "header",
                                      label: t("关键帧 · {name} F{frame}", { name: tc(layer.name), frame: String(localF) }),
                                    },
                                    {
                                      label: t("跳转到第 {local} 帧 (全局 F{frame})", { local: String(localF), frame: String(keyGlobalF).padStart(3, "0") }),
                                      icon: <Crosshair size={13} />,
                                      onClick: () => seek(keyGlobalF),
                                    },
                                    {
                                      label: t("前移 1 帧 (→ F{frame})", { frame: String(Math.max(0, localF - 1)) }),
                                      icon: <StepBack size={13} />,
                                      disabled: localF <= 0,
                                      onClick: () =>
                                        moveLayerKeyframe(item.id, layer.id, localF, Math.max(0, localF - 1)),
                                    },
                                    {
                                      label: t("后移 1 帧 (→ F{frame})", { frame: String(Math.min(VFX_LAST_FRAME, localF + 1)) }),
                                      icon: <StepForward size={13} />,
                                      disabled: localF >= VFX_LAST_FRAME,
                                      onClick: () =>
                                        moveLayerKeyframe(
                                          item.id,
                                          layer.id,
                                          localF,
                                          Math.min(VFX_LAST_FRAME, localF + 1),
                                        ),
                                    },
                                    ...(playheadLocalF !== localF
                                      ? [
                                          {
                                            label: t("移动到播放头 (→ F{frame})", { frame: String(playheadLocalF) }),
                                            icon: <Diamond size={13} />,
                                            onClick: () =>
                                              moveLayerKeyframe(
                                                item.id,
                                                layer.id,
                                                localF,
                                                playheadLocalF,
                                              ),
                                          },
                                        ]
                                      : []),
                                    { type: "divider" },
                                    {
                                      label: t("删除此关键帧"),
                                      icon: <Trash2 size={13} />,
                                      shortcut: "Del",
                                      danger: true,
                                      onClick: () => removeLayerKeyframe(item.id, layer.id, localF),
                                    },
                                    ...(keyframes.length > 1
                                      ? [
                                          {
                                            label: t("清空本层全部关键帧 ({n})", { n: keyframes.length }),
                                            icon: <Trash2 size={13} />,
                                            danger: true,
                                            onClick: () => clearAllLayerKeyframes(item.id, layer.id),
                                          },
                                        ]
                                      : []),
                                  ]);
                                }}
                              >
                                <span className="kf-diamond" aria-hidden="true" />
                              </button>
                              {isBeingDragged && (
                                <div
                                  className="drag-frame-pill"
                                  style={{
                                    left: (globalF / LAST_FRAME) * 100 + "%",
                                  }}
                                >
                                  F{localF} → F{displayLocalF}
                                </div>
                              )}
                            </Fragment>
                          );
                        })}
                        {notes
                          .filter(
                            (n) =>
                              n.itemId === item.id && n.layerId === layer.id,
                          )
                          .map((note) => (
                            <button
                              key={`sub-pin-${note.id}`}
                              type="button"
                              className={`sub-note-pin is-${note.status}`}
                              style={{
                                left: (note.frame / LAST_FRAME) * 100 + "%",
                              }}
                              title={t("F{frame} 批注：{comment}", { frame: String(note.frame).padStart(3, "0"), comment: note.comment })}
                              aria-label={t("{item} {layer} 第{frame}帧批注", { item: tcName(item.name), layer: tc(layer.name), frame: String(note.frame) })}
                              onClick={(e) => {
                                e.stopPropagation();
                                onSelectNote?.(note);
                              }}
                              onContextMenu={(e) =>
                                openContextMenu(e, [
                                  { type: "header", label: t("子层批注 · F{frame}", { frame: String(note.frame).padStart(3, "0") }) },
                                  {
                                    label: t("跳转并查看此批注"),
                                    icon: <MessageSquarePlus size={13} />,
                                    onClick: () => {
                                      seek(note.frame);
                                      onSelectNote?.(note);
                                    },
                                  },
                                ])
                              }
                            />
                          ))}
                        <button
                          type="button"
                          className={
                            "sub-add-key-btn " +
                            (hasKeyAtPlayhead ? "is-remove" : "")
                          }
                          title={
                            hasKeyAtPlayhead
                              ? t("点击删除「{name}」当前第 {frame} 帧的关键帧", { name: tc(layer.name), frame: String(currentLocalFrame) })
                              : t("在当前第 {frame} 帧为「{name}」打关键帧", { name: tc(layer.name), frame: String(currentLocalFrame) })
                          }
                          aria-label={
                            hasKeyAtPlayhead
                              ? t("删除 {item} {layer} 当前帧关键帧", { item: tcName(item.name), layer: tc(layer.name) })
                              : t("为 {item} {layer} 添加关键帧", { item: tcName(item.name), layer: tc(layer.name) })
                          }
                          onClick={(e) => {
                            e.stopPropagation();
                            handleToggleLayerKeyframe(item, layer);
                          }}
                        >
                          {hasKeyAtPlayhead ? (
                            <>
                              <X size={10} />
                              <Diamond size={7} fill="currentColor" />
                            </>
                          ) : (
                            <>
                              <Plus size={10} />
                              <Diamond size={7} />
                            </>
                          )}
                        </button>
                        {hoverFrame !== null && (
                          <i
                            className="track-hover-line"
                            style={{ left: (hoverFrame / LAST_FRAME) * 100 + "%" }}
                          />
                        )}
                        <i
                          className="track-cursor"
                          style={{ left: (frame / LAST_FRAME) * 100 + "%" }}
                        />
                      </div>
                    </div>
                  );
                })}
            </Fragment>
          );
        })}
        {audioClips.map((clip) => {
          const isAudioSel = clip.id === selectedAudioId && !selectedId && !selectedActorId;
          const isSliding = draggingClip?.kind === "audio" && draggingClip.itemId === clip.id && draggingClip.moved;
          const startF = isSliding ? draggingClip.previewStartFrame : clip.startFrame;
          const durFrames = Math.max(4, Math.round(clip.durationSec * FPS));
          const leftPct = (startF / LAST_FRAME) * 100;
          const widthPct = Math.min(100 - leftPct, Math.max(6, (durFrames / LAST_FRAME) * 100));
          return (
            <div
              key={clip.id}
              className={
                "timeline-row timeline-audio-row " +
                (isAudioSel ? "selected " : "") +
                (clip.muted ? "is-muted" : "")
              }
              onContextMenu={(e) => {
                select(null);
                onSelectActor?.(null);
                onSelectAudio?.(clip.id);
                openContextMenu(e, [
                  { type: "header", label: t("音效轨道 · {name}", { name: clip.name }) },
                  {
                    label: t("立即试听"),
                    icon: <Play size={13} />,
                    onClick: () => onAuditionAudio?.(clip),
                  },
                  {
                    label: t("对齐起始帧到播放头 (F{frame})", { frame: String(frame).padStart(3, "0") }),
                    icon: <Crosshair size={13} />,
                    onClick: () => onUpdateAudio?.(clip.id, { startFrame: frame }),
                  },
                  {
                    label: t("起始帧归零 (F000)"),
                    icon: <RotateCcw size={13} />,
                    disabled: clip.startFrame === 0,
                    onClick: () => onUpdateAudio?.(clip.id, { startFrame: 0 }),
                  },
                  {
                    label: clip.muted ? t("取消静音") : t("静音此音轨"),
                    icon: clip.muted ? <Volume2 size={13} /> : <VolumeX size={13} />,
                    onClick: () => onUpdateAudio?.(clip.id, { muted: !clip.muted }),
                  },
                  { type: "divider" },
                  {
                    label: t("删除此音效轨"),
                    icon: <Trash2 size={13} />,
                    danger: true,
                    onClick: () => onRemoveAudio?.(clip.id),
                  },
                ]);
              }}
            >
              <div className="track-label">
                <button
                  type="button"
                  title={clip.muted ? t("取消静音") : t("静音该音效")}
                  aria-label={clip.muted ? t("取消静音 {name}", { name: clip.name }) : t("静音 {name}", { name: clip.name })}
                  onClick={() => onUpdateAudio?.(clip.id, { muted: !clip.muted })}
                >
                  {clip.muted ? <VolumeX size={12} /> : <Volume2 size={12} className="audio-track-ico" />}
                </button>
                <button
                  type="button"
                  className="track-name"
                  onClick={() => {
                    select(null);
                    onSelectActor?.(null);
                    onSelectAudio?.(clip.id);
                  }}
                >
                  {tcName(clip.name)}
                </button>
                <button
                  type="button"
                  className="audio-mini-btn"
                  title={t("试听该音效")}
                  aria-label={t("时间轴试听 {name}", { name: clip.name })}
                  onClick={() => onAuditionAudio?.(clip)}
                >
                  <Play size={10} />
                </button>
                <button
                  type="button"
                  className="audio-mini-btn is-del"
                  title={t("删除该音效轨")}
                  aria-label={t("删除音效 {name}", { name: clip.name })}
                  onClick={() => onRemoveAudio?.(clip.id)}
                >
                  <Trash2 size={10} />
                </button>
              </div>
              <div
                className="track-area"
                onMouseMove={updateLaneHover}
                onPointerDown={(e) => {
                  if ((e.target as HTMLElement).closest(".clip-audio")) return;
                  startLaneScrub(e);
                }}
              >
                <button
                  type="button"
                  className={"clip clip-audio " + (isSliding ? "is-sliding" : "")}
                  aria-label={t("选中音效轨道 {name}", { name: clip.name })}
                  style={{
                    left: leftPct + "%",
                    width: widthPct + "%",
                    color: "#43d9ad",
                  }}
                  onPointerDown={(e) => {
                    if (e.button !== 0) return;
                    e.stopPropagation();
                    const lane = e.currentTarget.parentElement;
                    const laneWidth = lane?.getBoundingClientRect().width ?? 1;
                    setDraggingClip({
                      kind: "audio",
                      itemId: clip.id,
                      initialStartFrame: clip.startFrame,
                      previewStartFrame: clip.startFrame,
                      startX: e.clientX,
                      moved: false,
                      laneWidth,
                    });
                  }}
                  onClick={(e) => {
                    e.stopPropagation();
                    select(null);
                    onSelectActor?.(null);
                    onSelectAudio?.(clip.id);
                  }}
                >
                  <span className="audio-wave" aria-hidden="true">
                    {(clip.waveform ?? []).slice(0, 36).map((amp, i) => (
                      <i key={i} style={{ height: `${Math.max(14, Math.round(amp * 100))}%` }} />
                    ))}
                  </span>
                  <span className="clip-title">
                    {tcName(clip.name)} ({formatFixed(clip.durationSec, 1)}s)
                  </span>
                </button>
                {isSliding && (
                  <div
                    className="drag-frame-pill"
                    style={{ left: leftPct + "%" }}
                  >
                    {t("音效 F{frame}", { frame: String(startF).padStart(3, "0") })}
                  </div>
                )}
                {hoverFrame !== null && (
                  <i
                    className="track-hover-line"
                    style={{ left: (hoverFrame / LAST_FRAME) * 100 + "%" }}
                  />
                )}
                <i
                  className="track-cursor"
                  style={{ left: (frame / LAST_FRAME) * 100 + "%" }}
                />
              </div>
            </div>
          );
        })}
        {items.length === 0 && actors.length === 0 && audioClips.length === 0 && (
          <div className="empty-tracks">
            {t("添加场景实例后，可在此安排播放时间。")}
          </div>
        )}
      </div>
    </section>
  );
}
