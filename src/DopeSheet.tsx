import { useLayoutEffect, useRef, useState } from "react";
import {
  Check,
  CopyPlus,
  Crosshair,
  Footprints,
  Hand,
  Move,
  MousePointer2,
  Pause,
  PersonStanding,
  Play,
  Redo2,
  RotateCcw,
  RotateCw,
  Scissors,
  Sparkles,
  StepBack,
  StepForward,
  Trash2,
  Undo2,
} from "lucide-react";
import { openContextMenu } from "./ContextMenu";
import type { GizmoTransformMode } from "./poseGizmo";
import { formatFixed, formatNumber, formatPercent, useT } from "./i18n";
import { Range, Seg } from "./motion/controls";

export interface ContactIntervalItem {
  effector: "left_foot" | "right_foot" | "left_hand" | "right_hand";
  startFrame: number;
  endFrame: number;
  locked: boolean;
}

export interface KeyedFrameEntry {
  frame: number;
  bone: string;
  canonical: string;
}

const SPEED_OPTIONS = [0.25, 0.5, 1, 1.5] as const;

export default function DopeSheet({
  currentTime,
  duration,
  fps = 30,
  playing,
  playbackRate,
  onPlaybackRate,
  onTogglePlay,
  onScrub,
  trimStart,
  trimEnd,
  onTrimRangeChange,
  onApplyTrim,
  gizmoEnabled,
  onToggleGizmo,
  transformMode,
  onTransformMode,
  lockLeftFoot,
  lockRightFoot,
  onToggleLockLeft,
  onToggleLockRight,
  autoPhysics,
  onToggleAutoPhysics,
  physicsBlend,
  onPhysicsBlend,
  sourceKeyframes,
  editedKeys,
  onMoveKeyFrame,
  onDeleteKeyFrame,
  contacts,
  selectedBoneLabel,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onCommit,
  onCommitCopy,
  onClearKeys,
  busy,
}: {
  currentTime: number;
  duration: number;
  fps?: number;
  playing: boolean;
  playbackRate: number;
  onPlaybackRate: (rate: number) => void;
  onTogglePlay: () => void;
  onScrub: (seconds: number) => void;
  trimStart: number;
  trimEnd: number;
  onTrimRangeChange: (start: number, end: number) => void;
  onApplyTrim: () => void;
  gizmoEnabled: boolean;
  onToggleGizmo: () => void;
  transformMode: GizmoTransformMode;
  onTransformMode: (m: GizmoTransformMode) => void;
  lockLeftFoot: boolean;
  lockRightFoot: boolean;
  onToggleLockLeft: () => void;
  onToggleLockRight: () => void;
  autoPhysics: boolean;
  onToggleAutoPhysics: () => void;
  physicsBlend: number;
  onPhysicsBlend: (v: number) => void;
  sourceKeyframes: number[];
  editedKeys: KeyedFrameEntry[];
  onMoveKeyFrame: (fromFrame: number, toFrame: number) => void;
  onDeleteKeyFrame: (frame: number) => void;
  contacts: ContactIntervalItem[];
  selectedBoneLabel: string | null;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onCommit: () => void;
  onCommitCopy: () => void;
  onClearKeys: () => void;
  busy: boolean;
}) {
  const t = useT();
  const trackRef = useRef<HTMLDivElement>(null);
  const [dragMode, setDragMode] = useState<
    | { kind: "scrub" }
    | { kind: "trim-in" }
    | { kind: "trim-out" }
    | { kind: "key"; originFrame: number; currentFrame: number }
    | null
  >(null);
  const [selectedKeyFrame, setSelectedKeyFrame] = useState<number | null>(null);
  const [laneWidth, setLaneWidth] = useState(0);
  useLayoutEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const measure = () => setLaneWidth(el.clientWidth);
    measure();
    const resize = new ResizeObserver(measure);
    resize.observe(el);
    return () => resize.disconnect();
  }, []);

  const totalFrames = Math.max(1, Math.round(duration * fps));
  const curFrame = Math.min(totalFrames, Math.max(0, Math.round(currentTime * fps)));
  const safeTrimStart = Math.max(0, Math.min(totalFrames - 1, Math.round(trimStart)));
  const safeTrimEnd = Math.max(safeTrimStart + 1, Math.min(totalFrames, Math.round(trimEnd)));
  const hasCustomTrim = safeTrimStart > 0 || safeTrimEnd < totalFrames;
  const pct = (frame: number) => `${Math.min(100, Math.max(0, (frame / totalFrames) * 100)).toFixed(3)}%`;

  function frameFromClientX(clientX: number): number {
    const el = trackRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / Math.max(1, rect.width)));
    return Math.round(ratio * totalFrames);
  }

  function handleTrackPointerDown(e: React.PointerEvent<HTMLDivElement>) {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragMode({ kind: "scrub" });
    onScrub(frameFromClientX(e.clientX) / fps);
  }

  function handleTrackPointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (!dragMode || e.buttons !== 1) return;
    const f = frameFromClientX(e.clientX);
    if (dragMode.kind === "scrub") {
      onScrub(f / fps);
    } else if (dragMode.kind === "trim-in") {
      onTrimRangeChange(Math.min(f, safeTrimEnd - 2), safeTrimEnd);
    } else if (dragMode.kind === "trim-out") {
      onTrimRangeChange(safeTrimStart, Math.max(f, safeTrimStart + 2));
    } else if (dragMode.kind === "key") {
      if (f !== dragMode.currentFrame) {
        onMoveKeyFrame(dragMode.currentFrame, f);
        setDragMode({ kind: "key", originFrame: dragMode.originFrame, currentFrame: f });
        setSelectedKeyFrame(f);
        onScrub(f / fps);
      }
    }
  }

  function handleTrackPointerUp() {
    setDragMode(null);
  }

  function startTrimDrag(kind: "trim-in" | "trim-out", e: React.PointerEvent) {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current?.setPointerCapture(e.pointerId);
    setDragMode({ kind });
  }

  function startKeyDrag(frame: number, e: React.PointerEvent) {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current?.setPointerCapture(e.pointerId);
    setSelectedKeyFrame(frame);
    setDragMode({ kind: "key", originFrame: frame, currentFrame: frame });
    onScrub(frame / fps);
  }

  function openTrackContextMenu(e: React.MouseEvent<HTMLDivElement>) {
    const clickedFrame = frameFromClientX(e.clientX);
    openContextMenu(e, [
      {
        type: "header",
        label: t("动作时间轴 · 第 {frame} 帧 ({seconds}s)", { frame: String(clickedFrame), seconds: formatFixed(clickedFrame / fps, 2) }),
      },
      {
        label: t("跳转播放头到第 {frame} 帧", { frame: String(clickedFrame) }),
        icon: <Crosshair size={13} />,
        onClick: () => onScrub(clickedFrame / fps),
      },
      {
        label: playing ? t("暂停播放") : t("开始播放"),
        icon: playing ? <Pause size={13} /> : <Play size={13} />,
        shortcut: "Space",
        onClick: onTogglePlay,
      },
      { type: "divider" },
      {
        label: t("设第 {frame} 帧为裁切入点 (In)", { frame: String(clickedFrame) }),
        icon: <Scissors size={13} />,
        onClick: () => onTrimRangeChange(Math.min(clickedFrame, safeTrimEnd - 2), safeTrimEnd),
      },
      {
        label: t("设第 {frame} 帧为裁切出点 (Out)", { frame: String(clickedFrame) }),
        icon: <Scissors size={13} />,
        onClick: () => onTrimRangeChange(safeTrimStart, Math.max(clickedFrame, safeTrimStart + 2)),
      },
      ...(hasCustomTrim
        ? [
            {
              label: t("应用裁切并无缝循环 ({start}–{end}f)", { start: String(safeTrimStart), end: String(safeTrimEnd) }),
              icon: <Scissors size={13} />,
              disabled: busy,
              onClick: onApplyTrim,
            },
            {
              label: t("重置裁切范围 (0–{total}f)", { total: String(totalFrames) }),
              icon: <RotateCcw size={13} />,
              onClick: () => onTrimRangeChange(0, totalFrames),
            },
          ]
        : []),
      { type: "divider" },
      {
        label: gizmoEnabled ? t("关闭 3D 调姿态手柄") : t("开启 3D 调姿态手柄"),
        icon: <MousePointer2 size={13} />,
        onClick: onToggleGizmo,
      },
      {
        label: lockLeftFoot ? t("取消左脚锁定") : t("固定左脚不滑动"),
        icon: <Footprints size={13} />,
        onClick: onToggleLockLeft,
      },
      {
        label: lockRightFoot ? t("取消右脚锁定") : t("固定右脚不滑动"),
        icon: <Footprints size={13} />,
        onClick: onToggleLockRight,
      },
      {
        label: autoPhysics ? t("关闭物理惯性校正") : t("开启物理惯性校正"),
        icon: <Sparkles size={13} />,
        onClick: onToggleAutoPhysics,
      },
      { type: "divider" },
      ...(canUndo
        ? [
            {
              label: t("撤销姿态修改"),
              icon: <Undo2 size={13} />,
              shortcut: "Ctrl+Z",
              onClick: onUndo,
            },
          ]
        : []),
      ...(canRedo
        ? [
            {
              label: t("重做姿态修改"),
              icon: <Redo2 size={13} />,
              shortcut: "Ctrl+Y",
              onClick: onRedo,
            },
          ]
        : []),
      ...(editedKeys.length > 0
        ? [
            {
              label: t("放弃未保存修改 ({n} 帧)", { n: editedKeys.length }),
              icon: <Trash2 size={13} />,
              danger: true,
              disabled: busy,
              onClick: onClearKeys,
            },
          ]
        : []),
    ]);
  }

  function openTrimContextMenu(e: React.MouseEvent) {
    openContextMenu(e, [
      { type: "header", label: t("裁切区间 · {start}–{end} 帧", { start: String(safeTrimStart), end: String(safeTrimEnd) }) },
      {
        label: t("跳到入点 (第 {frame} 帧)", { frame: String(safeTrimStart) }),
        icon: <StepBack size={13} />,
        onClick: () => onScrub(safeTrimStart / fps),
      },
      {
        label: t("跳到出点 (第 {frame} 帧)", { frame: String(safeTrimEnd) }),
        icon: <StepForward size={13} />,
        onClick: () => onScrub(safeTrimEnd / fps),
      },
      { type: "divider" },
      {
        label: t("应用裁切并无缝循环 ({start}–{end}f)", { start: String(safeTrimStart), end: String(safeTrimEnd) }),
        icon: <Scissors size={13} />,
        disabled: busy || !hasCustomTrim,
        onClick: onApplyTrim,
      },
      {
        label: t("重置裁切为全长 (0–{total}f)", { total: String(totalFrames) }),
        icon: <RotateCcw size={13} />,
        disabled: !hasCustomTrim,
        onClick: () => onTrimRangeChange(0, totalFrames),
      },
    ]);
  }

  const hipsKeys = new Set(
    editedKeys
      .filter((k) => k.canonical === "hips" || k.canonical === "spine" || k.canonical === "chest" || k.canonical === "head")
      .map((k) => k.frame),
  );
  const armKeys = new Set(
    editedKeys.filter((k) => k.canonical.includes("arm") || k.canonical.includes("hand")).map((k) => k.frame),
  );
  const legKeys = new Set(
    editedKeys.filter((k) => k.canonical.includes("leg") || k.canonical.includes("foot")).map((k) => k.frame),
  );
  const leftContacts = contacts.filter((c) => c.effector === "left_foot");
  const rightContacts = contacts.filter((c) => c.effector === "right_foot");

  // Ruler (SPEC §11): ticks on real frame boundaries; a labelled major tick every 5 frames and a minor tick every
  // frame, thinned out when the frames get too close; the final label is dropped when it would clip.
  const pxPerFrame = laneWidth > 0 ? laneWidth / totalFrames : 0;
  const majorStep = [5, 10, 15, 30, 60, 120, 300, 600].find((s) => s * pxPerFrame >= 34) ?? 1200;
  const minorStep = pxPerFrame >= 5 ? 1 : (majorStep / 5) * pxPerFrame >= 5 ? majorStep / 5 : 0;
  const ticks: Array<{ f: number; major: boolean }> = [];
  if (pxPerFrame > 0) {
    const step = minorStep || majorStep;
    for (let f = 0; f <= totalFrames; f += step) ticks.push({ f, major: f % majorStep === 0 });
  }

  const selectedKeyExists = selectedKeyFrame !== null && editedKeys.some((k) => k.frame === selectedKeyFrame);
  const canCommit = !busy && (editedKeys.length > 0 || autoPhysics);

  const keyRow = (keys: Set<number>, tone: string, label: string) =>
    Array.from(keys).map((f) => (
      <i
        key={`${tone}-${f}`}
        className={"key" + (selectedKeyFrame === f ? " sel" : "")}
        style={{ left: pct(f) }}
        onPointerDown={(e) => startKeyDrag(f, e)}
        onContextMenu={(e) => {
          setSelectedKeyFrame(f);
          openContextMenu(e, [
            { type: "header", label: t("{part}关键帧 · 第 {frame} 帧", { part: label, frame: String(f) }) },
            {
              label: t("跳转播放头到第 {frame} 帧", { frame: String(f) }),
              icon: <Crosshair size={13} />,
              onClick: () => onScrub(f / fps),
            },
            {
              label: t("设此帧为裁切入点 (In = {frame}f)", { frame: String(f) }),
              icon: <Scissors size={13} />,
              onClick: () => onTrimRangeChange(Math.min(f, safeTrimEnd - 2), safeTrimEnd),
            },
            {
              label: t("设此帧为裁切出点 (Out = {frame}f)", { frame: String(f) }),
              icon: <Scissors size={13} />,
              onClick: () => onTrimRangeChange(safeTrimStart, Math.max(f, safeTrimStart + 2)),
            },
            { type: "divider" },
            {
              label: t("前移 1 帧 (→ 第 {frame} 帧)", { frame: String(Math.max(0, f - 1)) }),
              icon: <StepBack size={13} />,
              disabled: f <= 0,
              onClick: () => {
                const next = Math.max(0, f - 1);
                onMoveKeyFrame(f, next);
                setSelectedKeyFrame(next);
                onScrub(next / fps);
              },
            },
            {
              label: t("后移 1 帧 (→ 第 {frame} 帧)", { frame: String(Math.min(totalFrames, f + 1)) }),
              icon: <StepForward size={13} />,
              disabled: f >= totalFrames,
              onClick: () => {
                const next = Math.min(totalFrames, f + 1);
                onMoveKeyFrame(f, next);
                setSelectedKeyFrame(next);
                onScrub(next / fps);
              },
            },
            { type: "divider" },
            {
              label: t("删除第 {frame} 帧关键帧", { frame: String(f) }),
              icon: <Trash2 size={13} />,
              danger: true,
              onClick: () => {
                onDeleteKeyFrame(f);
                if (selectedKeyFrame === f) setSelectedKeyFrame(null);
              },
            },
          ]);
        }}
        title={t("第 {frame} 帧 · {part}关键帧（左右拖动调帧 / 右键快捷操作）", { frame: String(f), part: label })}
      />
    ));

  const contactBar = (c: ContactIntervalItem, idx: number, side: "left" | "right") => {
    const left = side === "left";
    const lock = left ? lockLeftFoot : lockRightFoot;
    const toggleLock = left ? onToggleLockLeft : onToggleLockRight;
    return (
      <i
        key={`${side}-${idx}`}
        className={"contact " + (left ? "l" : "r")}
        style={{ left: pct(c.startFrame), width: `${Math.max(1.2, ((c.endFrame - c.startFrame) / totalFrames) * 100)}%` }}
        onContextMenu={(e) =>
          openContextMenu(e, [
            {
              type: "header",
              label: left
                ? t("左脚着地 · {start}–{end} 帧", { start: String(c.startFrame), end: String(c.endFrame) })
                : t("右脚着地 · {start}–{end} 帧", { start: String(c.startFrame), end: String(c.endFrame) }),
            },
            {
              label: t("跳到着地帧 (第 {frame} 帧)", { frame: String(c.startFrame) }),
              icon: <StepBack size={13} />,
              onClick: () => onScrub(c.startFrame / fps),
            },
            {
              label: t("跳到离地帧 (第 {frame} 帧)", { frame: String(c.endFrame) }),
              icon: <StepForward size={13} />,
              onClick: () => onScrub(c.endFrame / fps),
            },
            { type: "divider" },
            {
              label: left
                ? (lock ? t("取消左脚锁定") : t("固定左脚不滑动"))
                : (lock ? t("取消右脚锁定") : t("固定右脚不滑动")),
              icon: <Footprints size={13} />,
              onClick: toggleLock,
            },
          ])
        }
        title={left
          ? t("左脚着地：第 {start}–{end} 帧（右键快捷操作）", { start: String(c.startFrame), end: String(c.endFrame) })
          : t("右脚着地：第 {start}–{end} 帧（右键快捷操作）", { start: String(c.startFrame), end: String(c.endFrame) })}
      />
    );
  };

  return (
    <div className="mo-dope" aria-label={t("关键帧时间轴")}>
      <div className={"tl-bar mo-dope-bar" + (autoPhysics || hasCustomTrim || selectedKeyExists || selectedBoneLabel ? " is-full" : "")}>
        <div className="mo-transport">
          <button type="button" className="ibtn" title={t("上一帧")} aria-label={t("上一帧")} disabled={curFrame <= 0}
            onClick={() => onScrub(Math.max(0, curFrame - 1) / fps)}>
            <StepBack className="i" />
          </button>
          <button
            type="button"
            className="btn btn-secondary has-icon mo-play"
            onClick={onTogglePlay}
            title={playing ? t("暂停 (空格)") : t("播放 (空格)")}
          >
            {playing ? <Pause className="i" /> : <Play className="i" />}
            <span className="mo-bar-label">{playing ? t("暂停") : t("播放")}</span>
          </button>
          <button type="button" className="ibtn" title={t("下一帧")} aria-label={t("下一帧")} disabled={curFrame >= totalFrames}
            onClick={() => onScrub(Math.min(totalFrames, curFrame + 1) / fps)}>
            <StepForward className="i" />
          </button>
        </div>
        <Seg
          className="mo-speed"
          label={t("播放速度")}
          value={playbackRate as (typeof SPEED_OPTIONS)[number]}
          onChange={onPlaybackRate}
          options={SPEED_OPTIONS.map((rate) => ({ value: rate, label: `${formatNumber(rate)}×`, title: t("{rate} 倍速播放", { rate: String(rate) }) }))}
        />
        <span className="timecode" title={t("当前帧 / 总帧数")}>
          <span className="f">{"F" + String(curFrame).padStart(3, "0")}</span>
          <span className="d">/ {totalFrames}</span>
        </span>

        <span className="spacer" />

        <div className="mo-bar-group">
          <button
            type="button"
            className={"btn btn-quiet has-icon mo-toggle" + (gizmoEnabled ? " is-on" : "")}
            aria-pressed={gizmoEnabled}
            onClick={onToggleGizmo}
            title={t("暂停后可直接在视口中拖动角色的手、脚、躯干来调整姿态")}
          >
            <MousePointer2 className="i" /><span className="mo-bar-label">{t("调姿态")}</span>
          </button>
          {gizmoEnabled && (
            <Seg
              className="mo-icon-seg"
              label={t("拖拽方式")}
              value={transformMode}
              onChange={onTransformMode}
              options={[
                { value: "translate", label: "", icon: Move, title: t("移动 (W)") },
                { value: "rotate", label: "", icon: RotateCw, title: t("旋转 (E)") },
              ]}
            />
          )}
          <div className="mo-locks" role="group" aria-label={t("拖动时固定双脚")}>
            <Footprints className="i sm" aria-hidden="true" />
            <button type="button" className={"pill" + (lockLeftFoot ? " is-on" : "")} aria-pressed={lockLeftFoot} onClick={onToggleLockLeft} title={t("调整躯干时固定左脚不滑动")}>
              <Check className="i" />{t("左")}
            </button>
            <button type="button" className={"pill" + (lockRightFoot ? " is-on" : "")} aria-pressed={lockRightFoot} onClick={onToggleLockRight} title={t("调整躯干时固定右脚不滑动")}>
              <Check className="i" />{t("右")}
            </button>
          </div>
          {selectedBoneLabel && <span className="tag mo-bone-tag" title={selectedBoneLabel}>{selectedBoneLabel}</span>}
          {selectedKeyExists && (
            <button
              type="button"
              className="btn btn-quiet has-icon"
              onClick={() => {
                if (selectedKeyFrame !== null) {
                  onDeleteKeyFrame(selectedKeyFrame);
                  setSelectedKeyFrame(null);
                }
              }}
              title={t("删除第 {frame} 帧的关键帧", { frame: String(selectedKeyFrame) })}
            >
              <Trash2 className="i" /><span className="mo-bar-label">{t("删除帧")}</span>
            </button>
          )}
          {hasCustomTrim && (
            <button
              type="button"
              className="btn btn-quiet has-icon"
              disabled={busy}
              onClick={onApplyTrim}
              title={t("只保留第 {start}–{end} 帧并做成无缝循环", { start: String(safeTrimStart), end: String(safeTrimEnd) })}
            >
              <Scissors className="i" />{t("裁切 {start}–{end}", { start: String(safeTrimStart), end: String(safeTrimEnd) })}
            </button>
          )}
        </div>

        <span className="sep-v" />

        <div className="mo-bar-group">
          <button type="button" className="ibtn" disabled={!canUndo} onClick={onUndo} title={t("撤销 ({shortcut})", { shortcut: "Ctrl+Z" })} aria-label={t("撤销")}>
            <Undo2 className="i" />
          </button>
          <button type="button" className="ibtn" disabled={!canRedo} onClick={onRedo} title={t("重做 ({shortcut})", { shortcut: "Ctrl+Y" })} aria-label={t("重做")}>
            <Redo2 className="i" />
          </button>
          <label className="check-row mo-physics" title={t("让动作更符合物理：惯性跟随、脚不穿地、腾空自然")}>
            <input type="checkbox" checked={autoPhysics} onChange={onToggleAutoPhysics} />
            <span className="sw" aria-hidden="true" />
            <span>{t("物理")}</span>
          </label>
          {autoPhysics && (
            <span className="mo-blend" title={t("物理校正强度")}>
              <Range label={t("物理校正强度")} value={physicsBlend} min={0.1} max={1} step={0.05} onChange={onPhysicsBlend} />
              <span className="readval">{formatPercent(Math.round(physicsBlend * 100))}</span>
            </span>
          )}
          {editedKeys.length > 0 && (
            <button type="button" className="ibtn" disabled={busy} onClick={onClearKeys} title={t("放弃未保存的姿态修改")} aria-label={t("放弃修改")}>
              <RotateCcw className="i" />
            </button>
          )}
          <button type="button" className="btn btn-secondary" disabled={!canCommit} onClick={onCommit} title={t("把修改直接写入当前动作")}>
            {editedKeys.length > 0 ? t("应用 · {count}", { count: editedKeys.length }) : t("应用")}
          </button>
          <button
            type="button"
            className="ibtn"
            disabled={!canCommit}
            onClick={onCommitCopy}
            title={t("另存为新动作（保留原动作）")}
            aria-label={t("另存为新动作")}
          >
            <CopyPlus className="i" />
          </button>
        </div>
      </div>

      <div className="tline mo-tline">
        <div className="tl-heads">
          <div className="tl-ruler">{t("帧")} · <span className="num">{fps}</span> FPS</div>
          <div className="tl-head"><PersonStanding className="i sm" /><span className="t">{t("躯干")}</span></div>
          <div className="tl-head"><Hand className="i sm" /><span className="t">{t("手臂")}</span></div>
          <div className="tl-head"><Footprints className="i sm" /><span className="t">{t("腿部")}</span></div>
          <div className="tl-head">
            <Footprints className="i sm" />
            <span className="t">{t("脚步落地")}</span>
            <span className="trail mo-contact-legend">
              <i className="contact l" />{t("左")}
              <i className="contact r" />{t("右")}
            </span>
          </div>
        </div>

        <div
          className="tl-lanes mo-lanes"
          onPointerDown={handleTrackPointerDown}
          onPointerMove={handleTrackPointerMove}
          onPointerUp={handleTrackPointerUp}
          onPointerCancel={handleTrackPointerUp}
          onContextMenu={openTrackContextMenu}
        >
          <div className="tl-ruler">
            <div className="mo-lane-in" ref={trackRef}>
              {ticks.map(({ f, major }) => (
                <i key={f} className={"tk" + (major ? " maj" : "")} style={{ left: pct(f) }} />
              ))}
              {ticks.filter(({ f, major }) => major && (totalFrames - f) * pxPerFrame + 12 >= 22).map(({ f }) => (
                <span key={`l-${f}`} className="lb" style={{ left: pct(f) }}>{f}</span>
              ))}
              <div
                className="mo-range-bar"
                style={{ left: pct(safeTrimStart), width: `${Math.max(1, ((safeTrimEnd - safeTrimStart) / totalFrames) * 100)}%` }}
              />
              <button
                type="button"
                className="mo-trim is-in"
                style={{ left: pct(safeTrimStart) }}
                onPointerDown={(e) => startTrimDrag("trim-in", e)}
                onContextMenu={openTrimContextMenu}
                title={t("拖动设置起始帧（当前第 {frame} 帧 · 右键更多操作）", { frame: String(safeTrimStart) })}
                aria-label={t("拖动设置起始帧")}
              />
              <button
                type="button"
                className="mo-trim is-out"
                style={{ left: pct(safeTrimEnd) }}
                onPointerDown={(e) => startTrimDrag("trim-out", e)}
                onContextMenu={openTrimContextMenu}
                title={t("拖动设置结束帧（当前第 {frame} 帧 · 右键更多操作）", { frame: String(safeTrimEnd) })}
                aria-label={t("拖动设置结束帧")}
              />
            </div>
          </div>
          <div className="tl-lane">
            <div className="mo-lane-in">
              {sourceKeyframes.map((f) => (
                <i key={`src-${f}`} className="key mo-src" style={{ left: pct(f) }} />
              ))}
              {keyRow(hipsKeys, "torso", t("躯干"))}
            </div>
          </div>
          <div className="tl-lane"><div className="mo-lane-in">{keyRow(armKeys, "arm", t("手臂"))}</div></div>
          <div className="tl-lane"><div className="mo-lane-in">{keyRow(legKeys, "leg", t("腿部"))}</div></div>
          <div className="tl-lane">
            <div className="mo-lane-in">
              {leftContacts.map((c, idx) => contactBar(c, idx, "left"))}
              {rightContacts.map((c, idx) => contactBar(c, idx, "right"))}
            </div>
          </div>
          <div className="mo-lanes-over" aria-hidden="true">
            {safeTrimStart > 0 && <div className="mo-out" style={{ left: 0, width: pct(safeTrimStart) }} />}
            {safeTrimEnd < totalFrames && (
              <div className="mo-out" style={{ left: pct(safeTrimEnd), right: 0 }} />
            )}
            <div className="playhead" style={{ left: pct(curFrame) }} />
          </div>
          <div className="lane-end mo-lane-end" />
        </div>
      </div>
    </div>
  );
}
