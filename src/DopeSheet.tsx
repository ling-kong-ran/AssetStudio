import { useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  Bone,
  Check,
  CopyPlus,
  Diamond,
  Crosshair,
  Footprints,
  Hand,
  Layers,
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
import { formatFixed, formatNumber, formatPercent, t, useT } from "./i18n";
import { jointLabel, laneOf, type Lane, posedWith } from "./jointSlots";
import { Range, Seg, TYPED_IN } from "./motion/controls";
import type { ClipSpan, PoseKey } from "./motion/poseKeys";
import type { KeyRef } from "./motion/usePoseKeys";
import NumField from "./shell/NumField";
import { CheckRow, Prop } from "./shell/Plate";
import { Popover } from "./workflow/Popover";

export interface TrimEdit {
  startFrame: number;
  endFrame: number;
  loopBlendFrames: number;
  preserveRootMotion: boolean;
  replaceSource: boolean;
}

function TrimPanel({ anchor, last, start, end, change, apply, close }: {
  anchor: DOMRect; last: number; start: number; end: number;
  change: (start: number, end: number) => void; apply: (edit: TrimEdit) => void; close: () => void;
}) {
  const t = useT();
  const [blend, setBlend] = useState(0);
  const [travel, setTravel] = useState(true);
  const invalid = blend > end - start || !Number.isSafeInteger(blend) || blend < 0;
  const unchanged = !start && end === last && !blend;
  const send = (replaceSource: boolean) => {
    apply({ startFrame: start, endFrame: end, loopBlendFrames: blend, preserveRootMotion: travel, replaceSource });
    close();
  };
  const title = t("裁切与循环");
  return <Popover anchor={anchor} keep="[data-motion-trim]" label={title} onClose={close}>
    <div className="wf-pop-head">{title}</div>
    <Prop label={t("从第几帧")}>
      <NumField compact label={t("从第几帧")} value={start} min={0} max={end - 1} onChange={(v) => change(v, end)} />
    </Prop>
    <Prop label={t("到第几帧")}>
      <NumField compact label={t("到第几帧")} value={end} min={start + 1} max={last} onChange={(v) => change(start, v)} />
    </Prop>
    <Prop label={t("循环过渡")}>
      <NumField compact label={t("循环过渡帧")} value={blend} min={0} invalid={invalid} onChange={setBlend} />
    </Prop>
    {invalid ? <p role="alert">{t("首帧后只有 {n} 帧可用于循环过渡", { n: end - start })}</p>
      : <p>{t("保留起止两帧。过渡为 0 时只裁切，大于 0 时把末尾这些帧逐渐过渡到起始姿势。")}</p>}
    {blend > 0 && <CheckRow checked={travel} onChange={setTravel}>{t("保留水平位移")}</CheckRow>}
    <div className="wf-do">
      <button type="button" className="btn btn-secondary" disabled={invalid || unchanged} onClick={() => send(false)}>{t("另存副本")}</button>
      <button type="button" className="btn btn-primary" disabled={invalid || unchanged} onClick={() => send(true)}>{t("更新此动作")}</button>
    </div>
  </Popover>;
}

export interface ContactIntervalItem {
  effector: "left_foot" | "right_foot" | "left_hand" | "right_hand";
  startFrame: number;
  endFrame: number;
  locked: boolean;
}

const SPEED_OPTIONS = [0.25, 0.5, 1, 1.5] as const;

const LANES: Array<{ id: Lane; label: () => string; icon: typeof Hand }> = [
  { id: "torso", label: () => t("躯干"), icon: PersonStanding },
  { id: "arms", label: () => t("手臂"), icon: Hand },
  { id: "legs", label: () => t("腿部"), icon: Footprints },
  { id: "other", label: () => t("其他关节"), icon: Layers },
];

/** The keys of one row at one frame. */
interface PickedKeys {
  row: Lane | "joint";
  frame: number;
}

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
  trimBlocked,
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
  keys,
  span,
  joint,
  canEdit,
  canKey,
  onKeyHere,
  onMoveKeys,
  onCopyKeys,
  onDeleteKeys,
  onReach,
  range,
  onRange,
  contacts,
  dirty,
  savesCopy,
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
  onApplyTrim: (edit: TrimEdit) => void;
  trimBlocked: string | null;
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
  keys: readonly PoseKey[];
  span: ClipSpan;
  /** Slot of the chosen joint. */
  joint: string | null;
  /** The keys can be changed now. */
  canEdit: boolean;
  canKey: boolean;
  onKeyHere: () => void;
  onMoveKeys: (keys: KeyRef[], frame: number) => void;
  onCopyKeys: (keys: KeyRef[], frame: number) => void;
  onDeleteKeys: (keys: KeyRef[]) => void;
  onReach: (keys: KeyRef[], side: 0 | 1, frames: number) => void;
  /** A span of time that is chosen, for a request; trimming has its own. */
  range: [number, number] | null;
  onRange: (range: [number, number] | null) => void;
  contacts: ContactIntervalItem[];
  dirty: boolean;
  /** The motion on the stage is not in the library: saving puts a new one there. */
  savesCopy: boolean;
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
  const trimButton = useRef<HTMLButtonElement>(null);
  const [trimAnchor, setTrimAnchor] = useState<DOMRect | null>(null);
  const showTrim = () => setTrimAnchor(trimButton.current?.getBoundingClientRect() ?? null);
  const trimLocked = busy || !!trimBlocked;
  useEffect(() => { if (trimLocked) setTrimAnchor(null); }, [trimLocked]);
  const [dragMode, setDragMode] = useState<
    | { kind: "scrub" }
    | { kind: "trim-in" }
    | { kind: "trim-out" }
    | { kind: "range"; from: number; to: number }
    | { kind: "key"; picked: PickedKeys; refs: KeyRef[]; to: number; copy: boolean }
    | { kind: "reach"; side: 0 | 1; refs: PoseKey[]; to: number }
    | null
  >(null);
  const [picked, setPicked] = useState<PickedKeys | null>(null);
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
    const frame = frameFromClientX(e.clientX);
    if (e.shiftKey) {
      setDragMode({ kind: "range", from: frame, to: frame });
      return;
    }
    setPicked(null);
    setDragMode({ kind: "scrub" });
    onScrub(frame / fps);
  }

  function handleTrackPointerMove(e: React.PointerEvent<HTMLDivElement>) {
    if (!dragMode || e.buttons !== 1) return;
    const f = frameFromClientX(e.clientX);
    if (dragMode.kind === "scrub") {
      onScrub(f / fps);
    } else if (dragMode.kind === "trim-in") {
      onTrimRangeChange(Math.min(f, safeTrimEnd - 1), safeTrimEnd);
    } else if (dragMode.kind === "trim-out") {
      onTrimRangeChange(safeTrimStart, Math.max(f, safeTrimStart + 1));
    } else if (dragMode.kind === "key") {
      setDragMode({ ...dragMode, to: f, copy: e.altKey });
      if (f !== dragMode.to) onScrub(f / fps);
    } else if (f !== dragMode.to) {
      setDragMode({ ...dragMode, to: f });
    }
  }

  /** The list only changes when the pointer lets go: one step to undo, and no key is run over on the way. */
  function handleTrackPointerUp(e: React.PointerEvent<HTMLDivElement>) {
    if (dragMode?.kind === "key" && locked) {
      setDragMode(null);
      return;
    }
    if (dragMode?.kind === "range") {
      const [from, to] = [dragMode.from, dragMode.to].sort((a, b) => a - b);
      onRange(from === to ? null : [from, to]);
    } else if (dragMode?.kind === "key" && dragMode.to !== dragMode.picked.frame) {
      (e.altKey ? onCopyKeys : onMoveKeys)(dragMode.refs, dragMode.to);
      setPicked({ ...dragMode.picked, frame: dragMode.to });
    } else if (dragMode?.kind === "reach") {
      onReach(dragMode.refs, dragMode.side, reachAt(dragMode.refs[0].frame, dragMode.side, dragMode.to));
    }
    setDragMode(null);
  }

  /** Frames from a key to where its reach is dragged; in a loop, over the seam. */
  function reachAt(frame: number, side: 0 | 1, to: number): number {
    const away = side ? to - frame : frame - to;
    if (away >= 0) return away;
    const others = jointKeys.filter((key) => key.frame !== frame);
    return span.loop && !others.some((key) => (side ? key.frame <= to : key.frame >= to)) ? away + span.lastFrame : 0;
  }

  function startTrimDrag(kind: "trim-in" | "trim-out", e: React.PointerEvent) {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current?.setPointerCapture(e.pointerId);
    setDragMode({ kind });
  }

  function startKeyDrag(picked: PickedKeys, refs: KeyRef[], e: React.PointerEvent) {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current?.setPointerCapture(e.pointerId);
    setPicked(picked);
    setDragMode({ kind: "key", picked, refs, to: picked.frame, copy: false });
    onScrub(picked.frame / fps);
  }

  function startReachDrag(refs: PoseKey[], side: 0 | 1, to: number, e: React.PointerEvent) {
    if (e.button !== 0) return;
    e.stopPropagation();
    trackRef.current?.setPointerCapture(e.pointerId);
    setDragMode({ kind: "reach", refs, side, to });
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
        onClick: () => onTrimRangeChange(Math.min(clickedFrame, safeTrimEnd - 1), safeTrimEnd),
      },
      {
        label: t("设第 {frame} 帧为裁切出点 (Out)", { frame: String(clickedFrame) }),
        icon: <Scissors size={13} />,
        onClick: () => onTrimRangeChange(safeTrimStart, Math.max(clickedFrame, safeTrimStart + 1)),
      },
      ...(hasCustomTrim
        ? [
            {
              label: trimBlocked || t("裁切与循环"),
              icon: <Scissors size={13} />,
              disabled: trimLocked,
              onClick: showTrim,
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
      ...(dirty
        ? [
            {
              label: t("放弃未保存的姿态修改"),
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
        label: trimBlocked || t("裁切与循环"),
        icon: <Scissors size={13} />,
        disabled: trimLocked,
        onClick: showTrim,
      },
      {
        label: t("重置裁切为全长 (0–{total}f)", { total: String(totalFrames) }),
        icon: <RotateCcw size={13} />,
        disabled: !hasCustomTrim,
        onClick: () => onTrimRangeChange(0, totalFrames),
      },
    ]);
  }

  const jointKeys = joint ? keys.filter((key) => posedWith(joint).includes(key.bone)).sort((a, b) => a.frame - b.frame) : [];
  /** Frame to the keys there, for one row. */
  const byFrame = (row: PickedKeys["row"]) => {
    const found = new Map<number, PoseKey[]>();
    for (const key of row === "joint" ? jointKeys : keys.filter((one) => laneOf(one.bone) === row)) found.set(key.frame, [...(found.get(key.frame) ?? []), key]);
    return found;
  };
  const lanes = LANES.filter((lane) => lane.id !== "other" || keys.some((key) => laneOf(key.bone) === "other"));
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

  const locked = busy || !canEdit;
  const pickedKeys = picked ? byFrame(picked.row).get(picked.frame) ?? [] : [];
  const remove = (refs: KeyRef[]) => {
    onDeleteKeys(refs);
    setPicked(null);
  };
  useEffect(() => {
    if (!pickedKeys.length || locked) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if ((e.key !== "Delete" && e.key !== "Backspace") || target?.closest(TYPED_IN)) return;
      e.preventDefault();
      remove(pickedKeys);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const keyRow = (row: PickedKeys["row"], label: string) => {
    const dragged = dragMode?.kind === "key" && dragMode.picked.row === row ? dragMode : null;
    return (
      <>
        {[...byFrame(row)].map(([f, refs]) => {
          const at: PickedKeys = { row, frame: f }, moving = dragged?.picked.frame === f && !dragged.copy && dragged.to !== f;
          const names = refs.map((key) => jointLabel(key.bone)).join(t("、"));
          const nudge = (to: number) => {
            onMoveKeys(refs, to);
            setPicked({ row, frame: to });
            onScrub(to / fps);
          };
          return (
            <i
              key={f}
              className={"key" + (picked?.row === row && picked.frame === f ? " sel" : "") + (refs.every((key) => key.ease === "step") ? " hold" : "") + (moving ? " is-moving" : "")}
              style={{ left: pct(f) }}
              data-frame={f}
              onPointerDown={(e) => startKeyDrag(at, refs, e)}
              onContextMenu={(e) => {
                setPicked(at);
                openContextMenu(e, [
                  { type: "header", label: t("{part}关键帧 · 第 {frame} 帧", { part: label, frame: String(f) }) },
                  {
                    label: t("跳转播放头到第 {frame} 帧", { frame: String(f) }),
                    icon: <Crosshair size={13} />,
                    onClick: () => onScrub(f / fps),
                  },
                  {
                    label: t("复制到播放头 (第 {frame} 帧)", { frame: String(curFrame) }),
                    icon: <CopyPlus size={13} />,
                    disabled: f === curFrame || locked,
                    onClick: () => {
                      onCopyKeys(refs, curFrame);
                      setPicked({ row, frame: curFrame });
                    },
                  },
                  { type: "divider" },
                  {
                    label: t("前移 1 帧 (→ 第 {frame} 帧)", { frame: String(Math.max(0, f - 1)) }),
                    icon: <StepBack size={13} />,
                    disabled: f <= 0 || locked,
                    onClick: () => nudge(f - 1),
                  },
                  {
                    label: t("后移 1 帧 (→ 第 {frame} 帧)", { frame: String(Math.min(totalFrames, f + 1)) }),
                    icon: <StepForward size={13} />,
                    disabled: f >= totalFrames || locked,
                    onClick: () => nudge(f + 1),
                  },
                  { type: "divider" },
                  {
                    label: t("删除第 {frame} 帧关键帧", { frame: String(f) }),
                    icon: <Trash2 size={13} />,
                    danger: true,
                    disabled: locked,
                    onClick: () => remove(refs),
                  },
                ]);
              }}
              title={t("第 {frame} 帧 · {joints}（左右拖动移动，按住 Alt 拖动复制，Delete 删除）", { frame: String(f), joints: names })}
            />
          );
        })}
        {dragged && dragged.to !== dragged.picked.frame && <i className="key sel is-target" style={{ left: pct(dragged.to) }} />}
      </>
    );
  };

  /** How far the keys of the chosen joint change the motion: up to the next key, and on the open sides as far as is dragged here. */
  const reachBar = () => {
    if (!jointKeys.length) return null;
    const last = span.lastFrame, from = jointKeys[0].frame, to = jointKeys[jointKeys.length - 1].frame;
    const sides = [from, to].map((frame) => jointKeys.filter((key) => key.frame === frame));
    /** Frames up to where the motion is itself again, no further than `influence` lets them reach. */
    const room = (side: 0 | 1) => {
      const open = side ? last - to || last : from || last;
      const reach = dragMode?.kind === "reach" && dragMode.side === side
        ? reachAt(dragMode.refs[0].frame, side, dragMode.to)
        : Math.max(...sides[side].map((key) => key.reach?.[side] ?? (span.loop ? open : side ? last - to : from)));
      return span.loop ? Math.min(reach, from + last - to) : reach;
    };
    const start = from - room(0), end = to + room(1);
    const over = (frame: number) => (span.loop ? (frame < 0 ? frame + last : frame > last ? frame - last : frame) : Math.min(last, Math.max(0, frame)));
    const bar = (from: number, to: number, id: string) => <i key={id} className="mo-reach" style={{ left: pct(from), width: pct(Math.max(0, to - from)) }} />;
    const handle = (side: 0 | 1, frame: number) => (
      <button
        type="button"
        className={"mo-reach-end " + (side ? "is-out" : "is-in")}
        style={{ left: pct(frame) }}
        disabled={locked}
        onPointerDown={(e) => startReachDrag(sides[side], side, frame, e)}
        title={side ? t("这一帧的修改到第 {frame} 帧淡出，拖动调整", { frame: String(frame) }) : t("这一帧的修改从第 {frame} 帧开始淡入，拖动调整", { frame: String(frame) })}
        aria-label={side ? t("关键帧影响的结束") : t("关键帧影响的开始")}
      />
    );
    return (
      <>
        {bar(Math.max(0, start), Math.min(last, end), "main")}
        {span.loop && start < 0 && bar(last + start, last, "before")}
        {span.loop && end > last && bar(0, end - last, "after")}
        {handle(0, over(start))}
        {handle(1, over(end))}
      </>
    );
  };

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

  const canCommit = !locked && dirty;
  const drawnRange = dragMode?.kind === "range" ? [dragMode.from, dragMode.to].sort((a, b) => a - b) : range;

  return (
    <div className="mo-dope" aria-label={t("关键帧时间轴")}>
      <div className={"tl-bar mo-dope-bar" + (autoPhysics || hasCustomTrim || pickedKeys.length || joint ? " is-full" : "")}>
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
          <button
            type="button"
            className="btn btn-quiet has-icon"
            disabled={!canKey || locked}
            onClick={onKeyHere}
            title={joint ? t("给「{joint}」在第 {frame} 帧打关键帧 (K)", { joint: jointLabel(joint), frame: String(curFrame) }) : t("先点选一个关节，再打关键帧 (K)")}
          >
            <Diamond className="i" /><span className="mo-bar-label">{t("打关键帧")}</span>
          </button>
          {pickedKeys.length > 0 && (
            <button
              type="button"
              className="btn btn-quiet has-icon"
              disabled={locked}
              onClick={() => remove(pickedKeys)}
              title={t("删除第 {frame} 帧的关键帧 (Delete)", { frame: String(picked!.frame) })}
            >
              <Trash2 className="i" /><span className="mo-bar-label">{t("删除帧")}</span>
            </button>
          )}
          <button type="button" className="btn btn-quiet has-icon" ref={trimButton} data-motion-trim
            aria-label={t("裁切与循环")} aria-haspopup="dialog" aria-expanded={!!trimAnchor}
            disabled={trimLocked} title={trimBlocked || t("裁切与循环")}
            onClick={() => trimAnchor ? setTrimAnchor(null) : showTrim()}>
            <Scissors className="i" />
            <span className="mo-bar-label">{hasCustomTrim ? t("裁切 {start}–{end}", { start: String(safeTrimStart), end: String(safeTrimEnd) }) : t("裁切")}</span>
          </button>
          {trimAnchor && !trimLocked && <TrimPanel anchor={trimAnchor} last={totalFrames} start={safeTrimStart}
            end={safeTrimEnd} change={onTrimRangeChange} apply={onApplyTrim} close={() => setTrimAnchor(null)} />}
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
            <input type="checkbox" checked={autoPhysics} disabled={busy} onChange={onToggleAutoPhysics} />
            <span className="sw" aria-hidden="true" />
            <span>{t("物理")}</span>
          </label>
          {autoPhysics && (
            <span className="mo-blend" title={t("物理校正强度")}>
              <Range label={t("物理校正强度")} value={physicsBlend} min={0.1} max={1} step={0.05} disabled={busy} onChange={onPhysicsBlend} />
              <span className="readval">{formatPercent(Math.round(physicsBlend * 100))}</span>
            </span>
          )}
          {dirty && (
            <button type="button" className="ibtn" disabled={busy} onClick={onClearKeys} title={t("放弃未保存的姿态修改")} aria-label={t("放弃修改")}>
              <RotateCcw className="i" />
            </button>
          )}
          <button type="button" className="btn btn-secondary" disabled={!canCommit} onClick={onCommit}
            title={savesCopy ? t("把改过的动作存进动作库，内置的那段不变") : t("保存为当前动作的新版本；关键帧以后还能改，旧版本在修订历史里")}>
            {savesCopy ? t("存入动作库") : keys.length > 0 && dirty ? t("应用 · {count}", { count: keys.length }) : t("应用")}
          </button>
          {!savesCopy && (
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
          )}
        </div>
      </div>

      <div className="tline mo-tline">
        <div className="tl-heads">
          <div className="tl-ruler">{t("帧")} · <span className="num">{fps}</span> FPS</div>
          <div className="tl-head mo-joint-head">
            <Bone className="i sm" />
            <span className={"t" + (joint ? "" : " is-none")}>{joint ? jointLabel(joint) : t("在画面上点选关节")}</span>
          </div>
          {lanes.map(({ id, label, icon: Icon }) => (
            <div key={id} className="tl-head"><Icon className="i sm" /><span className="t">{label()}</span></div>
          ))}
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
          onPointerCancel={() => setDragMode(null)}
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
              {drawnRange && (
                <div className="mo-span" style={{ left: pct(drawnRange[0]), width: pct(drawnRange[1] - drawnRange[0]) }} />
              )}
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
          <div className="tl-lane mo-joint-lane"><div className="mo-lane-in">{reachBar()}{joint && keyRow("joint", jointLabel(joint))}</div></div>
          {lanes.map(({ id, label }, i) => (
            <div key={id} className="tl-lane">
              <div className="mo-lane-in">
                {i === 0 && sourceKeyframes.map((f) => <i key={`src-${f}`} className="key mo-src" style={{ left: pct(f) }} />)}
                {keyRow(id, label())}
              </div>
            </div>
          ))}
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
