import { DesignEditor, FormControls } from "./VfxComposer";
import { useEffect, useId, useRef } from "react";
import type { CSSProperties, ChangeEvent, ReactNode } from "react";
import {
  Box,
  Copy,
  Diamond,
  Eye,
  EyeOff,
  Layers,
  Link2,
  Music2,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
  Volume2,
  VolumeX,
} from "lucide-react";
import "./inspector.css";
import type { ActorRole, SceneActor, SceneAudioClip, SceneItem } from "./types";
import type { ActorMeta } from "./sceneActors";
import type { ActorPatch, AudioPatch, ItemPatch, WorkspaceCommand } from "./commandBus";
import { LAST_FRAME as FRAME_MAX, MAX_INTENSITY as INTENSITY_MAX } from "./sceneLimits";
import { emptyGraph, evaluateParam, parameterRanges } from "./vfx";
import { formatFixed, t, tc, tcName, useT } from "./i18n";
import { localizeEffectKind } from "./i18nTerms";

export interface InspectorProps {
  onDetachAnchor: () => void;
  headerAction?: ReactNode;
  item: SceneItem | null;
  actors?: SceneActor[];
  selectedActor?: SceneActor | null;
  selectedAudio?: SceneAudioClip | null;
  actorMeta?: Record<string, ActorMeta>;
  focusedLayerId?: string | null;
  onSelectLayer?: (layerId: string | null) => void;
  currentFrame?: number;
  onSeekFrame?: (frame: number) => void;
  onUpdate: (id: string, patch: Partial<SceneItem>) => void;
  onUpdateActor?: (id: string, patch: ActorPatch) => void;
  onRemoveActor?: (id: string) => void;
  onUpdateAudio?: (id: string, patch: AudioPatch) => void;
  onRemoveAudio?: (id: string) => void;
  onAuditionAudio?: (clip: SceneAudioClip) => void;
  onBeginEdit?: (id: string) => void;
  onUpdatePreview?: (id: string, patch: ItemPatch) => void;
  onCommitEdit?: () => void;
  onDispatchCommand?: (command: WorkspaceCommand) => void;
  onRemove: (id: string) => void;
  onDuplicate: (id: string) => void;
  onReplay: (id: string) => void;
}

const PARAM_LABELS: Record<string, string> = {
  get opacity() { return t("不透明度"); },
  get size() { return t("尺寸"); },
  get spin() { return t("旋转速度"); },
  get count() { return t("数量"); },
  get speed() { return t("速率"); },
};

const KIND_LABELS: Record<SceneItem["kind"], string> = {
  get rune() { return t("符文"); },
  get portal() { return t("传送门"); },
  get sparks() { return t("火花"); },
  get trail() { return t("拖尾"); },
  get shockwave() { return t("冲击波"); },
  get mist() { return t("迷雾"); },
  get fissure() { return t("地裂"); },
  get lightning() { return t("电弧"); },
  get slash() { return t("重斩"); },
  get beam() { return t("光束"); },
  get shield() { return t("护盾"); },
  get vortex() { return t("旋涡"); },
  get meteor() { return t("陨星"); },
  get frost() { return t("冰爆"); },
  get flame() { return t("烈焰"); },
};

const COLOR_SWATCHES: ReadonlyArray<{ hex: string; label: string }> = [
  { hex: "#3ee6b5", get label() { return t("薄荷绿"); } },
  { hex: "#38bdf8", get label() { return t("冰川蓝"); } },
  { hex: "#818cf8", get label() { return t("星辰靛"); } },
  { hex: "#c084fc", get label() { return t("奥术紫"); } },
  { hex: "#f472b6", get label() { return t("霓虹粉"); } },
  { hex: "#fb7185", get label() { return t("绯红"); } },
  { hex: "#fb923c", get label() { return t("熔岩橙"); } },
  { hex: "#facc15", get label() { return t("鎏金黄"); } },
  { hex: "#a3e635", get label() { return t("荧光青"); } },
  { hex: "#e2e8f0", get label() { return t("月光白"); } },
];

const INTENSITY_MIN = 0;
const FRAME_MIN = 0;
const SCALE_MIN = 0.05;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function normalizeHexColor(color: string): string {
  const trimmed = color.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(trimmed)) {
    return trimmed.toLowerCase();
  }
  if (/^#[0-9a-fA-F]{3}$/.test(trimmed)) {
    const r = trimmed[1];
    const g = trimmed[2];
    const b = trimmed[3];
    return `#${r}${r}${g}${g}${b}${b}`.toLowerCase();
  }
  return "#3ee6b5";
}

function NumericField({id, value, min, max, step, className, integer = false, commit}: {
  id: string; value: number; min: number; max: number; step: number;
  className: string; integer?: boolean; commit: (value: number) => void;
}) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current && document.activeElement !== ref.current) ref.current.value = String(value);
  }, [value]);
  return <input ref={ref} id={id} className={className} type="number" min={min} max={max} step={step}
    defaultValue={value}
    onBlur={e => {
      const raw = e.currentTarget.valueAsNumber;
      const next = Number.isFinite(raw) ? clamp(integer ? Math.round(raw) : raw, min, max) : value;
      e.currentTarget.value = String(next);
      if (next !== value) commit(next);
    }}
    onKeyDown={e => {
      if (e.key === "Escape") e.currentTarget.value = String(value);
      if (e.key === "Enter" || e.key === "Escape") e.currentTarget.blur();
    }} />;
}

export default function Inspector({
  item,
  actors = [],
  selectedActor = null,
  selectedAudio = null,
  actorMeta = {},
  focusedLayerId,
  onSelectLayer,
  currentFrame = 0,
  onSeekFrame,
  onUpdate,
  onUpdateActor,
  onRemoveActor,
  onUpdateAudio,
  onRemoveAudio,
  onAuditionAudio,
  onBeginEdit,
  onUpdatePreview,
  onCommitEdit,
  onDispatchCommand,
  onRemove,
  onDuplicate,
  onReplay,
  onDetachAnchor,
  headerAction,
}: InspectorProps) {
  const t = useT();
  const baseId = useId();
  const xId = `${baseId}-x`;
  const yId = `${baseId}-y`;
  const zId = `${baseId}-z`;
  const rotationId = `${baseId}-rotation`;
  const scaleId = `${baseId}-scale`;
  const intensityId = `${baseId}-intensity`;
  const startFrameId = `${baseId}-start-frame`;
  const colorId = `${baseId}-color`;
  const draggingRef = useRef(false);
  const layerRefs = useRef<Record<string, HTMLDivElement | null>>({});

  useEffect(() => {
    if (!focusedLayerId) return;
    const node = layerRefs.current[focusedLayerId];
    node?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [focusedLayerId]);

  if (!item && selectedActor) {
    const meta = actorMeta[selectedActor.id];
    const clips = meta?.clips ?? [];
    const bones = meta?.bones ?? ["Root"];
    return (
      <aside className="ins-panel" aria-label={t("实例检查器")}>
        <header className="ins-header">
          <div className="ins-header-title">
            <Box className="ins-header-icon" size={14} aria-hidden="true" />
            <span>{t("3D 模型与动作")}</span>
          </div>
          <button
            type="button"
            className={`ins-vis-btn ${selectedActor.visible ? "ins-vis-btn--on" : "ins-vis-btn--off"}`}
            aria-pressed={selectedActor.visible}
            onClick={() =>
              onUpdateActor?.(selectedActor.id, { visible: !selectedActor.visible })
            }
          >
            {selectedActor.visible ? <Eye size={13} /> : <EyeOff size={13} />}
            <span>{selectedActor.visible ? t("可见") : t("已隐藏")}</span>
          </button>
          {headerAction}
        </header>
        <div className="ins-body">
          <section className="ins-section ins-identity">
            <div className="ins-identity-top">
              <h2 className="ins-item-name" title={tcName(selectedActor.name)}>
                {tcName(selectedActor.name)}
              </h2>
              <span className="ins-kind-badge">
                {selectedActor.role === "character"
                  ? t("角色")
                  : selectedActor.role === "environment"
                    ? t("地编")
                    : t("道具")}
              </span>
            </div>
            <div className="ins-meta-row">
              <span className="ins-meta-label">{t("类型")}</span>
              <select
                className="ins-inline-select"
                aria-label={t("模型场景角色")}
                value={selectedActor.role}
                onChange={(e) =>
                  onUpdateActor?.(selectedActor.id, {
                    role: e.target.value as ActorRole,
                  })
                }
              >
                <option value="character">{t("角色（含动作与挂点）")}</option>
                <option value="environment">{t("场景地编")}</option>
                <option value="prop">{t("场景道具")}</option>
              </select>
            </div>
            <div className="ins-meta-row">
              <span className="ins-meta-label">{t("可用挂点")}</span>
              <span className="ins-meta-value">{t("{n} 个骨骼/节点", { n: bones.length })}</span>
            </div>
          </section>

          <section className="ins-section" aria-label={t("模型变换")}>
            <div className="ins-section-head">
              <h3 className="ins-section-title">{t("变换")}</h3>
              <button
                type="button"
                className="ins-reset-btn"
                onClick={() =>
                  onUpdateActor?.(selectedActor.id, {
                    x: 0,
                    y: 0,
                    z: 0,
                    rotation: 0,
                    scale: 1,
                  })
                }
              >
                <RotateCcw size={11} /> {t("重置")}
              </button>
            </div>
            <div className="ins-vec3">
              {(["x", "y", "z"] as const).map((axis) => (
                <label key={axis} className="ins-axis-field">
                  <span className={`ins-axis-tag ins-axis-tag--${axis}`}>
                    {axis.toUpperCase()}
                  </span>
                  <NumericField
                    id={`${baseId}-actor-${axis}`}
                    className="ins-num-input"
                    value={selectedActor[axis]}
                    step={0.1}
                    min={-100}
                    max={100}
                    commit={(val) =>
                      onUpdateActor?.(selectedActor.id, { [axis]: val })
                    }
                  />
                </label>
              ))}
            </div>
            <div className="ins-grid-2">
              <label className="ins-field-stack">
                <span className="ins-label">{t("朝向角度 ({unit})", { unit: "°" })}</span>
                <NumericField
                  id={`${baseId}-actor-rot`}
                  className="ins-num-input"
                  value={selectedActor.rotation}
                  step={5}
                  min={-360}
                  max={360}
                  commit={(rotation) =>
                    onUpdateActor?.(selectedActor.id, { rotation })
                  }
                />
              </label>
              <label className="ins-field-stack">
                <span className="ins-label">{t("缩放")}</span>
                <NumericField
                  id={`${baseId}-actor-scale`}
                  className="ins-num-input"
                  value={selectedActor.scale}
                  step={0.1}
                  min={0.1}
                  max={10}
                  commit={(scale) => onUpdateActor?.(selectedActor.id, { scale })}
                />
              </label>
            </div>
          </section>

          <section className="ins-section" aria-label={t("骨骼动作控制")}>
            <div className="ins-section-head">
              <h3 className="ins-section-title">{t("动作与时间")}</h3>
              <span className="ins-hint">{t("{n} 段动作", { n: clips.length })}</span>
            </div>
            {clips.length > 0 && (
              <div className="ins-field-row">
                <span className="ins-label">{t("动作片段")}</span>
                <select
                  className="ins-inline-select"
                  aria-label={t("模型动作片段")}
                  value={String(selectedActor.clipIndex)}
                  onChange={(e) =>
                    onUpdateActor?.(selectedActor.id, {
                      clipIndex: Number(e.target.value),
                    })
                  }
                >
                  {clips.map((c, idx) => (
                    <option key={idx} value={idx}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="ins-grid-2">
              <label className="ins-field-stack">
                <span className="ins-label">{t("起始帧")}</span>
                <NumericField
                  id={`${baseId}-actor-start`}
                  integer
                  className="ins-num-input"
                  value={selectedActor.startFrame}
                  step={1}
                  min={0}
                  max={FRAME_MAX}
                  commit={(startFrame) =>
                    onUpdateActor?.(selectedActor.id, { startFrame })
                  }
                />
              </label>
              <label className="ins-field-stack">
                <span className="ins-label">{t("播速倍率")}</span>
                <NumericField
                  id={`${baseId}-actor-speed`}
                  className="ins-num-input"
                  value={selectedActor.speed}
                  step={0.1}
                  min={0.1}
                  max={3}
                  commit={(speed) => onUpdateActor?.(selectedActor.id, { speed })}
                />
              </label>
            </div>
            <label className="ins-checkbox-row">
              <input
                type="checkbox"
                checked={selectedActor.loop}
                onChange={(e) =>
                  onUpdateActor?.(selectedActor.id, { loop: e.target.checked })
                }
              />
              <span>{t("循环播放骨骼动作")}</span>
            </label>
          </section>
        </div>
        <footer className="ins-footer">
          <div className="ins-footer-row">
            <button
              type="button"
              className="ins-btn ins-btn--danger"
              onClick={() => onRemoveActor?.(selectedActor.id)}
            >
              <Trash2 size={13} /> {t("从场景移除模型")}
            </button>
          </div>
        </footer>
      </aside>
    );
  }

  if (!item && selectedAudio) {
    return (
      <aside className="ins-panel" aria-label={t("实例检查器")}>
        <header className="ins-header">
          <div className="ins-header-title">
            <Music2 className="ins-header-icon" size={14} aria-hidden="true" />
            <span>{t("AI 音效轨道")}</span>
          </div>
          <button
            type="button"
            className={`ins-vis-btn ${!selectedAudio.muted ? "ins-vis-btn--on" : "ins-vis-btn--off"}`}
            onClick={() =>
              onUpdateAudio?.(selectedAudio.id, { muted: !selectedAudio.muted })
            }
          >
            {selectedAudio.muted ? <VolumeX size={13} /> : <Volume2 size={13} />}
            <span>{selectedAudio.muted ? t("已静音") : t("发声")}</span>
          </button>
          {headerAction}
        </header>
        <div className="ins-body">
          <section className="ins-section ins-identity">
            <div className="ins-identity-top">
              <h2 className="ins-item-name" title={tcName(selectedAudio.name)}>
                {tcName(selectedAudio.name)}
              </h2>
              <span className="ins-kind-badge">
                {formatFixed(selectedAudio.durationSec, 1)}s
              </span>
            </div>
            {selectedAudio.prompt && (
              <p className="ins-empty-desc" style={{ textAlign: "left", margin: "4px 0 0" }}>
                {t("提示词：{prompt}", { prompt: selectedAudio.prompt })}
              </p>
            )}
          </section>
          <section className="ins-section">
            <div className="ins-field-row">
              <span className="ins-label">{t("触发起始帧")}</span>
              <NumericField
                id={`${baseId}-audio-start`}
                integer
                className="ins-num-input"
                value={selectedAudio.startFrame}
                min={0}
                max={FRAME_MAX}
                step={1}
                commit={(startFrame) =>
                  onUpdateAudio?.(selectedAudio.id, { startFrame })
                }
              />
            </div>
            <div className="ins-field-row">
              <span className="ins-label">{t("音量")}</span>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={selectedAudio.volume}
                onChange={(e) =>
                  onUpdateAudio?.(selectedAudio.id, {
                    volume: Number(e.target.value),
                  })
                }
              />
              <span className="ins-hex-code">
                {Math.round(selectedAudio.volume * 100)}%
              </span>
            </div>
            <button
              type="button"
              className="ins-btn ins-btn--primary"
              onClick={() => onAuditionAudio?.(selectedAudio)}
            >
              <Play size={13} /> {t("立即试听")}
            </button>
          </section>
        </div>
        <footer className="ins-footer">
          <div className="ins-footer-row">
            <button
              type="button"
              className="ins-btn ins-btn--danger"
              onClick={() => onRemoveAudio?.(selectedAudio.id)}
            >
              <Trash2 size={13} /> {t("删除音效轨")}
            </button>
          </div>
        </footer>
      </aside>
    );
  }

  if (!item) {
    return (
      <aside className="ins-panel ins-panel--empty" aria-label={t("实例检查器")}>
        <header className="ins-header">
          <div className="ins-header-title">
            <Sliders className="ins-header-icon" size={14} aria-hidden="true" />
            <span>{t("实例检查器")}</span>
          </div>
          {headerAction}
        </header>

        <div className="ins-empty" role="status">
          <div className="ins-empty-badge" aria-hidden="true">
            <Sparkles size={20} />
          </div>
          <p className="ins-empty-title">{t("未选中任何对象")}</p>
          <p className="ins-empty-desc">
            {t("请在视口或时间轴中选择一个 3D 模型、技能特效或音效轨，以调整变换、骨骼挂点、贴图与帧时间。")}
          </p>
        </div>
      </aside>
    );
  }

  const normalizedColor = normalizeHexColor(item.color);
  const clampedIntensity = clamp(item.intensity, INTENSITY_MIN, INTENSITY_MAX);
  const clampedStartFrame = clamp(
    Math.round(item.startFrame),
    FRAME_MIN,
    FRAME_MAX,
  );
  const intensityPct =
    ((clampedIntensity - INTENSITY_MIN) / (INTENSITY_MAX - INTENSITY_MIN)) *
    100;
  const framePct =
    ((clampedStartFrame - FRAME_MIN) / (FRAME_MAX - FRAME_MIN)) * 100;

  const beginPreview = () => {
    if (!draggingRef.current && onBeginEdit) {
      draggingRef.current = true;
      onBeginEdit(item.id);
    }
  };
  const endPreview = () => {
    if (draggingRef.current && onCommitEdit) {
      draggingRef.current = false;
      onCommitEdit();
    }
  };
  const applyContinuous = (patch: ItemPatch) => {
    if (draggingRef.current && onUpdatePreview) {
      onUpdatePreview(item.id, patch);
    } else {
      onUpdate(item.id, patch as Partial<SceneItem>);
    }
  };

  const handleIntensityChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (!Number.isFinite(parsed)) {
      return;
    }
    applyContinuous({
      intensity: clamp(parsed, INTENSITY_MIN, INTENSITY_MAX),
    });
  };

  const handleStartFrameChange = (event: ChangeEvent<HTMLInputElement>) => {
    const parsed = Number.parseFloat(event.target.value);
    if (!Number.isFinite(parsed)) {
      return;
    }
    applyContinuous({
      startFrame: clamp(Math.round(parsed), FRAME_MIN, FRAME_MAX),
    });
  };

  const handleColorChange = (event: ChangeEvent<HTMLInputElement>) => {
    applyContinuous({ color: event.target.value });
  };

  const handleResetTransform = () => {
    onUpdate(item.id, {
      x: 0,
      y: 0,
      z: 0,
      rotation: 0,
      scale: 1,
    });
  };

  const graph = item.vfx ?? emptyGraph();
  const localFrame = clamp(Math.round(currentFrame - item.startFrame), 0, FRAME_MAX);

  return (
    <aside className="ins-panel" aria-label={t("实例检查器")}>
      <header className="ins-header">
        <div className="ins-header-title">
          <Sliders className="ins-header-icon" size={14} aria-hidden="true" />
          <span>{t("实例检查器")}</span>
        </div>
        <button
          type="button"
          className={`ins-vis-btn ${item.visible ? "ins-vis-btn--on" : "ins-vis-btn--off"}`}
          aria-pressed={item.visible}
          title={item.visible ? t("可见") : t("已隐藏")}
          onClick={() => onUpdate(item.id, { visible: !item.visible })}
        >
          {item.visible ? (
            <Eye size={13} aria-hidden="true" />
          ) : (
            <EyeOff size={13} aria-hidden="true" />
          )}
          <span>{item.visible ? t("可见") : t("已隐藏")}</span>
        </button>
        {headerAction}
      </header>

      <div className="ins-body">
        <section className="ins-section ins-identity" aria-label="Object">
          <div className="ins-identity-top">
            <h2 className="ins-item-name" title={tcName(item.name)}>
              {tcName(item.name)}
            </h2>
            <span className="ins-kind-badge">{localizeEffectKind(item.kind)}</span>
          </div>
          <div className="ins-meta-row">
            <span className="ins-meta-label">{t("定位")}</span>
            <span className="ins-meta-value">
              {item.socketBinding
                ? `Socket · ${item.socketBinding.boneName}`
                : item.anchor === "preview"
                  ? t("移动锚点")
                  : t("场景地面")}
            </span>
            {item.anchor === "preview" && (
              <button type="button" className="ins-icon-btn" onClick={onDetachAnchor}>
                {t("解绑并落地")}
              </button>
            )}
          </div>
          {actors.length > 0 && (
            <div className="ins-socket-box" aria-label={t("骨骼挂点绑定")}>
              <div className="ins-socket-head">
                <Link2 size={11} /> {t("绑定到角色骨骼挂点")}
              </div>
              <div className="ins-socket-row">
                <select
                  aria-label={t("绑定目标模型")}
                  value={item.socketBinding?.actorId ?? ""}
                  onChange={(e) => {
                    const actorId = e.target.value;
                    if (!actorId) {
                      onUpdate(item.id, { socketBinding: undefined });
                      return;
                    }
                    const bones = actorMeta[actorId]?.bones ?? [];
                    if (!bones.length) return;
                    const currentBone = item.socketBinding?.boneName ?? "";
                    const nextBone = bones.includes(currentBone) ? currentBone : bones[0];
                    onUpdate(item.id, {
                      socketBinding: {
                        actorId,
                        boneName: nextBone,
                        mode: item.socketBinding?.mode ?? "follow",
                      },
                    });
                  }}
                >
                  <option value="">{t("不绑定（自由场景坐标）")}</option>
                  {actors.map((a) => (
                    <option key={a.id} value={a.id}>
                      {tcName(a.name)}
                    </option>
                  ))}
                </select>
                {item.socketBinding && (() => {
                  const loadedBones = actorMeta[item.socketBinding.actorId]?.bones ?? [];
                  const boneMissing = loadedBones.length > 0 && !loadedBones.includes(item.socketBinding.boneName);
                  return (
                    <>
                      <select
                        aria-label={t("绑定骨骼名称")}
                        value={loadedBones.includes(item.socketBinding.boneName) ? item.socketBinding.boneName : ""}
                        onChange={(e) => {
                          if (!e.target.value) return;
                          onUpdate(item.id, {
                            socketBinding: {
                              ...item.socketBinding!,
                              boneName: e.target.value,
                            },
                          });
                        }}
                      >
                        {!loadedBones.length && <option value="">{t("角色骨骼未加载")}</option>}
                        {boneMissing && <option value="">{t("请选择已加载骨骼…")}</option>}
                        {loadedBones.map((b) => (
                          <option key={b} value={b}>
                            {b}
                          </option>
                        ))}
                      </select>
                      {boneMissing && (
                        <div className="ins-error" role="alert">
                          {t("当前角色不含骨骼「{bone}」，请重新选择已加载骨骼", { bone: item.socketBinding.boneName })}
                        </div>
                      )}
                    </>
                  );
                })()}
              </div>
              {item.socketBinding && (
                <div className="ins-socket-mode">
                  <button
                    type="button"
                    className={item.socketBinding.mode === "follow" ? "active" : ""}
                    onClick={() =>
                      onUpdate(item.id, {
                        socketBinding: { ...item.socketBinding!, mode: "follow" },
                      })
                    }
                  >
                    {t("随骨骼跟随")}
                  </button>
                  <button
                    type="button"
                    className={
                      item.socketBinding.mode === "detach_at_start" ? "active" : ""
                    }
                    onClick={() =>
                      onUpdate(item.id, {
                        socketBinding: {
                          ...item.socketBinding!,
                          mode: "detach_at_start",
                        },
                      })
                    }
                  >
                    {t("触发帧脱手落地")}
                  </button>
                </div>
              )}
            </div>
          )}
        </section>

        <section className="ins-section" aria-label={t("变换")}>
          <div className="ins-section-head">
            <h3 className="ins-section-title">{t("变换")}</h3>
            <button
              type="button"
              className="ins-icon-btn"
              title={t("重置")}
              aria-label={t("重置")}
              onClick={handleResetTransform}
            >
              <RotateCcw size={12} aria-hidden="true" />
              <span>{t("重置")}</span>
            </button>
          </div>

          <div className="ins-subgroup">
            <span className="ins-sublabel">{t("位置")}</span>
            <div className="ins-grid-3">
              <div className="ins-num-field">
                <label
                  className="ins-axis-label ins-axis-label--x"
                  htmlFor={xId}
                >
                  <span className="ins-sr-only">{t("位置")} </span>X
                </label>
                <NumericField
                  id={xId}
                  className="ins-num-input"
                  min={-1000} max={1000}
                  step={0.1}
                  value={item.x}
                  commit={x => onUpdate(item.id, {x})}
                />
              </div>
              <div className="ins-num-field">
                <label
                  className="ins-axis-label ins-axis-label--y"
                  htmlFor={yId}
                >
                  <span className="ins-sr-only">{t("位置")} </span>Y
                </label>
                <NumericField
                  id={yId}
                  className="ins-num-input"
                  min={-1000} max={1000}
                  step={0.1}
                  value={item.y ?? 0}
                  commit={y => onUpdate(item.id, {y})}
                />
              </div>
              <div className="ins-num-field">
                <label
                  className="ins-axis-label ins-axis-label--z"
                  htmlFor={zId}
                >
                  <span className="ins-sr-only">{t("位置")} </span>Z
                </label>
                <NumericField
                  id={zId}
                  className="ins-num-input"
                  min={-1000} max={1000}
                  step={0.1}
                  value={item.z}
                  commit={z => onUpdate(item.id, {z})}
                />
              </div>
            </div>
          </div>

          <div className="ins-grid-2">
            <div className="ins-field">
              <label className="ins-label" htmlFor={rotationId}>
                {t("旋转")}
              </label>
              <div className="ins-input-unit">
                <NumericField
                  id={rotationId}
                  className="ins-num-input ins-num-input--with-unit"
                  min={-3600} max={3600}
                  step={1}
                  value={item.rotation}
                  commit={rotation => onUpdate(item.id, {rotation})}
                />
                <span className="ins-unit" aria-hidden="true">
                  °
                </span>
              </div>
            </div>

            <div className="ins-field">
              <label className="ins-label" htmlFor={scaleId}>
                {t("缩放")}
              </label>
              <div className="ins-input-unit">
                <NumericField
                  id={scaleId}
                  className="ins-num-input ins-num-input--with-unit"
                  max={20}
                  min={SCALE_MIN}
                  step={0.1}
                  value={item.scale}
                  commit={scale => onUpdate(item.id, {scale})}
                />
                <span className="ins-unit" aria-hidden="true">
                  ×
                </span>
              </div>
            </div>
          </div>
        </section>

        <section className="ins-section" aria-label={t("外观")}>
          <div className="ins-section-head">
            <h3 className="ins-section-title">{t("外观")}</h3>
          </div>

          <div className="ins-slider-field">
            <div className="ins-field-row">
              <label className="ins-label" htmlFor={intensityId}>
                {t("强度")}
              </label>
              <span className="ins-value-pill">
                {formatFixed(clampedIntensity, 2)}
              </span>
            </div>
            <input
              id={intensityId}
              className="ins-range"
              type="range"
              min={INTENSITY_MIN}
              max={INTENSITY_MAX}
              step={0.05}
              value={clampedIntensity}
              style={
                { "--ins-slider-pct": `${intensityPct}%` } as CSSProperties
              }
              onPointerDown={beginPreview}
              onPointerUp={endPreview}
              onBlur={endPreview}
              onChange={handleIntensityChange}
            />
            <div className="ins-scale-marks" aria-hidden="true">
              <span>0</span>
              <span>1.0</span>
              <span>2.0</span>
            </div>
          </div>

          <div className="ins-color-block">
            <div className="ins-field-row">
              <label className="ins-label" htmlFor={colorId}>
                {t("颜色")}
              </label>
              <div className="ins-color-control">
                <input
                  id={colorId}
                  className="ins-color-input"
                  type="color"
                  value={normalizedColor}
                  onChange={handleColorChange}
                />
                <span className="ins-hex-code">
                  {normalizedColor.toUpperCase()}
                </span>
              </div>
            </div>

            <div className="ins-swatches" role="group" aria-label={t("预设色板")}>
              {COLOR_SWATCHES.map((swatch) => {
                const isSelected = normalizedColor === swatch.hex.toLowerCase();
                return (
                  <button
                    key={swatch.hex}
                    type="button"
                    className={`ins-swatch ${isSelected ? "ins-swatch--active" : ""}`}
                    style={{ "--ins-swatch-bg": swatch.hex } as CSSProperties}
                    title={t("{name} {hex}", { name: swatch.label, hex: swatch.hex.toUpperCase() })}
                    aria-label={t("预设颜色：{name}", { name: swatch.label })}
                    aria-pressed={isSelected}
                    onClick={() => onUpdate(item.id, { color: swatch.hex })}
                  />
                );
              })}
            </div>
          </div>
        </section>

        <section className="ins-section" aria-label={t("时间")}>
          <div className="ins-section-head">
            <h3 className="ins-section-title">{t("时间")}</h3>
            <span className="ins-hint">{t("0–179 帧")}</span>
          </div>

          <div className="ins-frame-block">
            <div className="ins-field-row">
              <label className="ins-label" htmlFor={startFrameId}>
                {t("起始帧")}
              </label>
              <div className="ins-input-unit ins-input-unit--compact">
                <NumericField
                  id={startFrameId}
                  integer
                  className="ins-num-input ins-num-input--with-unit"
                  min={FRAME_MIN}
                  max={FRAME_MAX}
                  step={1}
                  value={clampedStartFrame}
                  commit={startFrame => onUpdate(item.id, {startFrame})}
                />
                <span className="ins-unit" aria-hidden="true">
                  f
                </span>
              </div>
            </div>

            <input
              className="ins-range"
              type="range"
              min={FRAME_MIN}
              max={FRAME_MAX}
              step={1}
              value={clampedStartFrame}
              aria-label={t("时间轴位置")}
              style={{ "--ins-slider-pct": `${framePct}%` } as CSSProperties}
              onPointerDown={beginPreview}
              onPointerUp={endPreview}
              onBlur={endPreview}
              onChange={handleStartFrameChange}
            />
          </div>
        </section>

        {onDispatchCommand && (
          <section className="ins-section ins-vfx-layers" aria-label={t("分层节点与逐帧关键帧")}>
            <div className="ins-section-head">
              <h3 className="ins-section-title">
                <Layers size={12} aria-hidden="true" /> {t("分层节点与逐帧关键帧")}
              </h3>
              <span className="ins-hint">{t("局部第 {frame} 帧", { frame: String(localFrame) })}</span>
            </div>
            {graph.design && <DesignEditor key={item.id} item={item} graph={graph} apply={vfx=>onUpdate(item.id,{vfx})} />}
            <div className="vfx-layer-stack">
              {graph.layers.map((layer) => {
                const focused = focusedLayerId === layer.id;
                return (
                <div
                  key={layer.id}
                  ref={(el) => {
                    layerRefs.current[layer.id] = el;
                  }}
                  className={
                    "vfx-layer-card " +
                    (layer.visible ? "" : "is-hidden ") +
                    (focused ? "is-focused" : "")
                  }
                >
                  <div className="vfx-layer-head">
                    <button
                      type="button"
                      className="vfx-layer-title-btn"
                      aria-pressed={focused}
                      title={
                        focused
                          ? t("点击取消场景高亮")
                          : t("点击在 3D 场景中高亮显示「{name}」", { name: tc(layer.name) })
                      }
                      onClick={() => onSelectLayer?.(focused ? null : layer.id)}
                    >
                      <span className="vfx-layer-title-group">
                        <strong>{tc(layer.name)}</strong>
                      </span>
                      {focused && <span className="vfx-layer-hl-badge">{t("高亮中")}</span>}
                    </button>
                    <button
                      type="button"
                      className="ins-icon-btn"
                      aria-label={layer.visible ? t("隐藏图层 {name}", { name: tc(layer.name) }) : t("显示图层 {name}", { name: tc(layer.name) })}
                      disabled={layer.locked}
                      aria-pressed={layer.visible}
                      onClick={() =>
                        onDispatchCommand({
                          type: "vfx.layer.update",
                          id: item.id,
                          layerId: layer.id,
                          visible: !layer.visible,
                        })
                      }
                    >
                      {layer.visible ? <Eye size={12} /> : <EyeOff size={12} />}
                      <span>{layer.visible ? t("开启") : t("静音")}</span>
                    </button>
                  </div>
                  {graph.design && <FormControls graph={graph} layer={layer} apply={vfx=>onUpdate(item.id,{vfx})}/>}
                  {layer.visible && !layer.locked &&
                    layer.nodes.map((node) => (
                      <div key={node.id} className="vfx-node-card">
                        <div className="vfx-node-title">{tc(node.name)}</div>
                        {Object.keys(node.params).map((param) => {
                          const [lo, hi] = parameterRanges[param] ?? [0, 1];
                          const isInt = param === "count";
                          const keys = node.keys[param] ?? [];
                          const hasKeyHere = keys.some((k) => k.frame === localFrame);
                          const currentVal = evaluateParam(node, param, localFrame);
                          const step = isInt ? 1 : hi <= 1 ? 0.05 : 0.1;
                          return (
                            <div key={param} className="vfx-param-row">
                              <div className="vfx-param-head">
                                <span>{PARAM_LABELS[param] ?? param}</span>
                                <div className="vfx-param-controls">
                                  <span className="ins-value-pill">
                                    {isInt ? Math.round(currentVal) : formatFixed(currentVal, 2)}
                                  </span>
                                  <button
                                    type="button"
                                    className={"vfx-key-btn " + (hasKeyHere ? "is-keyed" : "")}
                                    title={
                                      hasKeyHere
                                        ? t("移除局部第 {frame} 帧关键帧", { frame: String(localFrame) })
                                        : t("在局部第 {frame} 帧打关键帧", { frame: String(localFrame) })
                                    }
                                    aria-label={t("{name} {param} 第{frame}帧关键帧", { name: tc(node.name), param: PARAM_LABELS[param] ?? param, frame: String(localFrame) })}
                                    onClick={() =>
                                      hasKeyHere
                                        ? onDispatchCommand({
                                            type: "vfx.key.remove",
                                            id: item.id,
                                            layerId: layer.id,
                                            nodeId: node.id,
                                            param,
                                            frame: localFrame,
                                          })
                                        : onDispatchCommand({
                                            type: "vfx.node.update",
                                            id: item.id,
                                            layerId: layer.id,
                                            nodeId: node.id,
                                            param,
                                            value: currentVal,
                                            frame: localFrame,
                                          })
                                    }
                                  >
                                    <Diamond size={10} fill={hasKeyHere ? "currentColor" : "none"} />
                                  </button>
                                </div>
                              </div>
                              <input
                                type="range"
                                className="ins-range"
                                aria-label={`${tc(node.name)} ${PARAM_LABELS[param] ?? param}`}
                                min={lo}
                                max={hi}
                                step={step}
                                value={currentVal}
                                style={
                                  {
                                    "--ins-slider-pct": `${((currentVal - lo) / Math.max(1e-6, hi - lo)) * 100}%`,
                                  } as CSSProperties
                                }
                                onChange={(e) => {
                                  const raw = Number(e.target.value);
                                  if (!Number.isFinite(raw)) return;
                                  const nextVal = isInt ? Math.round(raw) : raw;
                                  onDispatchCommand({
                                    type: "vfx.node.update",
                                    id: item.id,
                                    layerId: layer.id,
                                    nodeId: node.id,
                                    param,
                                    value: nextVal,
                                    ...(keys.length > 0 ? { frame: localFrame } : {}),
                                  });
                                }}
                              />
                              {keys.length > 0 && (
                                <div className="vfx-key-pills">
                                  {keys.map((k) => (
                                    <button
                                      key={k.frame}
                                      type="button"
                                      className={k.frame === localFrame ? "is-here" : ""}
                                      onClick={() => onSeekFrame?.(item.startFrame + k.frame)}
                                      title={t("跳转到局部第 {frame} 帧（值 {value}）", { frame: String(k.frame), value: String(k.value) })}
                                    >
                                      F{k.frame}:{isInt ? k.value : formatFixed(Number(k.value), 1)}
                                    </button>
                                  ))}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    ))}
                </div>
                );
              })}
            </div>
          </section>
        )}
      </div>

      <footer className="ins-footer" aria-label={t("对象操作")}>
        <button
          type="button"
          className="ins-btn ins-btn--accent ins-btn--full"
          onClick={() => onReplay(item.id)}
        >
          <Play size={13} aria-hidden="true" />
          <span>{t("重播选中")}</span>
        </button>

        <div className="ins-action-row">
          <button
            type="button"
            className="ins-btn"
            onClick={() => onDuplicate(item.id)}
          >
            <Copy size={13} aria-hidden="true" />
            <span>{t("复制")}</span>
          </button>
          <button
            type="button"
            className="ins-btn ins-btn--danger"
            onClick={() => onRemove(item.id)}
          >
            <Trash2 size={13} aria-hidden="true" />
            <span>{t("删除")}</span>
          </button>
        </div>
      </footer>
    </aside>
  );
}
