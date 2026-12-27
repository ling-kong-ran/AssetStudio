import { EffectEditor } from "./VfxComposer";
import { useEffect, useId, useRef } from "react";
import type { CSSProperties, ChangeEvent, ReactNode } from "react";
import {
  Copy,
  Eye,
  EyeOff,
  Play,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
} from "lucide-react";
import "./inspector.css";
import type { SceneItem } from "./types";
import type { ItemPatch, WorkspaceCommand } from "./commandBus";
import { MAX_INTENSITY as INTENSITY_MAX } from "./sceneLimits";
import { formatFixed, t, tcName, useT } from "./i18n";
import { localizeVfxCategory } from "./i18nTerms";

export interface InspectorProps {
  onDetachAnchor: () => void;
  headerAction?: ReactNode;
  item: SceneItem | null;
  activeLayerId: string | null;
  soloLayerId: string | null;
  onSelectLayer: (layerId: string | null) => void;
  onSoloLayer: (layerId: string) => void;
  currentFrame?: number;
  /** Last frame of the time line. */
  lastFrame: number;
  onSeekFrame: (frame: number) => void;
  onUpdate: (id: string, patch: ItemPatch) => void;
  onBeginEdit?: (id: string) => void;
  onUpdatePreview?: (id: string, patch: ItemPatch) => void;
  onCommitEdit?: () => void;
  onDispatchCommand?: (command: WorkspaceCommand) => void;
  onRemove: (id: string) => void;
  onDuplicate: (id: string) => void;
  onReplay: (id: string) => void;
}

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
  id: string; value: number; min: number; max?: number; step: number;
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
      const next = Number.isFinite(raw) ? clamp(integer ? Math.round(raw) : raw, min, max ?? Infinity) : value;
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
  activeLayerId,
  soloLayerId,
  onSelectLayer,
  onSoloLayer,
  currentFrame = 0,
  lastFrame,
  onSeekFrame,
  onUpdate,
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

  const normalizedColor = normalizeHexColor(item.color ?? item.vfx?.design.color ?? "");
  const clampedIntensity = clamp(item.intensity, INTENSITY_MIN, INTENSITY_MAX);
  const clampedStartFrame = Math.max(FRAME_MIN, Math.round(item.startFrame));
  const intensityPct =
    ((clampedIntensity - INTENSITY_MIN) / (INTENSITY_MAX - INTENSITY_MIN)) *
    100;
  const framePct =
    ((clampedStartFrame - FRAME_MIN) / (lastFrame - FRAME_MIN)) * 100;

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
      startFrame: clamp(Math.round(parsed), FRAME_MIN, lastFrame),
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

  const vfx = item.vfx;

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
            {item.category && <span className="ins-kind-badge">{localizeVfxCategory(item.category)}</span>}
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
              max={lastFrame}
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

        {vfx && (
          <EffectEditor
            key={item.id}
            item={{ ...item, vfx }}
            frame={clamp(currentFrame - item.startFrame, 0, lastFrame)}
            activeLayerId={activeLayerId}
            soloLayerId={soloLayerId}
            onSelectLayer={onSelectLayer}
            onSoloLayer={onSoloLayer}
            onSeek={(at) => onSeekFrame(clamp(item.startFrame + at, FRAME_MIN, lastFrame))}
            onUpdate={(next) => onUpdate(item.id, { vfx: next })}
          />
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
