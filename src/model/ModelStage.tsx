import type { ReactNode } from "react";
import { Clapperboard, Pause, Play, SlidersHorizontal } from "lucide-react";
import { useT } from "../i18n";
import type { InspectionMode } from "../modelInspection";

/**
 * Stage plate of the model workshop (SPEC §3): header 40 with the asset title (truncates, tooltip), meta, progress,
 * the view-mode segmented control and the secondary 放入场景; below it the inset stage picture.
 */
export default function ModelStage({
  title,
  meta,
  progress,
  inspection,
  onInspection,
  inspectionDisabled,
  playing,
  onPlay,
  onSendToScene,
  onTouchUp,
  materials,
  subhead,
  children,
}: {
  title: string;
  meta?: ReactNode;
  progress?: string;
  inspection?: InspectionMode;
  onInspection?: (mode: InspectionMode) => void;
  inspectionDisabled?: boolean;
  /** Set when the model has animation clips. */
  playing?: boolean;
  onPlay?: () => void;
  onSendToScene?: () => void;
  /** Opens the hand touch-up of the shown model. */
  onTouchUp?: () => void;
  materials?: ReactNode;
  /** A row under the header (the workflow stepper). */
  subhead?: ReactNode;
  children: ReactNode;
}) {
  const t = useT();
  const modes: Array<{ id: InspectionMode; label: string }> = [
    { id: "standard", label: t("标准") },
    { id: "chrome", label: t("金属检视") },
    { id: "wireframe", label: t("线框") },
    { id: "checker", label: t("UV棋盘") },
  ];
  return (
    <section className="plate stage-plate" aria-label={t("当前模型信息与快捷操作")}>
      <div className="stage-head">
        <span className="title" title={title}>{title}</span>
        {meta && <span className="meta">{meta}</span>}
        {progress && (
          <span className="stage-progress" role="status">
            <span className="spinner sm is-spinning" aria-hidden="true" />
            <span className="trunc">{progress}</span>
          </span>
        )}
        <span className="spacer" />
        {materials}
        {onTouchUp && (
          <button type="button" className="btn btn-quiet has-icon" onClick={onTouchUp}>
            <SlidersHorizontal className="i" />{t("微调")}
          </button>
        )}
        {onPlay && (
          <button type="button" className="btn btn-quiet has-icon" onClick={onPlay}>
            {playing ? <Pause className="i" /> : <Play className="i" />}{playing ? t("暂停") : t("播放")}
          </button>
        )}
        {inspection && onInspection && (
          <div className="seg stage-view-seg" role="radiogroup" aria-label={t("质检视图")}>
            {modes.map((m) => (
              <button
                key={m.id}
                type="button"
                role="radio"
                aria-checked={inspection === m.id}
                className={inspection === m.id ? "is-active" : undefined}
                disabled={inspectionDisabled}
                title={m.label}
                onClick={() => onInspection(m.id)}
              >
                <span className="lbl">{m.label}</span>
              </button>
            ))}
          </div>
        )}
        {onSendToScene && (
          <button
            type="button"
            className="btn btn-secondary has-icon stage-scene-btn"
            title={t("放入场景")}
            onClick={onSendToScene}
          >
            <Clapperboard className="i" /><span className="stage-scene-lbl">{t("放入场景")}</span>
          </button>
        )}
      </div>
      {subhead}
      <div className="stage model-stage">{children}</div>
    </section>
  );
}
