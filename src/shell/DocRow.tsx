import { ChevronDown, FolderOpen, History, Redo2, Save, Undo2 } from "lucide-react";
import { useT } from "../i18n";

/**
 * Document controls of a scene (title, undo/redo, history, open, save). SPEC §3 keeps them out of the top bar; until
 * a workshop draws them in its own stage header, the app shows them in this row above that workshop.
 */
export default function DocRow({
  label,
  title,
  meta,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onHistory,
  onOpenScene,
  onSave,
  compact,
  primarySave = true,
}: {
  label?: string;
  title?: string;
  meta?: string;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onHistory?: () => void;
  onOpenScene?: () => void;
  onSave?: () => void;
  /** Split view: undo and redo only. */
  compact?: boolean;
  primarySave?: boolean;
}) {
  const t = useT();
  return (
    <div className="dr">
    <div className="shell-docrow" role="toolbar" aria-label={t("场景文档")}>
      {title !== undefined && onOpenScene && (
        <div className="doc-title-group">
          {label && <span className="doc-kind">{label}</span>}
          <button type="button" className="btn btn-quiet doc-title-btn" title={t("切换或打开特效组合")} onClick={onOpenScene}>
            <span className="doc-title trunc">{title}</span>
            <ChevronDown className="i sm" aria-hidden="true" />
          </button>
        </div>
      )}
      {meta && !compact && <span className="doc-meta">{meta}</span>}
      <span className="spacer" />
      <div className="btn-group">
        <button type="button" className="ibtn" aria-label={t("撤销")} title={t("撤销 {shortcut}", { shortcut: "Ctrl+Z" })}
          disabled={!canUndo} onClick={onUndo}><Undo2 className="i" /></button>
        <button type="button" className="ibtn" aria-label={t("重做")} title={t("重做 {shortcut}", { shortcut: "Ctrl+Shift+Z" })}
          disabled={!canRedo} onClick={onRedo}><Redo2 className="i" /></button>
        {!compact && onHistory && (
          <button type="button" className="ibtn" aria-label={t("历史与分支")} title={t("查看历史修订树与创建分支")} onClick={onHistory}>
            <History className="i" />
          </button>
        )}
      </div>
      {!compact && onOpenScene && (
        <button type="button" className="btn btn-secondary has-icon" aria-label={t("打开组合")} onClick={onOpenScene}>
          <FolderOpen className="i" />{t("打开组合")}
        </button>
      )}
      {!compact && onSave && (
        <button type="button" className={"btn has-icon " + (primarySave ? "btn-primary" : "btn-secondary")} onClick={onSave}>
          <Save className="i" />{t("保存组合")}
        </button>
      )}
    </div>
    </div>
  );
}
