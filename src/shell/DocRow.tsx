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
  onSaveAs,
  unsaved,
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
  onSaveAs?: () => void;
  /** Something changed since the scene was opened or saved. */
  unsaved?: boolean;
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
          <button type="button" className="btn btn-quiet doc-title-btn" title={t("打开场景")} onClick={onOpenScene}>
            <span className="doc-title trunc">{title}</span>
            {unsaved && <span className="dot" role="img" aria-label={t("有没保存的修改")} title={t("有没保存的修改")} />}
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
        <button type="button" className="btn btn-secondary has-icon" aria-label={t("打开场景")} title={t("打开场景")} onClick={onOpenScene}>
          <FolderOpen className="i" /><span className="lbl">{t("打开场景")}</span>
        </button>
      )}
      {!compact && onSave && (
        <button type="button" className={"btn has-icon " + (primarySave ? "btn-primary" : "btn-secondary")} aria-label={t("保存场景")} title={t("保存场景")} onClick={onSave}>
          <Save className="i" /><span className="lbl">{t("保存场景")}</span>
        </button>
      )}
      {!compact && onSaveAs && (
        <button type="button" className="btn btn-secondary" onClick={onSaveAs}>{t("另存为")}</button>
      )}
    </div>
    </div>
  );
}
