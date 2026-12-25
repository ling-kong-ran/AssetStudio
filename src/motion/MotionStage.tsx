import { WorkflowSlot } from "../workflow/WorkflowLayer";
import WorkflowPicker from "../workflow/WorkflowPicker";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Check, ClipboardCheck, Download, Eye } from "lucide-react";
import { useT } from "../i18n";
import { Select } from "../shell/Plate";
import { Seg } from "./controls";

export type CameraView = "iso" | "front" | "side" | "back";

/**
 * Stage plate of the motion workshop (SPEC §3): header 40 with the motion title (truncates, tooltip), meta and
 * progress, then the character selector, the view presets and the secondary 导出; below it the inset stage.
 */
export default function MotionStage({
  title,
  meta,
  progress,
  character,
  characters,
  onCharacter,
  view,
  onView,
  viewsDisabled,
  onExport,
  exportDisabled,
  onReview,
  children,
}: {
  title: string;
  meta?: ReactNode;
  progress?: string;
  /** "female", "male" or the id of a rigged model from the library. */
  character: string;
  characters: Array<{ value: string; label: string }>;
  onCharacter: (value: string) => void;
  view: CameraView;
  onView: (view: CameraView) => void;
  viewsDisabled?: boolean;
  onExport: () => void;
  exportDisabled?: boolean;
  /** Hands the shown motion to the workflow (retarget, check, export); absent when there is no library motion. */
  onReview?: () => void;
  children: ReactNode;
}) {
  const t = useT();
  const mannequins = [
    { value: "female", label: t("女性") },
    { value: "male", label: t("男性") },
  ];
  const shown = [...mannequins, ...characters].find((c) => c.value === character)?.label ?? t("自定义角色…");
  return (
    <section className="plate stage-plate mo-stage-plate" aria-label={t("动作预览")}>
      <div className="stage-head mo-stage-head">
        <span className="title" title={title}>{title}</span>
        {meta && <span className="meta mo-stage-meta">{meta}</span>}
        {progress && (
          <span className="mo-stage-progress" role="status">
            <span className="spinner sm is-spinning" aria-hidden="true" />
            <span className="trunc">{progress}</span>
          </span>
        )}
        <span className="spacer" />
        <Select
          className="mo-character"
          label={t("切换预览角色模型")}
          title={t("用模型库中带骨骼的角色实时预览当前动作")}
          value={character}
          display={shown}
          onChange={onCharacter}
        >
          <optgroup label={t("预览角色")}>
            {mannequins.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </optgroup>
          {characters.length > 0 && (
            <optgroup label={t("模型库角色")}>
              {characters.map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </optgroup>
          )}
        </Select>
        <Seg
          className="shrink mo-views"
          label={t("视角快捷切换")}
          value={view}
          disabled={viewsDisabled}
          onChange={onView}
          options={[
            { value: "iso", label: "45°" },
            { value: "front", label: t("正面") },
            { value: "side", label: t("侧面") },
            { value: "back", label: t("背面") },
          ]}
        />
        {onReview && (
          <WorkflowPicker domain="motion" starts="action" />
        )}
        {onReview && (
          <button type="button" className="btn btn-secondary has-icon" onClick={onReview}
            title={t("把当前动作交给工作流：套到角色上、自动审片，在审片处停下给你看，通过后导出")}>
            <ClipboardCheck className="i" />{t("审核后导出")}
          </button>
        )}
        <button type="button" className="btn btn-secondary has-icon" disabled={exportDisabled} onClick={onExport}>
          <Download className="i" />{t("导出")}
        </button>
      </div>
      <WorkflowSlot name="stepper" />
      <div className="stage mo-stage">
        {children}
        <WorkflowSlot name="overlay" />
      </div>
    </section>
  );
}

export interface DisplayOption {
  id: string;
  label: string;
  hint: string;
  on: boolean;
  toggle: () => void;
}

/**
 * Stage chip that opens the viewport overlay options. Unlike a plain menu it stays open while options are toggled;
 * it closes on an outside click or Escape.
 */
export function DisplayMenu({ options, pure, onPure }: { options: DisplayOption[]; pure: boolean; onPure: () => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => {
      if (host.current && !host.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation(); // it closes the menu, and does nothing to what lies below it
      setOpen(false);
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [open]);
  const on = options.filter((o) => o.on);
  const summary = on.length === 0 ? t("无叠加") : on.length <= 2 ? on.map((o) => o.label).join(" · ") : t("{n} 项", { n: on.length });
  return (
    <div className="mo-display" ref={host}>
      <button
        type="button"
        className={"stage-chip is-btn" + (open ? " is-open" : "")}
        aria-haspopup="true"
        aria-expanded={open}
        title={t("视口显示选项")}
        onClick={() => setOpen((v) => !v)}
      >
        <Eye className="i xs" aria-hidden="true" />{t("显示")} · {summary}
      </button>
      {open && (
        <div className="menu mo-display-menu" role="menu" aria-label={t("视口显示选项")}>
          <div className="menu-label">{t("视口叠加")}</div>
          {options.map((o) => (
            <button key={o.id} type="button" role="menuitemcheckbox" aria-checked={o.on} className="menu-item" title={o.hint} onClick={o.toggle}>
              <span className={"cb" + (o.on ? " is-on" : "")} aria-hidden="true">{o.on && <Check className="i" />}</span>
              <span>{o.label}</span>
            </button>
          ))}
          <div className="menu-sep" role="separator" />
          <button type="button" role="menuitemcheckbox" aria-checked={pure} className="menu-item" title={t("播放时隐藏所有辅助线，暂停后恢复")} onClick={onPure}>
            <span className={"sw" + (pure ? " is-on" : "")} aria-hidden="true" />
            <span>{t("纯享播放")}</span>
          </button>
        </div>
      )}
    </div>
  );
}
