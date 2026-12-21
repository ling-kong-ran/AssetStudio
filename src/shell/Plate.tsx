import { useCallback, useState, type ReactNode } from "react";
import { Check, ChevronDown, X } from "lucide-react";
import { useT } from "../i18n";

/** Header row of a plate (40): title, mono count, actions, optional close (SPEC §3 drawer). */
export function PlateHead({
  title,
  count,
  actions,
  onClose,
  closeLabel,
}: {
  title: ReactNode;
  count?: ReactNode;
  actions?: ReactNode;
  onClose?: () => void;
  closeLabel?: string;
}) {
  const t = useT();
  return (
    <div className="plate-head">
      <span className="plate-title trunc">{title}</span>
      {count !== undefined && count !== null && <span className="plate-sub num">{count}</span>}
      <span className="spacer" />
      {actions}
      {onClose && (
        <button type="button" className="ibtn" aria-label={closeLabel ?? t("关闭")} title={closeLabel ?? t("关闭")} onClick={onClose}>
          <X className="i" />
        </button>
      )}
    </div>
  );
}

/** Collapse state of inspector sections, persisted per section per workshop (SPEC §7). */
export function useSections(workshop: string, defaults: Record<string, boolean> = {}) {
  const key = `asset-studio.sections.${workshop}`;
  const [state, setState] = useState<Record<string, boolean>>(() => {
    try { return { ...defaults, ...(JSON.parse(localStorage.getItem(key) || "{}") as Record<string, boolean>) }; }
    catch { return { ...defaults }; }
  });
  const set = useCallback((id: string, collapsed: boolean) => {
    setState((prev) => {
      const next = { ...prev, [id]: collapsed };
      try { localStorage.setItem(key, JSON.stringify(next)); } catch { /* private mode */ }
      return next;
    });
  }, [key]);
  return { collapsed: (id: string) => !!state[id], set, toggle: (id: string) => set(id, !state[id]) };
}

/** Inspector section: disclosure, 12/600 title, mono count, summary when collapsed, actions on the right. */
export function Section({
  id,
  title,
  count,
  summary,
  actions,
  first,
  collapsed,
  onToggle,
  children,
  className = "",
}: {
  id: string;
  title: ReactNode;
  count?: ReactNode;
  summary?: ReactNode;
  actions?: ReactNode;
  first?: boolean;
  collapsed: boolean;
  onToggle: () => void;
  children: ReactNode;
  className?: string;
}) {
  const bodyId = `section-${id}`;
  return (
    <section className={"section " + (collapsed ? "is-collapsed " : "") + className} data-section={id}>
      <div className="section-head" style={first ? { height: "var(--h-plate-head)" } : undefined}>
        <button type="button" className="section-toggle" aria-expanded={!collapsed} aria-controls={bodyId} onClick={onToggle}>
          <ChevronDown className="i disc" aria-hidden="true" />
          <span className="t">{title}</span>
          {count !== undefined && count !== null && <span className="count">{count}</span>}
          {summary && <span className="summary trunc">{summary}</span>}
        </button>
        {actions}
      </div>
      {!collapsed && <div id={bodyId} className="section-body">{children}</div>}
    </section>
  );
}

export interface SelectOption {
  value: string;
  label: string;
}

/**
 * Darkroom select: looks like a secondary button with a chevron; a transparent native <select> on top keeps the
 * keyboard, the platform picker and the accessible name.
 */
export function Select({
  value,
  onChange,
  options,
  label,
  display,
  disabled,
  className = "",
  title,
  children,
}: {
  value: string;
  onChange: (value: string) => void;
  options?: SelectOption[];
  label: string;
  /** Text shown in the closed control; defaults to the label of the selected option. */
  display?: ReactNode;
  disabled?: boolean;
  className?: string;
  title?: string;
  /** Custom <option>/<optgroup> elements instead of `options`. */
  children?: ReactNode;
}) {
  const shown = display ?? options?.find((o) => o.value === value)?.label ?? value;
  return (
    <span className={"input select " + (disabled ? "is-disabled " : "") + className} title={title}>
      <span className="sel-val">{shown}</span>
      <ChevronDown className="i chev" aria-hidden="true" />
      <select aria-label={label} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)}>
        {children ?? options?.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </span>
  );
}

/** Checkbox row: native input under the Darkroom .cb box. */
export function CheckRow({
  checked,
  onChange,
  children,
  disabled,
}: {
  checked: boolean;
  onChange: (checked: boolean) => void;
  children: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className="check-row">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="cb" aria-hidden="true"><Check className="i" /></span>
      <span>{children}</span>
    </label>
  );
}

/** Property row (SPEC §7): 72 px label column that wraps, value on the right. */
export function Prop({ label, top, children, htmlFor }: { label: ReactNode; top?: boolean; children: ReactNode; htmlFor?: string }) {
  return (
    <div className={"prop" + (top ? " top" : "")}>
      {htmlFor ? <label className="k" htmlFor={htmlFor}>{label}</label> : <span className="k">{label}</span>}
      <div className="v">{children}</div>
    </div>
  );
}
