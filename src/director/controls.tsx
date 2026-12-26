import { type ReactNode } from "react";
import { ChevronDown } from "lucide-react";

/* Design-system controls (src/design/ui.css) wired to real values: inspector section, property row,
   slider and switch. Markup follows the Darkroom mockups. */

export function Section({
  id,
  title,
  count,
  summary,
  collapsed,
  onToggle,
  actions,
  children,
}: {
  id: string;
  title: string;
  count?: number;
  summary?: string;
  collapsed: boolean;
  onToggle: (id: string) => void;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className={`section${collapsed ? " is-collapsed" : ""}`}>
      <div
        className="section-head"
        role="button"
        tabIndex={0}
        aria-expanded={!collapsed}
        onClick={() => onToggle(id)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onToggle(id);
          }
        }}
      >
        <ChevronDown className="i disc" aria-hidden="true" />
        <span className="section-title">{title}</span>
        {count !== undefined && <span className="count">{count}</span>}
        {collapsed && summary && <span className="summary" title={summary}>{summary}</span>}
        {actions && (
          <span className="section-actions" onClick={(e) => e.stopPropagation()}>
            {actions}
          </span>
        )}
      </div>
      {children}
    </div>
  );
}

export function Prop({ label, top, end, children }: { label: string; top?: boolean; end?: boolean; children: ReactNode }) {
  return (
    <div className={`prop${top ? " top" : ""}`}>
      <span className="k">{label}</span>
      <span className={`v${end ? " end" : ""}`}>{children}</span>
    </div>
  );
}

/** Slider in the design's track/knob look, on a native range input. */
export function RangeField({
  value,
  min,
  max,
  step,
  onChange,
  label,
  readout,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  label: string;
  readout: string;
}) {
  const pct = max > min ? ((value - min) / (max - min)) * 100 : 0;
  return (
    <>
      <input
        className="dr-range"
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-label={label}
        style={{ ["--p" as string]: `${Math.max(0, Math.min(100, pct))}%` }}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span className="readval">{readout}</span>
    </>
  );
}

export function Switch({ on, onChange, label }: { on: boolean; onChange: (v: boolean) => void; label: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      className={`sw${on ? " is-on" : ""}`}
      onClick={() => onChange(!on)}
    />
  );
}
