import { useEffect, useRef, useState, type ReactNode } from "react";
import { ChevronDown, GripVertical } from "lucide-react";
import { formatFixed } from "../i18n";

/* Design-system controls (src/design/ui.css) wired to real values: inspector section, property row,
   number field with a scrub handle, vector row, slider and switch. Markup follows the Darkroom mockups. */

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

/** Number field: scrub handle (axis letter or grip) + editable value + unit. Drag the handle to scrub. */
export function NumField({
  value,
  onChange,
  axis,
  unit,
  digits = 2,
  step = 0.1,
  min,
  max,
  label,
  compact,
  late,
}: {
  value: number;
  onChange: (v: number) => void;
  axis?: "x" | "y" | "z";
  unit?: string;
  digits?: number;
  step?: number;
  min?: number;
  max?: number;
  label: string;
  compact?: boolean;
  /** What is typed counts once the field is left, for values whose beginnings would already change something. */
  late?: boolean;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const drag = useRef<{ x: number; v: number } | null>(null);
  const clamp = (v: number) => Math.max(min ?? -Infinity, Math.min(max ?? Infinity, v));
  const round = (v: number) => Number(v.toFixed(digits));
  const take = (typed: string) => {
    const parsed = Number(typed.replace(",", "."));
    if (typed.trim() !== "" && Number.isFinite(parsed)) onChange(clamp(parsed));
  };

  useEffect(() => {
    if (!scrubbing) return;
    const move = (e: PointerEvent) => {
      if (!drag.current) return;
      const dx = e.clientX - drag.current.x;
      onChange(round(clamp(drag.current.v + Math.round(dx / 3) * step)));
    };
    const up = () => {
      drag.current = null;
      setScrubbing(false);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    return () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
  });

  const deg = unit === "°";
  return (
    <label className={`nf${compact ? " cmp" : ""}${scrubbing ? " is-scrub" : ""}`}>
      <span
        className={`scrub${axis ? ` ${axis}` : ""}`}
        aria-hidden="true"
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          drag.current = { x: e.clientX, v: value };
          setScrubbing(true);
        }}
      >
        {axis ? axis.toUpperCase() : <GripVertical className="i" />}
      </span>
      <input
        className="v"
        type="text"
        inputMode="decimal"
        aria-label={label}
        value={draft ?? formatFixed(value, digits)}
        onFocus={(e) => {
          setDraft(String(round(value)));
          e.currentTarget.select();
        }}
        onChange={(e) => {
          setDraft(e.target.value);
          if (!late) take(e.target.value);
        }}
        onBlur={() => {
          if (late && draft !== null && draft !== String(round(value))) take(draft);
          setDraft(null);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
          if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            const next = round(clamp(value + (e.key === "ArrowUp" ? step : -step)));
            onChange(next);
            setDraft(String(next));
          }
        }}
      />
      {unit && <span className={`u${deg ? " deg" : ""}`}>{unit}</span>}
    </label>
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
