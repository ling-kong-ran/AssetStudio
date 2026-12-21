import { useRef, useState, type ReactNode } from "react";
import { GripVertical, type LucideIcon } from "lucide-react";
import { Prop } from "../shell/Plate";

/**
 * Darkroom slider (SPEC §6): a 4 px sunken track, a neutral fill from the neutral value to the knob and a 12 px knob,
 * drawn over a transparent native range input that keeps dragging, keys and the accessible name. The fill turns
 * amber only while the slider is the control in use.
 */
export function Range({
  value,
  min,
  max,
  step,
  neutral,
  label,
  onChange,
  onReset,
  disabled,
  className = "",
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  /** Where the fill starts; a value between min and max also draws the zero mark there. */
  neutral?: number;
  label: string;
  onChange: (value: number) => void;
  /** Double click returns to this value. */
  onReset?: () => void;
  disabled?: boolean;
  className?: string;
}) {
  const span = Math.max(1e-9, max - min);
  const at = (v: number) => Math.min(100, Math.max(0, ((v - min) / span) * 100));
  const base = neutral ?? min;
  const from = Math.min(at(base), at(value));
  const to = Math.max(at(base), at(value));
  return (
    <div className={"slider mo-range " + (disabled ? "is-disabled " : "") + className}>
      <div className="track">
        {neutral !== undefined && neutral > min && neutral < max && <span className="zero" style={{ left: `${at(neutral)}%` }} />}
        <div className="fill" style={{ left: `${from}%`, width: `${to - from}%` }} />
        <div className="knob" style={{ left: `${at(value)}%` }} />
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        aria-label={label}
        onChange={(e) => onChange(Number(e.target.value))}
        onDoubleClick={onReset}
      />
    </div>
  );
}

/** Compact slider row of the component sheet: label, slider and value on one 26 px line. */
export function RangeRow({
  label,
  valueText,
  changed,
  sub,
  ...range
}: Parameters<typeof Range>[0] & {
  valueText: ReactNode;
  /** The value differs from its neutral; the readout is then drawn in full text colour. */
  changed?: boolean;
  /** Captions under the two ends of the track ("挺拔 … 潜行"). */
  sub?: [string, string];
}) {
  return (
    <Prop label={label} top={!!sub}>
      <div className="mo-range-row">
        <div className="mo-range-line">
          <Range label={label} {...range} />
          <output className={"readval" + (changed ? "" : " is-neutral")}>{valueText}</output>
        </div>
        {sub && (
          <div className="mo-range-ends">
            <span>{sub[0]}</span>
            <span>{sub[1]}</span>
          </div>
        )}
      </div>
    </Prop>
  );
}

/**
 * Number field `.nf` (SPEC §6): a scrub handle on the left (an axis letter or a grip) that changes the value by
 * dragging sideways, the editable value right-aligned in mono, and the unit after it.
 */
export function NumberField({
  value,
  onChange,
  label,
  axis,
  unit,
  min,
  max,
  step = 1,
  compact,
  disabled,
}: {
  value: number;
  onChange: (value: number) => void;
  label: string;
  axis?: "x" | "y" | "z";
  unit?: string;
  min?: number;
  max?: number;
  step?: number;
  compact?: boolean;
  disabled?: boolean;
}) {
  const [scrubbing, setScrubbing] = useState(false);
  const drag = useRef<{ x: number; start: number } | null>(null);
  const clamp = (v: number) => Math.min(max ?? Infinity, Math.max(min ?? -Infinity, v));
  const decimals = (String(step).split(".")[1] ?? "").length;
  const round = (v: number) => Number(v.toFixed(decimals));
  return (
    <span className={"nf" + (compact ? " cmp" : "") + (scrubbing ? " is-scrub" : "")}>
      <span
        className={"scrub" + (axis ? " " + axis : "")}
        aria-hidden="true"
        onPointerDown={(e) => {
          if (disabled || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, start: value };
          setScrubbing(true);
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          onChange(round(clamp(drag.current.start + Math.round((e.clientX - drag.current.x) / 3) * step)));
        }}
        onPointerUp={() => { drag.current = null; setScrubbing(false); }}
        onPointerCancel={() => { drag.current = null; setScrubbing(false); }}
      >
        {axis ? axis.toUpperCase() : <GripVertical className="i" />}
      </span>
      <input
        className="v"
        type="number"
        aria-label={label}
        value={value}
        min={min}
        max={max}
        step={step}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {unit && <span className={"u" + (unit === "°" ? " deg" : "")}>{unit}</span>}
    </span>
  );
}

/** Segmented control of buttons (SPEC §6): the active segment is raised with an amber tick. */
export function Seg<T extends string | number>({
  value,
  options,
  onChange,
  label,
  className = "",
  disabled,
}: {
  value: T | null;
  options: Array<{ value: T; label: ReactNode; title?: string; icon?: LucideIcon }>;
  onChange: (value: T) => void;
  label: string;
  className?: string;
  disabled?: boolean;
}) {
  return (
    <div className={"seg " + className} role="radiogroup" aria-label={label}>
      {options.map((o) => {
        const Icon = o.icon;
        return (
          <button
            key={String(o.value)}
            type="button"
            role="radio"
            aria-checked={value === o.value}
            className={value === o.value ? "is-active" : undefined}
            title={o.title}
            aria-label={o.label === "" ? o.title : undefined}
            disabled={disabled}
            onClick={() => onChange(o.value)}
          >
            {Icon && <Icon className="i sm" aria-hidden="true" />}
            {o.label !== "" && <span className="lbl">{o.label}</span>}
          </button>
        );
      })}
    </div>
  );
}
