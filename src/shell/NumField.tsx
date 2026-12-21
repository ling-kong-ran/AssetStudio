import { useEffect, useRef, useState } from "react";
import { GripVertical } from "lucide-react";
import { formatNumber } from "../i18n";

/**
 * Darkroom number field (`.nf`, SPEC §6): sunken well, a scrub handle on the left (drag sideways), the value right
 * aligned in mono, the unit spaced after it. Typing keeps the raw draft while the parsed value is committed, so an
 * incomplete edit ("1" on the way to 1280) never snaps back. Arrow keys step; Enter commits.
 */
export default function NumField({
  value,
  onChange,
  label,
  unit,
  digits = 0,
  step = 1,
  min = -Infinity,
  max = Infinity,
  compact,
  disabled,
  id,
}: {
  value: number;
  onChange: (v: number) => void;
  label: string;
  unit?: string;
  digits?: number;
  step?: number;
  min?: number;
  max?: number;
  compact?: boolean;
  disabled?: boolean;
  id?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const [scrubbing, setScrubbing] = useState(false);
  const drag = useRef<{ x: number; v: number } | null>(null);
  const clamp = (v: number) => Math.max(min, Math.min(max, v));
  const round = (v: number) => Number(v.toFixed(digits));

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

  const deg = unit === "°" || unit === "%";
  return (
    <span className={"nf" + (compact ? " cmp" : "") + (scrubbing ? " is-scrub" : "") + (disabled ? " is-readonly" : "")}>
      <span
        className="scrub"
        aria-hidden="true"
        onPointerDown={(e) => {
          if (e.button !== 0 || disabled) return;
          e.preventDefault();
          drag.current = { x: e.clientX, v: value };
          setScrubbing(true);
        }}
      >
        <GripVertical className="i" />
      </span>
      <input
        id={id}
        className="v"
        type="text"
        inputMode="decimal"
        aria-label={label}
        disabled={disabled}
        value={draft ?? formatNumber(value, { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false })}
        onFocus={(e) => {
          setDraft(String(round(value)));
          e.currentTarget.select();
        }}
        onChange={(e) => {
          setDraft(e.target.value);
          const parsed = Number(e.target.value.replace(",", "."));
          if (e.target.value.trim() !== "" && Number.isFinite(parsed)) onChange(round(clamp(parsed)));
        }}
        onBlur={() => setDraft(null)}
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
      {unit && <span className={"u" + (deg ? " deg" : "")}>{unit}</span>}
    </span>
  );
}
