import { useRef, useState, type PointerEvent as ReactPointerEvent } from "react";
import { GripVertical } from "lucide-react";
import { formatNumber } from "../i18n";

const read = (typed: string) => {
  const plain = typed.replace(/\s/g, "").replace(",", ".");
  return plain !== "" && Number.isFinite(Number(plain)) ? Number(plain) : undefined;
};

/**
 * Darkroom number field (`.nf`, SPEC §6): sunken well, a scrub handle on the left (an axis letter or a grip; drag
 * sideways), the value right aligned in mono, the unit spaced after it. Typing keeps the raw draft while the parsed
 * value is committed, so an incomplete edit ("1" on the way to 1280) never snaps back; what is no number changes
 * nothing. Arrow keys step; Enter commits and leaves the field. Without a value the field is empty.
 */
export default function NumField({
  value,
  onChange,
  onClear,
  onDone,
  label,
  axis,
  unit,
  digits = 0,
  trim,
  step = 1,
  perPixel,
  min = -Infinity,
  max = Infinity,
  late,
  lateDrag,
  compact,
  disabled,
  invalid,
  placeholder,
  id,
}: {
  value: number | undefined;
  onChange: (v: number) => void;
  /** The field had a value and was left empty. Without this the value stays. */
  onClear?: () => void;
  /** The field is left or its handle let go: what comes next is another change. */
  onDone?: () => void;
  label: string;
  axis?: "x" | "y" | "z";
  unit?: string;
  /** Decimals that are shown, and that dragging and stepping round to. What is typed is rounded for whole numbers only. */
  digits?: number;
  /** Leaves out zeros at the end: `digits` is the most it shows. */
  trim?: boolean;
  /** One arrow key, and three pixels of dragging. */
  step?: number;
  /** What one pixel of dragging adds, where the way along the screen has to fit the range. */
  perPixel?: number;
  min?: number;
  max?: number;
  /** What is typed counts once the field is left, for values whose beginnings would already change something; Escape drops it. */
  late?: boolean;
  /** Dragging counts once the handle is let go. */
  lateDrag?: boolean;
  compact?: boolean;
  disabled?: boolean;
  invalid?: boolean;
  placeholder?: string;
  id?: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const [scrub, setScrub] = useState<{ held?: number } | null>(null);
  const drag = useRef<{ x: number; from: number; moved: number; held?: number } | null>(null);
  const typed = useRef(false); // something that has not counted yet
  const input = useRef<HTMLInputElement>(null);
  const clamp = (v: number) => Math.max(min, Math.min(max, v));
  const round = (v: number) => Number(v.toFixed(digits));
  const text = (v: number | undefined) => (v === undefined ? "" : formatNumber(v, { minimumFractionDigits: trim ? 0 : digits, maximumFractionDigits: digits, useGrouping: false }));

  const take = (words: string) => {
    const parsed = read(words);
    if (parsed === undefined) return;
    const next = clamp(digits === 0 ? Math.round(parsed) : parsed);
    if (next !== value) onChange(next);
  };
  const move = (e: ReactPointerEvent) => {
    const at = drag.current;
    if (!at) return;
    const dx = e.clientX - at.x, moved = perPixel === undefined ? Math.round(dx / 3) : dx;
    if (moved === at.moved) return;
    at.moved = moved;
    const next = round(clamp(at.from + moved * (perPixel ?? step)));
    if (lateDrag) setScrub({ held: (at.held = next) });
    else onChange(next);
  };
  const letGo = (counts: boolean) => {
    const at = drag.current;
    if (!at) return;
    drag.current = null;
    setScrub(null);
    if (counts && at.held !== undefined && at.held !== value) onChange(at.held);
    onDone?.();
  };

  const shown = scrub?.held ?? value;
  const deg = unit === "°" || unit === "%";
  return (
    <span className={"nf" + (compact ? " cmp" : "") + (scrub ? " is-scrub" : "") + (disabled ? " is-readonly" : "") + (invalid ? " is-invalid" : "")}>
      <span
        className={"scrub" + (axis ? " " + axis : "")}
        aria-hidden="true"
        onPointerDown={(e) => {
          if (e.button !== 0 || disabled) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, from: value ?? clamp(0), moved: 0 };
          setScrub({});
        }}
        onPointerMove={move}
        onPointerUp={() => letGo(true)}
        onPointerCancel={() => letGo(false)}
      >
        {axis ? axis.toUpperCase() : <GripVertical className="i" />}
      </span>
      <input
        ref={input}
        id={id}
        className="v"
        type="text"
        inputMode="decimal"
        aria-label={label}
        disabled={disabled}
        placeholder={placeholder}
        value={draft ?? text(shown)}
        onFocus={(e) => {
          setDraft(text(value)); // the same words: with others the browser would drop the selection
          e.currentTarget.select();
        }}
        onChange={(e) => {
          setDraft(e.target.value);
          typed.current = true;
          if (!late) take(e.target.value);
        }}
        onBlur={() => {
          if (typed.current && draft !== null) {
            if (draft.trim() === "") { if (value !== undefined) onClear?.(); }
            else if (late) take(draft);
          }
          typed.current = false;
          setDraft(null);
          onDone?.();
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
          if (e.key === "Escape" && late) {
            typed.current = false;
            e.currentTarget.blur();
          }
          if (e.key === "ArrowUp" || e.key === "ArrowDown") {
            e.preventDefault();
            const from = (typed.current && draft !== null ? read(draft) : undefined) ?? value ?? 0;
            const next = round(clamp(from + (e.key === "ArrowUp" ? step : -step)));
            onChange(next);
            typed.current = false;
            setDraft(text(next));
          }
        }}
      />
      {unit && (
        <span className={"u" + (deg ? " deg" : "")} onPointerDown={(e) => {
          if (disabled) return;
          e.preventDefault();
          input.current?.focus();
        }}>{unit}</span>
      )}
    </span>
  );
}
