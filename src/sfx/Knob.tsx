import { useCallback, useEffect, useRef, useState } from "react";
import { useT } from "../i18n";

function polar(cx: number, cy: number, r: number, angleDeg: number) {
  const rad = ((angleDeg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function arc(cx: number, cy: number, r: number, a0: number, a1: number): string {
  if (Math.abs(a1 - a0) < 0.5) return "";
  const s = Math.min(a0, a1);
  const e = Math.max(a0, a1);
  const start = polar(cx, cy, r, e);
  const end = polar(cx, cy, r, s);
  return `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${r} ${r} 0 ${e - s > 180 ? 1 : 0} 0 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
}

const START = -135;
const END = 135;

/**
 * Rotary control in the Darkroom look: a 270° sunken track, the value arc in --text-2 (amber while it is being
 * dragged, the selected control), a raised cap with a pointer, the label above and the tabular value below.
 * Drag up/down, wheel, arrow keys; Shift is fine; double-click or Home resets. Focus shows the cool ring.
 */
export default function Knob({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  bipolar = false,
  format,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  bipolar?: boolean;
  format: (v: number) => string;
  onChange: (v: number) => void;
}) {
  const t = useT();
  const dialRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<{ startY: number; startVal: number } | null>(null);
  const [dragging, setDragging] = useState(false);
  const clamped = Math.max(min, Math.min(max, value));
  const angle = START + ((clamped - min) / (max - min)) * (END - START);

  const snap = useCallback(
    (raw: number) => {
      const c = Math.max(min, Math.min(max, raw));
      const snapped = Math.round((c - min) / step) * step + min;
      return Number(Math.max(min, Math.min(max, snapped)).toFixed(4));
    },
    [max, min, step],
  );

  useEffect(() => {
    const el = dialRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const dir = e.deltaY < 0 ? 1 : -1;
      const mult = e.shiftKey ? 1 : Math.max(1, Math.round((max - min) / (step * 40)));
      onChange(snap(clamped + dir * step * mult));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [clamped, max, min, onChange, snap, step]);

  const end = () => {
    dragRef.current = null;
    setDragging(false);
  };

  const c = 22;
  const zero = bipolar ? START + ((0 - min) / (max - min)) * (END - START) : START;
  const pIn = polar(c, c, 5, angle);
  const pOut = polar(c, c, 12.5, angle);
  const readout = format(clamped);
  return (
    <div className={"sfx-knob" + (dragging ? " is-dragging" : "")}>
      <span className="sfx-knob-label" title={label}>{label}</span>
      <div
        ref={dialRef}
        className="sfx-knob-dial"
        role="slider"
        tabIndex={0}
        aria-label={label}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={clamped}
        aria-valuetext={readout}
        title={t("上下拖拽调节 · 滚轮微调 · Shift精细 · 双击复位")}
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          e.currentTarget.focus({ preventScroll: true });
          dragRef.current = { startY: e.clientY, startVal: clamped };
          setDragging(true);
        }}
        onPointerMove={(e) => {
          if (!dragRef.current) return;
          const dy = dragRef.current.startY - e.clientY;
          const sensitivity = e.shiftKey ? 360 : 145;
          onChange(snap(dragRef.current.startVal + (dy / sensitivity) * (max - min)));
        }}
        onPointerUp={(e) => {
          if (!dragRef.current) return;
          try { e.currentTarget.releasePointerCapture(e.pointerId); } catch { /* released */ }
          end();
        }}
        onPointerCancel={end}
        onDoubleClick={() => onChange(defaultValue)}
        onKeyDown={(e) => {
          if (e.key === "ArrowUp" || e.key === "ArrowRight") {
            e.preventDefault();
            onChange(snap(clamped + step));
          } else if (e.key === "ArrowDown" || e.key === "ArrowLeft") {
            e.preventDefault();
            onChange(snap(clamped - step));
          } else if (e.key === "Home") {
            e.preventDefault();
            onChange(defaultValue);
          }
        }}
      >
        <svg viewBox="0 0 44 44" width="44" height="44" aria-hidden="true">
          <path className="trk" d={arc(c, c, 19, START, END)} />
          <path className="val" d={arc(c, c, 19, zero, angle)} />
          <circle className="cap" cx={c} cy={c} r={14} />
          <line className="ptr" x1={pIn.x} y1={pIn.y} x2={pOut.x} y2={pOut.y} />
        </svg>
      </div>
      <span className="sfx-knob-val num">{readout}</span>
    </div>
  );
}
