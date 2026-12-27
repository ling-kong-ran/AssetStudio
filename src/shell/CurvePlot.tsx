import { useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import { useT } from "../i18n";
import "./curvePlot.css";

/** [part of the time, value] */
export type CurveKey = [number, number];
/** Two points never share a moment. */
const APART = 0.005;

/** The values it is drawn between: what the curve holds and some room to drag into. */
function room(keys: CurveKey[], min: number, max: number, octaves: boolean): [number, number] {
  const values = keys.map((key) => key[1]), lowest = Math.min(...values), highest = Math.max(...values);
  if (octaves) return [Math.max(min, lowest / 2), Math.min(max, highest * 2)];
  // Where nothing ends the values, what the curve holds says how far a step is.
  const wide = Number.isFinite(max - min) ? max - min : 4 * Math.max(highest - lowest, Math.abs(highest), Math.abs(lowest), 0.1);
  if (min < 0) return [Math.max(min, lowest - wide * 0.15), Math.min(max, highest + wide * 0.15)];
  return [0, Math.min(max, Math.max(highest, Math.min(max, 0.1)) * 1.2)];
}

/** A value over a length of time as a line with points: drag them, move them with the arrow keys, double-click to add one.
 * `octaves`: even steps upward are even steps in pitch. */
export default function CurvePlot({ keys, label, min, max, octaves = false, disabled, picked, onPick, onChange }: {
  keys: CurveKey[]; label: string; min: number; max: number; octaves?: boolean; disabled?: boolean;
  picked: number; onPick: (index: number) => void; onChange: (keys: CurveKey[]) => void;
}) {
  const t = useT();
  const [moved, setMoved] = useState<CurveKey[] | null>(null);
  const box = useRef<HTMLDivElement>(null);
  // It stays while a point is dragged, or the line would run away from the pointer.
  const span = useRef<[number, number]>([0, 1]);
  if (!moved) span.current = room(keys, min, max, octaves);
  const shown = moved ?? keys, [low, top] = span.current;
  const scale = octaves ? Math.log2 : (value: number) => value;
  const height = Math.max(1e-6, scale(top) - scale(low));
  const y = (value: number) => 100 - ((scale(value) - scale(low)) / height) * 100;
  const fit = (value: number) => Number(Math.min(max, Math.max(min, Number(value.toFixed(3)))).toPrecision(5));
  const between = (i: number, time: number) => {
    const before = i ? keys[i - 1][0] + APART : 0, after = i < keys.length - 1 ? keys[i + 1][0] - APART : 1;
    return Number(Math.min(after, Math.max(before, time)).toFixed(3));
  };
  const place = (e: ReactPointerEvent | ReactMouseEvent): CurveKey => {
    const area = box.current!.getBoundingClientRect();
    const time = Math.min(1, Math.max(0, (e.clientX - area.left) / area.width));
    const raised = scale(low) + (1 - Math.min(1, Math.max(0, (e.clientY - area.top) / area.height))) * height;
    return [Number(time.toFixed(3)), fit(octaves ? 2 ** raised : raised)];
  };
  const put = (i: number, key: CurveKey) => onChange(keys.map((old, j) => (j === i ? key : old)));
  const nudge = (e: ReactKeyboardEvent, i: number) => {
    const across = { ArrowLeft: -0.01, ArrowRight: 0.01 }[e.key], up = { ArrowUp: 0.02, ArrowDown: -0.02 }[e.key];
    if (!across && !up) return;
    e.preventDefault();
    const [time, value] = keys[i], raised = scale(value) + (up ?? 0) * height;
    put(i, across ? [between(i, time + across), value] : [time, fit(octaves ? 2 ** raised : raised)]);
  };
  const line = [[0, shown[0][1]], ...shown, [1, shown[shown.length - 1][1]]].map(([time, value]) => `${time * 100},${y(value)}`).join(" ");
  return (
    <div ref={box} className="curve-plot" title={disabled ? undefined : t("双击空白处加点，拖动圆点调整")}
      onDoubleClick={(e) => {
        if (disabled) return;
        const added = place(e);
        if (keys.some((key) => Math.abs(key[0] - added[0]) < APART)) return;
        const next = [...keys, added].sort((a, b) => a[0] - b[0]);
        onPick(next.indexOf(added));
        onChange(next);
      }}>
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><polyline points={line} /></svg>
      {shown.map(([time, value], i) => (
        <button key={i} type="button" className={"curve-key" + (i === picked ? " is-picked" : "")} disabled={disabled} style={{ left: `${time * 100}%`, top: `${y(value)}%` }}
          aria-label={t("{name} 第 {index} 个点", { name: label, index: String(i + 1) })}
          onFocus={() => onPick(i)}
          onKeyDown={(e) => nudge(e, i)}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId);
            onPick(i);
            setMoved(keys);
          }}
          onPointerMove={(e) => {
            if (!moved) return;
            const [at, to] = place(e);
            setMoved(keys.map((key, j) => (j === i ? [between(i, at), to] : key)));
          }}
          onPointerUp={() => {
            if (moved && (moved[i][0] !== keys[i][0] || moved[i][1] !== keys[i][1])) onChange(moved);
            setMoved(null);
          }}
          onPointerCancel={() => setMoved(null)} />
      ))}
    </div>
  );
}
