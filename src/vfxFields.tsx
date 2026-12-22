import { createContext, useContext, useEffect, useId, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactNode } from "react";
import { ChevronDown, GripVertical, Plus, Spline, Trash2, X } from "lucide-react";
import { useT } from "./i18n";
import { CheckRow, Prop, Select } from "./shell/Plate";
import type { VfxGraph } from "./vfx";
import type { VfxField, VfxFields, VfxFormat } from "./vfxFormat";
import { easeLabel, fieldLabel, optionLabel, unitLabel } from "./vfxLabels";

/**
 * Forms for any part of an effect, built from the definitions the compiler checks with (src/vfxFormat.ts). A field that
 * has no value yet is shown empty: nothing is filled in on the user's behalf, and a design with a gap is not applied.
 */
export type FormContext = {
  format: VfxFormat;
  graph: VfxGraph;
  /** Phase of the layer that is edited: markers and other layers are offered from it. */
  phase?: string;
  layerId?: string;
  /** Paths the checker found something wrong with. */
  wrong: ReadonlySet<string>;
  disabled?: boolean;
  /** Colour a new colour stop starts with. */
  color: string;
};
const Form = createContext<FormContext | null>(null);
export const FormProvider = Form.Provider;
const useForm = () => useContext(Form)!;

type Change = (value: unknown) => void;
const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value);
const tidy = (value: number) => Number(value.toPrecision(5));
/** A useful step for a value of this size. */
const stepFor = (value: number, whole: boolean) => (whole ? 1 : 10 ** (Math.floor(Math.log10(Math.max(Math.abs(value), 0.05))) - 1));

/** One number. It is handed on when the edit is over: on Enter, on leaving the field, or when the scrub ends. */
export function Num({ value, onChange, label, min, max, whole, unit, axis, wrong }: {
  value: unknown; onChange: Change; label: string; min: number; max: number; whole?: boolean; unit?: string; axis?: string; wrong?: boolean;
}) {
  const { disabled } = useForm();
  const [text, setText] = useState<string | null>(null);
  const [scrub, setScrub] = useState<number | null>(null);
  const from = useRef<{ x: number; value: number } | null>(null);
  const fit = (n: number) => tidy(Math.min(max, Math.max(min, whole ? Math.round(n) : n)));
  const done = () => {
    if (text === null) return;
    const typed = text.trim().replace(",", ".");
    setText(null);
    if (typed === "") {
      if (isNumber(value)) onChange(null);
      return;
    }
    const parsed = Number(typed);
    if (Number.isFinite(parsed) && fit(parsed) !== value) onChange(fit(parsed));
  };
  const shown = scrub ?? value;
  return (
    <span className={"nf cmp" + (scrub !== null ? " is-scrub" : "") + (wrong ? " is-invalid" : "")}>
      <span className={"scrub " + (axis ?? "")} aria-hidden="true"
        onPointerDown={(e) => {
          if (e.button !== 0 || disabled || !isNumber(value)) return;
          e.preventDefault();
          e.currentTarget.setPointerCapture(e.pointerId);
          from.current = { x: e.clientX, value };
          setScrub(value);
        }}
        onPointerMove={(e) => {
          const at = from.current;
          if (at) setScrub(fit(at.value + Math.round((e.clientX - at.x) / 3) * stepFor(at.value, !!whole)));
        }}
        onPointerUp={() => {
          if (from.current && scrub !== null && scrub !== value) onChange(scrub);
          from.current = null;
          setScrub(null);
        }}
        onPointerCancel={() => {
          from.current = null;
          setScrub(null);
        }}>
        {axis ? axis.toUpperCase() : <GripVertical className="i" />}
      </span>
      <input className="v" type="text" inputMode="decimal" aria-label={label} disabled={disabled} placeholder={`${min}…${max}`}
        value={text ?? (isNumber(shown) ? String(tidy(shown)) : "")}
        onFocus={(e) => {
          setText(isNumber(value) ? String(tidy(value)) : "");
          e.currentTarget.select();
        }}
        onChange={(e) => setText(e.target.value)}
        onBlur={done}
        onKeyDown={(e) => {
          if (e.key === "Enter") done();
          else if (e.key === "Escape") setText(null);
          else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && isNumber(value)) {
            e.preventDefault();
            const next = fit(value + (e.key === "ArrowUp" ? 1 : -1) * stepFor(value, !!whole));
            setText(String(next));
            onChange(next);
          }
        }} />
      {unit && <span className={"u" + (unit === "°" ? " deg" : "")}>{unit}</span>}
    </span>
  );
}

const AXES = ["x", "y", "z"];
function Vec({ value, size, onChange, label, min, max, unit, axes = size === 3, wrong }: {
  value: unknown; size: number; onChange: Change; label: string; min: number; max: number; unit?: string; axes?: boolean; wrong?: boolean;
}) {
  const row = Array.isArray(value) ? value : [];
  return (
    <div className="vfx-vec" style={{ gridTemplateColumns: `repeat(${size}, minmax(0, 1fr))` }}>
      {Array.from({ length: size }, (_, i) => (
        <Num key={i} value={row[i]} min={min} max={max} axis={axes ? AXES[i] : undefined} label={`${label} ${axes ? AXES[i].toUpperCase() : i + 1}`} wrong={wrong}
          unit={size < 3 && i === size - 1 ? unit : undefined}
          onChange={(next) => onChange(Array.from({ length: size }, (_x, j) => (j === i ? next : (row[j] ?? null))))} />
      ))}
    </div>
  );
}

type Key = [number, number];
/** A value over the life of a layer: a drawn line with points that can be dragged, added and removed. */
function CurveKeys({ keys, onChange, label, min, max, unit }: {
  keys: Key[]; onChange: (keys: Key[]) => void; label: string; min: number; max: number; unit?: string;
}) {
  const t = useT();
  const { disabled } = useForm();
  const [moved, setMoved] = useState<Key[] | null>(null);
  const [picked, setPicked] = useState(0);
  const box = useRef<HTMLDivElement>(null);
  const top = useRef(1);
  const shown = moved ?? keys;
  if (!moved) top.current = Math.min(max, Math.max(...keys.map((k) => k[1]), Math.min(max, 0.1)) * 1.2);
  const low = Math.min(0, ...keys.map((k) => k[1]));
  const x = (time: number) => time * 100;
  const y = (value: number) => 100 - ((value - low) / Math.max(1e-6, top.current - low)) * 100;
  const at = Math.min(picked, shown.length - 1);
  const place = (e: ReactPointerEvent | React.MouseEvent): Key => {
    const area = box.current!.getBoundingClientRect();
    const time = Math.min(1, Math.max(0, (e.clientX - area.left) / area.width));
    const value = low + (1 - Math.min(1, Math.max(0, (e.clientY - area.top) / area.height))) * (top.current - low);
    return [Number(time.toFixed(3)), tidy(Math.min(max, Math.max(min, Number(value.toFixed(3)))))];
  };
  const line = [[0, shown[0][1]], ...shown, [1, shown[shown.length - 1][1]]].map(([a, b]) => `${x(a)},${y(b)}`).join(" ");
  return (
    <div className="vfx-curve">
      <div ref={box} className="vfx-curve-plot" title={disabled ? undefined : t("双击空白处加点，拖动圆点调整")}
        onDoubleClick={(e) => {
          if (disabled || keys.length >= 12) return;
          const added = place(e);
          if (keys.some((k) => Math.abs(k[0] - added[0]) < 0.005)) return;
          const next = [...keys, added].sort((a, b) => a[0] - b[0]);
          setPicked(next.indexOf(added));
          onChange(next);
        }}>
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><polyline points={line} /></svg>
        {shown.map((key, i) => (
          <button key={i} type="button" className={"vfx-curve-key" + (i === at ? " is-picked" : "")} disabled={disabled}
            style={{ left: `${x(key[0])}%`, top: `${y(key[1])}%` }}
            aria-label={t("{name} 第 {index} 个点", { name: label, index: String(i + 1) })}
            onFocus={() => setPicked(i)}
            onPointerDown={(e) => {
              e.currentTarget.setPointerCapture(e.pointerId);
              setPicked(i);
              setMoved(keys);
            }}
            onPointerMove={(e) => {
              if (!moved) return;
              const [time, value] = place(e);
              const before = i ? keys[i - 1][0] + 0.005 : 0, after = i < keys.length - 1 ? keys[i + 1][0] - 0.005 : 1;
              setMoved(keys.map((k, j) => (j === i ? [Number(Math.min(after, Math.max(before, time)).toFixed(3)), value] : k)));
            }}
            onPointerUp={() => {
              if (moved && (moved[i][0] !== keys[i][0] || moved[i][1] !== keys[i][1])) onChange(moved);
              setMoved(null);
            }}
            onPointerCancel={() => setMoved(null)} />
        ))}
      </div>
      <div className="vfx-curve-values">
        <Num label={t("时间")} min={at ? tidy(shown[at - 1][0] * 100 + 0.5) : 0} max={at < shown.length - 1 ? tidy(shown[at + 1][0] * 100 - 0.5) : 100} unit="%"
          value={tidy(shown[at][0] * 100)} onChange={(v) => isNumber(v) && onChange(keys.map((k, j) => (j === at ? [tidy(v / 100), k[1]] : k)))} />
        <Num label={label} min={min} max={max} unit={unit} value={shown[at][1]}
          onChange={(v) => isNumber(v) && onChange(keys.map((k, j) => (j === at ? [k[0], v] : k)))} />
        <button type="button" className="ibtn cmp" disabled={disabled || keys.length < 2} aria-label={t("删除这个点")} title={t("删除这个点")}
          onClick={() => onChange(keys.filter((_, j) => j !== at))}><Trash2 className="i" /></button>
      </div>
    </div>
  );
}

function Toggle({ on, label, onClick }: { on: boolean; label: string; onClick: () => void }) {
  const { disabled } = useForm();
  return (
    <button type="button" className={"ibtn cmp" + (on ? " is-on" : "")} aria-pressed={on} aria-label={label} title={label} disabled={disabled} onClick={onClick}>
      <Spline className="i" />
    </button>
  );
}

type TrackKey = [number, unknown, string?];
function TrackKeys({ keys, spec, label, onChange }: { keys: TrackKey[]; spec: Extract<VfxField, { type: "track" }>; label: string; onChange: Change }) {
  const t = useT();
  const { format, disabled } = useForm();
  const put = (i: number, key: TrackKey) => onChange(keys.map((k, j) => (j === i ? key : k)));
  return (
    <div className="vfx-track">
      {keys.map((key, i) => (
        <div key={i} className="vfx-track-key">
          <Num label={t("时间")} unit="%" min={i ? tidy(keys[i - 1][0] * 100 + 0.5) : 0} max={i < keys.length - 1 ? tidy(keys[i + 1][0] * 100 - 0.5) : 100}
            value={tidy(key[0] * 100)} onChange={(v) => isNumber(v) && put(i, [tidy(v / 100), key[1], key[2]].slice(0, key.length) as TrackKey)} />
          <Select label={t("到下一点的过渡")} value={key[2] ?? "linear"} disabled={disabled} options={format.eases.map((ease) => ({ value: ease, label: easeLabel(ease) }))}
            onChange={(ease) => put(i, [key[0], key[1], ease])} />
          <button type="button" className="ibtn cmp" disabled={disabled || keys.length < 2} aria-label={t("删除这个点")} title={t("删除这个点")}
            onClick={() => onChange(keys.filter((_, j) => j !== i))}><Trash2 className="i" /></button>
          {spec.size === 1
            ? <Num label={label} min={spec.min} max={spec.max} value={key[1]} onChange={(v) => put(i, [key[0], v, key[2]].slice(0, key.length) as TrackKey)} />
            : <Vec label={label} size={spec.size} min={spec.min} max={spec.max} value={key[1]} onChange={(v) => put(i, [key[0], v, key[2]].slice(0, key.length) as TrackKey)} />}
        </div>
      ))}
      <button type="button" className="btn btn-quiet has-icon" disabled={disabled || keys.length >= 12}
        onClick={() => {
          // Between the last two points, or after the only one: always a time that is still free.
          const last = keys[keys.length - 1];
          const time = last[0] < 1 ? 1 : (last[0] + (keys[keys.length - 2]?.[0] ?? 0)) / 2;
          onChange([...keys, [tidy(time), structuredClone(last[1])] as TrackKey].sort((a, b) => a[0] - b[0]));
        }}><Plus className="i" />{t("加一个点")}</button>
    </div>
  );
}

function Gradient({ value, label, onChange }: { value: unknown; label: string; onChange: Change }) {
  const t = useT();
  const { disabled, color } = useForm();
  const stops = Array.isArray(value) ? (value as [number, string][]) : [];
  const css = stops.length > 1 ? `linear-gradient(90deg, ${stops.map(([at, hex]) => `${hex} ${at * 100}%`).join(", ")})` : (stops[0]?.[1] ?? "transparent");
  return (
    <div className="vfx-gradient">
      <span className="vfx-gradient-bar" style={{ background: css }} aria-hidden="true" />
      {stops.map(([at, hex], i) => (
        <div key={i} className="vfx-gradient-stop">
          <ColorInput label={t("{name} 第 {index} 个颜色", { name: label, index: String(i + 1) })} value={hex} disabled={disabled}
            onChange={(next) => onChange(stops.map((s, j) => (j === i ? [s[0], next] : s)))} />
          <Num label={t("颜色位置")} unit="%" min={i ? tidy(stops[i - 1][0] * 100 + 0.5) : 0} max={i < stops.length - 1 ? tidy(stops[i + 1][0] * 100 - 0.5) : 100}
            value={tidy(at * 100)} onChange={(v) => isNumber(v) && onChange(stops.map((s, j) => (j === i ? [tidy(v / 100), s[1]] : s)))} />
          <button type="button" className="ibtn cmp" disabled={disabled || stops.length < 2} aria-label={t("删除这个颜色")} title={t("删除这个颜色")}
            onClick={() => onChange(stops.filter((_, j) => j !== i))}><X className="i" /></button>
        </div>
      ))}
      <button type="button" className="btn btn-quiet has-icon" disabled={disabled || stops.length >= 8}
        onClick={() => {
          const last = stops[stops.length - 1];
          if (!last) return onChange([[0, color]]);
          const time = last[0] < 1 ? 1 : (last[0] + (stops[stops.length - 2]?.[0] ?? 0)) / 2;
          onChange([...stops, [tidy(time), last[1]] as [number, string]].sort((a, b) => a[0] - b[0]));
        }}><Plus className="i" />{t("加一个颜色")}</button>
    </div>
  );
}

/** The picker reports every step while it is open; the colour is handed on when it closes. */
export function ColorInput({ value, label, disabled, onChange }: { value: string; label: string; disabled?: boolean; onChange: (hex: string) => void }) {
  const ref = useRef<HTMLInputElement>(null);
  const latest = useRef(onChange);
  latest.current = onChange;
  useEffect(() => {
    const input = ref.current!;
    const done = () => latest.current(input.value);
    input.addEventListener("change", done);
    return () => input.removeEventListener("change", done);
  }, []);
  useEffect(() => {
    if (ref.current) ref.current.value = value;
  }, [value]);
  return <input ref={ref} type="color" className="vfx-color" aria-label={label} title={label} defaultValue={value} disabled={disabled} />;
}

function PointRows({ value, spec, label, onChange }: { value: unknown; spec: Extract<VfxField, { type: "points" }>; label: string; onChange: Change }) {
  const t = useT();
  const { disabled } = useForm();
  const points = Array.isArray(value) ? (value as unknown[]) : [];
  return (
    <div className="vfx-points">
      {points.map((point, i) => (
        <div key={i} className="vfx-point">
          <Vec label={`${label} ${i + 1}`} size={spec.size} axes min={spec.min} max={spec.max} value={point}
            onChange={(next) => onChange(points.map((p, j) => (j === i ? next : p)))} />
          <button type="button" className="ibtn cmp" disabled={disabled || points.length <= spec.least} aria-label={t("删除这个点")} title={t("删除这个点")}
            onClick={() => onChange(points.filter((_, j) => j !== i))}><X className="i" /></button>
        </div>
      ))}
      <button type="button" className="btn btn-quiet has-icon" disabled={disabled || points.length >= spec.most}
        onClick={() => onChange([...points, structuredClone(points[points.length - 1]) ?? Array(spec.size).fill(null)])}><Plus className="i" />{t("加一个点")}</button>
    </div>
  );
}

const isStructure = (spec: VfxField) => spec.type === "group" || spec.type === "variant" || spec.type === "rows";

function Block({ title, extra, children, wrong, open = false }: { title: ReactNode; extra?: ReactNode; children?: ReactNode; wrong?: boolean; open?: boolean }) {
  const [shown, setShown] = useState(open || !!wrong);
  const id = useId();
  useEffect(() => {
    if (wrong) setShown(true);
  }, [wrong]);
  return (
    <div className={"vfx-block" + (wrong ? " is-invalid" : "")}>
      <div className="vfx-block-head">
        <button type="button" className="section-toggle" aria-expanded={shown} aria-controls={id} disabled={!children} onClick={() => setShown(!shown)}>
          <ChevronDown className="i disc" aria-hidden="true" style={shown && children ? undefined : { transform: "rotate(-90deg)" }} />
          <span>{title}</span>
        </button>
        {extra}
      </div>
      {shown && children && <div id={id} className="vfx-block-body">{children}</div>}
    </div>
  );
}

/** `owner` names the structure for the labels (`look.mask.disc`), `path` is the place in the design. */
function Field({ name, spec, value, onChange, owner, path }: { name: string; spec: VfxField; value: unknown; onChange: Change; owner: string; path: string }) {
  const t = useT();
  const { format, graph, phase, layerId, wrong, disabled } = useForm();
  const label = fieldLabel(owner, name);
  const bad = [...wrong].some((p) => p === path || p.startsWith(path + ".") || p.startsWith(path + "["));
  const unit = unitLabel("unit" in spec ? spec.unit : undefined);
  const remove = spec.optional && value !== undefined && spec.type !== "marker" && (
    <button type="button" className="ibtn cmp" disabled={disabled} aria-label={t("去掉「{name}」", { name: label })} title={t("去掉「{name}」", { name: label })}
      onClick={() => onChange(undefined)}><X className="i" /></button>
  );
  const row = (control: ReactNode, extra?: ReactNode, wide = false) => wide ? (
    <div className="vfx-wide">
      <div className="vfx-wide-head"><span className="k">{label}</span>{extra}{remove}</div>
      {control}
    </div>
  ) : <Prop label={label}>{control}{extra}{remove}</Prop>;
  const list = (options: { value: string; label: string }[], none?: string) => row(
    <Select className={bad ? "is-invalid" : ""} label={label} disabled={disabled} value={typeof value === "string" ? value : ""}
      options={[...(none !== undefined ? [{ value: "", label: none }] : typeof value === "string" ? [] : [{ value: "", label: t("请选择") }]), ...options]}
      onChange={(next) => onChange(next || (none !== undefined ? null : undefined))} />);

  switch (spec.type) {
    case "number":
    case "integer":
      return row(<Num label={label} min={spec.min} max={spec.max} whole={spec.type === "integer"} unit={unit} value={value} onChange={onChange} wrong={bad} />);
    case "vector":
      return row(<Vec label={label} size={spec.size} min={spec.min} max={spec.max} unit={unit} value={value} onChange={onChange} wrong={bad} />, undefined, spec.size > 2);
    case "range": {
      const pair = Array.isArray(value) ? value : null;
      return row(pair
        ? <Vec label={label} size={2} min={spec.min} max={spec.max} unit={unit} value={pair} onChange={onChange} wrong={bad} />
        : <Num label={label} min={spec.min} max={spec.max} unit={unit} value={value} onChange={onChange} wrong={bad} />,
        <button type="button" className={"btn btn-quiet vfx-mini" + (pair ? " is-on" : "")} aria-pressed={!!pair} disabled={disabled || (!pair && !isNumber(value))}
          title={pair ? t("改为固定值") : t("改为在两个值之间随机")} onClick={() => onChange(pair ? pair[0] : [value, value])}>{t("随机", { _: "range" })}</button>);
    }
    case "curve": {
      const keys = Array.isArray(value) ? (value as Key[]) : null;
      return row(keys
        ? <CurveKeys label={label} keys={keys} min={spec.min} max={spec.max} unit={unit} onChange={onChange} />
        : <Num label={label} min={spec.min} max={spec.max} unit={unit} value={value} onChange={onChange} wrong={bad} />,
        (keys || isNumber(value)) && <Toggle on={!!keys} label={keys ? t("改为固定值") : t("改为随时间变化")} onClick={() => onChange(keys ? keys[0][1] : [[0, value], [1, value]])} />,
        !!keys);
    }
    case "track": {
      const keyed = Array.isArray(value) && (spec.size === 1 || Array.isArray(value[0]));
      const ready = keyed || (spec.size === 1 ? isNumber(value) : Array.isArray(value) && value.every(isNumber));
      return row(keyed
        ? <TrackKeys label={label} spec={spec} keys={value as TrackKey[]} onChange={onChange} />
        : spec.size === 1
          ? <Num label={label} min={spec.min} max={spec.max} unit={unit} value={value} onChange={onChange} wrong={bad} />
          : <Vec label={label} size={spec.size} min={spec.min} max={spec.max} value={value} onChange={onChange} wrong={bad} />,
        ready && <Toggle on={keyed} label={keyed ? t("改为固定值") : t("改为随时间变化")}
          onClick={() => onChange(keyed ? (value as TrackKey[])[0][1] : [[0, value], [1, structuredClone(value)]])} />,
        keyed || spec.size > 1);
    }
    case "flag":
      return row(typeof value === "boolean"
        ? <CheckRow checked={value} disabled={disabled} onChange={onChange}>{value ? t("开") : t("关")}</CheckRow>
        : <Select className="is-invalid" label={label} value="" disabled={disabled} onChange={(next) => next && onChange(next === "on")}
          options={[{ value: "", label: t("请选择") }, { value: "on", label: t("开") }, { value: "off", label: t("关") }]} />);
    case "choice":
      return list(spec.options.map((o) => ({ value: o, label: optionLabel(name, o) })));
    case "color":
      return row(<ColorInput label={label} value={String(value)} disabled={disabled} onChange={onChange} />);
    case "gradient":
      return row(<Gradient label={label} value={value} onChange={onChange} />, undefined, true);
    case "text":
      return row(<TextInput label={label} value={typeof value === "string" ? value : ""} most={spec.most} onChange={onChange} wrong={bad} />);
    case "phase":
      return list(graph.design.phases.map((p) => ({ value: p.id, label: p.id })));
    case "marker":
      return list(Object.entries(graph.design.markers).filter(([, m]) => m.phase === phase).map(([id]) => ({ value: id, label: id })), t("阶段开头"));
    case "layer":
      return list(graph.layers.filter((l) => l.phase === phase && l.id !== layerId).map((l) => ({ value: l.id, label: l.name })));
    case "held": {
      // Names of places in their order; the first empty choice ends the list.
      const names = Array.isArray(value) ? (value as string[]) : [];
      const known = Object.keys(graph.design.points ?? {});
      return row(
        <div className="vfx-held">
          {Array.from({ length: Math.min(spec.most, names.length + 1) }, (_, i) => (
            <Select key={i} className={bad ? "is-invalid" : ""} label={`${label} ${i + 1}`} disabled={disabled} value={names[i] ?? ""}
              options={[{ value: "", label: i ? t("无") : t("请选择") }, ...known.filter((k) => k === names[i] || !names.includes(k)).map((k) => ({ value: k, label: k }))]}
              onChange={(next) => onChange(next ? names.map((n, j) => (j === i ? next : n)).concat(i === names.length ? [next] : []) : names.slice(0, i))} />
          ))}
        </div>, undefined, true);
    }
    case "texture":
      return list(Object.keys(graph.textures ?? {}).map((id) => ({ value: id, label: id })));
    case "gas":
      return list(format.gases.map((id) => ({ value: id, label: id })));
    case "points":
      return <Block title={label} wrong={bad} extra={remove}><PointRows label={label} spec={spec} value={value} onChange={onChange} /></Block>;
    case "group":
      return (
        <Block title={label} wrong={bad} extra={remove} open={name === "look"}>
          <Fields fields={spec.fields} value={value} onChange={onChange} owner={`${owner}.${name}`} path={path} />
        </Block>
      );
    case "rows": {
      const items = Array.isArray(value) ? (value as Record<string, unknown>[]) : [];
      return (
        <Block title={label} wrong={bad} extra={remove}>
          {items.map((item, i) => (
            <Block key={i} title={`#${i + 1}`} open={items.length === 1} wrong={[...wrong].some((p) => p.startsWith(`${path}[${i}]`))} extra={
              <button type="button" className="ibtn cmp" disabled={disabled || items.length < 2} aria-label={t("删除这一项")} title={t("删除这一项")}
                onClick={() => onChange(items.filter((_, j) => j !== i))}><X className="i" /></button>}>
              <Fields fields={spec.fields} value={item} owner={`${owner}.${name}`} path={`${path}[${i}]`}
                onChange={(next) => onChange(items.map((x, j) => (j === i ? next : x)))} />
            </Block>
          ))}
          <button type="button" className="btn btn-quiet has-icon" disabled={disabled || items.length >= spec.most}
            onClick={() => onChange([...items, structuredClone(items[items.length - 1]) ?? {}])}><Plus className="i" />{t("加一项")}</button>
        </Block>
      );
    }
    case "variant": {
      const held = (value ?? {}) as Record<string, unknown>;
      const picked = typeof held.type === "string" ? spec.options[held.type] : undefined;
      return (
        <Block title={label} wrong={bad} extra={<>
          <Select className={"vfx-variant" + (bad && !picked ? " is-invalid" : "")} label={label} disabled={disabled} value={picked ? String(held.type) : ""}
            options={[...(picked ? [] : [{ value: "", label: t("请选择") }]), ...Object.keys(spec.options).map((o) => ({ value: o, label: optionLabel(name, o) }))]}
            onChange={(next) => {
              // What both have in common stays; the rest is for the user to fill in.
              const kept = Object.entries(spec.options[next] ?? {}).filter(([key, field]) => key in held && picked?.[key]?.type === field.type);
              onChange({ type: next, ...Object.fromEntries(kept.map(([key]) => [key, held[key]])) });
            }} />
          {remove}</>}>
          {picked && Object.keys(picked).length > 0 &&
            <Fields fields={picked} value={held} onChange={onChange} owner={`${owner}.${name}.${held.type}`} path={path} />}
        </Block>
      );
    }
  }
}

export function TextInput({ value, label, most, onChange, wrong, placeholder }: {
  value: string; label: string; most: number; onChange: (value: string) => void; wrong?: boolean; placeholder?: string;
}) {
  const { disabled } = useForm();
  const [text, setText] = useState<string | null>(null);
  return (
    <span className={"input fill" + (wrong ? " is-invalid" : "")}>
      <input aria-label={label} maxLength={most} disabled={disabled} value={text ?? value} placeholder={placeholder}
        onChange={(e) => setText(e.target.value)}
        onBlur={() => {
          if (text !== null && text !== value) onChange(text);
          setText(null);
        }}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.currentTarget.blur();
        }} />
    </span>
  );
}

/** Every field of a structure: plain values first, then its parts, then what can still be added. */
export function Fields({ fields, value, onChange, owner, path }: { fields: VfxFields; value: unknown; onChange: Change; owner: string; path: string }) {
  const t = useT();
  const { disabled } = useForm();
  const held = (value ?? {}) as Record<string, unknown>;
  const put = (name: string, next: unknown) => {
    const { [name]: _old, ...rest } = held;
    onChange(next === undefined ? rest : { ...held, [name]: next });
  };
  const here = Object.entries(fields).filter(([name, spec]) => !spec.optional || spec.type === "marker" || name in held);
  const absent = Object.entries(fields).filter(([name, spec]) => spec.optional && spec.type !== "marker" && !(name in held));
  const show = ([name, spec]: [string, VfxField]) => (
    <Field key={name} name={name} spec={spec} value={held[name]} onChange={(next) => put(name, next)} owner={owner} path={`${path}.${name}`} />
  );
  return (
    <>
      {here.filter(([, spec]) => !isStructure(spec)).map(show)}
      {here.filter(([, spec]) => isStructure(spec)).map(show)}
      {absent.length > 0 && !disabled && (
        <Select className="vfx-add" label={t("添加属性")} display={<><Plus className="i" />{t("添加属性")}</>} value=""
          options={[{ value: "", label: t("添加属性") }, ...absent.map(([name]) => ({ value: name, label: fieldLabel(owner, name) }))]}
          onChange={(name) => name && put(name, isStructure(fields[name]) ? (fields[name].type === "rows" ? [] : {}) : null)} />
      )}
    </>
  );
}
