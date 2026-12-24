import { createContext, useContext, useLayoutEffect, useState } from "react";
import { Crosshair, Link2, Plus, Trash2, Unlink2, Upload, X } from "lucide-react";
import { t, useT } from "../i18n";
import FormatFields, { Amount as Plain, Choice, ColorField, Swatch, Words, unitLabel, type EditorProps, type FieldForm, type FieldSpec } from "../shell/FormatFields";
import { Prop, Select, type SelectOption } from "../shell/Plate";
import { fieldLabel, optionLabel } from "./labels";
import type { UiAmount, UiDocument, UiFields as Specs, UiFormat, UiPaint } from "./model";
import { colorOf, numberOf, paintCss } from "./NodeView";
import { firstValue } from "./parts";

/** Forms for any part of an interface document, built from the tables it is checked with (`GET /ui/format`). */
export interface FieldContext {
  document: UiDocument;
  format: UiFormat;
  /** Controls the focus can go to from the place that is edited. */
  controls: SelectOption[];
  /** What the focus finds from there as things lie now, by the way it goes. */
  leads: () => Record<string, string>;
  /** Width and height the node has on the canvas now. */
  measured: (side: string) => number | undefined;
  picture: (id: string) => string | undefined;
  /** Pictures the document has already. */
  pictures: string[];
  onPicture: (file: File) => Promise<string | null>;
  /** Lets a person click a control on the canvas; null while there is nothing to click. */
  onPick: ((done: (target: string) => void) => void) | null;
}
const Context = createContext<FieldContext | null>(null);
export const FieldProvider = Context.Provider;
const useFields = () => useContext(Context)!;

const NONE = "";
const pick = (names: string[]): SelectOption[] => names.map((name) => ({ value: name, label: name }));

/** A number or one of the named numbers; `modes` are the words that may stand there instead. */
function Amount({ value, spec, label, name, modes = [], onChange }: { value?: UiAmount; spec: FieldSpec; label: string; name: string; modes?: SelectOption[]; onChange: (value: unknown) => void }) {
  const t = useT();
  const { document, measured } = useFields();
  const own = value === undefined || typeof value === "number";
  const options = [{ value: NONE, label: unitLabel(spec.unit) ?? t("数值") }, ...modes, ...pick(Object.keys(document.numbers).map((one) => `$${one}`))];
  return (
    <span className="uiv-pair">
      {own ? <Plain value={value as number | undefined} spec={{ ...spec, type: "number" }} label={label} bare={options.length > 1} onChange={onChange} />
        : <span className="uiv-val num">{value.startsWith("$") ? numberOf(document, value) : measured(name)}</span>}
      {options.length > 1 && (
        <Select label={t("{name}的单位", { name: label })} value={own ? NONE : value} options={options}
          onChange={(next) => onChange(next !== NONE ? next : typeof value === "string" && value.startsWith("$") ? numberOf(document, value) : measured(name))} />
      )}
    </span>
  );
}

const SIDES = () => [t("左"), t("上"), t("右"), t("下")];
const CORNERS = () => [t("左上"), t("右上"), t("右下"), t("左下")];
const GAPS = () => [t("列之间"), t("行之间")];

/** One amount for all, or one for each. */
const several = (names: () => string[]) => function Several({ value, spec, label, name, onChange }: EditorProps) {
  const t = useT();
  const each = Array.isArray(value), places = names();
  const words = each ? t("{name}用同一个值", { name: label }) : t("{name}分别设置", { name: label });
  return (
    <span className="uiv-several">
      {each ? (
        <span className="uiv-each">
          {(value as UiAmount[]).map((one, i) => (
            <label key={i} className="ff-axis"><span>{places[i]}</span>
              <Amount value={one} spec={spec} name={name} label={`${label} ${places[i]}`} onChange={(next) => next !== undefined && onChange(value.map((old: UiAmount, j: number) => (j === i ? next : old)))} />
            </label>
          ))}
        </span>
      ) : <Amount value={value} spec={spec} name={name} label={label} onChange={onChange} />}
      <button type="button" className={"ibtn cmp" + (each ? " is-on" : "")} aria-pressed={each} title={words} aria-label={words} disabled={value === undefined}
        onClick={() => onChange(each ? value[0] : Array<UiAmount>(places.length).fill(value))}>{each ? <Unlink2 className="i sm" /> : <Link2 className="i sm" />}</button>
    </span>
  );
};

/** A color of the table or one of its own. What is picked is a color of its own, no longer that of the table. `kinds` are
 * what can stand there instead of a color. */
export function Tone({ value, label, kinds = [], onKind, onChange }: { value?: string; label: string; kinds?: SelectOption[]; onKind?: (kind: string) => void; onChange: (value: unknown) => void }) {
  const t = useT();
  const { document } = useFields();
  const names = Object.keys(document.colors), own = !!value && !value.startsWith("$"), shown = value && colorOf(document, value);
  if (!names.length && !kinds.length) return <ColorField label={label} value={shown} alpha onChange={onChange} />;
  return (
    <span className={"uiv-tone" + (own ? " is-own" : "")}>
      <span className="uiv-pair">
        <Swatch label={label} value={shown} onChange={onChange} />
        <Select className="fill" label={t("{name}取自", { name: label })} value={own ? "#" : (value ?? NONE)} onChange={(next) => (kinds.some((kind) => kind.value === next) ? onKind!(next) : next !== NONE && onChange(next === "#" ? (shown ?? "#808080") : next))}
          options={[...(value ? [] : [{ value: NONE, label: t("请选择") }]), { value: "#", label: t("自定义") }, ...pick(names.map((name) => `$${name}`)), ...kinds]} />
      </span>
      {own && <ColorField plain label={label} value={shown} alpha onChange={onChange} />}
    </span>
  );
}

type Backdrop = UiPaint | { type: "picture"; asset: string };
const whole = (value: number) => Number(value.toFixed(3));

function Paint({ value, spec, label, form, said, name, owner, onChange }: EditorProps) {
  const t = useT();
  const { document, format } = useFields();
  const [asking, setAsking] = useState(false);
  const paint = value as Backdrop | undefined;
  const kind = asking ? "picture" : paint === undefined || typeof paint === "string" ? "color" : paint.type;
  const solid = typeof paint === "string" ? colorOf(document, paint) : paint && paint.type !== "picture" ? colorOf(document, paint.stops[0][1]) : undefined;
  const turn = (next: string) => {
    setAsking(next === "picture");
    if (next === "picture") return;
    if (next === "color") return onChange(solid ?? "#808080");
    const color = solid ?? "#808080";
    const stops = paint && typeof paint === "object" && paint.type !== "picture" ? paint.stops : [[0, color], [1, `${color.slice(0, 7)}00`]];
    onChange(next === "linear" ? { type: next, angle: 90, stops } : { type: next, stops });
  };
  const kinds = [{ value: "color", label: t("一种颜色") }, { value: "linear", label: t("线性渐变") }, { value: "radial", label: t("径向渐变") }, ...(spec.type === "backdrop" ? [{ value: "picture", label: t("图片") }] : [])];
  if (kind === "color") return <Tone value={paint as string | undefined} label={label} kinds={kinds.slice(1)} onKind={turn} onChange={onChange} />;
  return (
    <div className="ff-stack">
      <Select className="fill" label={t("{name}的种类", { name: label })} value={kind} options={kinds} onChange={turn} />
      {kind === "picture" && <Picture value={(paint as { asset?: string } | undefined)?.asset} spec={spec} owner={owner} name={name} label={label} form={form} said={said}
        onChange={(asset) => { setAsking(false); onChange({ type: "picture", asset }); }} />}
      {(kind === "linear" || kind === "radial") && <Gradient paint={paint as Exclude<UiPaint, string>} angle={format.gradient.angle} label={label} onChange={onChange} />}
    </div>
  );
}

function Gradient({ paint, angle, label, onChange }: { paint: Exclude<UiPaint, string>; angle: FieldSpec; label: string; onChange: (value: unknown) => void }) {
  const t = useT();
  const { document } = useFields();
  const { stops } = paint;
  const put = (next: [number, string][]) => onChange({ ...paint, stops: next });
  return (
    <>
      <span className="uiv-ramp" style={{ ["--ramp" as string]: paintCss(document, { type: "linear", angle: 0, stops }) }} />
      {paint.type === "linear" && <Prop label={fieldLabel("gradient", "angle")}><Plain value={paint.angle} spec={angle} label={`${label} ${fieldLabel("gradient", "angle")}`} onChange={(next) => onChange({ ...paint, angle: next })} /></Prop>}
      {stops.map(([at, color], i) => {
        const words = t("{name} 第 {n} 个色标", { name: label, n: String(i + 1) });
        return (
          <div key={i} className="uiv-stop">
            <Plain value={at} label={t("{name}的位置", { name: words })} spec={{ type: "number", unit: "shares", min: stops[i - 1]?.[0] ?? 0, max: stops[i + 1]?.[0] ?? 1 }}
              onChange={(next) => put(stops.map((stop, j) => (j === i ? [next, stop[1]] : stop)))} />
            <Tone value={color} label={words} onChange={(next) => put(stops.map((stop, j) => (j === i ? [stop[0], next as string] : stop)))} />
            <button type="button" className="ibtn cmp" disabled={stops.length <= 2} aria-label={t("去掉{name}", { name: words })} onClick={() => put(stops.filter((_, j) => j !== i))}><X className="i sm" /></button>
          </div>
        );
      })}
      <button type="button" className="btn btn-quiet has-icon ff-add" disabled={stops.length >= 8} onClick={() => {
        const [a, b] = stops.slice(-2);
        put([...stops.slice(0, -1), [whole((a[0] + b[0]) / 2), a[1]], b]);
      }}><Plus className="i sm" />{t("加一个色标")}</button>
    </>
  );
}

function Picture({ value, label, onChange }: EditorProps) {
  const t = useT();
  const { picture, pictures, onPicture } = useFields();
  const [busy, setBusy] = useState(false);
  return (
    <div className="ff-stack">
      {pictures.length > 0 && (
        <div className="uiv-pictures" role="radiogroup" aria-label={t("{name}：界面稿里已有的图片", { name: label })}>
          {pictures.map((id, i) => (
            <button key={id} type="button" role="radio" aria-checked={id === value} aria-label={t("图片 {n}", { n: String(i + 1) })} className={"uiv-picture" + (id === value ? " is-active" : "")}
              style={picture(id) ? { backgroundImage: `url("${picture(id)}")` } : undefined} onClick={() => onChange(id)} />
          ))}
        </div>
      )}
      <label className={"btn btn-secondary has-icon uiv-upload" + (busy ? " is-busy" : "")}>
        <Upload className="i sm" />{busy ? t("正在添加…") : t("添加图片文件")}
        <input type="file" aria-label={label} accept="image/png,image/jpeg,image/webp" disabled={busy} onChange={(e) => {
          const file = e.target.files?.[0];
          e.target.value = "";
          if (!file) return;
          setBusy(true);
          void onPicture(file).then((id) => id && onChange(id)).finally(() => setBusy(false));
        }} />
      </label>
    </div>
  );
}

function Icons({ value, label, onChange }: EditorProps) {
  const { format } = useFields();
  return (
    <div className="uiv-icons" role="radiogroup" aria-label={label}>
      {Object.entries(format.icons).map(([name, { view, paths }]) => (
        <button key={name} type="button" role="radio" aria-checked={value === name} title={name} aria-label={name} className={"uiv-icon" + (value === name ? " is-active" : "")}
          onClick={() => onChange(name)}>
          <svg viewBox={`0 0 ${view[0]} ${view[1]}`} aria-hidden="true">{paths.map((path, i) => <path key={i} d={path.d} />)}</svg>
        </button>
      ))}
    </div>
  );
}

const WAYS = ["width", "height"] as const;
function Limits({ value, spec, label, onChange }: EditorProps) {
  const t = useT();
  const { format } = useFields();
  return (
    <div className="ff-stack">
      {WAYS.map((side, i) => {
        const now = (value as (UiAmount | null)[] | undefined)?.[i] ?? undefined, words = `${label} ${fieldLabel("", side)}`;
        const put = (next: UiAmount | null) => {
          const both = [0, 1].map((j) => (j === i ? next : (value?.[j] ?? null)));
          onChange(both.some((one) => one !== null) ? both : undefined);
        };
        return (
          <span key={side} className="uiv-pair">
            <label className="ff-axis"><span>{fieldLabel("", side)}</span>
              <Amount value={now} spec={{ ...format.common[side], ...spec }} name={side} label={words} onChange={(next) => put((next as UiAmount | undefined) ?? null)} /></label>
            {now !== undefined && <button type="button" className="ibtn cmp" aria-label={t("去掉「{name}」", { name: words })} title={t("不限制")} onClick={() => put(null)}><X className="i sm" /></button>}
          </span>
        );
      })}
    </div>
  );
}

/** Other sizes of the screen. */
function Sizes({ value, label, onChange }: EditorProps) {
  const t = useT();
  const { format, measured } = useFields();
  const rows = (value as [number, number][] | undefined) ?? [];
  return (
    <div className="ff-stack">
      {rows.map((size, i) => (
        <div key={i} className="uiv-pair">
          {WAYS.map((side, j) => (
            <Plain key={side} bare value={size[j]} spec={format.artboard[side]} label={`${label} ${i + 1} ${fieldLabel("", side)}`}
              onChange={(next) => onChange(rows.map((row, k) => (k === i ? row.map((old, l) => (l === j ? next : old)) : row)))} />
          ))}
          <button type="button" className="ibtn cmp" aria-label={t("删除第 {n} 项", { n: String(i + 1) })} onClick={() => onChange(rows.length > 1 ? rows.filter((_, k) => k !== i) : undefined)}><Trash2 className="i sm" /></button>
        </div>
      ))}
      <button type="button" className="btn btn-quiet has-icon ff-add" disabled={rows.length >= 12} onClick={() => onChange([...rows, WAYS.map(measured)])}><Plus className="i sm" />{t("加一个尺寸")}</button>
    </div>
  );
}

/** A control, from a list or clicked on the canvas. `auto` is what happens without one. */
function Aim({ value, label, auto, onChange }: { value?: string; label: string; auto?: string; onChange: (value: unknown) => void }) {
  const t = useT();
  const { controls, onPick } = useFields();
  const words = t("在画布上点选{name}", { name: label });
  // One that is hidden or disabled now cannot be chosen, but it is still what is written there.
  const options = [...controls, ...(value && !controls.some((one) => one.value === value) ? [{ value, label: t("{id}（现在走不到）", { id: value }) }] : [])];
  return (
    <span className="uiv-pair">
      {auto === undefined ? <Choice value={value} label={label} options={options} onChange={onChange} />
        : <Select className={"fill" + (value ? "" : " is-auto")} label={label} value={value ?? NONE} options={[{ value: NONE, label: auto }, ...options]} onChange={(next) => onChange(next || undefined)} />}
      {onPick && <button type="button" className="ibtn cmp" title={words} aria-label={words} onClick={() => onPick(onChange)}><Crosshair className="i sm" /></button>}
    </span>
  );
}
const Target = ({ value, label, onChange }: EditorProps) => <Aim value={value} label={label} onChange={onChange} />;

/** Where keyboard and pad go from a control. Every way is there, with where it leads by itself. */
export function FocusFields({ ways, value = {}, said, onChange }: { ways: string[]; value?: Record<string, string>; said: Record<string, string>; onChange: (value: Record<string, string> | undefined) => void }) {
  const t = useT();
  const { leads } = useFields();
  const [found, setFound] = useState<Record<string, string>>({});
  // Measured after everything was laid out.
  useLayoutEffect(() => {
    const next = leads();
    setFound((cur) => (JSON.stringify(cur) === JSON.stringify(next) ? cur : next));
  });
  return (
    <>
      {ways.map((way) => (
        <div key={way} className={"prop" + (value[way] ? " is-changed" : "") + (said[`focus.${way}`] ? " is-refused" : "")} data-field={`focus.${way}`}>
          <span className="k">{fieldLabel("focus", way)}</span>
          <div className="v">
            <Aim value={value[way]} label={fieldLabel("focus", way)} auto={found[way] ? t("自动 · {name}", { name: found[way] }) : t("这边没有控件")} onChange={(target) => {
              const next = { ...value, [way]: target as string };
              if (!target) delete next[way];
              onChange(Object.keys(next).length ? next : undefined);
            }} />
          </div>
          {said[`focus.${way}`] && <p className="ff-said" role="alert">{said[`focus.${way}`]}</p>}
        </div>
      ))}
    </>
  );
}

const named = (table: "textStyles" | "fonts") => function Named({ value, label, onChange }: EditorProps) {
  return <Choice value={value} label={label} options={pick(Object.keys(useFields().document[table]))} onChange={onChange} />;
};

export const FORM: FieldForm = {
  label: fieldLabel,
  option: optionLabel,
  axes: (_owner, name) => (name === "view" ? [t("宽"), t("高")] : name === "move" ? [t("右"), t("下")] : name === "safe" ? SIDES() : name === "range" ? [t("从"), t("到")] : undefined),
  begin: firstValue,
  editors: {
    limits: Limits, picture: Picture, icon: Icons, paint: Paint, backdrop: Paint, sizes: Sizes, target: Target,
    code: (props) => <Words {...props} late />,
    id: (props) => <Words {...props} late />,
    path: (props) => <Words {...props} late spec={{ ...props.spec, type: "text", most: 100000 }} />,
    size: function Size(props) {
      const t = useT();
      return <Amount {...props} modes={[{ value: "fill", label: t("占满") }, { value: "hug", label: t("随内容") }]} />;
    },
    amount: Amount,
    sides: several(SIDES),
    corners: several(CORNERS),
    gaps: several(GAPS),
    tone: Tone,
    style: named("textStyles"),
    font: named("fonts"),
    component: function Component(props) { return <Choice {...props} options={useFields().document.components.map((part) => ({ value: part.id, label: part.name }))} />; },
  },
};
const WIDE = ["icon", "picture", "backdrop"];

/** Fields of a node, an artboard or a text style. `first`: what a field of this part begins with when it is added. */
export default function UiFields({ first, ...props }: Omit<Parameters<typeof FormatFields>[0], "form" | "wide" | "specs"> & { specs: Specs; first?: (name: string) => unknown }) {
  const form = first ? { ...FORM, begin: (owner: string, name: string, spec: FieldSpec) => (owner === props.owner ? first(name) : firstValue(owner, name, spec)) } : FORM;
  return <FormatFields {...props} form={form} wide={WIDE} />;
}
