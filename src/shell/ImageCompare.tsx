import { useCallback, useEffect, useRef, useState, type ReactElement } from "react";
import { ChevronsLeftRight, Move, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { useT } from "../i18n";
import { useDaemonImageState } from "../workflow/ui";
import "./imageCompare.css";

type Pair = { left: string; right: string | ReactElement; a: string; b: string; alignable?: boolean | "linked" };
type Side = "left" | "right";
type View = { x: number; y: number; scale: number };

const original = { x: 0, y: 0, scale: 1 };
const full = { left: original, right: original };
const zoomStep = 2 ** 0.25;

function transform(view: View) {
  return `translate(${view.x * 100}%, ${view.y * 100}%) scale(${view.scale})`;
}

/** Offsets are fractions of the frame, relative to its centre. Keep the point under the cursor fixed. */
function zoom(view: View, ratio: number, x = 0, y = 0): View {
  const scale = view.scale * ratio;
  const next = { x: x + (view.x - x) * ratio, y: y + (view.y - y) * ratio, scale };
  return scale > 0 && Object.values(next).every(Number.isFinite) ? next : view;
}

/** Alignment is local to one pair of pictures. Calibrated comparisons can keep the original registration. */
export default function ImageCompare(props: Pair) {
  const key = props.alignable && JSON.stringify([props.alignable, props.left,
    typeof props.right === "string" ? props.right : props.right.key]);
  return <Comparison key={key || undefined} {...props} />;
}

function Comparison({ left, right, a, b, alignable }: Pair) {
  const t = useT();
  const first = useDaemonImageState(left);
  const second = useDaemonImageState(typeof right === "string" ? right : undefined);
  const [at, setAt] = useState(50);
  const [aspect, setAspect] = useState(1);
  const [broken, setBroken] = useState<string>();
  const [views, setViews] = useState(full);
  const [side, setSide] = useState<Side>("right");
  const [aligning, setAligning] = useState(false);
  const surface = useRef<HTMLDivElement>(null);
  const drag = useRef<{ id: number; x: number; y: number; view: View } | null>(null);
  const linked = alignable === "linked";
  const adjust = useCallback((change: (v: View) => View) => setViews(pair => {
    const next = change(pair[side]);
    return linked ? { left: next, right: next } : { ...pair, [side]: next };
  }), [linked, side]);

  useEffect(() => {
    const box = surface.current;
    if (!aligning || !box) return;
    const wheel = (event: WheelEvent) => {
      if (event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      if (drag.current) return;
      const r = box.getBoundingClientRect();
      const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? r.height : 1;
      const ratio = zoomStep ** (-event.deltaY * unit / 100);
      const x = (event.clientX - r.left) / r.width - .5, y = (event.clientY - r.top) / r.height - .5;
      adjust(v => zoom(v, ratio, x, y));
    };
    box.addEventListener("wheel", wheel, { passive: false });
    return () => { box.removeEventListener("wheel", wheel); drag.current = null; };
  }, [aligning, adjust]);

  if (first.failed || second.failed || (broken && (first.url === broken || second.url === broken))) {
    return <p role="alert">{t("图像读取失败")}</p>;
  }
  if (!first.url || (typeof right === "string" && !second.url)) return <p>{t("读取中…")}</p>;
  const changed = views !== full;
  const wipe = { clipPath: `inset(0 ${100 - at}% 0 0)` };
  const reference = <img src={first.url} alt={a} style={alignable ? { transform: transform(views.left) } : wipe}
    onError={e => setBroken(e.currentTarget.src)}
    onLoad={({ currentTarget: img }) => setAspect(img.naturalWidth / img.naturalHeight)} />;
  const picture = <div className="image-compare" style={{ aspectRatio: aspect, maxWidth: `calc(var(--compare-height, 56vh) * ${aspect})` }}>
    {typeof right === "string"
      ? <img src={second.url!} alt={b} style={{ transform: transform(views.right) }} onError={e => setBroken(e.currentTarget.src)} />
      : <div className="image-compare-live" style={{ transform: transform(views.right) }}>{right}</div>}
    {alignable ? <div className="image-compare-plane" style={aligning && !linked ? { opacity: .5 } : wipe}>{reference}</div> : reference}
    <span>{a}</span><span>{b}</span>
    {aligning ? <div className="image-compare-drag" role="group" tabIndex={0} ref={surface}
      aria-label={t("拖动移位，滚轮缩放")} title={t("拖动移位，滚轮缩放")}
      onPointerDown={e => {
        if (e.button !== 0 || drag.current) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY, view: views[side] };
      }}
      onPointerMove={e => {
        const start = drag.current;
        if (!start || start.id !== e.pointerId) return;
        const rect = e.currentTarget.getBoundingClientRect();
        const x = start.view.x + (e.clientX - start.x) / rect.width;
        const y = start.view.y + (e.clientY - start.y) / rect.height;
        adjust(() => ({ ...start.view, x, y }));
      }}
      onLostPointerCapture={e => { if (drag.current?.id === e.pointerId) drag.current = null; }}
      onKeyDown={e => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        const step = e.shiftKey ? 10 : 1;
        const x = e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0;
        const y = e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0;
        const by = e.key === "+" || e.key === "=" ? zoomStep : e.key === "-" ? 1 / zoomStep : 0;
        if (!x && !y && !by) return;
        e.preventDefault();
        e.stopPropagation();
        const rect = e.currentTarget.getBoundingClientRect();
        adjust(v => by ? zoom(v, by) : { ...v, x: v.x + x / rect.width, y: v.y + y / rect.height });
      }} /> : <>
      <i style={{ left: at + "%" }}><ChevronsLeftRight className="i" aria-hidden="true" /></i>
      <input type="range" min="0" max="100" value={at} onChange={e => setAt(e.currentTarget.valueAsNumber)}
        aria-label={t("滑动对比")} aria-valuetext={`${a} ${at}% · ${b} ${100 - at}%`} />
    </>}
  </div>;
  if (!alignable) return picture;
  return <div className="image-compare-work">
    <div className="image-compare-area">{picture}</div>
    <div className="image-compare-tools">
      <button type="button" className="btn btn-secondary has-icon" aria-pressed={aligning}
        onClick={() => setAligning(!aligning)} title={t("仅调整对照视图，不修改原图")}>
        {aligning ? <ChevronsLeftRight className="i" /> : <Move className="i" />}
        {aligning ? t("滑动对比") : linked ? t("同步缩放") : t("对齐画面")}
      </button>
      {aligning && <>
        {!linked && <div className="image-compare-switch">
          <button type="button" className="btn btn-quiet" title={a} aria-pressed={side === "left"} onClick={() => setSide("left")}>{t("左图")}</button>
          <button type="button" className="btn btn-quiet" title={b} aria-pressed={side === "right"} onClick={() => setSide("right")}>{t("右图")}</button>
        </div>}
        <div className="image-compare-zoom">
          <button type="button" className="ibtn" aria-label={t("缩小")} title={t("缩小")} onClick={() => adjust(v => zoom(v, 1 / zoomStep))}><ZoomOut className="i" /></button>
          <span>{Number((views[side].scale * 100).toFixed(1))}%</span>
          <button type="button" className="ibtn" aria-label={t("放大")} title={t("放大")} onClick={() => adjust(v => zoom(v, zoomStep))}><ZoomIn className="i" /></button>
        </div>
      </>}
      {(aligning || changed) && <button type="button" className="btn btn-quiet has-icon" disabled={!changed}
        onClick={() => setViews(full)}><RotateCcw className="i" />{t("还原对齐")}</button>}
      {aligning && <small>{t("拖动移位，滚轮缩放")}</small>}
    </div>
  </div>;
}
