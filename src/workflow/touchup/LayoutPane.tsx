import { useEffect, useRef, useState } from "react";
import { Maximize, ZoomIn, ZoomOut } from "lucide-react";
import { useT } from "../../i18n";
import type { PaintTarget } from "./paint";
import type { TouchUpViewer } from "./viewer";

interface View { z: number; x: number; y: number }

/** The flat picture of one material next to the model: the same texels, so a mark made on either side lands on both. */
export default function LayoutPane({ viewer, target, probe, painting, onMessage }: {
  viewer: TouchUpViewer;
  target: PaintTarget;
  probe: [number, number] | null;
  painting: boolean;
  onMessage: (text: string) => void;
}) {
  const t = useT();
  const box = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [view, setView] = useState<View>({ z: 1, x: 0, y: 0 });
  const viewRef = useRef(view);
  viewRef.current = view;
  const probeRef = useRef(probe);
  probeRef.current = probe;
  const outlines = useRef<Float32Array | null>(null);
  const drag = useRef<{ kind: "pan"; x: number; y: number } | { kind: "pen"; u: number; v: number } | null>(null);
  const hover = useRef<[number, number] | null>(null);
  const space = useRef(false);

  useEffect(() => { outlines.current = target.outlines(); }, [target]);

  // The picture is redrawn when the paint changes, not on a timer.
  useEffect(() => {
    let raf = 0, seen = -1, key = "";
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const c = canvas.current, b = box.current;
      if (!c || !b) return;
      const side = Math.max(60, Math.round(Math.min(b.clientWidth, b.clientHeight) - 24));
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const v = viewRef.current;
      const pr = probeRef.current, hv = hover.current;
      const now = `${side}|${v.z}|${v.x}|${v.y}|${pr?.join()}|${hv?.join()}|${painting}|${viewer.brush.size}`;
      if (target.version === seen && now === key) return;
      seen = target.version;
      key = now;
      if (c.width !== side * dpr) { c.width = c.height = side * dpr; c.style.width = c.style.height = `${side}px`; }
      const g = c.getContext("2d")!;
      g.setTransform(dpr, 0, 0, dpr, 0, 0);
      g.clearRect(0, 0, side, side);
      g.setTransform(dpr * v.z, 0, 0, dpr * v.z, dpr * v.x * side, dpr * v.y * side);
      g.imageSmoothingEnabled = v.z < 4;
      g.drawImage(target.display, 0, 0, side, side);
      const lines = outlines.current;
      if (lines) {
        g.strokeStyle = "rgba(255,255,255,.35)";
        g.lineWidth = 0.75 / v.z;
        g.beginPath();
        for (let i = 0; i < lines.length; i += 4) { g.moveTo(lines[i] * side, lines[i + 1] * side); g.lineTo(lines[i + 2] * side, lines[i + 3] * side); }
        g.stroke();
      }
      const ring = (u: number, vv: number, r: number, color: string) => { g.strokeStyle = color; g.lineWidth = 1.5 / v.z; g.beginPath(); g.arc(u * side, vv * side, r, 0, 7); g.stroke(); };
      for (const p of [pr, hv]) if (p) { ring(p[0], p[1], 6 / v.z, "#000"); ring(p[0], p[1], 4.5 / v.z, "#fff"); }
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [target, viewer, painting]);

  const toUv = (e: { clientX: number; clientY: number }): [number, number] => {
    const r = canvas.current!.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width - view.x) / view.z, ((e.clientY - r.top) / r.height - view.y) / view.z];
  };

  const clamp = (n: number, a: number, b: number) => Math.min(b, Math.max(a, n));
  const zoomTo = (z: number, cx = 0.5, cy = 0.5) => setView((v) => {
    const nz = clamp(z, 1, 16), k = nz / v.z;
    return { z: nz, x: clamp(cx - (cx - v.x) * k, 1 - nz, 0), y: clamp(cy - (cy - v.y) * k, 1 - nz, 0) };
  });

  useEffect(() => {
    const down = (e: KeyboardEvent) => { if (e.code === "Space" && box.current?.matches(":hover") && !(e.target as HTMLElement).closest?.("input:not([type=range]),textarea")) { e.preventDefault(); space.current = true; } };
    const up = (e: KeyboardEvent) => { if (e.code === "Space") space.current = false; };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => { window.removeEventListener("keydown", down); window.removeEventListener("keyup", up); };
  }, []);

  /** Dabs between two map positions, close enough that the stroke has no gaps. */
  const along = (from: [number, number], to: [number, number]) => {
    const r = (viewer.brush.size * viewer.diag) / 2;
    const probe0 = target.atUv(to[0], to[1]);
    const px = Math.max(1, (probe0 ? probe0.uvPerMetre * r * target.width : 8) * 0.3);
    const n = Math.max(1, Math.ceil(Math.hypot((to[0] - from[0]) * target.width, (to[1] - from[1]) * target.height) / px));
    const out = [];
    for (let i = 1; i <= n; i++) {
      const p = target.atUv(from[0] + ((to[0] - from[0]) * i) / n, from[1] + ((to[1] - from[1]) * i) / n);
      if (p) out.push(p);
    }
    return out;
  };

  const onDown = (e: React.PointerEvent) => {
    const el = canvas.current!;
    if (e.button === 1 || e.button === 2 || space.current || !painting) {
      drag.current = { kind: "pan", x: e.clientX, y: e.clientY };
      el.setPointerCapture(e.pointerId);
      return;
    }
    const [u, v] = toUv(e);
    const here = target.atUv(u, v);
    if (viewer.pen === "drop" || (viewer.pen === "brush" && e.altKey)) {
      const c = target.colorAt(u, v);
      if (c) viewer.pickColor(c);
      return;
    }
    if (!here) { onMessage(t("这里没有模型的表面，不能画。")); return; }
    if (viewer.pen === "clone" && (e.altKey || !viewer.cloneSource)) { viewer.setCloneSource(target.material, [u, v]); return; }
    if (viewer.beginStroke(target, [here])) {
      drag.current = { kind: "pen", u, v };
      el.setPointerCapture(e.pointerId);
    }
  };

  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (d?.kind === "pan") {
      const r = canvas.current!.getBoundingClientRect();
      setView((v) => ({ ...v, x: clamp(v.x + (e.clientX - d.x) / r.width, 1 - v.z, 0), y: clamp(v.y + (e.clientY - d.y) / r.height, 1 - v.z, 0) }));
      d.x = e.clientX;
      d.y = e.clientY;
      return;
    }
    const uv = toUv(e);
    hover.current = painting ? uv : null;
    if (d?.kind === "pen") {
      viewer.addDabs(along([d.u, d.v], uv));
      d.u = uv[0];
      d.v = uv[1];
    }
  };

  const onUp = () => {
    const d = drag.current;
    drag.current = null;
    if (d?.kind === "pen") viewer.endStroke();
  };

  const onWheel = (e: React.WheelEvent) => {
    const r = canvas.current!.getBoundingClientRect();
    zoomTo(view.z * Math.exp(-e.deltaY * 0.002), clamp((e.clientX - r.left) / r.width, 0, 1), clamp((e.clientY - r.top) / r.height, 0, 1));
  };

  return (
    <div className="tu-uv" ref={box} onWheel={onWheel} onContextMenu={(e) => e.preventDefault()}>
      <canvas ref={canvas} className="tu-flat" aria-label={t("贴图平铺图，在这里画和在模型上画是同一张")} data-testid="tu-layout"
        onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp} onPointerLeave={() => { hover.current = null; }} />
      <div className="tu-zoom">
        <button type="button" className="ibtn" title={t("缩小")} aria-label={t("缩小")} onClick={() => zoomTo(view.z / 1.5)}><ZoomOut className="i" /></button>
        <span className="num">{Math.round(view.z * 100)}%</span>
        <button type="button" className="ibtn" title={t("放大")} aria-label={t("放大")} onClick={() => zoomTo(view.z * 1.5)}><ZoomIn className="i" /></button>
        <button type="button" className="ibtn" title={t("看全图")} aria-label={t("看全图")} onClick={() => zoomTo(1)}><Maximize className="i" /></button>
      </div>
    </div>
  );
}
