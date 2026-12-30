import { useState, type PointerEvent } from "react";
import { useT } from "../i18n";
import NumField from "../shell/NumField";
import { Select } from "../shell/Plate";
import type { InterruptRequest } from "../workflow/types";
import { DaemonImage } from "../workflow/ui";
import "./inspection.css";

type Stroke = { include: boolean; radius: number; points: number[][] };
type Joint = { type?: string; parent?: string; axis?: string | number[]; range?: number[]; origin?: number[] };
type Measures = { iou: number | null; missingPx: number; extraPx: number; boundaryPx: number | null };
type Placement = {
  id: string; componentId: string; joint?: Joint; jointParent?: string; centerYUp: number[]; sizeYUp: number[];
  rotationYDeg?: number; rotationXDeg?: number; rotationZDeg?: number; gapsM?: Record<string, number>;
  window?: Measures; shift?: number; ratio?: number;
};
type Outline = {
  version: number; source: string; size: number[]; placements: Placement[];
  measurement?: { source: "concept"; region: [number, number, number, number] };
  limits?: { iou: number; shift: number; ratio: number; gapM?: number };
  pendingGeometry?: boolean;
  attempts: { id: string; camera: Record<string, number>; box: Measures; iou: number; version: number;
    geometry?: "drawings"; cameraFit?: "before" | "after"; placementFit?: boolean }[];
};
type Edit = { strokes?: Stroke[]; placement?: Partial<Placement>; joint?: Joint | null };
const axes = ["x", "y", "z"] as const;
const rotations = ["rotationXDeg", "rotationYDeg", "rotationZDeg"] as const;
const options = (keys: string[]) => keys.map(value => ({ label: value, value }));
const pct = (n?: number | null, min?: number) => {
  if (n == null) return "—";
  const value = (n * 100).toFixed(2);
  return (min != null && n < min && value === (min * 100).toFixed(2) ? "<" : "") + value + "%";
};

function Vector({ label, value, change, unit, count = 3 }: {
  label: string; value?: number[]; change: (v: number[]) => void; unit: string; count?: number;
}) {
  return <div className="geo-row">{label}{axes.slice(0, count).map((axis, i) => (
    <NumField key={axis} value={value?.[i]} label={label + " " + axis} axis={count === 3 ? axis : undefined}
      compact step={unit === "°" ? 1 : .001} digits={5} trim unit={unit} onChange={v => {
        const next = [...(value ?? [])];
        next[i] = v;
        change(next);
      }} />
  ))}</div>;
}

export default function OutlineReview({ request, values, onChange }: {
  request: InterruptRequest; values: Edit; onChange: (edit: Edit) => void;
}) {
  const t = useT();
  const data = request.data!.outline as Outline;
  const [include, setInclude] = useState(true);
  const [radius, setRadius] = useState(3);
  const [selection, select] = useState(values.placement?.id ?? "");
  const [w, h] = data.size;
  const strokes = values.strokes ?? [];
  const region = data.measurement?.region;
  const picture = (key: string) => request.items.find(i => i.id === key)?.imageUrl;
  const row = data.placements.find(p => p.id === selection);
  const point = (e: PointerEvent<SVGSVGElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return [(e.clientX - r.x) / r.width, (e.clientY - r.y) / r.height].map(v => Math.max(0, Math.min(1, v)));
  };
  const update = (patch: Partial<Placement>) => onChange({ ...values, placement: { id: selection, ...values.placement, ...patch } });
  const joint = "joint" in values ? values.joint : row?.joint;
  const setJoint = (patch: Joint | null) => onChange({ ...values, placement: { id: selection, ...values.placement }, joint: patch });
  const measure = (m: Measures) => <>IoU {pct(m.iou)} · ↔ {m.boundaryPx ?? "—"} px · −{m.missingPx} / +{m.extraPx} px</>;
  return <section className="geo-report">
    <div className="geo-row">
      <strong>{t("前景蒙版")} · {data.source} v{data.version} · {w}×{h}</strong>
      {[true, false].map(v => <button key={String(v)} type="button" className="btn btn-secondary" aria-pressed={include === v}
        onClick={() => setInclude(v)}>{v ? t("添加") : t("删除")}</button>)}
      <NumField value={radius} onChange={setRadius} compact min={0.1} max={100} digits={1} label={t("笔刷大小")} unit="%" />
      <button className="btn btn-quiet" type="button" disabled={!strokes.length}
        onClick={() => onChange({ ...values, strokes: strokes.slice(0, -1) })}>{t("撤销")}</button>
    </div>
    {region && <p>{strokes.length
      ? t("重新测量时使用涂改后的蒙版，框外的笔画也会生效。")
      : t("虚线框为自动测量范围。可在蒙版上涂改，再重新测量。")}</p>}
    <div className="geo-grid">
      <div className="geo-mask" style={{ aspectRatio: w + "/" + h }}>
        <DaemonImage src={picture("foreground")} alt={t("前景蒙版")} />
        <svg viewBox={"0 0 " + w + " " + h} onPointerDown={e => {
          if (!e.isPrimary || e.button !== 0) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          onChange({ ...values, strokes: [...strokes, { include, radius: radius / 100, points: [point(e)] }] });
        }} onPointerMove={e => {
          if (!e.currentTarget.hasPointerCapture(e.pointerId) || !strokes.length) return;
          const last = strokes[strokes.length - 1];
          onChange({ ...values, strokes: [...strokes.slice(0, -1), { ...last, points: [...last.points, point(e)] }] });
        }}>
          {region && !strokes.length && <rect pointerEvents="none" x={region[0] * w} y={region[1] * h}
            width={(region[2] - region[0]) * w} height={(region[3] - region[1]) * h} fill="none"
            stroke="white" strokeWidth={2} strokeDasharray="6 4" vectorEffect="non-scaling-stroke"
            style={{ filter: "drop-shadow(0 0 1px black)" }} />}
          {strokes.map((s, i) => <polyline key={i} fill="none" opacity={.72} stroke={s.include ? "#28baf6" : "#fb6443"}
            strokeWidth={2 * s.radius * Math.min(w, h)} strokeLinecap="round" strokeLinejoin="round"
            points={[s.points[0], ...s.points].map(([x, y]) => x * w + "," + y * h).join(" ")} />)}
        </svg>
      </div>
      <DaemonImage src={picture("overlay") ?? request.data?.referenceUrl as string} alt={t("参考图")} />
    </div>
    <div>{t("蓝色为漏覆盖，红色为多覆盖，黄色箭头指向参考位置。")}</div>
    <div className="geo-grid">{data.attempts.map((a, i) => <div key={a.id}>
      <DaemonImage src={picture(a.id)} alt={t("轮廓")} />
      <b>#{i + 1} · v{a.version} · {a.geometry === "drawings" ? t("四视图轮廓") : t("长方体轮廓")}
        {a.cameraFit && <> · {a.placementFit
          ? (a.cameraFit === "before" ? t("镜头与摆放校准前") : t("镜头与摆放校准后"))
          : (a.cameraFit === "before" ? t("镜头校准前") : t("镜头校准后"))}</>}
        {" · "}IoU {pct(a.iou, data.limits?.iou)}{data.limits && <> / {pct(data.limits.iou)}</>}
      </b>
      <div>{measure(a.box)}</div>
      <div>Az {a.camera.azimuthDeg}° · El {a.camera.elevationDeg}° · FOV {a.camera.fovDeg}°</div>
    </div>)}</div>
    {data.pendingGeometry && <b>{t("整体轮廓达标，局部偏差待实模复核。")}</b>}
    {(request.data!.issues as string[]).map((message, i) =>
      <div key={i} className={data.pendingGeometry ? "wf-audit" : "wf-audit bad"}>{message}</div>)}
    {data.placements.length > 0 && <div className="geo-row">
      <Select label={t("部件")} value={selection} options={[{ label: t("部件"), value: "" }, ...options(data.placements.map(p => p.id))]}
        onChange={key => { select(key); onChange({ strokes }); }} />
      {row && <span>{row.componentId} · {row.window && measure(row.window)} · {t("偏移")} {pct(row.shift)} / {pct(data.limits?.shift)} · ×{row.ratio?.toFixed(3) ?? "—"} / {data.limits?.ratio}</span>}
    </div>}
    {row && <>
      {(["centerYUp", "sizeYUp"] as const).map(k => <Vector key={k} unit="m" label={k === "centerYUp" ? t("位置") : t("尺寸")}
        value={values.placement?.[k] ?? row[k]} change={v => update({ [k]: v })} />)}
      <Vector label={t("旋转")} unit="°" value={rotations.map(k => values.placement?.[k] ?? row[k] ?? 0)}
        change={v => update(Object.fromEntries(rotations.map((k, i) => [k, v[i]])))} />
      <div className="geo-row">
        {t("关节")} · {row.componentId}
        <Select label={t("关节")} value={joint?.type ?? ""} options={[{ value: "", label: "—" }, ...options(["hinge", "slide", "spin"])]}
          onChange={type => setJoint(type ? { type, parent: joint?.parent, axis: joint?.axis } : null)} />
        {joint && <>
          <Select label="parent" value={joint.parent ?? ""} options={[{ value: "", label: "parent" }, ...options([...new Set(data.placements.map(p => p.componentId))].filter(c => c !== row.componentId))]}
            onChange={parent => setJoint({ ...joint, parent })} />
          <Select label="jointParent" value={values.placement?.jointParent ?? row.jointParent ?? ""}
            options={[{ value: "", label: "jointParent" }, ...options(data.placements.filter(p => p.componentId !== row.componentId).map(p => p.id))]}
            onChange={jointParent => update({ jointParent })} />
          <Select label="axis" value={String(joint.axis ?? "")} options={[{ value: "", label: "axis" }, ...options(["X", "Y", "Z"])]}
            onChange={axis => setJoint({ ...joint, axis })} />
        </>}
      </div>
      {joint && ["hinge", "slide"].includes(joint.type!) && <Vector label="range" unit={joint.type === "slide" ? "m" : "°"}
        count={2} value={joint.range} change={range => setJoint({ ...joint, range })} />}
      {joint && ["hinge", "spin"].includes(joint.type!) && <Vector label="origin" unit="m" value={joint.origin}
        change={origin => setJoint({ ...joint, origin })} />}
      {Object.entries(row.gapsM ?? {}).map(([id, gap]) => <div key={id}>{row.id} → {id} · {gap} / {data.limits?.gapM} m</div>)}
    </>}
  </section>;
}
