import { useState } from "react";
import { ChevronsLeftRight } from "lucide-react";
import { useT } from "../i18n";
import ImageCompare from "../shell/ImageCompare";
import { Select } from "../shell/Plate";
import { DaemonImage, Modal, runFileUrl } from "../workflow/ui";
import "./inspection.css";

type Slot = { node: number; slot: number | null; normalScale: number | null; emission: number[]; strength: number;
  maps: Record<string, { image: number; space: string; size: number[]; pxPerM: number | null }> };
type Part = { instances: (string | number)[]; triangles: number; slots: Slot[] };
type Measure = { iou: number | null; boundaryPx: number | null; missingPx: number; extraPx: number;
  meanNormalDeg?: number; meanColorShift?: number; emissionShift?: number; roughnessShift?: number; metallicShift?: number };
type View = { images: Record<string, string>; master?: Measure; previous?: Measure };
type Lens = { basis: number[][]; centre: number[]; span: number };
type Cameras = Record<string, Lens>;
type Evidence = {
  number?: number; error?: string; sha256: string; triangles: number; texels: number; bytes: number;
  parts: Record<string, Part>; views: Record<string, View>; restorable?: string[];
  cameras?: Cameras;
  issues?: { componentId: string; what: string; from: string }[]; missingReview?: string[]; score?: number; missing: string[];
  outline?: Measure & { box: Measure; difference: string; placements: Record<string, Measure> };
};
type Restore = (version: number, componentId: string) => void;
const delta = (a?: number, b?: number) => a == null || b == null ? "" : " (" + (a > b ? "+" : "") + (a - b).toLocaleString() + ")";
const iou = (m: Measure) => "IoU " + (m.iou == null ? "—" : (100 * m.iou).toFixed(1) + "%") + " · ↔ " + (m.boundaryPx ?? "—") + " px · −" + m.missingPx + " / +" + m.extraPx + " px";

function sameLens(a?: Lens, b?: Lens) {
  return a && b && a.span === b.span && JSON.stringify([a.basis, a.centre]) === JSON.stringify([b.basis, b.centre]);
}

function Stage({ title, entry, view, channel, runId, before, restore, sliding }: {
  title: string; entry: Evidence; view: string; channel: string; runId: string; before?: Evidence; restore?: Restore; sliding: boolean;
}) {
  const t = useT();
  if (entry.error) return <div role="alert">{title} · {entry.error}</div>;
  const angle = entry.views[view];
  const images = angle?.images;
  const image = channel === "outline" ? entry.outline?.difference : images?.[channel];
  const ref = channel === "previous" ? angle?.previous : angle?.master;
  return <article>
    <h3>{title} {entry.score != null && " · " + entry.score + "/10"}</h3>
    {!sliding && (image ? <DaemonImage src={runFileUrl(runId, image)} alt={title} /> : <p>{t("待验证")}</p>)}
    <strong>{t("三角面")} {entry.triangles.toLocaleString()}{delta(entry.triangles, before?.triangles)}</strong>
    <p>{entry.bytes.toLocaleString()} B{delta(entry.bytes, before?.bytes)} · {entry.texels.toLocaleString()} texels{delta(entry.texels, before?.texels)}</p>
    {entry.outline && <p>{t("粗模")} · {iou(entry.outline.box)}<br />GLB · {iou(entry.outline)}</p>}
    {ref && <p>{channel === "previous" ? t("与上一步对比") : t("与母版对比")} · {iou(ref)}<br />
      {t("法线")} {ref.meanNormalDeg ?? "—"}° · Δ RGB {ref.meanColorShift ?? "—"} · Δ {t("自发光")} {ref.emissionShift ?? "—"}
      {ref.roughnessShift != null && <><br />Δ {t("粗糙度")} {ref.roughnessShift} · Δ {t("金属度")} {ref.metallicShift ?? "—"}</>}
    </p>}
    {[...entry.missing, ...entry.missingReview ?? []].map((id, i) => <p className="wf-audit bad" key={i}>− {id}</p>)}
    {Object.entries(entry.parts).map(([id, part]) => <div className="geo-part" key={id}>
      <div className="geo-row"><strong>{id} ×{part.instances.length} · {part.triangles.toLocaleString()}{delta(part.triangles, before?.parts?.[id]?.triangles)}</strong>
        {restore && entry.number && entry.restorable?.includes(id) &&
          <button className="btn btn-secondary" type="button" onClick={() => restore(entry.number!, id)}>{t("恢复")}</button>}
      </div>
      {entry.issues?.filter(issue => issue.componentId === id).map((issue, i) => <p key={i}>{issue.from} · {issue.what}</p>)}
      {part.instances.map(key => entry.outline?.placements[key] && <small key={key}>{key} · {iou(entry.outline.placements[key])}</small>)}
      <details><summary>{t("材质与贴图")} ×{part.slots.length}{delta(part.slots.length, before?.parts?.[id]?.slots.length)}</summary>
        {part.slots.map((slot, i) => <div key={i}>#{slot.node} · {t("材质")} {slot.slot ?? "—"} · {t("法线")} ×{slot.normalScale ?? "—"} · Emissive [{slot.emission.join(", ")}] ×{slot.strength}
          {Object.entries(slot.maps).map(([role, map]) => <small key={role}>{role} #{map.image} · {map.size.join("×")} {map.space} · {map.pxPerM ?? "—"} px/m</small>)}
        </div>)}
      </details>
    </div>)}
  </article>;
}

export default function ModelInspection({ target, runId, onRestore }: {
  target: Record<string, unknown>; runId: string; onRestore?: Restore;
}) {
  const t = useT();
  const [open, show] = useState(false);
  const versions = (target.versions as Evidence[] | undefined) ?? [];
  const inspection = target.inspection as { cameras?: Cameras; stages: Record<string, Evidence> } | undefined;
  const rows = [...versions.map((v, i) => ({ id: "v" + (i + 1), data: v, cameras: v.cameras })),
    ...Object.entries(inspection?.stages ?? {}).map(([id, data]) => ({ id, data, cameras: inspection?.cameras }))];
  const [left, setLeft] = useState("");
  const [right, setRight] = useState("");
  const [view, setView] = useState("threeQuarter");
  const [channel, setChannel] = useState("neutral");
  const [slide, setSlide] = useState(false);
  if (!rows.length) return null;
  const b = rows.find(r => r.id === right) ?? rows[rows.length - 1];
  const a = rows.find(r => r.id === left) ?? rows[rows.length - 2];
  const title = t("版本对比");
  const choices = rows.map(r => ({ value: r.id, label: r.id + (r.data.sha256 && target.selectedSha256 === r.data.sha256 ? " ✓" : "") }));
  const angles = [
    ["threeQuarter", t("斜视")], ["front", t("正面")], ["back", t("背面")], ["left", t("左侧")], ["right", t("右侧")], ["top", t("俯视")],
  ].filter(([value]) => rows.some(r => r.data.views?.[value]));
  const channels = [
    ["neutral", t("明暗")], ["clay", t("白模")], ["base", t("颜色")], ["normal", t("法线")],
    ["roughness", t("粗糙度")], ["metallic", t("金属度")], ["emission", t("自发光")],
    ["outline", t("概念图轮廓差异")], ["master", t("与母版对比")], ["previous", t("与上一步对比")],
  ].filter(([value]) => rows.some(r => value === "outline" ? r.data.outline : Object.values(r.data.views ?? {}).some(v => v.images[value])));
  const leftImage = runFileUrl(runId, a?.data.views?.[view]?.images[channel]);
  const rightImage = runFileUrl(runId, b.data.views?.[view]?.images[channel]);
  // A saved difference uses its own baseline. A concept outline uses the drawing camera.
  const matched = a && b.id !== a.id && channel !== "master" && channel !== "previous" && channel !== "outline" &&
    sameLens(a.cameras?.[view], b.cameras?.[view]) && leftImage && rightImage;
  const sliding = slide && !!matched;
  return <>
    <button className="btn btn-secondary" type="button" onClick={() => show(true)}>{title}</button>
    {open && <Modal label={title} wide onClose={() => show(false)}>
      <section className="geo-report geo-modal">
        <div className="geo-row">
          {a && <Select label="A" options={choices} value={a.id} onChange={setLeft} />}
          <Select label="B" options={choices} value={b.id} onChange={setRight} />
          {!!angles.length && <Select label={t("视图")} value={view} onChange={setView} disabled={channel === "outline"}
            options={angles.map(([value, label]) => ({ value, label }))} />}
          {!!channels.length && <Select label={t("材质")} value={channel} onChange={setChannel}
            options={channels.map(([value, label]) => ({ value, label }))} />}
          {a && <button className="btn btn-secondary has-icon" type="button" aria-pressed={sliding} disabled={!matched}
            title={!matched ? t("两版需要同一机位和同一通道的图才能滑动对比") : undefined} onClick={() => setSlide(!slide)}>
            <ChevronsLeftRight className="i" />{t("滑动对比")}
          </button>}
          {"engineVerified" in target && <span>{t("引擎验证")} · {target.engineVerified == null ? t("待验证") : target.engineVerified ? t("通过") : t("未通过")}</span>}
        </div>
        {sliding && leftImage && rightImage && <ImageCompare left={leftImage} right={rightImage} a={a.id} b={b.id} />}
        <div className="geo-grid">
          {[a, b].map((row, i) => row && <Stage key={i} title={row.id} entry={row.data} before={i && a ? a.data : undefined}
            view={view} channel={channel} runId={runId} sliding={sliding} restore={row.data.number !== versions.length ? onRestore : undefined} />)}
        </div>
      </section>
    </Modal>}
  </>;
}
