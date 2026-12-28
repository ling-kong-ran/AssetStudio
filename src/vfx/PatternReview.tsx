import { useEffect, useState } from "react";
import { Grid2X2, Loader2 } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { useT } from "../i18n";
import NumField from "../shell/NumField";
import { Modal } from "../workflow/ui";
import type { VfxGraph, VfxLayer } from "../vfx";

type Channel = "value" | "rgb" | "reveal" | "relief";
type Jump = {mean: number; peak: number};
type Pattern = {
  url: string;
  mask: string;
  columns: Channel[];
  size: [number, number];
  seams: Record<Channel, {u: Jump; v: Jump}>;
  paths: {index: number; overlaps: number; covered: number; url: string}[];
};

export default function PatternReview({graph, layer}: { graph: VfxGraph; layer: VfxLayer }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const mask = (layer.look as {mask?: {type?: string; grid?: number[]}} | undefined)?.mask;
  if (!mask || layer.visible === false) return null;
  const cells = mask.type === "image" && mask.grid ? mask.grid[0] * mask.grid[1] : 1;
  return <>
    <button type="button" className="btn btn-secondary has-icon" onClick={() => setOpen(true)}>
      <Grid2X2 className="i"/>{t("检查图案")}
    </button>
    {open && <Modal label={t("图案检查 · {layer}", {layer: layer.name})} onClose={() => setOpen(false)} wide>
      <Baked graph={graph} layer={layer.id} cells={cells} />
    </Modal>}
  </>;
}

function Baked({graph, layer, cells}: {graph: VfxGraph; layer: string; cells: number}) {
  const t = useT();
  const [cell, setCell] = useState(0);
  const [response, update] = useState<{graph: VfxGraph; cell: number; error?: string; data?: Pattern[]}>();
  const ready = response?.graph === graph && response.cell === cell ? response : undefined;
  useEffect(() => {
    const abort = new AbortController();
    apiJson<Pattern[]>("/production/vfx/patterns", {
      ...post({graph, patterns: [{layer, cell}]}), signal: abort.signal,
    }).then(data => {
      if (!abort.signal.aborted) update({graph, cell, data});
    }, e => {
      if (!abort.signal.aborted) update({graph, cell, error: e instanceof Error ? e.message : String(e)});
    });
    return () => abort.abort();
  }, [graph, layer, cell]);
  const label = {value: t("明暗与透明度"), rgb: t("颜色"), reveal: t("显现顺序"), relief: t("起伏与消蚀")};
  const jump = (j: Jump) => t("均值 {mean} · 最大 {peak}", {mean: j.mean.toFixed(4), peak: j.peak.toFixed(4)});
  return <section className="vfx-pattern-review">
    {cells > 1 && <div className="vfx-acts">
      {t("序列帧格号")}
      <NumField label={t("序列帧格号")} value={cell} onChange={setCell} min={0} max={cells - 1} digits={0} step={1} late />
      <span className="dim">0 – {cells - 1}</span>
    </div>}
    <p>{t("上排是单张图案，下排是四张平铺。数据表示两侧边缘像素的差值，范围为 0 到 1。")}</p>
    {!ready && <div role="status"><Loader2 className="i spin"/>{t("读取中…")}</div>}
    {ready?.error && <div role="alert" className="vfx-error">{ready.error}</div>}
    {ready?.data?.map(row => <figure key={row.mask}>
      <figcaption>{row.mask} · {row.size[0]} × {row.size[1]} px</figcaption>
      <div className="vfx-pattern-cols">{row.columns.map(key => <b key={key}>{label[key]}</b>)}</div>
      <img src={row.url} alt={t("单张与平铺对照")} />
      <div className="vfx-pattern-cols">{row.columns.map(key => <div key={key}>
        <div>U · {jump(row.seams[key].u)}</div>
        <div>V · {jump(row.seams[key].v)}</div>
      </div>)}</div>
      {!!row.paths?.length && <>
        <p>{t("下面是各步的路径范围。橙色表示多处路径经过同一像素。")}</p>
        <div className="vfx-pattern-paths">{row.paths.map(p => <div key={p.index}>
          <b>{t("第 {n} 步 · 重叠 {overlaps} / {covered} 像素", {n: p.index + 1, overlaps: p.overlaps, covered: p.covered})}</b>
          <img src={p.url} alt={t("第 {n} 步的路径范围", {n: p.index + 1})} />
        </div>)}</div>
      </>}
    </figure>)}
  </section>;
}
