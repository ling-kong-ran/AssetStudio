import { useEffect, useMemo, useState } from "react";
import { Box, ChevronLeft, ChevronRight, File, Images, LayoutGrid, Table } from "lucide-react";
import { useT } from "../i18n";
import { workflowApi } from "./api";
import { DaemonImage, Modal, runFileUrl, useDaemonImageState } from "./ui";
import type { NodeOutput, NodeOutputItem, OutputFile } from "./types";

function scoreLabel(result: NonNullable<NodeOutputItem["evaluation"]>) {
  return `${result.technical}/30`;
}

interface Shot { src: string; name: string; title: string; node: string }

/** What the given steps produced; read again whenever `stamp` changes (a step finished once more). */
export function useNodeOutputs(runId: string, nodes: string[], stamp: string) {
  const [data, setData] = useState<Record<string, NodeOutput> | null>(null);
  const [error, setError] = useState<string | null>(null);
  const key = nodes.join(",");
  useEffect(() => {
    let alive = true;
    setError(null);
    workflowApi.outputs(runId, key.split(",").filter(Boolean))
      .then((d) => { if (alive) setData(d); })
      .catch((e) => { if (alive) setError(e instanceof Error ? e.message : String(e)); });
    return () => { alive = false; };
  }, [runId, key, stamp]);
  return { data, error, loading: data === null && error === null };
}

function shotsOf(outputs: NodeOutput[]): Shot[] {
  return outputs.flatMap((o) => o.items.flatMap((it) => it.files
    .filter((f) => f.kind === "picture" && f.src)
    .map((f) => ({ src: f.src!, name: f.name, title: it.title, node: o.label }))));
}

/** A row of the step's pictures under the flow chart's node card, and a way into all of them. */
export function OutputStrip({ runId, nodeId, label, stamp }: { runId: string; nodeId: string; label: string; stamp: string }) {
  const t = useT();
  const { data, error, loading } = useNodeOutputs(runId, [nodeId], stamp);
  const [open, setOpen] = useState<number | null>(null);
  const out = data?.[nodeId];
  const shots = useMemo(() => (out ? shotsOf([out]) : []), [out]);
  const count = (...kinds: OutputFile["kind"][]) => out ? out.items.reduce((n, it) => n + it.files.filter((f) => kinds.includes(f.kind)).length, 0) : 0;
  const counted = [
    shots.length && t("{n} 张图", { n: String(shots.length) }),
    count("model") && t("{n} 个模型", { n: String(count("model")) }),
    count("sound") && t("{n} 段声音", { n: String(count("sound")) }),
    count("video") && t("{n} 段视频", { n: String(count("video")) }),
    count("table", "file") && t("{n} 个文件", { n: String(count("table", "file")) }),
  ].filter(Boolean);
  return (
    <div className="wf-outs" aria-label={t("{name}的产出", { name: label })}>
      <span className="k">{t("产出")}</span>
      {loading ? <span className="dim">{t("读取中…")}</span>
        : error ? <span className="bad">{error}</span>
        : !out || out.items.length === 0 ? <span className="dim">{t("这一步还没有产出")}</span>
        : (
          <>
            {out.items[0]?.evaluation && <span className={"num " + (out.items[0].evaluation.passed ? "" : "bad")}>{scoreLabel(out.items[0].evaluation)}</span>}
            <div className="wf-outs-strip">
              {shots.slice(0, 8).map((s, i) => (
                <button key={s.src + i} type="button" className="wf-outs-thumb" title={`${s.title} · ${s.name}`} aria-label={t("放大 {name}", { name: `${s.title} · ${s.name}` })} onClick={() => setOpen(i)}>
                  <DaemonImage src={runFileUrl(runId, s.src)} alt="" />
                </button>
              ))}
            </div>
            <span className="dim num">
              {counted.length > 0 ? counted.join(" · ") : t("{n} 份数据", { n: String(out.items.length) })}
            </span>
            <button type="button" className="btn btn-quiet has-icon" onClick={() => setOpen(-1)}><LayoutGrid className="i" />{t("查看全部产出")}</button>
          </>
        )}
      {open !== null && out && <OutputGallery runId={runId} outputs={[out]} title={t("{name}的产出", { name: label })} start={open >= 0 ? open : null} onClose={() => setOpen(null)} />}
    </div>
  );
}

/** Opens the gallery for the steps of a stage (from the stepper's stage card). */
export function StageOutputs({ runId, nodes, title, stamp, onClose }: { runId: string; nodes: string[]; title: string; stamp: string; onClose: () => void }) {
  const t = useT();
  const { data, error } = useNodeOutputs(runId, nodes, stamp);
  if (!data) {
    return (
      <Modal label={title} onClose={onClose} wide>
        <p className="wf-outs-empty">{error ?? t("读取中…")}</p>
      </Modal>
    );
  }
  return <OutputGallery runId={runId} outputs={nodes.map((n) => data[n]).filter(Boolean)} title={title} start={null} onClose={onClose} />;
}

/** A sound or a video of the run, to be played in place. */
function Playable({ runId, file }: { runId: string; file: OutputFile }) {
  const t = useT();
  const { url, failed } = useDaemonImageState(runFileUrl(runId, file.src));
  return (
    <figure className="wf-out-play" title={file.key}>
      {failed ? <span role="alert" className="bad">{t("这个文件读不出来")}</span>
        : !url ? <span className="dim">{t("读取中…")}</span>
        : file.kind === "sound" ? <audio controls src={url} aria-label={file.name} /> : <video controls src={url} aria-label={file.name} />}
      <figcaption>{file.name}</figcaption>
    </figure>
  );
}

const NAMED = { model: Box, table: Table, file: File, sound: File, video: File, picture: File };

function ItemCard({ runId, item, shots, onZoom }: { runId: string; item: NodeOutputItem; shots: Shot[]; onZoom: (i: number) => void }) {
  const t = useT();
  const pics = item.files.filter((f) => f.kind === "picture" && f.src);
  const played = item.files.filter((f) => (f.kind === "sound" || f.kind === "video") && f.src);
  const named = item.files.filter((f) => !pics.includes(f) && !played.includes(f));
  const hasValues = Object.keys(item.values).length > 0;
  return (
    <article className="wf-out-item">
      <header className="wf-out-head">
        <span className="wf-card-name" title={item.title}>{item.title}</span>
        {item.times > 1 && <span className="tag">{t("做了 {n} 次", { n: String(item.times) })}</span>}
      </header>
      {item.evaluation && (
        <div className="wf-evaluation">
          <strong className={item.evaluation.passed ? "" : "bad"}>
            {t("第 {n} 轮", { n: item.evaluation.round })} · {scoreLabel(item.evaluation)}
          </strong>
          <ul className="wf-scores">{item.evaluation.axes.map(axis =>
            <li key={axis.name} title={axis.evidence}>{axis.name} <b className="num">{axis.score}/{axis.max ?? 10}</b></li>
          )}</ul>
          {item.evaluation.revision && <p>{item.evaluation.revision}</p>}
          <details>
            <summary>{t("评审依据")}</summary>
            {item.evaluation.axes.map(axis =>
              <p key={axis.name}><b>{axis.name}</b> {axis.evidence}</p>
            )}
          </details>
        </div>
      )}
      {pics.length > 0 && (
        <div className="wf-out-pics">
          {pics.map((f) => {
            const i = shots.findIndex((s) => s.src === f.src && s.title === item.title);
            return (
              <button key={f.src! + f.key} type="button" className="wf-out-pic" title={f.key} aria-label={t("放大 {name}", { name: `${item.title} · ${f.name}` })} onClick={() => onZoom(i)}>
                <DaemonImage src={runFileUrl(runId, f.src)} alt="" />
                <span className="wf-out-cap">{f.name}</span>
              </button>
            );
          })}
        </div>
      )}
      {played.map((f) => <Playable key={f.src! + f.key} runId={runId} file={f} />)}
      {named.length > 0 && (
        <div className="wf-out-files">{named.map((f) => { const Icon = NAMED[f.kind]; return <span key={f.key + f.name} className="tag outline" title={f.key}><Icon className="i xs" />{f.name}</span>; })}</div>
      )}
      {hasValues && (
        <details className="wf-out-data">
          <summary>{t("数据")}</summary>
          <pre>{JSON.stringify(item.values, null, 2)}</pre>
        </details>
      )}
      {item.files.length === 0 && !hasValues && <p className="wf-outs-empty">{t("这一步没有改动数据")}</p>}
    </article>
  );
}

/**
 * Everything the steps produced, part by part: pictures (click to look closer, arrows or ←/→ to go through all of
 * them), sounds and videos to play, other files by name, and the rest of the output as data.
 */
export function OutputGallery({ runId, outputs, title, start, onClose }: { runId: string; outputs: NodeOutput[]; title: string; start: number | null; onClose: () => void }) {
  const t = useT();
  const shots = useMemo(() => shotsOf(outputs), [outputs]);
  const [zoom, setZoom] = useState<number | null>(start);
  const at = zoom !== null && shots[zoom] ? zoom : null;
  useEffect(() => {
    if (at === null) return;
    const key = (e: KeyboardEvent) => {
      if (e.key === "ArrowRight") setZoom((z) => (z === null ? z : (z + 1) % shots.length));
      else if (e.key === "ArrowLeft") setZoom((z) => (z === null ? z : (z - 1 + shots.length) % shots.length));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [at, shots.length]);
  const total = outputs.reduce((n, o) => n + o.items.length, 0);
  return (
    <Modal label={title} onClose={onClose} wide>
      {at !== null ? (
        <div className="wf-out-zoom">
          <div className="wf-out-zoombar">
            <button type="button" className="btn btn-quiet has-icon" onClick={() => setZoom(null)}><Images className="i" />{t("全部")}</button>
            <span className="trunc">{shots[at].title} · {shots[at].name}</span>
            <span className="spacer" />
            <span className="num dim">{at + 1}/{shots.length}</span>
            <button type="button" className="ibtn" aria-label={t("上一张")} title={t("上一张")} onClick={() => setZoom((at - 1 + shots.length) % shots.length)}><ChevronLeft className="i" /></button>
            <button type="button" className="ibtn" aria-label={t("下一张")} title={t("下一张")} onClick={() => setZoom((at + 1) % shots.length)}><ChevronRight className="i" /></button>
          </div>
          <figure><DaemonImage src={runFileUrl(runId, shots[at].src)} alt={`${shots[at].title} · ${shots[at].name}`} /></figure>
        </div>
      ) : total === 0 ? (
        <p className="wf-outs-empty">{t("这一步还没有产出")}</p>
      ) : (
        <div className="wf-out-body">
          {outputs.filter((o) => o.items.length > 0).map((o) => (
            <section key={o.nodeId} className="wf-out-node" aria-label={o.label}>
              {outputs.length > 1 && <h3>{o.label}</h3>}
              <div className="wf-out-items">
                {o.items.map((it) => <ItemCard key={it.runId + ":" + it.at} runId={runId} item={it} shots={shots} onZoom={setZoom} />)}
              </div>
            </section>
          ))}
        </div>
      )}
    </Modal>
  );
}
