import { Fragment, lazy, Suspense, useEffect, useState } from "react";
import { Box, Download, File, Table } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { messageOf } from "../useProduction";
import { loadWorkflowFile } from "./api";
import { DaemonImage, runFileUrl, useDaemonImageState } from "./ui";
import type { OutputFile } from "./types";

const ModelViewer = lazy(() => import("../ModelViewer"));

/** Hands a file of a run to the person, under its name. */
export async function saveRunFile(runId: string, src: string, name: string): Promise<void> {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([await loadWorkflowFile(runFileUrl(runId, src)!)]));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

/** The bytes of a file of a run. */
export function useRunFile(runId: string, src: string | null): { bytes: ArrayBuffer | null; error: string } {
  const [found, setFound] = useState<{ bytes: ArrayBuffer | null; error: string }>({ bytes: null, error: "" });
  useEffect(() => {
    let alive = true;
    setFound({ bytes: null, error: "" });
    if (src) loadWorkflowFile(runFileUrl(runId, src)!).then((bytes) => { if (alive) setFound({ bytes, error: "" }); }, (err) => { if (alive) setFound({ bytes: null, error: messageOf(err) }); });
    return () => { alive = false; };
  }, [runId, src]);
  return found;
}

/** A sound or a video of the run, to be played in place. */
export function Playable({ runId, file }: { runId: string; file: OutputFile }) {
  const t = useT();
  const { url, failed } = useDaemonImageState(runFileUrl(runId, file.src));
  return (
    <figure className="wf-out-play" title={file.key}>
      {failed ? <span role="alert" className="bad">{t("这个文件读不出来")}</span>
        : !url ? <span className="dim">{t("读取中…")}</span>
        : file.kind === "sound" ? <audio controls src={url} aria-label={file.name} /> : <video controls src={url} aria-label={file.name} />}
      <figcaption title={file.name}>{file.name}</figcaption>
    </figure>
  );
}

/** The viewer of the model workshop takes this format alone. */
const VIEWED = /\.glb$/i;

/** A model of the run, to be turned around once it is asked for. */
function ModelShown({ runId, file }: { runId: string; file: OutputFile }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const { bytes, error } = useRunFile(runId, open ? file.src : null);
  const [broken, setBroken] = useState("");
  return (
    <figure className="wf-out-play wf-out-model" title={file.key}>
      {!open ? <button type="button" className="btn btn-secondary has-icon" onClick={() => setOpen(true)}><Box className="i" />{t("查看模型")}</button>
        : error || broken ? <span role="alert" className="bad">{t("这个文件读不出来")}{" "}{error || broken}</span>
        : <div className="wf-out-view"><Suspense fallback={<span className="dim">{t("读取中…")}</span>}>
          <ModelViewer bytes={bytes} hideOverlayControls hidePartToolbar partSelectEnabled={false} clickPickEnabled={false} onError={setBroken} />
        </Suspense></div>}
      <figcaption title={file.name}>{file.name}</figcaption>
    </figure>
  );
}

/** The cells of a table file: commas or tabs between them, by its ending; a quoted cell may hold both and new lines. */
export function cellsOf(text: string, tabs: boolean): string[][] {
  const rows: string[][] = [[""]], between = tabs ? "\t" : ",";
  let quoted = false;
  for (let i = 0; i < text.length; i += 1) {
    const sign = text[i], row = rows[rows.length - 1];
    if (quoted) {
      if (sign !== '"') row[row.length - 1] += sign;
      else if (text[i + 1] === '"') { row[row.length - 1] += '"'; i += 1; }
      else quoted = false;
    } else if (sign === '"' && row[row.length - 1] === "") quoted = true;
    else if (sign === between) row.push("");
    else if (sign === "\n") rows.push([""]);
    else if (sign !== "\r") row[row.length - 1] += sign;
  }
  return rows.filter((row) => row.length > 1 || row[0] !== "");
}

/** Rows a table shows at first: the browser lays all of them out at once. */
const ROWS = 200;

function TableShown({ runId, file }: { runId: string; file: OutputFile }) {
  const t = useT();
  const { bytes, error } = useRunFile(runId, file.src);
  const [all, setAll] = useState(false);
  if (error) return <figure className="wf-out-play"><span role="alert" className="bad">{t("这个文件读不出来")}{" "}{error}</span><figcaption title={file.name}>{file.name}</figcaption></figure>;
  if (!bytes) return <span className="dim">{t("读取中…")}</span>;
  const [head = [], ...rows] = cellsOf(new TextDecoder().decode(bytes), /\.tsv$/i.test(file.name));
  return (
    <figure className="wf-out-play" title={file.key}>
      <div className="wf-table"><table>
        <thead><tr>{head.map((cell, i) => <th key={i} scope="col">{cell}</th>)}</tr></thead>
        <tbody>{(all ? rows : rows.slice(0, ROWS)).map((row, n) => <tr key={n}>{row.map((cell, i) => <td key={i}>{cell}</td>)}</tr>)}</tbody>
      </table></div>
      {!all && rows.length > ROWS && <button type="button" className="btn btn-quiet" onClick={() => setAll(true)}>{t("显示全部 {n} 行", { n: rows.length })}</button>}
      <figcaption title={file.name}>{file.name}</figcaption>
    </figure>
  );
}

/** A file that has nothing to look at here: its name, and the way to save it. */
export function NamedFile({ runId, file }: { runId: string; file: OutputFile }) {
  const t = useT();
  const [error, setError] = useState("");
  const Icon = file.kind === "model" ? Box : file.kind === "table" ? Table : File;
  if (!file.src) return <span className="tag outline" title={file.key}><Icon className="i xs" />{file.name}</span>;
  const say = t("保存 {name}", { name: file.name });
  return (
    <>
      <button type="button" className="tag outline wf-out-file" title={say} aria-label={say} onClick={() => { setError(""); saveRunFile(runId, file.src!, file.name).catch((err) => setError(messageOf(err))); }}>
        <Icon className="i xs" />{file.name}<Download className="i xs" /></button>
      {error && <span role="alert" className="wf-field-said">{error}</span>}
    </>
  );
}

/** Whether a file is shown as what it is; else only its name stands there. */
export const isShown = (file: OutputFile): boolean =>
  !!file.src && (file.kind === "picture" || file.kind === "sound" || file.kind === "video" || file.kind === "table" || (file.kind === "model" && VIEWED.test(file.name)));

/** A file of a run as what it says it is. */
export function FileShown({ runId, file, onZoom }: { runId: string; file: OutputFile; onZoom?: () => void }) {
  const t = useT();
  if (!isShown(file)) return <NamedFile runId={runId} file={file} />;
  if (file.kind === "picture") {
    const picture = <DaemonImage src={runFileUrl(runId, file.src)} alt={file.name} />;
    return onZoom ? <button type="button" className="wf-shown-pic" aria-label={t("放大 {name}", { name: file.name })} onClick={onZoom}>{picture}</button> : <span className="wf-shown-pic">{picture}</span>;
  }
  if (file.kind === "model") return <ModelShown runId={runId} file={file} />;
  if (file.kind === "table") return <TableShown runId={runId} file={file} />;
  return <Playable runId={runId} file={file} />;
}

type Rec = Record<string, unknown>;
const isRecord = (value: unknown): value is Rec => typeof value === "object" && value !== null && !Array.isArray(value);
const KINDS: readonly string[] = ["picture", "model", "sound", "video", "table", "file"] satisfies OutputFile["kind"][];
/** `{"type": "sound", "path": "…"}`, the way a step says what a file is. */
export function fileOf(value: unknown): OutputFile | null {
  if (!isRecord(value) || typeof value.path !== "string" || typeof value.type !== "string" || !KINDS.includes(value.type)) return null;
  return { src: value.path || null, name: value.path.split(/[\\/]/).pop() || value.type, kind: value.type as OutputFile["kind"], key: "" };
}
const isPlain = (value: unknown) => value === null || typeof value !== "object";

/**
 * A value of a step, laid out by its shape: a text as text, a list of entries (what was found, what is to change) as a
 * table with their fields, a record field by field. A file is shown as what it is, or with `named` only by its name,
 * where the files stand above already.
 */
export function ValueShown({ runId, value, named, onZoom }: { runId: string; value: unknown; named?: boolean; onZoom?: (file: OutputFile) => void }) {
  const t = useT();
  const inner = (one: unknown) => <ValueShown runId={runId} value={one} named={named} onZoom={onZoom} />;
  const file = fileOf(value);
  if (file) return named ? <span>{file.name}</span> : <FileShown runId={runId} file={file} onZoom={onZoom && (() => onZoom(file))} />;
  if (value === null || value === undefined || value === "") return <span className="dim">{t("空")}</span>;
  if (typeof value === "boolean") return <span>{value ? t("是") : t("否")}</span>;
  if (typeof value === "number") return <span className="num">{formatNumber(value, { maximumFractionDigits: 6, useGrouping: false })}</span>;
  if (typeof value === "string") return <p className="wf-text">{value}</p>;
  if (Array.isArray(value)) {
    if (!value.length) return <span className="dim">{t("空")}</span>;
    if (value.every((one) => isRecord(one) && !fileOf(one))) {
      const columns = [...new Set((value as Rec[]).flatMap((one) => Object.keys(one)))];
      return (
        <div className="wf-table"><table>
          <thead><tr>{columns.map((name) => <th key={name} scope="col">{name}</th>)}</tr></thead>
          <tbody>{(value as Rec[]).map((one, n) => <tr key={n}>{columns.map((name) => <td key={name}>{name in one ? inner(one[name]) : null}</td>)}</tr>)}</tbody>
        </table></div>
      );
    }
    return <ul className={"wf-list" + (value.every(isPlain) ? "" : " is-things")}>{value.map((one, n) => <li key={n}>{inner(one)}</li>)}</ul>;
  }
  return <dl className="wf-record">{Object.entries(value as Rec).map(([name, one]) => <Fragment key={name}><dt>{name}</dt><dd>{inner(one)}</dd></Fragment>)}</dl>;
}
