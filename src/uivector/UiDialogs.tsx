import { useEffect, useMemo, useRef, useState } from "react";
import { Check, Copy, Download, X } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { Prop } from "../shell/Plate";
import type { UiExport } from "./model";

export type RenameState =
  | { kind: "project"; id: string; name: string; gameTag: string }
  | { kind: "artboard"; id: string; name: string };

/** Rename a kit (name + game tag) or an artboard. */
export function RenameDialog({
  state,
  busy,
  onChange,
  onCancel,
  onCommit,
}: {
  state: RenameState;
  busy: boolean;
  onChange: (next: RenameState) => void;
  onCancel: () => void;
  onCommit: () => void;
}) {
  const t = useT();
  return (
    <div className="modal-layer uiv-modal" onClick={onCancel}>
      <div className="scrim" />
      <div className="dialog" role="dialog" aria-modal="true" aria-labelledby="uiv-rename-title" onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill">
            <div id="uiv-rename-title" className="d-title">{state.kind === "project" ? t("重命名 UI 套件 / 游戏标签") : t("重命名画板")}</div>
          </div>
          <button type="button" className="ibtn" aria-label={t("关闭")} onClick={onCancel}><X className="i" /></button>
        </div>
        <div className="d-body uiv-form">
          {state.kind === "project" && (
            <Prop label={t("游戏")}>
              <label className="input fill">
                <input aria-label={t("所属游戏标签")} value={state.gameTag} onChange={(e) => onChange({ ...state, gameTag: e.target.value })} />
              </label>
            </Prop>
          )}
          <Prop label={t("名称")}>
            <label className="input fill">
              <input aria-label={t("名称")} autoFocus value={state.name} onChange={(e) => onChange({ ...state, name: e.target.value })}
                onKeyDown={(e) => { if (e.key === "Enter") onCommit(); }} />
            </label>
          </Prop>
        </div>
        <div className="d-foot">
          <button type="button" className="btn btn-quiet" onClick={onCancel}>{t("取消")}</button>
          <button type="button" className="btn btn-primary has-icon" disabled={busy || !state.name.trim()} onClick={onCommit}>
            <Check className="i" />{t("保存")}
          </button>
        </div>
      </div>
    </div>
  );
}

/** An exported file: a picture as such, a text to read and copy, and the download. */
export function ExportDialog({ result, onClose, onError }: { result: UiExport; onClose: () => void; onError?: (msg: string) => void }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  // Take focus so Esc and Tab stay in the dialog (the workshop closes it on Esc).
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);
  const data = useMemo(() => Uint8Array.from(atob(result.contentBase64), (c) => c.charCodeAt(0)), [result]);
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const made = URL.createObjectURL(new Blob([data], { type: result.mime }));
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [data, result.mime]);
  const text = result.format === "png" ? null : new TextDecoder().decode(data);
  return (
    <div className="modal-layer uiv-modal" onClick={onClose}>
      <div className="scrim" />
      <div ref={box} tabIndex={-1} className="dialog uiv-export-dialog" role="dialog" aria-modal="true" aria-labelledby="uiv-export-title" onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill uiv-export-titles">
            <div className="uiv-export-title">
              <span id="uiv-export-title" className="d-title trunc" title={result.filename}>{result.filename}</span>
              <span className="tag">{result.format.toUpperCase()}</span>
              <span className="num dim">{formatNumber(result.bytes / 1024, { style: "unit", unit: "kilobyte", minimumFractionDigits: 1, maximumFractionDigits: 1 })}</span>
            </div>
            <div className="d-sub">{t("已保存到 {path}", { path: result.path })}</div>
            {result.notes.map((note) => <div key={note} className="d-sub">{note}</div>)}
          </div>
          <button type="button" className="ibtn" aria-label={t("关闭导出预览")} onClick={onClose}><X className="i" /></button>
        </div>
        {text === null ? <div className="uiv-export-picture"><img alt={result.filename} src={url} /></div> : <pre className="uiv-export-pre">{text}</pre>}
        <div className="d-foot">
          {text !== null && (
            <button
              type="button"
              className="btn btn-secondary has-icon"
              onClick={async () => {
                try {
                  await navigator.clipboard.writeText(text);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1600);
                } catch {
                  onError?.(t("无法写入剪贴板，请选择并复制下方代码"));
                }
              }}
            >
              {copied ? <Check className="i" /> : <Copy className="i" />}{copied ? t("已复制") : t("复制代码")}
            </button>
          )}
          <a className="btn btn-primary has-icon" href={url} download={result.filename}><Download className="i" />{t("下载文件")}</a>
        </div>
      </div>
    </div>
  );
}
