import { useEffect, useRef, useState } from "react";
import { Check, Copy, Download, X } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { Prop } from "../shell/Plate";
import { downloadExport, type ExportResult } from "./model";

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
          <button type="button" className="btn btn-primary has-icon" disabled={busy} onClick={onCommit}>
            <Check className="i" />{t("保存")}
          </button>
        </div>
      </div>
    </div>
  );
}

/** Code preview of an export or delivery, with copy and download. */
export function ExportDialog({ result, onClose, onError }: { result: ExportResult; onClose: () => void; onError?: (msg: string) => void }) {
  const t = useT();
  const [copied, setCopied] = useState(false);
  // Take focus so Esc and Tab stay in the dialog (the workshop closes it on Esc).
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => box.current?.focus(), []);
  return (
    <div className="modal-layer uiv-modal" onClick={onClose}>
      <div className="scrim" />
      <div ref={box} tabIndex={-1} className="dialog uiv-export-dialog" role="dialog" aria-modal="true" aria-labelledby="uiv-export-title" onClick={(e) => e.stopPropagation()}>
        <div className="d-head">
          <div className="fill uiv-export-titles">
            <div className="uiv-export-title">
              <span id="uiv-export-title" className="d-title trunc" title={result.filename}>{result.filename}</span>
              <span className="tag">{result.format.toUpperCase()}</span>
              <span className="num dim">{formatNumber((result.archiveBytes ?? result.bytes) / 1024, { style: "unit", unit: "kilobyte", minimumFractionDigits: 1, maximumFractionDigits: 1 })}</span>
            </div>
            <div className="d-sub">
              {result.files && (
                <>
                  {result.format === "unity"
                    ? t("{n} 个文件 · UXML、USS 和图标。", { n: result.files.length })
                    : t("{n} 个文件 · Godot 场景和图标。", { n: result.files.length })}{" "}
                  {t("请整包解压到工程内同一目录，按钮事件由游戏逻辑绑定。")}{" "}
                </>
              )}
              {t("已保存到 {path}", { path: result.archivePath ?? result.path })}
            </div>
          </div>
          <button type="button" className="ibtn" aria-label={t("关闭导出预览")} onClick={onClose}><X className="i" /></button>
        </div>
        <pre className="uiv-export-pre">{result.content}</pre>
        <div className="d-foot">
          <button
            type="button"
            className="btn btn-secondary has-icon"
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(result.content);
                setCopied(true);
                setTimeout(() => setCopied(false), 1600);
              } catch {
                onError?.(t("无法写入剪贴板，请选择并复制下方代码"));
              }
            }}
          >
            {copied ? <Check className="i" /> : <Copy className="i" />}{copied ? t("已复制") : t("复制代码")}
          </button>
          <button type="button" className="btn btn-primary has-icon" onClick={() => downloadExport(result)}>
            <Download className="i" />{result.archiveBase64 ? t("下载 ZIP") : t("下载文件")}
          </button>
        </div>
      </div>
    </div>
  );
}
