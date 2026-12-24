import { CircleAlert, CircleCheck, Info, RefreshCw } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { PlateHead } from "../shell/Plate";
import { close } from "./UiDrawers";
import type { UiArtboard, UiFinding } from "./model";

export interface Checked { findings: UiFinding[]; revision: number; error?: string }

/** What a player could not read, reach or see, on every size and in every language. A click leads there. */
export function FindingsDrawer({ checked, running, stale, artboards, onRun, onOpen, onClose }: {
  checked: Checked | null;
  running: boolean;
  /** The document changed since. */
  stale: boolean;
  artboards: UiArtboard[];
  onRun: () => void;
  onOpen: (finding: UiFinding, where?: UiFinding["where"][number]) => void;
  onClose: () => void;
}) {
  const t = useT();
  const findings = checked?.findings ?? [];
  return (
    <>
      <PlateHead title={t("检查")} count={checked && !checked.error ? formatNumber(findings.length) : undefined} onClose={onClose} closeLabel={close(t)}
        actions={<button type="button" className="ibtn" disabled={running} title={t("再检查一遍")} aria-label={t("再检查一遍")} onClick={onRun}><RefreshCw className={"i" + (running ? " is-spinning" : "")} /></button>} />
      <div className="drawer-body" aria-busy={running}>
        {!checked && <p className="drawer-note uiv-none" role="status">{t("正在每种屏幕尺寸和语言下检查…")}</p>}
        {checked?.error && <p className="ff-said" role="alert">{checked.error}</p>}
        {checked && !checked.error && !findings.length && <p className="uiv-none drawer-note"><CircleCheck className="i" />{t("没有发现问题")}</p>}
        {artboards.map((ab) => {
          const rows = findings.filter((one) => one.artboardId === ab.id);
          return rows.length > 0 && (
            <section key={ab.id} aria-label={ab.name}>
              <div className="drawer-block-title">{ab.name}</div>
              {rows.map((one, i) => (
                <div key={i} className={"uiv-finding" + (one.level === "failed" ? " is-bad" : "")} data-kind={one.kind}>
                  {one.level === "failed" ? <CircleAlert className="i" aria-label={t("需要修改")} /> : <Info className="i" aria-label={t("提示")} />}
                  <div>
                    <button type="button" className="uiv-finding-said" onClick={() => onOpen(one)}>{one.message}</button>
                    <span className="uiv-where">
                      {one.where.map((where, j) => (
                        <button key={j} type="button" className="tag num" title={t("在画布上这样显示")} onClick={() => onOpen(one, where)}>{where.size.join("×")}{where.locale && ` · ${where.locale}`}</button>
                      ))}
                    </span>
                  </div>
                </div>
              ))}
            </section>
          );
        })}
      </div>
      <div className="drawer-foot" role="status">{running ? t("正在检查…") : stale ? t("改动保存后会再检查一遍") : t("检查文字、触控大小、焦点、对比度和安全边距")}</div>
    </>
  );
}
