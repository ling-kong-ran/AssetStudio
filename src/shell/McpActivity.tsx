import { useId, useState } from "react";
import { X } from "lucide-react";
import { formatPercent, useT } from "../i18n";
import { Popover } from "../workflow/Popover";

export interface McpActivityInfo {
  running: boolean;
  stage: string;
  detail: string;
  progress: number | null;
  source: string;
  clientIp: string;
  recent: Array<{ id: string; tool: string; action: string; label: string; ok: boolean; durationMs: number; source?: string }>;
}

/** Keep activity in the status line. Only the user opens a panel over the work surface. */
export function McpActivity({ info, onSettings, onDismiss }: {
  info: McpActivityInfo; onSettings: () => void; onDismiss: () => void;
}) {
  const t = useT();
  const key = useId();
  const [anchor, toggle] = useState<DOMRect | null>(null);
  const source = info.source === "tailscale" ? `Tailscale · ${info.clientIp}`
    : info.source === "lan" ? t("局域网 · {ip}", { ip: info.clientIp }) : t("本机 AI");
  const label = info.running ? t("MCP 实时直播") : t("MCP 已同步");
  return <aside className="mcp-live-broadcast" role="status" aria-live="polite" aria-label={t("MCP 实时交互直播")}>
    <button type="button" className="mcp-live-summary" data-live-tools={key} title={[label, source, info.detail].join(" · ")}
      aria-haspopup="dialog" aria-label={t("查看 MCP 直播详情")} aria-expanded={!!anchor}
      onClick={e => toggle(anchor ? null : e.currentTarget.getBoundingClientRect())}>
      <i className={info.running ? "dot wait" : "dot ok"} />
      <span className="trunc">{info.stage}</span>
      {info.progress !== null && <span className="num">{formatPercent(info.progress)}</span>}
    </button>
    <button type="button" className="mcp-live-bc-hub" onClick={onSettings}>{t("MCP 中心")}</button>
    <button type="button" className="ibtn cmp" aria-label={t("关闭 MCP 直播条")} onClick={onDismiss}><X className="i" /></button>
    {anchor && <Popover label={t("MCP 实时交互直播")} anchor={anchor} wide keep={'[data-live-tools="' + key + '"]'} onClose={() => toggle(null)}>
      <div className="wf-pop-head">{label}<span className="spacer" />{source}</div>
      <div className="mcp-live-bc-main"><strong>{info.stage}</strong><span>{info.detail}</span></div>
      {info.progress !== null && <div className="mcp-live-bc-bar" aria-label={t("进度 {percent}", { percent: formatPercent(info.progress) })}>
        <div style={{width: info.progress + "%"}} />
      </div>}
      {info.recent.length > 0 && <div className="mcp-live-bc-trail">
        {info.recent.map(item => <span key={item.id} className={"mcp-live-bc-chip " + (item.ok ? "is-ok" : "is-err")}>
          <code>{item.tool}.{item.action}</code><em>{Math.round(item.durationMs)}ms</em>
        </span>)}
      </div>}
    </Popover>}
  </aside>;
}
