import { useCallback, useEffect, useState } from "react";
import { Check, ChevronDown, Copy, RefreshCw } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { formatDate, formatNumber, useT } from "../i18n";
import { setMcpLiveBar, useMcpLiveBar } from "../mcpLiveBar";
import {
  InlineConfirm,
  MiddleTruncate,
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";

interface McpActivityItem {
  id: string;
  ts: number;
  tool: string;
  action: string;
  ok?: boolean;
  status?: "running" | "ok" | "error";
  label?: string;
  durationMs?: number;
  summary?: string;
  error?: string | null;
  clientIp?: string;
  source?: string;
  clientName?: string | null;
}

interface McpClientSource {
  id: string;
  name: string;
  version?: string;
  clientIp: string;
  isRemote: boolean;
  source: string;
  scope: string;
  builtin?: boolean;
  firstSeen: number;
  lastSeen: number;
  requests: number;
  toolCalls: number;
  active: boolean;
}

interface McpBoundAddress {
  ip: string;
  port: number;
  kind: "tailscale" | "lan";
  address: string;
  endpoint: string;
}

interface McpRemoteInfo {
  mainAddress: string;
  remoteEnabled: boolean;
  lanEnabled: boolean;
  running: boolean;
  boundAddresses: McpBoundAddress[];
  reason?: string | null;
  reasonCode?: string | null;
  port: number;
  token: string;
  tailscaleIps: string[];
  lanIps: string[];
  hasTailscale: boolean;
  primaryEndpoint: string;
  configs: {
    claudeCode: string;
    cursor: Record<string, unknown>;
    antigravity: Record<string, unknown>;
  } | null;
}

export interface McpInfoPayload {
  ok: boolean;
  schemaVersion: string;
  transport: string;
  endpoint: string;
  requireToken: boolean;
  remote?: McpRemoteInfo;
  toolCount: number;
  tools: Array<{ name: string; description: string }>;
  estimatedSchemaTokens: number;
  schemaBytes: number;
  activity: {
    totalCalls: number;
    active?: McpActivityItem[];
    clients?: McpClientSource[];
    items: McpActivityItem[];
  };
  configs: {
    claudeCode: string;
    cursor: Record<string, unknown>;
    antigravity: Record<string, unknown>;
    stdio: Record<string, unknown>;
  };
}

type ClientTab = "claudeCode" | "cursor" | "antigravity" | "stdio";
type AccessScope = "local" | "remote";

export default function McpPane({
  onNotice,
  onError,
}: {
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
}) {
  const t = useT();
  const liveBar = useMcpLiveBar();
  const [info, setInfo] = useState<McpInfoPayload | null>(null);
  const [activity, setActivity] = useState<McpActivityItem[]>([]);
  const [activeCalls, setActiveCalls] = useState<McpActivityItem[]>([]);
  const [clients, setClients] = useState<McpClientSource[]>([]);
  const [totalCalls, setTotalCalls] = useState(0);
  const [loading, setLoading] = useState(true);
  const [savingRemote, setSavingRemote] = useState(false);
  const [err, setErr] = useState("");
  const [paneNotice, setPaneNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);
  const [accessScope, setAccessScope] = useState<AccessScope>("local");
  const [clientTab, setClientTab] = useState<ClientTab>("claudeCode");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [confirmRotate, setConfirmRotate] = useState(false);
  const [clientsOpen, setClientsOpen] = useState(false);
  const [toolsOpen, setToolsOpen] = useState(false);

  const loadInfo = useCallback(async () => {
    try {
      const data = await apiJson<McpInfoPayload>("/mcp/info");
      setInfo(data);
      setActivity(data.activity?.items ?? []);
      setActiveCalls(data.activity?.active ?? []);
      setClients(data.activity?.clients ?? []);
      setTotalCalls(data.activity?.totalCalls ?? 0);
      setErr("");
    } catch (e) {
      setErr(e instanceof Error ? e.message : t("无法读取本地 MCP 服务状态"));
    } finally {
      setLoading(false);
    }
  }, [t]);

  const pollActivity = useCallback(async () => {
    try {
      const data = await apiJson<{
        totalCalls: number;
        active?: McpActivityItem[];
        clients?: McpClientSource[];
        items: McpActivityItem[];
      }>("/mcp/activity?limit=20");
      setActivity(data.items ?? []);
      setActiveCalls(data.active ?? []);
      setClients(data.clients ?? []);
      setTotalCalls(data.totalCalls ?? 0);
      setErr("");
    } catch (e) {
      setErr(e instanceof Error ? e.message : t("无法读取本地 MCP 服务状态"));
    }
  }, [t]);

  useEffect(() => {
    void loadInfo();
    const timer = window.setInterval(() => {
      void pollActivity();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [loadInfo, pollActivity]);

  const updateRemoteConfig = async (patch: {
    remoteEnabled?: boolean;
    lanEnabled?: boolean;
    rotateToken?: boolean;
  }) => {
    if (savingRemote) return;
    setSavingRemote(true);
    setPaneNotice(null);
    try {
      const res = await apiJson<{ ok: boolean; remote: McpRemoteInfo }>(
        "/mcp/config",
        post(patch),
      );
      if (res?.remote) {
        setInfo((prev) => (prev ? { ...prev, remote: res.remote } : prev));
        setConfirmRotate(false);
        if (patch.remoteEnabled === false) {
          setAccessScope("local");
        }
        if (patch.rotateToken) {
          const msg = t("已生成新的远程 MCP 访问令牌");
          setPaneNotice({ tone: "success", text: msg });
          onNotice?.(msg);
        } else if (typeof patch.remoteEnabled === "boolean") {
          const msg = patch.remoteEnabled
            ? t("已开启远程 MCP 接入")
            : t("已关闭远程 MCP 接入，仅允许本机调用");
          setPaneNotice({ tone: "success", text: msg });
          onNotice?.(msg);
        } else if (typeof patch.lanEnabled === "boolean") {
          const msg = patch.lanEnabled
            ? t("已允许局域网私网 IP 访问 MCP")
            : t("已切换为仅允许 Tailscale 接入");
          setPaneNotice({ tone: "success", text: msg });
          onNotice?.(msg);
        }
      }
    } catch (e) {
      const msg = e instanceof Error ? e.message : t("更新远程 MCP 配置失败");
      setPaneNotice({ tone: "error", text: msg });
      onError?.(msg);
    } finally {
      setSavingRemote(false);
    }
  };

  const copyText = (key: string, text: string, label: string) => {
    if (!navigator.clipboard?.writeText) {
      const msg = t("当前环境不支持自动剪贴板，请手动选中复制");
      setPaneNotice({ tone: "warning", text: msg });
      onError?.(msg);
      return;
    }
    void navigator.clipboard.writeText(text).then(
      () => {
        setCopiedKey(key);
        onNotice?.(t("已复制 {label}", { label }));
        window.setTimeout(() => setCopiedKey((cur) => (cur === key ? null : cur)), 1600);
      },
      () => {
        const msg = t("剪贴板写入被拒绝，请手动选中复制");
        setPaneNotice({ tone: "warning", text: msg });
        onError?.(msg);
      },
    );
  };

  const remote = info?.remote;
  const remoteOn = Boolean(remote?.remoteEnabled);
  const remoteRunning = Boolean(remoteOn && remote?.running && remote.primaryEndpoint && remote.configs);
  const effectiveScope: AccessScope = accessScope === "remote" && remoteRunning ? "remote" : "local";
  const effectiveClient: ClientTab =
    effectiveScope === "remote" && clientTab === "stdio" ? "claudeCode" : clientTab;

  const configText = (() => {
    if (!info) return "";
    if (effectiveScope === "remote" && remote?.configs) {
      if (effectiveClient === "cursor") return JSON.stringify(remote.configs.cursor, null, 2);
      if (effectiveClient === "antigravity") return JSON.stringify(remote.configs.antigravity, null, 2);
      return remote.configs.claudeCode;
    }
    if (effectiveClient === "stdio") return JSON.stringify(info.configs.stdio, null, 2);
    if (effectiveClient === "claudeCode") return info.configs.claudeCode;
    if (effectiveClient === "cursor") return JSON.stringify(info.configs.cursor, null, 2);
    return JSON.stringify(info.configs.antigravity, null, 2);
  })();

  const formatTime = (ts: number) => {
    try {
      return formatDate(ts * 1000, { timeStyle: "medium", hourCycle: "h23" });
    } catch {
      return "";
    }
  };

  const sourceLabel = (src?: string, ip?: string) => {
    if (src === "tailscale") return `Tailscale ${ip || ""}`.trim();
    if (src === "lan") return t("局域网 {ip}", { ip: ip || "" }).trim();
    return t("本机");
  };

  const scopeLabel = (sc?: string) => {
    switch (sc) {
      case "model_3d": return t("3D 模型");
      case "motion": return t("动作");
      case "vfx": return t("特效");
      case "sfx": return t("音效");
      case "ui": return t("UI 矢量");
      case "scene": return t("导演台");
      default: return t("全部工具");
    }
  };

  const headState = loading
    ? t("正在读取状态…")
    : err
      ? t("未连接")
      : info
        ? [
            t("运行中"),
            t("本次会话 {n} 次调用", { n: totalCalls }),
          ].join(" · ")
        : undefined;

  const activeClientCount = clients.filter((c) => c.active).length;

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("MCP 接入")}
        state={headState}
        actions={
          <>
            <button
              type="button"
              className={"btn btn-quiet has-icon" + (clientsOpen ? " is-on" : "")}
              aria-expanded={clientsOpen}
              title={t("点击查看当前连接的 MCP 来源")}
              onClick={() => setClientsOpen((v) => !v)}
            >
              <span className={"dot " + (activeClientCount > 0 ? "ok" : "")} aria-hidden="true" />
              <span>{t("已连接 {n}", { n: formatNumber(clients.length) })}</span>
              <ChevronDown className={"i sm sw-chev" + (clientsOpen ? " is-open" : "")} aria-hidden="true" />
            </button>
            <button
              type="button"
              className="btn btn-quiet has-icon"
              onClick={() => void loadInfo()}
            >
              <RefreshCw className="i sm" />
              {t("刷新")}
            </button>
          </>
        }
      />

      <div className="sw-pane-body">
        {paneNotice && (
          <SettingsNotice
            tone={paneNotice.tone}
            text={paneNotice.text}
            onClose={() => setPaneNotice(null)}
          />
        )}

        {clientsOpen && (
          <SettingsSection
            title={t("已连接来源")}
            meta={clients.length > 0 ? t("{n} 个来源", { n: clients.length }) : undefined}
          >
            {clients.length === 0 ? (
              <div className="sw-empty-line">{t("暂无 MCP 客户端连接记录。")}</div>
            ) : (
              <div className="sw-list">
                {clients.map((c) => (
                  <div key={c.id} className="sw-act-row">
                    <div className="sw-act-head">
                      <span className={"dot " + (c.active ? "ok" : "")} aria-hidden="true" />
                      <strong translate="no">{c.name}</strong>
                      {c.version && <span className="sw-list-meta num">v{c.version}</span>}
                      <span className="tag">{sourceLabel(c.source, c.clientIp)}</span>
                      <span className="tag">{scopeLabel(c.scope)}</span>
                      <span className="spacer" />
                      <span className="sw-list-meta num">{t("{n} 次调用", { n: c.toolCalls })}</span>
                      <span className="sw-list-meta num">{formatTime(c.lastSeen)}</span>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </SettingsSection>
        )}

        {loading ? (
          <p className="sw-muted">{t("正在读取本地 MCP 服务状态…")}</p>
        ) : err ? (
          <SettingsNotice tone="error" text={err} />
        ) : info ? (
          <>
            <SettingsSection title={t("状态")}>
              <SettingsRow label={t("服务状态")}>
                <span className="sw-status-inline">
                  <span className={"dot " + (info.ok ? "ok" : "bad")} aria-hidden="true" />
                  <span>{info.ok ? t("运行中") : t("未运行")}</span>
                  <span className="dim">
                    {t("{n} 个工具 · ~{tokens} tokens", {
                      n: info.toolCount,
                      tokens: formatNumber(info.estimatedSchemaTokens),
                    })}
                  </span>
                </span>
              </SettingsRow>
              <SettingsRow label={t("本机地址")}>
                <MiddleTruncate
                  value={info.endpoint}
                  copyLabel={t("复制本机 MCP 地址")}
                  onCopied={() => onNotice?.(t("已复制 {label}", { label: t("本机 MCP 地址") }))}
                  onCopyError={() => onError?.(t("当前环境不支持自动剪贴板，请手动选中复制"))}
                />
              </SettingsRow>
              <SettingsRow label={t("本次会话调用")}>
                <span className="num">{formatNumber(totalCalls)}</span>
              </SettingsRow>
              <SettingsRow label={t("实时直播条")} help={t("有 Agent 调用 MCP 时，底部状态栏会显示当前活动，点开可看详情。")}>
                <label className="check-row">
                  <input type="checkbox" checked={liveBar} onChange={(e) => setMcpLiveBar(e.target.checked)} />
                  <span className="sw" aria-hidden="true" />
                  <span>{liveBar ? t("已开启") : t("关闭", { _: "switch" })}</span>
                </label>
              </SettingsRow>
            </SettingsSection>

            {remote && (
              <SettingsSection title={t("访问范围")}>
                <SettingsRow
                  label={t("远程访问")}
                  help={t("开启后，其他设备可通过 Tailscale 私网调用本机 MCP 接口（需携带令牌）。")}
                >
                  <label className="check-row">
                    <input
                      type="checkbox"
                      checked={remote.remoteEnabled}
                      disabled={savingRemote}
                      onChange={(e) => void updateRemoteConfig({ remoteEnabled: e.target.checked })}
                    />
                    <span className="sw" aria-hidden="true" />
                    <span>{remote.remoteEnabled ? t("已开启") : t("仅本机")}</span>
                  </label>
                </SettingsRow>

                <SettingsRow
                  label={t("允许局域网")}
                  help={t("同一局域网内的设备可通过私网 IP 连接。")}
                >
                  <label className={"check-row" + (!remote.remoteEnabled ? " is-disabled" : "")}>
                    <input
                      type="checkbox"
                      checked={remote.lanEnabled}
                      disabled={savingRemote || !remote.remoteEnabled}
                      onChange={(e) => void updateRemoteConfig({ lanEnabled: e.target.checked })}
                    />
                    <span className="sw" aria-hidden="true" />
                    <span>{remote.lanEnabled && remote.remoteEnabled ? t("已允许") : t("关闭", { _: "switch" })}</span>
                  </label>
                </SettingsRow>

                <SettingsRow label={t("监听地址")} top>
                  {!remoteOn ? (
                    <span className="sw-inline-pair">
                      <span className="dim">{t("仅本机")}</span>
                      {remote.mainAddress && <span className="mono">{remote.mainAddress}</span>}
                    </span>
                  ) : remote.boundAddresses.length > 0 ? (
                    <div className="sw-addr-list">
                      {remote.boundAddresses.map((b) => (
                        <div key={b.address} className="sw-addr-item">
                          <span className="tag">{b.kind === "tailscale" ? "Tailscale" : "LAN"}</span>
                          <MiddleTruncate
                            value={b.endpoint}
                            copyLabel={t("复制地址 {addr}", { addr: b.address })}
                            onCopied={() =>
                              onNotice?.(
                                t("已复制 {label}", {
                                  label:
                                    b.kind === "tailscale"
                                      ? t("Tailscale 地址 {ip}", { ip: b.ip })
                                      : t("局域网地址 {ip}", { ip: b.ip }),
                                }),
                              )
                            }
                            onCopyError={() => onError?.(t("当前环境不支持自动剪贴板，请手动选中复制"))}
                          />
                        </div>
                      ))}
                    </div>
                  ) : (
                    <span className="dim">
                      {remote.reason || t("当前未绑定可用的远程地址")}
                    </span>
                  )}
                </SettingsRow>

                {remoteOn && remote.token && (
                  <SettingsRow label={t("访问令牌")}>
                    {confirmRotate ? (
                      <InlineConfirm
                        message={t("轮换后旧令牌立即失效，远程客户端需更新配置")}
                        confirmLabel={t("确认")}
                        busy={savingRemote}
                        onCancel={() => setConfirmRotate(false)}
                        onConfirm={() => void updateRemoteConfig({ rotateToken: true })}
                      />
                    ) : (
                      <div className="sw-inline-pair fill">
                        <MiddleTruncate
                          value={remote.token}
                          copyLabel={t("复制远程 MCP Token")}
                          onCopied={() => onNotice?.(t("已复制 {label}", { label: t("远程 MCP Token") }))}
                          onCopyError={() => onError?.(t("当前环境不支持自动剪贴板，请手动选中复制"))}
                          className="fill"
                        />
                        <button
                          type="button"
                          className="btn sw-btn-danger-quiet"
                          disabled={savingRemote}
                          onClick={() => setConfirmRotate(true)}
                        >
                          {t("轮换")}
                        </button>
                      </div>
                    )}
                  </SettingsRow>
                )}
              </SettingsSection>
            )}

            <SettingsSection title={t("接入配置")}>
              {remoteRunning && (
                <SettingsRow label={t("连接方式")}>
                  <div className="seg" role="tablist" aria-label={t("连接方式")}>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={effectiveScope === "local"}
                      className={effectiveScope === "local" ? "is-active" : undefined}
                      onClick={() => setAccessScope("local")}
                    >
                      {t("本机直连")}
                    </button>
                    <button
                      type="button"
                      role="tab"
                      aria-selected={effectiveScope === "remote"}
                      className={effectiveScope === "remote" ? "is-active" : undefined}
                      onClick={() => setAccessScope("remote")}
                    >
                      {t("远程接入")}
                    </button>
                  </div>
                </SettingsRow>
              )}

              <SettingsRow label={t("客户端")} top>
                <div className="sw-client-block">
                  <div className="seg" role="tablist" aria-label={t("客户端")}>
                    {(
                      [
                        ["claudeCode", "Claude Code"],
                        ["cursor", "Cursor"],
                        ["antigravity", "Antigravity"],
                        ...(effectiveScope === "local" ? ([["stdio", "stdio"]] as const) : []),
                      ] as const
                    ).map(([id, label]) => (
                      <button
                        key={id}
                        type="button"
                        role="tab"
                        aria-selected={effectiveClient === id}
                        className={effectiveClient === id ? "is-active" : undefined}
                        onClick={() => setClientTab(id)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <div className="sw-code-box">
                    <pre className="sw-code mono">{configText}</pre>
                    <button
                      type="button"
                      className="btn btn-quiet has-icon sw-code-copy"
                      onClick={() => copyText("cfg", configText, t("MCP 接入配置"))}
                    >
                      {copiedKey === "cfg" ? <Check className="i sm" /> : <Copy className="i sm" />}
                      <span>{copiedKey === "cfg" ? t("已复制") : t("复制", { _: "copy" })}</span>
                    </button>
                  </div>
                </div>
              </SettingsRow>
            </SettingsSection>

            <section className="sw-sec">
              <button
                type="button"
                className="sw-disc-toggle sw-sec-disc"
                aria-expanded={toolsOpen}
                onClick={() => setToolsOpen((v) => !v)}
              >
                <ChevronDown className={"i sm sw-chev" + (toolsOpen ? " is-open" : "")} aria-hidden="true" />
                <span className="sw-sec-title">{t("工具")}</span>
                <span className="sw-sec-count num">{info.toolCount}</span>
              </button>
              {toolsOpen && (
                <div className="sw-list">
                  {info.tools.map((tool) => (
                    <div key={tool.name} className="sw-tool-row">
                      <code className="sw-tool-name mono">{tool.name}</code>
                      <span className="sw-tool-desc trunc" title={tool.description}>
                        {tool.description}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </section>

            <SettingsSection title={t("调用记录")} meta={t("1.5s 实时同步")}>
              {activeCalls.length === 0 && activity.length === 0 ? (
                <div className="sw-empty-line">{t("暂无外部 Agent 调用记录。")}</div>
              ) : (
                <div className="sw-list">
                  {activeCalls.map((item) => (
                    <div key={item.id} className="sw-act-row">
                      <div className="sw-act-head">
                        <span className="dot tally" aria-hidden="true" />
                        <code className="mono">{item.tool}.{item.action}</code>
                        {item.clientName && <span className="sw-list-meta" translate="no">{item.clientName}</span>}
                        <span className="sw-list-meta">{sourceLabel(item.source, item.clientIp)}</span>
                        <span className="spacer" />
                        <span className="sw-list-meta">{t("执行中…")}</span>
                      </div>
                      {item.label && <div className="sw-act-sub trunc" title={item.label}>{item.label}</div>}
                    </div>
                  ))}
                  {activity.map((item) => (
                    <div key={item.id} className="sw-act-row">
                      <div className="sw-act-head">
                        <span className={"dot " + (item.ok ? "ok" : "bad")} aria-hidden="true" />
                        <code className="mono">{item.tool}.{item.action}</code>
                        {item.clientName && <span className="sw-list-meta" translate="no">{item.clientName}</span>}
                        <span className="sw-list-meta">{sourceLabel(item.source, item.clientIp)}</span>
                        <span className="spacer" />
                        <span className="sw-list-meta num">{item.durationMs ?? 0} ms</span>
                        <span className="sw-list-meta num">{formatTime(item.ts)}</span>
                      </div>
                      {(item.error || item.label || item.summary) && (
                        <div
                          className={"sw-act-sub trunc" + (item.error ? " is-err" : "")}
                          title={item.error || item.label || item.summary}
                        >
                          {item.error || item.label || item.summary}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </SettingsSection>
          </>
        ) : null}
      </div>
    </div>
  );
}
