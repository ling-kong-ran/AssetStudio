import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertCircle,
  Box,
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Loader2,
  RefreshCw,
  RotateCcw,
  Square,
  Trash2,
  Wrench,
} from "lucide-react";
import {
  cancelAgentTurn,
  clearCompletedAgentTurns,
  deleteAgentTurnRecord,
  fetchAgentTurn,
  formatTurnElapsed,
  listAgentTurns,
  retryAgentTurn,
  type AgentLiveTurn,
} from "../agentTurn";
import { formatDate, useT } from "../i18n";
import {
  InlineConfirm,
  MiddleTruncate,
  PaneHead,
  SettingsNotice,
  SettingsRow,
  SettingsSection,
  type NoticeTone,
} from "./shared";
import { requestWorkflowOpen } from "../workflow/open";
import type { WorkflowDomain } from "../workflow/types";

type HistoryFilter = "all" | "model_3d" | "global" | "failed";

function firstLine(text: string): string {
  const line = text.split(/\r?\n/).find((l) => l.trim().length > 0) ?? text;
  return line.trim();
}

function formatTranscript(turn: AgentLiveTurn, scopeLabel: string, statusLabel: string): string {
  const lines: string[] = [
    `[${turn.label} · ${scopeLabel} · ${statusLabel} · ${formatTurnElapsed(turn.elapsedSec)}]`,
    `ID: ${turn.id}`,
    "",
    `Prompt: ${turn.prompt}`,
  ];
  if (turn.events.length > 0) {
    lines.push("", "Events:");
    for (const ev of turn.events) {
      const prefix = ev.kind === "tool" ? `[tool${ev.ok === false ? ":err" : ""}]` : `[${ev.kind}]`;
      lines.push(`${prefix} ${ev.text}`);
    }
  }
  if (turn.reply) {
    lines.push("", `Reply: ${turn.reply}`);
  }
  if (turn.error) {
    lines.push("", `Error: ${turn.error}`);
  }
  return lines.join("\n");
}

export default function AgentHistoryPane({
  onOpenAsset,
  onClose,
}: {
  onOpenAsset?: (assetId: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const [turns, setTurns] = useState<AgentLiveTurn[]>([]);
  const [loading, setLoading] = useState(false);
  const [filter, setFilter] = useState<HistoryFilter>("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [confirmClearCompleted, setConfirmClearCompleted] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  const refreshList = useCallback(async () => {
    setLoading(true);
    try {
      const list = await listAgentTurns(undefined, 80);
      setTurns(list);
      setSelectedId((prev) => (prev && list.some((x) => x.id === prev) ? prev : null));
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshList();
  }, [refreshList]);

  // Poll active running turns while pane is visible
  const runningIds = useMemo(
    () => turns.filter((x) => x.status === "running").map((x) => x.id),
    [turns],
  );
  const runningIdsKey = runningIds.join(",");

  useEffect(() => {
    if (!runningIdsKey) return;
    const ids = runningIdsKey.split(",");
    const timer = window.setInterval(() => {
      void Promise.allSettled(ids.map((id) => fetchAgentTurn(id))).then((results) => {
        const errors: string[] = [];
        const updated: AgentLiveTurn[] = [];
        for (const r of results) {
          if (r.status === "fulfilled") updated.push(r.value);
          else errors.push(r.reason instanceof Error ? r.reason.message : String(r.reason));
        }
        if (errors.length > 0) {
          setNotice({ tone: "error", text: errors[0] });
        }
        const byId = new Map(updated.map((u) => [u.id, u]));
        if (byId.size === 0) return;
        let completedAsset = false;
        setTurns((prev) =>
          prev.map((item) => {
            const next = byId.get(item.id);
            if (!next) return item;
            if (item.status === "running" && next.status === "completed" && next.assetId) {
              completedAsset = true;
            }
            return next;
          }),
        );
        if (completedAsset) {
          window.dispatchEvent(new CustomEvent("studio-assets-changed"));
        }
      });
    }, 800);
    return () => window.clearInterval(timer);
  }, [runningIdsKey]);

  const filtered = useMemo(() => {
    return turns.filter((item) => {
      if (filter === "model_3d") return item.scope === "model_3d";
      if (filter === "global") return item.scope === "all";
      if (filter === "failed") return item.status === "failed" || item.status === "cancelled";
      return true;
    });
  }, [turns, filter]);

  const selected = useMemo(
    () => (selectedId ? turns.find((x) => x.id === selectedId) ?? null : null),
    [turns, selectedId],
  );

  const completedCount = useMemo(
    () => turns.filter((x) => x.status === "completed").length,
    [turns],
  );

  const statusText = (s: AgentLiveTurn["status"]) =>
    s === "running"
      ? t("执行中")
      : s === "completed"
        ? t("已完成")
        : s === "cancelled"
          ? t("已停止")
          : t("执行失败");

  const statusDot = (s: AgentLiveTurn["status"]) =>
    s === "running" ? "tally" : s === "completed" ? "ok" : s === "cancelled" ? "warn" : "bad";

  const workshops: Record<WorkflowDomain, string> = {
    model_3d: t("3D 模型工坊"), motion: t("动作工坊"), vfx: t("特效工坊"), sfx: t("音效工坊"), ui: t("UI 矢量工坊"), scene: t("场景导演台"),
  };
  const scopeText = (scope: string) => (scope === "all" ? t("全局 AI 助手") : workshops[scope as WorkflowDomain] ?? scope);

  function formatShortTime(tsSec: number): string {
    if (!tsSec) return "—";
    try {
      return formatDate(new Date(tsSec * 1000), {
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
      });
    } catch {
      return "—";
    }
  }

  function formatFullTime(tsSec: number): string {
    if (!tsSec) return "—";
    try {
      return formatDate(new Date(tsSec * 1000), {
        dateStyle: "medium",
        timeStyle: "short",
      });
    } catch {
      return "—";
    }
  }

  async function copyText(key: string, text: string, okMsg: string) {
    if (!navigator.clipboard?.writeText) {
      setNotice({ tone: "error", text: t("当前环境不支持剪贴板复制") });
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      setNotice({ tone: "success", text: okMsg });
      window.setTimeout(() => setCopiedKey((cur) => (cur === key ? null : cur)), 1600);
    } catch {
      setNotice({ tone: "error", text: t("复制失败") });
    }
  }

  async function handleRetry(turn: AgentLiveTurn) {
    setBusyId(turn.id);
    setNotice(null);
    try {
      const restarted = await retryAgentTurn(turn.id);
      setTurns((prev) => [restarted, ...prev.filter((x) => x.id !== restarted.id)]);
      setSelectedId(restarted.id);
      // A session of a workshop belongs to a workflow run, which goes on with it: the workshop follows that run.
      const runId = restarted.meta?.runId;
      if (typeof runId === "string") requestWorkflowOpen({ runId, domain: restarted.scope as WorkflowDomain });
      setNotice({
        tone: "info",
        text: turn.hasContext ? t("已恢复上下文并重新开始执行") : t("已重新开始执行"),
      });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  }

  async function handleCancel(turn: AgentLiveTurn) {
    setBusyId(turn.id);
    setNotice(null);
    try {
      const stopped = await cancelAgentTurn(turn.id);
      setTurns((prev) => prev.map((x) => (x.id === stopped.id ? stopped : x)));
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  }

  async function handleDelete(turn: AgentLiveTurn) {
    setBusyId(turn.id);
    setNotice(null);
    try {
      await deleteAgentTurnRecord(turn.id);
      setTurns((prev) => prev.filter((x) => x.id !== turn.id));
      if (selectedId === turn.id) setSelectedId(null);
      setConfirmDeleteId(null);
      setNotice({ tone: "success", text: t("已删除会话记录") });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  }

  async function handleClearCompleted() {
    setBusyId("__clear__");
    setNotice(null);
    try {
      const removed = await clearCompletedAgentTurns();
      setConfirmClearCompleted(false);
      await refreshList();
      setNotice({
        tone: "success",
        text: t("已清理 {n} 条已完成记录", { n: removed }),
      });
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusyId(null);
    }
  }

  const headState = selected
    ? [selected.label, scopeText(selected.scope), statusText(selected.status), formatTurnElapsed(selected.elapsedSec)]
        .filter(Boolean)
        .join(" · ")
    : loading && turns.length === 0
      ? t("正在加载会话历史…")
      : [
          runningIds.length > 0 ? t("执行中：{count}", { count: runningIds.length }) : "",
          t("共 {n} 条记录", { n: turns.length }),
        ]
          .filter(Boolean)
          .join(" · ");

  const filterItems: Array<[HistoryFilter, string]> = [
    ["all", t("全部")],
    ["model_3d", t("3D 模型工坊")],
    ["global", t("全局 AI 助手")],
    ["failed", t("失败 / 待重试")],
  ];

  const showTrailingReply = Boolean(
    selected?.reply &&
      !(
        selected.events.length > 0 &&
        selected.events[selected.events.length - 1].kind === "message" &&
        selected.events[selected.events.length - 1].text.trim() === selected.reply.trim()
      ),
  );

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("Agent 会话历史")}
        state={headState}
        actions={
          !selected ? (
            <>
              <button
                type="button"
                className="btn btn-quiet has-icon"
                disabled={loading || busyId === "__clear__" || completedCount === 0}
                title={t("只清理已完成记录，保留失败与进行中任务的恢复上下文")}
                onClick={() => setConfirmClearCompleted(true)}
              >
                <Trash2 className="i sm" />
                {t("清理已完成")}
              </button>
              <button
                type="button"
                className="btn btn-quiet has-icon"
                disabled={loading}
                title={t("刷新会话历史")}
                onClick={() => void refreshList()}
              >
                <RefreshCw className={"i sm" + (loading ? " sw-ah-spin" : "")} />
                {t("刷新")}
              </button>
            </>
          ) : undefined
        }
      />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {!selected ? (
          <>
            {confirmClearCompleted && (
              <div className="sw-ah-confirm-bar">
                <InlineConfirm
                  message={t("清理全部已完成记录？失败与进行中任务的恢复上下文会保留。")}
                  confirmLabel={t("确认清理")}
                  busy={busyId === "__clear__"}
                  onConfirm={() => void handleClearCompleted()}
                  onCancel={() => setConfirmClearCompleted(false)}
                />
              </div>
            )}

            <div className="sw-ah-toolbar">
              <div className="seg" role="group" aria-label={t("筛选 Agent 会话")}>
                {filterItems.map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    className={filter === id ? "is-on" : undefined}
                    aria-pressed={filter === id}
                    onClick={() => setFilter(id)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            {filtered.length === 0 ? (
              <p className="sw-empty">
                {loading ? t("正在加载会话历史…") : t("暂无 Agent 会话记录")}
              </p>
            ) : (
              <div className="sw-list">
                {filtered.map((item) => {
                  const summary = firstLine(item.prompt || item.id);
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className="sw-ah-row"
                      data-turn-id={item.id}
                      onClick={() => {
                        setSelectedId(item.id);
                        setConfirmDeleteId(null);
                      }}
                    >
                      <div className="sw-ah-row-top">
                        <span className={"dot " + statusDot(item.status)} aria-hidden="true" />
                        <span className="sw-ah-prompt trunc" title={item.prompt || item.id}>
                          {summary}
                        </span>
                        <span className="sw-ah-time mono">{formatShortTime(item.updatedAt || item.startedAt)}</span>
                        <ChevronRight className="i sm sw-ah-chev" aria-hidden="true" />
                      </div>
                      <div className="sw-ah-meta">
                        <span>{scopeText(item.scope)}</span>
                        <span aria-hidden="true">·</span>
                        <span>{item.label}</span>
                        <span aria-hidden="true">·</span>
                        <span>{statusText(item.status)}</span>
                        <span aria-hidden="true">·</span>
                        <span className="mono">{formatTurnElapsed(item.elapsedSec)}</span>
                        {item.hasContext && (item.status === "failed" || item.status === "cancelled") && (
                          <span className="tag warn">{t("已保留上下文")}</span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </>
        ) : (
          <>
            <div className="sw-ah-back-row">
              <button
                type="button"
                className="btn btn-quiet has-icon"
                onClick={() => {
                  setSelectedId(null);
                  setConfirmDeleteId(null);
                }}
              >
                <ChevronLeft className="i sm" />
                {t("返回列表")}
              </button>

              <div className="sw-ah-detail-actions">
                {selected.status === "running" && (
                  <button
                    type="button"
                    className="btn btn-quiet has-icon"
                    disabled={busyId === selected.id}
                    onClick={() => void handleCancel(selected)}
                  >
                    <Square className="i sm" />
                    {t("停止")}
                  </button>
                )}
                {selected.canRetry && (
                  <button
                    type="button"
                    className="btn btn-primary has-icon"
                    disabled={busyId === selected.id}
                    onClick={() => void handleRetry(selected)}
                  >
                    <RotateCcw className="i sm" />
                    {selected.hasContext ? t("恢复上下文并重试") : t("重试")}
                  </button>
                )}
                {selected.assetId && onOpenAsset && (
                  <button
                    type="button"
                    className="btn btn-quiet has-icon"
                    onClick={() => {
                      onOpenAsset(selected.assetId!);
                      onClose();
                    }}
                  >
                    <Box className="i sm" />
                    {t("在视口查看模型")}
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-quiet has-icon"
                  onClick={() =>
                    void copyText(
                      `log:${selected.id}`,
                      formatTranscript(selected, scopeText(selected.scope), statusText(selected.status)),
                      t("已复制会话记录"),
                    )
                  }
                >
                  {copiedKey === `log:${selected.id}` ? <Check className="i sm" /> : <Copy className="i sm" />}
                  {t("复制记录")}
                </button>
                <button
                  type="button"
                  className="btn sw-btn-danger-quiet has-icon"
                  disabled={busyId === selected.id}
                  title={t("删除该记录及保留的上下文")}
                  onClick={() => setConfirmDeleteId(selected.id)}
                >
                  <Trash2 className="i sm" />
                  {t("删除")}
                </button>
              </div>
            </div>

            {confirmDeleteId === selected.id && (
              <div className="sw-ah-confirm-bar">
                <InlineConfirm
                  message={t("删除该会话记录及保留的恢复上下文？删除后无法撤销。")}
                  confirmLabel={t("确认删除")}
                  busy={busyId === selected.id}
                  onConfirm={() => void handleDelete(selected)}
                  onCancel={() => setConfirmDeleteId(null)}
                />
              </div>
            )}

            <SettingsSection title={t("会话信息")}>
              <SettingsRow label={t("来源工坊")}>
                <span className="sw-inline-pair">
                  <span>{scopeText(selected.scope)}</span>
                  <span className="dim">·</span>
                  <span>{selected.label}</span>
                </span>
              </SettingsRow>
              <SettingsRow label={t("状态")}>
                <span className="sw-inline-pair">
                  <span className="sw-status-inline">
                    <span className={"dot " + statusDot(selected.status)} aria-hidden="true" />
                    <span>{statusText(selected.status)}</span>
                  </span>
                  <span className="mono dim">{formatTurnElapsed(selected.elapsedSec)}</span>
                  {selected.retryCount ? (
                    <span className="dim">{t("已重试 {n} 次", { n: selected.retryCount })}</span>
                  ) : null}
                  {selected.hasContext && (selected.status === "failed" || selected.status === "cancelled") && (
                    <span className="tag warn">{t("已保留上下文")}</span>
                  )}
                </span>
              </SettingsRow>
              <SettingsRow label={t("时间", { _: "timestamp" })}>
                <span className="dim">{formatFullTime(selected.updatedAt || selected.startedAt)}</span>
              </SettingsRow>
              <SettingsRow label={t("会话 ID")}>
                <MiddleTruncate
                  value={selected.id}
                  copyLabel={t("复制会话 ID")}
                  onCopied={() => setNotice({ tone: "success", text: t("已复制会话 ID") })}
                />
              </SettingsRow>
              {selected.resumeId && (
                <SettingsRow label={t("恢复上下文")}>
                  <MiddleTruncate
                    value={selected.resumeId}
                    copyLabel={t("复制恢复上下文 ID")}
                    onCopied={() => setNotice({ tone: "success", text: t("已复制恢复上下文 ID") })}
                  />
                </SettingsRow>
              )}
            </SettingsSection>

            <SettingsSection
              title={t("指令")}
              actions={
                <button
                  type="button"
                  className="btn btn-quiet has-icon"
                  onClick={() => void copyText(`prompt:${selected.id}`, selected.prompt, t("已复制指令"))}
                >
                  {copiedKey === `prompt:${selected.id}` ? <Check className="i sm" /> : <Copy className="i sm" />}
                  {t("复制指令")}
                </button>
              }
            >
              <div className="sw-ah-prompt-full">{selected.prompt || "—"}</div>
            </SettingsSection>

            <SettingsSection title={t("执行记录")} count={selected.events.length}>
              {selected.events.length === 0 && !showTrailingReply && !selected.error ? (
                <p className="sw-empty">{t("暂无事件记录")}</p>
              ) : (
                <div className="sw-ah-events">
                  {selected.events.map((ev) => (
                    <div key={ev.seq} className={`sw-ah-ev is-${ev.kind}`}>
                      {ev.kind === "tool" ? (
                        <>
                          <span className="sw-ah-ev-ico" aria-hidden="true">
                            {ev.ok === undefined ? (
                              <Loader2 className="i xs sw-ah-spin" />
                            ) : ev.ok ? (
                              <CheckCircle2 className="i xs" />
                            ) : (
                              <AlertCircle className="i xs" />
                            )}
                          </span>
                          <Wrench className="i xs sw-ah-ev-ico" aria-hidden="true" />
                          <span className="sw-ah-ev-text mono">{ev.text}</span>
                        </>
                      ) : ev.kind === "error" ? (
                        <>
                          <AlertCircle className="i xs sw-ah-ev-ico" aria-hidden="true" />
                          <span className="sw-ah-ev-text">{ev.text}</span>
                        </>
                      ) : (
                        <span className="sw-ah-ev-text">{ev.text}</span>
                      )}
                    </div>
                  ))}
                  {showTrailingReply && (
                    <div className="sw-ah-ev is-message">
                      <span className="sw-ah-ev-text">{selected.reply}</span>
                    </div>
                  )}
                  {selected.error &&
                    !selected.events.some((ev) => ev.kind === "error" && ev.text.trim() === selected.error?.trim()) && (
                      <div className="sw-ah-ev is-error">
                        <AlertCircle className="i xs sw-ah-ev-ico" aria-hidden="true" />
                        <span className="sw-ah-ev-text">{selected.error}</span>
                      </div>
                    )}
                </div>
              )}
            </SettingsSection>
          </>
        )}
      </div>
    </div>
  );
}
