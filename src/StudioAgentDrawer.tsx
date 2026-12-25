import { useEffect, useRef, useState } from "react";
import {
  Bot,
  CheckCircle2,
  KeyRound,
  Loader2,
  Paperclip,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  Trash2,
  Wrench,
  X,
  AlertCircle,
} from "lucide-react";
import {
  extractFilesFromTransfer,
  hasDraggedFiles,
  toAttachmentPayloads,
  useAgentAttachments,
  type AgentAttachment,
  type AgentAttachmentPayload,
} from "./agentAttachments";
import { cancelAgentTurn, fetchAgentTurn, formatTurnElapsed, retryAgentTurn, type AgentLiveTurn } from "./agentTurn";
import { apiJson, errorCode, post } from "./coreApi";
import { tc, useT } from "./i18n";
import { AttachmentChip } from "./AttachmentChip";
import ConceptDraftList from "./model/ConceptDraftCard";

export interface AgentToolLog {
  tool: string;
  ok: boolean;
  summary: string;
}

export interface AgentChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  /** shown instead of content (content is what the agent receives) */
  display?: string;
  /** The turn that a message of the user started, and its files. */
  turnId?: string;
  attachments?: AgentAttachmentPayload[];
  /** Who answered, if anybody did. The files go along with the history: a model behind an API key keeps nothing it has seen. */
  shownTo?: { id: string; model: string };
  mode?: AgentRunResult["mode"];
  providerName?: string;
  toolLogs?: AgentToolLog[];
  canUndo?: boolean;
  needsProviderConfig?: boolean;
  /** `files`: what was attached, put back into the input when the turn itself cannot be repeated. */
  retryPrompt?: { text: string; display?: string; turnId?: string; files?: AgentAttachment[] };
}

export interface AgentRunResult {
  ok: boolean;
  /** Who answered: a model behind an API key, or an agent program, which changes the library itself. */
  mode: "channel" | "program";
  provider?: { id: string; name: string; model: string } | null;
  reply: string;
  workspaceCommands: Array<Record<string, unknown>>;
  toolLogs: AgentToolLog[];
}

function quickPrompts(t: (s: string) => string): Array<{ prompt: string; label: string }> {
  return [
    { prompt: "在原点生成古代符文石阶祭坛，并在旁边加两棵东方曲干樱花树与落樱飞瓣特效", label: t("在原点生成古代符文石阶祭坛，并在旁边加两棵东方曲干樱花树与落樱飞瓣特效") }, // i18n-ignore: example prompt
    { prompt: "添加苍青剑气纵斩特效，把颜色改成冰蓝色并放大到 1.4 倍", label: t("添加苍青剑气纵斩特效，把颜色改成冰蓝色并放大到 1.4 倍") }, // i18n-ignore: example prompt
    { prompt: "生成单手剑三连斩击 30FPS 动作并入库", label: t("生成单手剑三连斩击 30FPS 动作并入库") }, // i18n-ignore: example prompt
    { prompt: "生成一款高度 1.5 倍的科幻能量传送门框模型并放入场景", label: t("生成一款高度 1.5 倍的科幻能量传送门框模型并放入场景") }, // i18n-ignore: example prompt
  ];
}

export default function StudioAgentDrawer({
  open,
  onClose,
  onOpenKeys,
  activeProviderLabel,
  activeCliLabel,
  workspaceTab,
  frame,
  selectedLabel,
  buildContext,
  onExecuteCommands,
  onUndoLast,
}: {
  open: boolean;
  onClose: () => void;
  onOpenKeys: () => void;
  activeProviderLabel: string | null;
  activeCliLabel?: string | null;
  workspaceTab: "model" | "motion" | "vfx" | "sfx" | "ui" | "scene";
  frame: number;
  selectedLabel: string | null;
  buildContext: () => Record<string, unknown>;
  onExecuteCommands: (commands: Array<Record<string, unknown>>) => number;
  onUndoLast: () => void;
}) {
  const t = useT();
  const [messages, setMessages] = useState<AgentChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content: "", // greeting text is rendered with t() at display time
    },
  ]);
  const [input, setInput] = useState("");
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const drawerAttachments = useAgentAttachments({
    onError: (msg) => {
      setMessages((prev) => [
        ...prev,
        { id: `e-${Date.now()}`, role: "assistant", content: t("附件添加失败：{message}", { message: msg }) },
      ]);
    },
  });
  const [busy, setBusy] = useState(false);
  const [activeTurn, setActiveTurn] = useState<AgentLiveTurn | null>(null);
  const pollRef = useRef<number | null>(null);
  const lastPromptRef = useRef<{ text: string; display?: string; files?: AgentAttachment[] } | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  const sessionIdRef = useRef<string>(`as_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`);

  useEffect(() => {
    return () => {
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
        pollRef.current = null;
      }
    };
  }, []);

  function handleClearConversation() {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    if (activeTurn && activeTurn.status === "running") {
      void cancelAgentTurn(activeTurn.id).catch((err) => {
        setMessages((prev) => [
          ...prev,
          {
            id: `e-cancel-${Date.now()}`,
            role: "assistant",
            content: t("停止执行失败：{message}", { message: err instanceof Error ? err.message : String(err) }),
          },
        ]);
      });
    }
    setActiveTurn(null);
    setBusy(false);
    const oldSid = sessionIdRef.current;
    sessionIdRef.current = `as_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    setMessages((prev) => prev.slice(0, 1));
    void apiJson(`/production/ai/agent/session/${encodeURIComponent(oldSid)}`, { method: "DELETE" }).catch((err) => {
      setMessages((prev) => [
        ...prev,
        {
          id: `e-del-${Date.now()}`,
          role: "assistant",
          content: t("执行出错：{message}", { message: err instanceof Error ? err.message : String(err) }),
        },
      ]);
    });
  }

  useEffect(() => {
    if (open) endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, open, busy, activeTurn?.events.length]);

  if (!open) return null;

  function finalizeDrawerTurn(turn: AgentLiveTurn) {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
    setActiveTurn(null);
    setBusy(false);
    if (turn.status === "completed" && turn.result) {
      const res = turn.result as unknown as AgentRunResult;
      const applied =
        Array.isArray(res.workspaceCommands) && res.workspaceCommands.length > 0
          ? onExecuteCommands(res.workspaceCommands)
          : 0;

      if (
        res.mode === "program" ||
        res.toolLogs?.some((tl) => tl.tool === "start_model_task" || tl.tool === "generate_motion_preset" || tl.tool === "stylize_motion")
      ) {
        window.dispatchEvent(new CustomEvent("studio-assets-changed"));
        window.dispatchEvent(new CustomEvent("studio-audio-changed"));
        window.dispatchEvent(new CustomEvent("studio-ui-changed"));
      }

      const resolvedProviderName = res.provider
        ? res.mode === "program"
          ? `${res.provider.name} · MCP`
          : `${res.provider.name} · ${res.provider.model}`
        : undefined;

      const { provider } = res;
      setMessages((prev) => [
        ...prev.map((m) => (provider && m.turnId === turn.id ? { ...m, shownTo: { id: provider.id, model: provider.model } } : m)),
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: res.reply || turn.reply,
          mode: res.mode,
          providerName: resolvedProviderName,
          toolLogs: res.toolLogs?.length ? res.toolLogs : turn.toolLogs,
          canUndo: applied > 0,
        },
      ]);
    } else if (turn.status === "cancelled") {
      setMessages((prev) => [
        ...prev,
        {
          id: `c-${Date.now()}`,
          role: "assistant",
          providerName: turn.label,
          content: t("已手动停止本次 Agent 执行"),
          retryPrompt: { ...(lastPromptRef.current ?? { text: turn.prompt }), turnId: turn.id },
        },
      ]);
    } else {
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          providerName: turn.label,
          content: t("执行出错：{message}", { message: turn.error || t("未知错误") }),
          retryPrompt: { ...(lastPromptRef.current ?? { text: turn.prompt }), turnId: turn.id },
        },
      ]);
    }
  }

  async function handleStopTurn() {
    if (!activeTurn || activeTurn.status !== "running") return;
    try {
      const stopped = await cancelAgentTurn(activeTurn.id);
      finalizeDrawerTurn(stopped);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          content: t("停止执行失败：{message}", { message: err instanceof Error ? err.message : String(err) }),
        },
      ]);
    }
  }

  async function handleRetryMessage(retry: NonNullable<AgentChatMessage["retryPrompt"]>) {
    if (busy) return;
    if (retry.turnId) {
      setBusy(true);
      try {
        const restarted = await retryAgentTurn(retry.turnId);
        setActiveTurn(restarted);
        if (restarted.status !== "running") {
          finalizeDrawerTurn(restarted);
          return;
        }
        if (pollRef.current !== null) {
          window.clearInterval(pollRef.current);
        }
        const tid = restarted.id;
        pollRef.current = window.setInterval(() => {
          void fetchAgentTurn(tid)
            .then((latest) => {
              if (latest.status !== "running") {
                finalizeDrawerTurn(latest);
              } else {
                setActiveTurn(latest);
              }
            })
            .catch((err) => {
              if (pollRef.current !== null) {
                window.clearInterval(pollRef.current);
                pollRef.current = null;
              }
              setActiveTurn(null);
              setBusy(false);
              setMessages((prev) => [
                ...prev,
                {
                  id: `e-${Date.now()}`,
                  role: "assistant",
                  content: t("执行出错：{message}", { message: err instanceof Error ? err.message : String(err) }),
                  retryPrompt: retry,
                },
              ]);
            });
        }, 500);
        return;
      } catch (err) {
        setActiveTurn(null);
        setBusy(false);
        drawerAttachments.restore(retry.files ?? []);
        setMessages((prev) => [
          ...prev,
          {
            id: `e-${Date.now()}`,
            role: "assistant",
            content: t("重试失败：{message}", { message: err instanceof Error ? err.message : String(err) }),
            retryPrompt: { text: retry.text, display: retry.display },
          },
        ]);
        return;
      }
    }
    await sendPrompt(retry.text, retry.display);
  }

  async function sendPrompt(textRaw?: string, display?: string) {
    const text = (textRaw ?? input).trim();
    const attPayloads = toAttachmentPayloads(drawerAttachments.attachments);
    if ((!text && attPayloads.length === 0) || busy || drawerAttachments.uploading) return;
    const files = drawerAttachments.attachments;
    lastPromptRef.current = { text, display, files };
    setInput("");
    const attNames = files.map((a) => a.name);
    const displayText =
      display ??
      (attNames.length > 0
        ? [text, t("附件：{files}", { files: attNames.join(", ") })].filter(Boolean).join("\n")
        : text);
    drawerAttachments.clear();
    const userMsg: AgentChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text || t("处理已附加的文件"),
      display: displayText,
    };
    setMessages([...messages, userMsg]);
    setBusy(true);

    try {
      const ctx = buildContext();
      const payload = {
        message: text,
        sessionId: sessionIdRef.current,
        history: messages
          .filter((m) => m.id !== "welcome")
          .map((m) => ({ role: m.role, content: m.content, attachments: m.attachments, shownTo: m.shownTo })),
        context: attPayloads.length > 0 ? { ...ctx, attachments: attPayloads } : ctx,
      };
      const started = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>("/production/ai/agent/turn", post(payload));
      const turn = started.turn;
      if (attPayloads.length > 0)
        setMessages((prev) => prev.map((m) => (m.id === userMsg.id ? { ...m, turnId: turn.id, attachments: attPayloads } : m)));
      setActiveTurn(turn);
      if (turn.status !== "running") {
        finalizeDrawerTurn(turn);
        return;
      }
      if (pollRef.current !== null) {
        window.clearInterval(pollRef.current);
      }
      const tid = turn.id;
      pollRef.current = window.setInterval(() => {
        void fetchAgentTurn(tid)
          .then((latest) => {
            if (latest.status !== "running") {
              finalizeDrawerTurn(latest);
            } else {
              setActiveTurn(latest);
            }
          })
          .catch((err) => {
            if (pollRef.current !== null) {
              window.clearInterval(pollRef.current);
              pollRef.current = null;
            }
            setActiveTurn(null);
            setBusy(false);
            drawerAttachments.restore(files);
            setMessages((prev) => [
              ...prev,
              {
                id: `e-${Date.now()}`,
                role: "assistant",
                content: t("执行出错：{message}", { message: err instanceof Error ? err.message : String(err) }),
                retryPrompt: { text, display },
              },
            ]);
          });
      }, 500);
    } catch (err) {
      setActiveTurn(null);
      setBusy(false);
      drawerAttachments.restore(files);
      const needsProviderConfig = errorCode(err) === "AGENT_NOT_CONFIGURED";
      setMessages((prev) => [
        ...prev,
        {
          id: `e-${Date.now()}`,
          role: "assistant",
          content: needsProviderConfig
            ? (err instanceof Error ? err.message : t("未配置可用的本地 Agent 命令行或对话 API Key，请先在「AI 渠道」中配置 Agent 或填入 API Key。"))
            : t("执行出错：{message}", { message: err instanceof Error ? err.message : String(err) }),
          needsProviderConfig,
          retryPrompt: { text, display },
        },
      ]);
    }
  }

  const tabName =
    workspaceTab === "model"
      ? t("3D 模型")
      : workspaceTab === "motion"
        ? t("动作")
        : workspaceTab === "vfx"
          ? t("特效")
          : workspaceTab === "sfx"
            ? t("音效")
            : workspaceTab === "ui"
              ? t("UI 矢量")
              : t("导演台");

  const activeEngineButtonLabel = activeProviderLabel
    ? tc(activeProviderLabel)
    : activeCliLabel || t("配置 AI 渠道");

  return (
    <aside
      className={"as-agent-drawer" + (dragOver ? " is-drag" : "")}
      aria-label={t("全局 AI 助手")}
      onDragOver={(e) => {
        if (hasDraggedFiles(e.dataTransfer)) {
          e.preventDefault();
          e.stopPropagation();
          e.dataTransfer.dropEffect = "copy";
          setDragOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setDragOver(false);
        }
      }}
      onDrop={(e) => {
        if (!hasDraggedFiles(e.dataTransfer)) return;
        e.preventDefault();
        e.stopPropagation();
        setDragOver(false);
        const dropped = extractFilesFromTransfer(e.dataTransfer);
        if (dropped.length > 0) void drawerAttachments.addFiles(dropped);
      }}
      onPaste={(e) => {
        const pasted = extractFilesFromTransfer(e.clipboardData);
        if (pasted.length > 0) {
          e.preventDefault();
          void drawerAttachments.addFiles(pasted);
        }
      }}
    >
      <div className="as-agent-head">
        <div className="as-agent-title">
          <Bot size={16} />
          <strong className="trunc">{t("全局 AI 助手")}</strong>
        </div>
        <div className="as-agent-head-actions">
          <button type="button" className="as-mini-btn" onClick={onOpenKeys} title={t("切换本地 Agent 命令行或配置自有 API Key")}>
            <KeyRound size={12} />
            <span className="trunc">{activeEngineButtonLabel}</span>
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={handleClearConversation}
            title={t("清空对话")}
          >
            <Trash2 size={13} />
          </button>
          <button type="button" className="icon-btn" onClick={onClose} title={t("收起 AI 助手")}>
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="as-agent-context-bar">
        <span>{t("当前：{name}", { name: tabName })}</span>
        <span>{t("帧 F{frame}", { frame: String(frame).padStart(3, "0") })}</span>
        {selectedLabel && <span className="as-ctx-sel trunc">{t("已选：{name}", { name: selectedLabel })}</span>}
        {!activeProviderLabel && activeCliLabel && <span className="as-badge-ok">{t("本地 CLI · MCP")}</span>}
      </div>

      <div className="as-agent-messages">
        {messages.map((m) => (
          <div key={m.id} className={`as-chat-bubble ${m.role}`}>
            {m.role === "assistant" && m.providerName && (
              <div className="as-chat-meta">
                <Sparkles size={11} />
                <span>{m.providerName}</span>
              </div>
            )}
            <div className="as-chat-text">
              {m.id === "welcome"
                ? t("你好！我是 AssetStudio 全局 AI 助手，可以跨工坊调用全部功能：3D 建模与拆件、动作生成与重定向、特效规划、音效合成、UI 矢量绘制以及场景导演。\n\n已自动打通本机 Agent 命令行（经 MCP 操控全功能），也可在「AI 渠道」中接入自有 API Key。")
                : m.display ?? m.content}
            </div>
            {m.toolLogs && m.toolLogs.length > 0 && (
              <div className="as-tool-log-list">
                {m.toolLogs.map((log, idx) => (
                  <div key={idx} className={`as-tool-log ${log.ok ? "ok" : "err"}`}>
                    {log.ok ? <CheckCircle2 size={12} /> : <AlertCircle size={12} />}
                    <Wrench size={11} />
                    <span>{log.summary}</span>
                  </div>
                ))}
              </div>
            )}
            {m.needsProviderConfig && (
              <button type="button" className="as-undo-chip" onClick={onOpenKeys}>
                <KeyRound size={11} /> {t("配置 AI 渠道")}
              </button>
            )}
            {m.canUndo && (
              <button type="button" className="as-undo-chip" onClick={onUndoLast}>
                <RotateCcw size={11} /> {t("撤销本次 AI 场景改动")}
              </button>
            )}
            {m.retryPrompt && (
              <button
                type="button"
                className="as-undo-chip"
                disabled={busy}
                onClick={() => void handleRetryMessage(m.retryPrompt!)}
              >
                <RotateCcw size={11} /> {t("重试")}
              </button>
            )}
          </div>
        ))}
        {busy && (
          <div className="as-chat-bubble assistant as-chat-live">
            <div className="as-live-head">
              <Loader2 size={13} className="spin" />
              <span className="trunc">{activeTurn?.label || t("AI 正在规划并直接操控工作区…")}</span>
              {activeTurn && <span className="as-live-time">{formatTurnElapsed(activeTurn.elapsedSec)}</span>}
              {activeTurn && (
                <button type="button" className="as-mini-btn as-live-stop" onClick={() => void handleStopTurn()}>
                  <Square size={10} />
                  <span>{t("停止")}</span>
                </button>
              )}
            </div>
            {activeTurn && activeTurn.events.length > 0 ? (
              <div className="as-live-feed">
                {activeTurn.events.map((ev) => (
                  <div key={ev.seq} className={`as-live-ev is-${ev.kind}`}>
                    {ev.kind === "tool" ? (
                      <>
                        {ev.ok === undefined ? (
                          <Loader2 size={11} className="spin" />
                        ) : ev.ok ? (
                          <CheckCircle2 size={11} />
                        ) : (
                          <AlertCircle size={11} />
                        )}
                        <Wrench size={11} />
                        <span>{ev.text}</span>
                      </>
                    ) : (
                      <span>{ev.text}</span>
                    )}
                  </div>
                ))}
              </div>
            ) : (
              <div className="as-live-ev is-status">{t("AI 正在规划并直接操控工作区…")}</div>
            )}
          </div>
        )}
        <ConceptDraftList variant="drawer" onSendFeedback={(msg) => void sendPrompt(msg)} />
        <div ref={endRef} />
      </div>

      <div className="as-agent-quick">
        {quickPrompts(t).map((q) => (
          <button key={q.prompt} type="button" className="as-quick-chip" disabled={busy} onClick={() => sendPrompt(q.prompt, q.label)}>
            {q.label}
          </button>
        ))}
      </div>

      {(drawerAttachments.attachments.length > 0 || drawerAttachments.uploading) && (
        <div className="as-agent-attach-tray">
          {drawerAttachments.attachments.map((att) => <AttachmentChip key={att.id} file={att} onRemove={() => drawerAttachments.remove(att.id)} />)}
          {drawerAttachments.uploading && (
            <span className="tag outline wa-attach-chip">
              <Loader2 className="i xs spin" aria-hidden="true" />
              <span>{t("正在添加文件…")}</span>
            </span>
          )}
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const picked = Array.from(e.target.files ?? []);
          if (picked.length > 0) void drawerAttachments.addFiles(picked);
          e.target.value = "";
        }}
      />

      <form
        className="as-agent-input-row"
        onSubmit={(e) => {
          e.preventDefault();
          sendPrompt();
        }}
      >
        <button
          type="button"
          className="icon-btn as-attach-btn"
          disabled={busy || drawerAttachments.uploading}
          title={t("附加图片或文件（也可直接 Ctrl+V 粘贴或拖入窗口）")}
          aria-label={t("附加文件")}
          onClick={() => fileInputRef.current?.click()}
        >
          {drawerAttachments.uploading ? <Loader2 size={14} className="spin" /> : <Paperclip size={14} />}
        </button>
        <textarea
          rows={2}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              sendPrompt();
            }
          }}
          placeholder={t("直接告诉 AI 要改什么，也可粘贴或拖入文件（{send} 发送，{newline} 换行）…", { send: "Enter", newline: "Shift+Enter" })}
          disabled={busy}
        />
        <button
          type="submit"
          className="btn-primary as-send-btn"
          disabled={busy || drawerAttachments.uploading || (!input.trim() && drawerAttachments.attachments.length === 0)}
          title={t("发送指令")}
        >
          {busy ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
        </button>
      </form>
    </aside>
  );
}
