import { WorkflowSlot } from "./workflow/WorkflowLayer";
import { useCallback, useEffect, useRef, useState } from "react";
import { useTabChoice } from "./workflow/tabChoice";
import { AlertCircle, CheckCircle2, ChevronDown, ChevronUp, ListPlus, Loader2, Paperclip, Plus, RotateCcw, Send, Sparkles, Square, Wrench, X } from "lucide-react";
import { apiJson } from "./coreApi";
import { startStudioRun } from "./workflow/start";
import { TO_AGENT, useWorkflowChoice } from "./workflow/definitions";
import { WorkflowSelect } from "./workflow/WorkflowPicker";
import type { WorkflowDomain } from "./workflow/types";
import { useT } from "./i18n";
import { AttachmentChip } from "./AttachmentChip";
import {
  extractFilesFromTransfer,
  hasDraggedFiles,
  toAttachmentPayloads,
  useAgentAttachments,
  type AgentAttachment,
} from "./agentAttachments";
import {
  cancelAgentTurn,
  fetchAgentTurn,
  formatTurnElapsed,
  listAgentTurns,
  retryAgentTurn,
  startWorkshopAgentTurn,
  type AgentLiveTurn,
  type WorkshopAgentScope,
} from "./agentTurn";

export interface UseWorkshopAgentOptions {
  scope: WorkshopAgentScope;
  onCompleted?: (turn: AgentLiveTurn) => void | Promise<void>;
  onError?: (msg: string) => void;
}

export interface WorkshopAgentState {
  turn: AgentLiveTurn | null;
  open: boolean;
  setOpen: (v: boolean) => void;
  busy: boolean;
  activeCliLabel: string | null;
  attachments: AgentAttachment[];
  uploadingFiles: boolean;
  addFiles: (files: File[]) => Promise<void>;
  removeAttachment: (id: string) => void;
  clearAttachments: () => void;
  start: (prompt: string, context?: Record<string, unknown>) => Promise<void>;
  cancel: () => Promise<void>;
  retry: () => Promise<void>;
  dismiss: () => void;
}

/**
 * Single shared hook powering live local-CLI MCP Agent turns across every workshop
 * (motion / vfx / sfx / ui / scene). One engine, scoped MCP tools only.
 */
export function useWorkshopAgent({ scope, onCompleted, onError }: UseWorkshopAgentOptions): WorkshopAgentState {
  const [turn, setTurn] = useState<AgentLiveTurn | null>(null);
  const [open, setOpen] = useState(true);
  const [starting, setStarting] = useState(false);
  const [activeCliLabel, setActiveCliLabel] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);
  const handledIdRef = useRef<string | null>(null);
  const onCompletedRef = useRef(onCompleted);
  const onErrorRef = useRef(onError);
  onCompletedRef.current = onCompleted;
  onErrorRef.current = onError;
  const files = useAgentAttachments({ onError: (msg) => onErrorRef.current?.(msg) });

  const stopPoll = useCallback(() => {
    if (pollRef.current !== null) {
      window.clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  const finalize = useCallback(async (finished: AgentLiveTurn) => {
    if (handledIdRef.current === `${finished.id}:${finished.retryCount ?? 0}`) return;
    handledIdRef.current = `${finished.id}:${finished.retryCount ?? 0}`;
    stopPoll();
    if (finished.status === "completed") {
      await onCompletedRef.current?.(finished);
    } else if (finished.status === "failed" && finished.error) {
      onErrorRef.current?.(finished.error);
    }
  }, [stopPoll]);

  const startPoll = useCallback((turnId: string) => {
    stopPoll();
    let failing = false;
    const tick = async () => {
      try {
        const snap = await fetchAgentTurn(turnId);
        failing = false;
        setTurn(snap);
        if (snap.status !== "running") {
          await finalize(snap);
        }
      } catch (err) {
        // The turn runs in the daemon, so one failed query says nothing about it: report the first failure of a row
        // and keep asking. Only a turn the daemon does not know ends the polling.
        const gone = (err as { status?: number }).status === 404;
        if (gone) {
          stopPoll();
          setTurn(null);
        }
        if (!failing || gone) onErrorRef.current?.(err instanceof Error ? err.message : String(err));
        failing = true;
      }
    };
    pollRef.current = window.setInterval(() => {
      void tick();
    }, 700);
  }, [finalize, stopPoll]);

  useEffect(() => stopPoll, [stopPoll]);

  useEffect(() => {
    let alive = true;
    const loadCli = () => {
      void apiJson<{ activeCliLabel?: string | null; activeCli?: string | null }>("/production/agent-model/capabilities")
        .then((r) => {
          if (alive) setActiveCliLabel(r.activeCliLabel || r.activeCli || null);
        })
        .catch(() => {
          if (alive) setActiveCliLabel(null);
        });
    };
    loadCli();
    window.addEventListener("studio-agent-cli-updated", loadCli);
    return () => {
      alive = false;
      window.removeEventListener("studio-agent-cli-updated", loadCli);
    };
  }, []);

  // Restore any running or failed/cancelled turn for this workshop on mount / reload.
  useEffect(() => {
    let alive = true;
    void listAgentTurns(scope, 1)
      .then((turns) => {
        if (!alive || !turns.length) return;
        const latest = turns[0];
        if (latest.status === "running") {
          setTurn(latest);
          setOpen(true);
          startPoll(latest.id);
        } else if (latest.status === "failed" || latest.status === "cancelled") {
          handledIdRef.current = `${latest.id}:${latest.retryCount ?? 0}`;
          setTurn(latest);
          setOpen(false);
        }
      })
      .catch((err) => {
        if (alive) onErrorRef.current?.(err instanceof Error ? err.message : String(err));
      });
    return () => {
      alive = false;
    };
  }, [scope, startPoll]);

  const start = useCallback(async (prompt: string, context?: Record<string, unknown>) => {
    const text = prompt.trim();
    const attPayloads = toAttachmentPayloads(files.attachments);
    if ((!text && attPayloads.length === 0) || starting || turn?.status === "running") return;
    setStarting(true);
    try {
      const mergedContext = attPayloads.length > 0
        ? { ...(context ?? {}), attachments: attPayloads }
        : context;
      const started = await startWorkshopAgentTurn({ scope, prompt: text, context: mergedContext });
      handledIdRef.current = null;
      setTurn(started);
      setOpen(true);
      files.clear();
      if (started.status !== "running") {
        await finalize(started);
      } else {
        startPoll(started.id);
      }
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }, [files, finalize, scope, startPoll, starting, turn?.status]);

  const cancel = useCallback(async () => {
    if (!turn || turn.status !== "running") return;
    try {
      const updated = await cancelAgentTurn(turn.id);
      setTurn(updated);
      stopPoll();
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    }
  }, [stopPoll, turn]);

  const retry = useCallback(async () => {
    if (!turn || turn.status === "running" || starting) return;
    setStarting(true);
    try {
      const restarted = await retryAgentTurn(turn.id);
      handledIdRef.current = null;
      setTurn(restarted);
      setOpen(true);
      if (restarted.status !== "running") {
        await finalize(restarted);
      } else {
        startPoll(restarted.id);
      }
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  }, [finalize, startPoll, starting, turn]);

  const dismiss = useCallback(() => {
    if (turn?.status === "running") return;
    stopPoll();
    setTurn(null);
  }, [stopPoll, turn?.status]);

  return {
    turn,
    open,
    setOpen,
    busy: starting || turn?.status === "running",
    activeCliLabel,
    attachments: files.attachments,
    uploadingFiles: files.uploading,
    addFiles: files.addFiles,
    removeAttachment: files.remove,
    clearAttachments: files.clear,
    start,
    cancel,
    retry,
    dismiss,
  };
}

/** Shared live streaming Agent session panel used inside any workshop drawer. */
export function WorkshopAgentSession({
  agent,
}: {
  agent: WorkshopAgentState;
}) {
  const t = useT();
  const feedRef = useRef<HTMLDivElement>(null);
  const { turn, open, setOpen, cancel, retry, dismiss } = agent;
  const running = turn?.status === "running";

  useEffect(() => {
    if (open && feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [open, turn?.events.length, turn?.status, turn?.reply]);

  if (!turn) return null;

  const lastEvent = turn.events.length > 0 ? turn.events[turn.events.length - 1] : null;
  const showReply = Boolean(
    turn.status === "completed" &&
      turn.reply.trim() &&
      !(lastEvent && lastEvent.kind === "message" && lastEvent.text.trim() === turn.reply.trim()),
  );
  const statusLabel =
    turn.status === "running"
      ? t("执行中")
      : turn.status === "completed"
        ? t("已完成")
        : turn.status === "cancelled"
          ? t("已停止")
          : t("执行失败");

  return (
    <div className="wa-session" aria-live="polite">
      <div className="wa-head">
        <span className={"dot " + (running ? "tally" : turn.status === "completed" ? "ok" : "bad")} />
        <span className="wa-title trunc" translate="no">{turn.label}</span>
        <span className={"tag " + (running ? "warn" : turn.status === "completed" ? "ok" : "bad")}>{statusLabel}</span>
        <span className="num dim wa-time">{formatTurnElapsed(turn.elapsedSec)}</span>
        <span className="spacer" />
        {running && (
          <button type="button" className="ibtn cmp" aria-label={t("停止")} title={t("停止")} onClick={() => void cancel()}>
            <Square className="i xs" />
          </button>
        )}
        {!running && (
          <button type="button" className="ibtn cmp" aria-label={t("重试")} title={t("重试")} onClick={() => void retry()}>
            <RotateCcw className="i xs" />
          </button>
        )}
        <button
          type="button"
          className="ibtn cmp"
          aria-label={open ? t("收起会话日志") : t("展开会话日志")}
          title={open ? t("收起会话日志") : t("展开会话日志")}
          onClick={() => setOpen(!open)}
        >
          {open ? <ChevronUp className="i xs" /> : <ChevronDown className="i xs" />}
        </button>
        {!running && (
          <button type="button" className="ibtn cmp" aria-label={t("关闭")} title={t("关闭")} onClick={dismiss}>
            <X className="i xs" />
          </button>
        )}
      </div>
      {open && (
        <div ref={feedRef} className="wa-feed">
          {turn.events.map((ev) => (
            <div key={ev.seq} className={"wa-ev is-" + ev.kind}>
              {ev.kind === "tool" && (
                ev.ok === undefined || ev.ok === null
                  ? <Loader2 className="i xs spin wa-ic" />
                  : ev.ok
                    ? <CheckCircle2 className="i xs wa-ic is-ok" />
                    : <AlertCircle className="i xs wa-ic is-bad" />
              )}
              {ev.kind === "tool" && <Wrench className="i xs wa-ic" />}
              {ev.kind === "error" && <AlertCircle className="i xs wa-ic is-bad" />}
              <span className="wa-ev-text">{ev.text}</span>
            </div>
          ))}
          {showReply && <div className="wa-ev is-message"><span className="wa-ev-text">{turn.reply}</span></div>}
        </div>
      )}
    </div>
  );
}

export interface WorkshopComposerTag {
  key: string;
  label: string;
  title?: string;
  mono?: boolean;
  onClear?: () => void;
  clearLabel?: string;
}

export interface WorkshopComposerMenuGroup {
  label: string;
  items: Array<{ label: string; text: string }>;
}

export interface WorkshopComposerActiveTarget {
  /** Stable identifier of the currently selected item; changing it re-attaches automatically. */
  key: string;
  /** Short visible label shown inside the detachable context pill (e.g. item name or frame). */
  label: string;
  /** Optional secondary monospace badge (e.g. F021). */
  badge?: string;
  title?: string;
}

/**
 * Single shared bottom-of-stage unified AI composer bar used across Motion, SFX, VFX, UI Vector,
 * and Scene Director workshops (matching 3D Model Studio's bottom Composer grammar).
 * Always visible: shows live Agent session above, detachable active-item context pill (click ×
 * to force brand-new creation, or keep attached so the Agent auto-detects create vs. modify),
 * quick suggestions menu, and Enter-to-send input.
 */
export function WorkshopComposer({
  className = "",
  ariaLabel,
  placeholder,
  placeholderNew,
  prompt,
  onPrompt,
  disabled = false,
  onSubmit,
  agent,
  activeTarget = null,
  tags = [],
  menuGroups = [],
  allowBatch = false,
  submitting,
  associationKey,
  menuTitle,
  workshop,
  boxRunsWorkflow = false,
}: {
  className?: string;
  ariaLabel: string;
  placeholder: string;
  placeholderNew?: string;
  prompt: string;
  onPrompt: (text: string) => void;
  disabled?: boolean;
  onSubmit: (detached: boolean, requests?: string[]) => void;
  allowBatch?: boolean;
  submitting?: {sent:number;total:number}|null;
  associationKey?: string;
  agent: WorkshopAgentState;
  activeTarget?: WorkshopComposerActiveTarget | null;
  tags?: WorkshopComposerTag[];
  menuGroups?: WorkshopComposerMenuGroup[];
  menuTitle?: string;
  /** Whose workflows can be picked for a new request. Without it the box only talks to the agent. */
  workshop?: WorkflowDomain;
  /** New requests always run a workflow and `onSubmit` starts the chosen one; otherwise the agent takes them unless a
      workflow is picked, which this box then starts itself. */
  boxRunsWorkflow?: boolean;
}) {
  const t = useT();
  const workflow = useWorkflowChoice(workshop, "prompt", !boxRunsWorkflow);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const [menuOpen, setMenuOpen] = useState(false);
  const target = activeTarget?.key;
  const [detachedFor, setDetachedFor] = useTabChoice(associationKey, "");
  const detached = !!target && detachedFor === target;
  const setDetached = (value:boolean) => setDetachedFor(value && target ? target : "");
  const priorTarget = useRef(target);
  const [batch, setBatch] = useState(false);
  const [drag, setDrag] = useState(false);
  const menuHostRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const hasAttachments = agent.attachments.length > 0 || agent.uploadingFiles;
  const nonEmptyGroups = menuGroups.filter((g) => g.items.length > 0);
  const effectiveDetached = !activeTarget || detached;
  const effectivePlaceholder = effectiveDetached && placeholderNew ? placeholderNew : placeholder;
  const multiple = allowBatch && batch && effectiveDetached;
  const lines = multiple ? prompt.split(/\r?\n/).map(s=>s.trim()).filter(Boolean) : [];
  const batchError = lines.length > 100 ? t("每批最多 100 条")
    : lines.some(s=>s.length>2000) ? t("每条最多 2000 字")
    : new Set(lines.map(s=>s.normalize("NFKC").replace(/\s+/gu,"").toLowerCase())).size < lines.length
      ? t("有重复指令，请先修改") : "";
  const canSubmit = !disabled && !starting && !agent.busy && !agent.uploadingFiles && (multiple
    ? lines.length > 0 && !batchError
    : Boolean(prompt.trim()) || agent.attachments.length > 0);

  useEffect(() => {
    // A reload hydrates the scene asynchronously. Only clear an explicit
    // "new" choice after leaving its actual target for a different asset.
    if (target && priorTarget.current && priorTarget.current !== target) {
      if (priorTarget.current === detachedFor) setDetachedFor("");
      setBatch(false);
    }
    if (target) priorTarget.current = target;
  }, [target, detachedFor, setDetachedFor]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: PointerEvent) => {
      if (menuHostRef.current && !menuHostRef.current.contains(e.target as Node)) setMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const pickPrompt = (text: string, forceNew?: boolean) => {
    if (forceNew !== undefined) setDetached(forceNew);
    onPrompt(text);
    setMenuOpen(false);
    inputRef.current?.focus();
  };

  const submit = () => {
    const own = !boxRunsWorkflow && effectiveDetached && workflow.chosen !== TO_AGENT ? workflow.chosen : null;
    if (!own) return onSubmit(effectiveDetached, multiple ? lines : undefined);
    if (workflow.blocked) return setStartError(workflow.blocked);
    const text = prompt.trim();
    setStarting(true);
    setStartError("");
    void startStudioRun(own, { prompt: text, attachments: toAttachmentPayloads(agent.attachments) }, (text || agent.attachments[0].name).slice(0, 40))
      .then(() => { onPrompt(""); agent.clearAttachments(); })
      .catch((err) => setStartError(err instanceof Error ? err.message : String(err)))
      .finally(() => setStarting(false));
  };

  return (
    <section
      className={`plate composer wa-composer${agent.turn || hasAttachments ? " has-session" : ""}${drag ? " is-drag" : ""}${className ? " " + className : ""}`}
      aria-label={ariaLabel}
      onDragOver={(e) => {
        if (hasDraggedFiles(e.dataTransfer)) {
          e.preventDefault();
          e.stopPropagation();
          e.dataTransfer.dropEffect = "copy";
          setDrag(true);
        }
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setDrag(false);
        }
      }}
      onDrop={(e) => {
        if (!hasDraggedFiles(e.dataTransfer)) return;
        e.preventDefault();
        e.stopPropagation();
        setDrag(false);
        const dropped = extractFilesFromTransfer(e.dataTransfer);
        if (dropped.length > 0) void agent.addFiles(dropped);
      }}
      onPaste={(e) => {
        const pasted = extractFilesFromTransfer(e.clipboardData);
        if (pasted.length > 0) {
          e.preventDefault();
          void agent.addFiles(pasted);
        }
      }}
    >
      <WorkflowSlot name="top" />
      <WorkshopAgentSession agent={agent} />
      {startError && (
        <div className="banner error" role="alert">
          <div className="fill"><div className="b">{startError}</div></div>
          <button type="button" className="ibtn" aria-label={t("关闭提示")} onClick={() => setStartError("")}><X className="i sm" /></button>
        </div>
      )}
      {hasAttachments && (
        <div className="wa-attach-tray">
          {agent.attachments.map((att) => <AttachmentChip key={att.id} file={att} onRemove={() => agent.removeAttachment(att.id)} />)}
          {agent.uploadingFiles && (
            <span className="tag outline wa-attach-chip">
              <Loader2 className="i xs spin" aria-hidden="true" />
              <span>{t("正在添加文件…")}</span>
            </span>
          )}
          {agent.attachments.length > 1 && (
            <button type="button" className="btn btn-quiet" onClick={agent.clearAttachments}>
              {t("清空")}
            </button>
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
          if (picked.length > 0) void agent.addFiles(picked);
          e.target.value = "";
        }}
      />
      {multiple && (
        <textarea className="wa-batch-text" value={prompt} rows={4}
          disabled={disabled || agent.busy} aria-label={ariaLabel}
          placeholder={t("每行一个特效。确认首件后，其余同时制作。")}
          onChange={e=>onPrompt(e.target.value)}/>
      )}
      <form
        className="wa-composer-row"
        onSubmit={(e) => {
          e.preventDefault();
          if (canSubmit) submit();
        }}
      >
        <button
          type="button"
          className="ibtn"
          title={t("附加图片、视频或文件（也可直接 Ctrl+V 粘贴或拖入输入框）")}
          aria-label={t("附加文件")}
          disabled={disabled || agent.busy || agent.uploadingFiles}
          onClick={() => fileInputRef.current?.click()}
        >
          {agent.uploadingFiles ? <Loader2 className="i spin" /> : <Paperclip className="i" />}
        </button>
        {nonEmptyGroups.length > 0 && (
          <div className="wa-composer-quick" ref={menuHostRef}>
            <button
              type="button"
              className={"ibtn" + (menuOpen ? " is-active" : "")}
              title={menuTitle ?? t("快捷修改或新建示例")}
              aria-label={menuTitle ?? t("快捷修改或新建示例")}
              aria-haspopup="menu"
              aria-expanded={menuOpen}
              disabled={disabled || agent.busy}
              onClick={() => setMenuOpen((v) => !v)}
            >
              <Sparkles className="i" />
            </button>
            {menuOpen && (
              <div className="menu wa-composer-menu" role="menu">
                {nonEmptyGroups.map((group, gi) => (
                  <div key={group.label}>
                    {gi > 0 && <div className="menu-sep" role="separator" />}
                    <div className="menu-label">{group.label}</div>
                    {group.items.map((item) => (
                      <button
                        key={item.label}
                        type="button"
                        role="menuitem"
                        className="menu-item"
                        title={item.text}
                        onClick={() => pickPrompt(item.text)}
                      >
                        <span>{item.label}</span>
                      </button>
                    ))}
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {activeTarget && !detached && (
          <span
            className="tag wa-composer-tag has-clear"
            title={t("已关联「{name}」（Agent 会自动判断新建或修改；点 × 解除关联并强制全新创建）", {
              name: activeTarget.title ?? activeTarget.label,
            })}
          >
            <span className="trunc">{activeTarget.label}</span>
            {activeTarget.badge && <span className="num dim">{activeTarget.badge}</span>}
            <button
              type="button"
              className="wa-composer-tag-x"
              title={t("解除关联，改为全新创建")}
              aria-label={t("解除关联，改为全新创建")}
              onClick={() => {
                setDetached(true);
                inputRef.current?.focus();
              }}
            >
              <X className="i" />
            </button>
          </span>
        )}
        {activeTarget && detached && (
          <button
            type="button"
            className="tag wa-composer-new"
            title={t("当前为全新创建模式（不会修改现有项）；点击重新关联「{name}」", {
              name: activeTarget.title ?? activeTarget.label,
            })}
            onClick={() => {
              setDetached(false);
              inputRef.current?.focus();
            }}
          >
            <Plus className="i" />
            <span>{t("新建")}</span>
          </button>
        )}

        {!detached && tags.map((tag) => (
          <span key={tag.key} className={"tag wa-composer-tag" + (tag.onClear ? " has-clear" : "")} title={tag.title ?? tag.label}>
            <span className={tag.mono ? "num" : "trunc"}>{tag.label}</span>
            {tag.onClear && (
              <button
                type="button"
                className="wa-composer-tag-x"
                aria-label={tag.clearLabel ?? t("移除")}
                onClick={tag.onClear}
              >
                <X className="i" />
              </button>
            )}
          </span>
        ))}

        {effectiveDetached && allowBatch && (
          <button type="button" className="ibtn" title={t("批量新建")} aria-label={t("批量新建")}
            aria-pressed={multiple} disabled={disabled || agent.busy}
            onClick={()=>setBatch(v=>!v)}>
            <ListPlus className="i"/>
          </button>
        )}
        {multiple ?
          <span className={"wa-batch-hint trunc"+(batchError?" warn":"")} role="status">
            {batchError || (hasAttachments ? t("共用附件，确认首件后其余同时制作") : t("每行一个特效，确认首件后其余同时制作"))}
          </span> : <label className="input fill">
          <input
            ref={inputRef}
            type="text"
            aria-label={ariaLabel}
            placeholder={effectivePlaceholder}
            value={prompt}
            disabled={disabled || agent.busy}
            onChange={(e) => onPrompt(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.nativeEvent.isComposing && canSubmit) {
                e.preventDefault();
                submit();
              }
            }}
          />
        </label>}

        {effectiveDetached && <WorkflowSelect choice={workflow} agent={!boxRunsWorkflow} disabled={disabled || agent.busy || starting} />}
        <button type="submit" className="btn btn-primary has-icon" disabled={!canSubmit}>
          {submitting || starting ? <Loader2 className="i spin" aria-hidden="true"/> : <Send className="i" />}
          {submitting ? <span role="status">{t("提交中")}{submitting.total>1 ? ` · ${submitting.sent}/${submitting.total}` : ""}</span>
            : starting ? t("提交中") : agent.busy ? t("执行中…") : multiple
              ? t("交给 Agent · {n} 条", {n:lines.length}) : t("交给 Agent")}
        </button>
      </form>
    </section>
  );
}
