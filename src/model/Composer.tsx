import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Layers,
  Loader2,
  MousePointerClick,
  Paperclip,
  Plus,
  RotateCcw,
  Scissors,
  Send,
  Sparkles,
  Square,
  Wand2,
  Wrench,
  X,
} from "lucide-react";
import {
  extractFilesFromTransfer,
  hasDraggedFiles,
  type AgentAttachment,
} from "../agentAttachments";
import { formatTurnElapsed, type AgentLiveTurn } from "../agentTurn";
import { useT } from "../i18n";
import { AttachmentChip } from "../AttachmentChip";
import { CheckRow } from "../shell/Plate";
import { STANDARD_MODEL, useWorkflowChoice } from "../workflow/definitions";
import StartForm, { useStartForm } from "../workflow/StartForm";
import { WorkflowSelect } from "../workflow/WorkflowPicker";
import type { ViewportVisualSnip } from "../ModelViewer";

export interface ComposerProps {
  /** Whether a 3D model is currently loaded in the viewport (affects placeholder hint only). */
  hasModel: boolean;
  prompt: string;
  onPrompt: (text: string) => void;
  inputRef: RefObject<HTMLInputElement | null>;
  refImage: { name: string; dataUrl: string } | null;
  onPickImage: () => void;
  onClearImage: () => void;
  onFiles: (files: File[]) => void;
  attachments?: AgentAttachment[];
  uploadingFiles?: boolean;
  onRemoveAttachment?: (id: string) => void;
  onClearAttachments?: () => void;
  busy: boolean;
  submitLabel: string;
  submitTitle?: string;
  onSubmit: () => void;
  /** Agent part-splitting from the attached image (shown while an image is attached). */
  components?: { blocker: string; onStart: () => void };
  /** Submitting starts a new model instead of a change of the shown one. */
  startsNew?: boolean;
  forceFourViews: boolean;
  onForceFourViews: (checked: boolean) => void;
  /** A job is running: shortcut to its drawer. */
  onOpenJobs?: () => void;
  canSnip: boolean;
  onSnip: () => void;
  pickMode: boolean;
  onPickMode: () => void;
  /** Snip shots and picked parts attach visual context to the unified prompt. */
  snips: ViewportVisualSnip[];
  onRemoveSnip: (id: string) => void;
  onClearSnips: () => void;
  onZoomSnip: (url: string) => void;
  pickedParts: string[];
  partLabel: (id: string) => string;
  onRemovePart: (id: string) => void;
  onClearParts: () => void;
  /** Live Agent conversation transcript docked above the composer input row. */
  liveTurn?: AgentLiveTurn | null;
  turnOpen?: boolean;
  onToggleTurn?: () => void;
  onCancelTurn?: () => void;
  onRetryTurn?: () => void;
  onDismissTurn?: () => void;
  /** Workflow feed and approval bars above everything else in the plate. */
  top?: ReactNode;
  topState?: "" | "gate" | "failed";
}

/**
 * Unified 3D workshop composer bar under the stage: live Agent session feed, attach image, snip and pick toggles,
 * a single prompt input that fills the width, and submit. The Agent infers create vs. modify
 * directly from the user's message and viewport context without a manual mode dropdown.
 */
export default function Composer(p: ComposerProps) {
  const t = useT();
  const [drag, setDrag] = useState(false);
  const feedRef = useRef<HTMLDivElement>(null);
  const workflow = useWorkflowChoice("model_3d", p.startsNew ? "prompt" : "edit");
  // A paid workflow has a start form of its own in place of what the free ones take.
  const paid = useStartForm(workflow, p);
  const takeFiles = paid ? paid.files.take : p.onFiles;
  const local = p.snips.length > 0 || p.pickedParts.length > 0;
  const attachments = p.attachments ?? [];
  const hasAttachments = attachments.length > 0 || Boolean(p.uploadingFiles);
  const hasSession = Boolean(p.liveTurn);
  const turn = p.liveTurn ?? null;
  const turnRunning = turn?.status === "running";

  useEffect(() => {
    if (p.turnOpen && feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [p.turnOpen, turn?.events.length, turn?.status, turn?.reply]);

  const quick = p.snips.length > 0
    ? [
        { label: t("修掉红圈穿模"), text: "红圈标出的部件穿模打架了，请重新分层贴合并消除穿模" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("悬浮部件贴合"), text: "红圈里的零件浮空没有支撑，请加上轴柱并贴合到主体上" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("摆正对齐"), text: "红圈里的结构歪斜了，请摆正对齐" /* i18n-ignore: text sent to the AI as an instruction */ },
      ]
    : [
        { label: t("修复穿模"), text: "修复穿模问题，适当缩小并往里收齐" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("摆正对齐"), text: "摆正对齐，消除歪斜" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("更亮金属"), text: "金属更亮更抛光" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("移除部件"), text: "删除选中部件" /* i18n-ignore: text sent to the AI as an instruction */ },
      ];

  const placeholder = p.snips.length > 0
    ? t("说明红圈里要改哪里（也可留空直接让 AI 按图修改）…")
    : p.pickedParts.length > 0
      ? t("输入对高亮组件的修改意见…")
      : p.refImage || attachments.length > 0
        ? t("补充说明或留空直接发送给 Agent（可继续粘贴/拖入文件）…")
        : p.hasModel
          ? t("告诉 Agent 要修改当前模型哪里，或直接描述新建、粘贴/拖入文件…")
          : t("描述想生成的 3D 模型，或直接粘贴、拖入参考图与文件…");

  const canSubmit = !p.busy && !p.uploadingFiles && (Boolean(p.prompt.trim()) || Boolean(p.refImage) || p.snips.length > 0 || attachments.length > 0);
  const lastEvent = turn && turn.events.length > 0 ? turn.events[turn.events.length - 1] : null;
  const showFinalReply = Boolean(
    turn &&
      turn.status === "completed" &&
      turn.reply.trim() &&
      !(lastEvent && lastEvent.kind === "message" && lastEvent.text.trim() === turn.reply.trim()),
  );
  const turnStatusLabel = !turn
    ? ""
    : turn.status === "running"
      ? t("执行中")
      : turn.status === "completed"
        ? t("已完成")
        : turn.status === "cancelled"
          ? t("已停止")
          : t("执行失败");

  return (
    <section
      className={"plate composer" + (p.top ? " has-wf" + (p.topState ? " is-" + p.topState : "") : paid || local || hasAttachments || hasSession ? " has-tray" : "") + (drag ? " is-drag" : "")}
      aria-label={local ? t("视口圈选看图微调") : t("快捷创作与看图微调")}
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
        const files = extractFilesFromTransfer(e.dataTransfer);
        if (files.length > 0) takeFiles(files);
      }}
      onPaste={(e) => {
        const files = extractFilesFromTransfer(e.clipboardData);
        if (files.length > 0) {
          e.preventDefault();
          takeFiles(files);
        }
      }}
    >
      {p.top}
      {turn && (
        <div className="composer-session" aria-live="polite">
          <div className="composer-session-head">
            <span className={"dot " + (turnRunning ? "tally" : turn.status === "completed" ? "ok" : "bad")} />
            <span className="composer-session-title">{turn.label}</span>
            <span className={"tag " + (turnRunning ? "warn" : turn.status === "completed" ? "ok" : "bad")}>
              {turnStatusLabel}
            </span>
            <span className="num dim composer-session-time">{formatTurnElapsed(turn.elapsedSec)}</span>
            {!p.turnOpen && lastEvent && (
              <span className="trunc dim composer-session-preview">{lastEvent.text}</span>
            )}
            <span className="spacer" />
            {turnRunning && p.onCancelTurn && (
              <button type="button" className="btn btn-quiet has-icon composer-session-btn" onClick={p.onCancelTurn}>
                <Square className="i xs" />{t("停止")}
              </button>
            )}
            {!turnRunning && p.onRetryTurn && (
              <button type="button" className="btn btn-quiet has-icon composer-session-btn" onClick={p.onRetryTurn}>
                <RotateCcw className="i xs" />{t("重试")}
              </button>
            )}
            {p.onToggleTurn && (
              <button
                type="button"
                className="ibtn cmp"
                aria-label={p.turnOpen ? t("收起会话日志") : t("展开会话日志")}
                title={p.turnOpen ? t("收起会话日志") : t("展开会话日志")}
                onClick={p.onToggleTurn}
              >
                {p.turnOpen ? <ChevronDown className="i sm" /> : <ChevronUp className="i sm" />}
              </button>
            )}
            {!turnRunning && p.onDismissTurn && (
              <button
                type="button"
                className="ibtn cmp"
                aria-label={t("关闭会话")}
                title={t("关闭会话")}
                onClick={p.onDismissTurn}
              >
                <X className="i sm" />
              </button>
            )}
          </div>
          {p.turnOpen && (
            <div ref={feedRef} className="composer-session-body">
              <div className="composer-ev is-user">
                <span className="composer-ev-role">{t("指令")}</span>
                <span className="composer-ev-text">{turn.prompt}</span>
              </div>
              {turn.events.map((ev) => (
                <div key={ev.seq} className={`composer-ev is-${ev.kind}`}>
                  {ev.kind === "tool" ? (
                    <>
                      {ev.ok === undefined ? (
                        <Loader2 className="i xs spin" />
                      ) : ev.ok ? (
                        <CheckCircle2 className="i xs ok" />
                      ) : (
                        <AlertCircle className="i xs bad" />
                      )}
                      <Wrench className="i xs dim" />
                      <span className="mono composer-ev-text">{ev.text}</span>
                    </>
                  ) : ev.kind === "error" ? (
                    <>
                      <AlertCircle className="i xs bad" />
                      <span className="composer-ev-text">{ev.text}</span>
                    </>
                  ) : (
                    <span className="composer-ev-text">{ev.text}</span>
                  )}
                </div>
              ))}
              {showFinalReply && (
                <div className="composer-ev is-message">
                  <span className="composer-ev-text">{turn.reply}</span>
                </div>
              )}
              {turnRunning && (
                <div className="composer-ev is-status">
                  <Loader2 className="i xs spin" />
                  <span className="composer-ev-text">
                    {turn.events.length === 0
                      ? t("正在启动 {agent} 并等待实时输出…", { agent: turn.label })
                      : t("{agent} 正在继续执行…", { agent: turn.label })}
                  </span>
                </div>
              )}
            </div>
          )}
        </div>
      )}
      {paid ? <StartForm state={paid} prompt={p.prompt} onPrompt={p.onPrompt} inputRef={p.inputRef} disabled={p.busy} /> : <>
        {hasAttachments && (
          <div className="composer-tray wa-attach-tray">
            {attachments.map((att) => <AttachmentChip key={att.id} file={att} onRemove={p.onRemoveAttachment && (() => p.onRemoveAttachment?.(att.id))} />)}
            {p.uploadingFiles && (
              <span className="tag outline wa-attach-chip">
                <Loader2 className="i xs spin" aria-hidden="true" />
                <span>{t("正在添加文件…")}</span>
              </span>
            )}
            {attachments.length > 1 && p.onClearAttachments && (
              <button type="button" className="btn btn-quiet" onClick={p.onClearAttachments}>
                {t("清空")}
              </button>
            )}
          </div>
        )}
        {local && (
          <div className="composer-tray">
            {p.snips.map((snip, idx) => (
              <span key={snip.id} className="composer-snip">
                <button type="button" className="composer-snip-img" title={t("点击放大查看红圈标注特写")} onClick={() => p.onZoomSnip(snip.imageDataUrl)}>
                  <img src={snip.imageDataUrl} alt={snip.label} />
                  <span className="num">#{idx + 1}</span>
                </button>
                <button type="button" className="ibtn cmp" aria-label={t("移除 {name}", { name: snip.label })} onClick={() => p.onRemoveSnip(snip.id)}>
                  <X className="i sm" />
                </button>
              </span>
            ))}
            {p.snips.length > 0 && (
              <button type="button" className="chip outline" title={t("旋转到另一个角度（如背面）后再追加一张标注特写")} onClick={p.onSnip}>
                <Plus className="i sm" />{t("再截一张")}
              </button>
            )}
            {p.snips.length > 0 && <button type="button" className="btn btn-quiet" onClick={p.onClearSnips}>{t("清空截图")}</button>}
            {p.pickedParts.length > 0 && (
              <>
                <span className="composer-tray-label"><Sparkles className="i sm" />{t("已高亮组件：")}</span>
                {p.pickedParts.map((pid) => (
                  <span key={pid} className="tag outline" title={pid}>
                    {p.partLabel(pid)}
                    <button type="button" className="composer-tag-x" aria-label={t("移除 {name}", { name: pid })} onClick={() => p.onRemovePart(pid)}>
                      <X className="i" />
                    </button>
                  </span>
                ))}
                <button type="button" className="btn btn-quiet" onClick={p.onClearParts}>{t("清空")}</button>
              </>
            )}
            <span className="spacer" />
            <div className="chips">
              {quick.map((q) => (
                <button key={q.label} type="button" className="chip outline" disabled={p.busy} onClick={() => p.onPrompt(q.text)}>
                  {q.label}
                </button>
              ))}
            </div>
          </div>
        )}
        <form
          className="composer-row"
          onSubmit={(e) => {
            e.preventDefault();
            p.onSubmit();
          }}
        >
          {p.refImage ? (
            <span className="composer-ref" title={t("参考图：{name}", { name: p.refImage.name })}>
              <img src={p.refImage.dataUrl} alt={p.refImage.name} />
              <button type="button" className="composer-ref-x" aria-label={t("移除参考图")} onClick={p.onClearImage}>
                <X className="i" />
              </button>
            </span>
          ) : (
            <button type="button" className="ibtn" disabled={p.busy || p.uploadingFiles}
              title={t("附加图片或文件（也可直接 Ctrl+V 粘贴或拖入输入框）")} aria-label={t("附加文件")} onClick={p.onPickImage}>
              {p.uploadingFiles ? <Loader2 className="i spin" /> : <Paperclip className="i" />}
            </button>
          )}
          <button type="button" data-testid="start-snip-btn" className="ibtn" disabled={!p.canSnip}
            title={t("冻结当前特写角度，画红圈或拉红框让 AI 按图局部修改")} aria-label={t("圈选局部修改")} onClick={p.onSnip}>
            <Scissors className="i" />
          </button>
          <button type="button" className={"ibtn" + (p.pickMode ? " is-on" : "")} disabled={!p.canSnip} aria-pressed={p.pickMode}
            title={t("开启后点击 3D 部件即可高亮选中")} aria-label={p.pickMode ? t("点选组件 · 开") : t("点选组件")} onClick={p.onPickMode}>
            <MousePointerClick className="i" />
          </button>
          {p.onOpenJobs && (
            <button type="button" className="ibtn" title={t("建模任务与质检")} aria-label={t("建模任务与质检")} onClick={p.onOpenJobs}>
              <Wand2 className="i" />
            </button>
          )}
          <label className="input fill">
            <input
              ref={p.inputRef}
              type="text"
              name="quickModelPrompt"
              autoComplete="off"
              aria-label={t("向 3D 建模 Agent 发送新建或修改指令")}
              value={p.prompt}
              onChange={(e) => p.onPrompt(e.target.value)}
              placeholder={placeholder}
              disabled={p.busy}
            />
            <span className="kbd" aria-hidden="true">↵</span>
          </label>
          {!local && p.components && (
            <button type="button" className="btn btn-secondary has-icon" disabled={!!p.components.blocker || p.busy}
              title={p.components.blocker || t("通过已配置的生图扩展逐件生成四视图，核对后分件建模")} onClick={p.components.onStart}>
              <Layers className="i" />{t("Agent 拆件")}
            </button>
          )}
          {p.startsNew && workflow.chosen === STANDARD_MODEL && (
            <div className="composer-views" title={t("每种零件都生成四视图，即使无人托管也不跳过。需要生图渠道，会增加耗时和生图用量。")}>
              <CheckRow checked={p.forceFourViews} onChange={p.onForceFourViews} disabled={p.busy}>
                {t("强制生成四视图")}
              </CheckRow>
            </div>
          )}
          <WorkflowSelect choice={workflow} disabled={p.busy} />
          <button type="submit" className="btn btn-secondary has-icon" title={p.submitTitle} disabled={!canSubmit}>
            {local ? <Sparkles className="i" /> : <Send className="i" />}
            {p.submitLabel}
          </button>
        </form>
      </>}
    </section>
  );
}
