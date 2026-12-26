import { useEffect, useRef, useState, type ReactNode, type RefObject } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Loader2,
  MousePointerClick,
  Paperclip,
  Plus,
  RotateCcw,
  Scissors,
  Send,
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
import Marks, { type Mark, type MarkedPicture, type MarkedThing, type MarkItem } from "../workflow/Marks";
import QuickMenu from "../workflow/QuickMenu";
import type { Answering } from "../workflow/useWorkflowSurface";
import StartForm, { useStartForm } from "../workflow/StartForm";
import WorkflowPicker from "../workflow/WorkflowPicker";

export interface ComposerProps {
  prompt: string;
  onPrompt: (text: string) => void;
  /** The start form's run has taken these words. */
  onSent: (text: string) => void;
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
  onSubmit: () => void;
  /** Four views of every kind of part, for a new model of the app's own workflow. */
  forceFourViews: boolean;
  onForceFourViews: (checked: boolean) => void;
  mark: Mark;
  /** The model on the stage, marked or not. */
  item: MarkItem | null;
  /** The parts picked and the places circled on it. */
  parts: MarkedThing[];
  snips: MarkedPicture[];
  onClearPicks: () => void;
  answering: Answering | null;
  /** A job is running: shortcut to its drawer. */
  onOpenJobs?: () => void;
  canSnip: boolean;
  onSnip: () => void;
  pickMode: boolean;
  onPickMode: () => void;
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
 * The input box of the 3D workshop: live Agent session feed, what the request will change (Marks), attach image, snip and
 * pick toggles, a single prompt input that fills the width, and submit.
 */
export default function Composer(p: ComposerProps) {
  const t = useT();
  const [drag, setDrag] = useState(false);
  const feedRef = useRef<HTMLDivElement>(null);
  const attachments = p.attachments ?? [];
  const hasAttachments = attachments.length > 0 || Boolean(p.uploadingFiles);
  const turn = p.liveTurn ?? null;
  const turnRunning = turn?.status === "running";

  useEffect(() => {
    if (p.turnOpen && feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight;
    }
  }, [p.turnOpen, turn?.events.length, turn?.status, turn?.reply]);

  const answers = !!p.answering?.on, change = !answers && p.mark.on;
  const workflow = useWorkflowChoice("model_3d");
  // A paid workflow has a start form of its own in place of what the free ones take. An answer goes to its run, whatever is picked.
  const paid = useStartForm(workflow, { prompt: p.prompt, sent: p.onSent, marked: p.mark.id });
  const form = answers ? null : paid;
  const takeFiles = form ? form.files.take : p.onFiles;
  const quick = !change ? [] : p.snips.length > 0
    ? [
        { label: t("修掉红圈穿模"), text: "红圈标出的部件穿模打架了，请重新分层贴合并消除穿模" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("悬浮部件贴合"), text: "红圈里的零件浮空没有支撑，请加上轴柱并贴合到主体上" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("摆正对齐"), text: "红圈里的结构歪斜了，请摆正对齐" /* i18n-ignore: text sent to the AI as an instruction */ },
      ]
    : [
        { label: t("修复穿模"), text: "修复穿模问题，适当缩小并往里收齐" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("摆正对齐"), text: "摆正对齐，消除歪斜" /* i18n-ignore: text sent to the AI as an instruction */ },
        { label: t("更亮金属"), text: "金属更亮更抛光" /* i18n-ignore: text sent to the AI as an instruction */ },
        ...(p.parts.length > 0 ? [{ label: t("移除部件"), text: "删除选中部件" /* i18n-ignore: text sent to the AI as an instruction */ }] : []),
      ];

  const hasFiles = Boolean(p.refImage) || attachments.length > 0;
  const placeholder = answers ? t("写下这个结果要怎么改…")
    : change
      ? p.snips.length > 0 ? t("说明红圈里要改哪里（也可留空直接让 AI 按图修改）…")
        : p.parts.length > 0 ? t("输入对选中部件的修改意见…") : t("描述要怎么改这个模型…")
      : hasFiles ? t("补充说明，或留空直接按参考图做…")
        : t("描述想生成的 3D 模型，或直接粘贴、拖入参考图与文件…");

  const filesStay = answers && hasFiles;
  // A change needs words: neither a picked part nor a reference picture says what to do. A circled place does.
  const enough = !filesStay && (answers ? p.answering!.ready(p.prompt) : Boolean(p.prompt.trim()) || (change ? p.snips.length > 0 : hasFiles));
  const canSubmit = !p.busy && !p.uploadingFiles && !p.answering?.busy && enough;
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
      className={"plate composer" + (p.topState ? " is-" + p.topState : "") + (drag ? " is-drag" : "")}
      aria-label={t("快捷创作与看图微调")}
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
      {!form && (hasAttachments || filesStay) && (
        <div className="wa-attach-tray">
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
          {filesStay && <span className="tag warn" role="status">{t("答复不能带附件：移除附件，或把它改成新的要求")}</span>}
        </div>
      )}
      <Marks domain="model_3d" paid={form?.paid} refused={form?.unmarked} mark={p.mark} item={p.item} things={p.parts} pictures={p.snips} answering={p.answering} onClearThings={p.onClearPicks} disabled={p.busy || form?.starting}>
        {p.snips.length > 0 && !form && (change || p.answering?.takesPicks) && (
          <button type="button" className="mark-switch" title={t("旋转到另一个角度（如背面）后再追加一张标注特写")} onClick={p.onSnip}>
            <Plus className="i xs" />{t("再截一张")}
          </button>
        )}
      </Marks>
      {form ? <StartForm state={form} prompt={p.prompt} onPrompt={p.onPrompt} inputRef={p.inputRef} disabled={p.busy} /> : <form
        className="composer-row"
        onSubmit={(e) => {
          e.preventDefault();
          if (canSubmit) p.onSubmit();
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
        <QuickMenu groups={[{ label: t("快捷修改"), items: quick }]} title={t("快捷修改")} disabled={p.busy} onPick={(text) => { p.onPrompt(text); p.inputRef.current?.focus(); }} />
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
        {!answers && !p.mark.on && workflow.chosen === STANDARD_MODEL && (
          <div className="composer-views" title={t("每种零件都生成四视图，即使无人托管也不跳过。需要生图渠道，会增加耗时和生图用量。")}>
            <CheckRow checked={p.forceFourViews} onChange={p.onForceFourViews} disabled={p.busy}>
              {t("强制生成四视图")}
            </CheckRow>
          </div>
        )}
        {!answers && <WorkflowPicker choice={workflow} disabled={p.busy} />}
        <button type="submit" className="btn btn-primary has-icon" title={change && !enough ? t("写下要改什么，或圈出要改的地方") : undefined} disabled={!canSubmit}>
          {p.busy ? <Loader2 className="i spin" aria-hidden="true" /> : <Send className="i" />}
          {p.busy ? t("提交中") : answers ? t("答复") : t("交给 Agent")}
        </button>
      </form>}
    </section>
  );
}
