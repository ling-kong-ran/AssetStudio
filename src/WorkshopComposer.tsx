import { useRef, useState } from "react";
import { Box, Loader2, Paperclip, Send, X } from "lucide-react";
import { AttachmentChip } from "./AttachmentChip";
import { extractFilesFromTransfer, hasDraggedFiles, toAttachmentPayloads } from "./agentAttachments";
import { useT } from "./i18n";
import { FieldControl } from "./workflow/AskedFields";
import { wrongWith } from "./workflow/fields";
import { chosenWorkflow, useWorkflowChoice } from "./workflow/definitions";
import Marks, { type Mark, type MarkedThing, type MarkItem } from "./workflow/Marks";
import QuickMenu, { type QuickGroup } from "./workflow/QuickMenu";
import { startStudioRun } from "./workflow/start";
import StartForm, { useStartForm } from "./workflow/StartForm";
import type { WorkflowDomain, WorkflowRunDetail } from "./workflow/types";
import { useBoxDraft } from "./workflow/useBoxDraft";
import { useAnswering, useFollowed, WorkflowSlot } from "./workflow/WorkflowLayer";
import WorkflowPicker from "./workflow/WorkflowPicker";

/** One line about a finished run, for the workshop's notice. */
export function runNotice(run: WorkflowRunDetail, fallback: string): string {
  const said = typeof run.digest?.summary === "string" ? run.digest.summary.replace(/[#*`]/g, "").trim() : "";
  return said ? said.slice(0, 72) : fallback;
}

/** The mark of a workshop that has no items to mark. */
const NO_MARK: Mark = { on: false, id: null, set: () => {} };

/**
 * The input box at the bottom of every workshop but the 3D one, which has more to attach. The line over it says what the
 * request will do (Marks); the request goes to the same workflow either way, with the marked item or without. A paid
 * workflow has its start form in the box's place. The run itself is shown by the workshop's WorkflowLayer.
 */
export function WorkshopComposer({
  workshop,
  className = "",
  ariaLabel,
  placeholder,
  placeholderNew,
  prompt,
  onPrompt,
  disabled = false,
  waits = false,
  mark = NO_MARK,
  item = null,
  things = [],
  onClearThings = () => {},
  notice,
  context,
  markContext,
  menuGroups = [],
  menuTitle,
}: {
  workshop: WorkflowDomain;
  className?: string;
  ariaLabel: string;
  placeholder: string;
  placeholderNew?: string;
  prompt: string;
  onPrompt: (text: string) => void;
  disabled?: boolean;
  /** The workshop saves something the request may be about: it can be written, and sent as soon as that is done. */
  waits?: boolean;
  mark?: Mark;
  /** What is on the stage, marked or not. */
  item?: MarkItem | null;
  /** What is marked inside the item, and how all of it is taken back. */
  things?: MarkedThing[];
  onClearThings?: () => void;
  /** Something to know before the marked item is changed. */
  notice?: { label: string; title: string };
  /** What the run is told besides the text, and what only a change is told (the marked item first of all). */
  context?: Record<string, unknown>;
  markContext?: Record<string, unknown>;
  menuGroups?: QuickGroup[];
  menuTitle?: string;
}) {
  const t = useT();
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const [drag, setDrag] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const typed = useRef(prompt);
  typed.current = prompt;
  const files = useBoxDraft({ domain: workshop, wf: useFollowed(), marked: mark.id, prompt, onPrompt, onError: setStartError });
  const sending = useRef(false);
  const answering = useAnswering(mark.on, prompt, { taken: files.answered, returned: (text) => { if (!typed.current.trim()) onPrompt(text); }, write: onPrompt });
  const answers = !!answering?.on;
  const hasAttachments = files.attachments.length > 0 || files.uploading;
  const workflow = useWorkflowChoice(workshop);
  // A paid workflow has a start form of its own in place of what the free ones take. An answer goes to its run, whatever is picked.
  const paid = useStartForm(workflow, { prompt, sent: files.sent, marked: mark.id });
  const form = answers ? null : paid;
  const takeFiles = (picked: File[]) => { if (form) form.files.take(picked); else void files.addFiles(picked); };
  const makesNew = !answers && !mark.on;
  const shownPlaceholder = answers ? t("写下这个结果要怎么改…") : makesNew && placeholderNew ? placeholderNew : placeholder;
  const filesStay = answers && files.attachments.length > 0;
  const models = { id: "modelIds", type: "model-asset", label: t("模型"), many: true };
  const canChooseModels = workshop === "vfx" && makesNew;
  const modelError = !files.models.length ? "" : !canChooseModels ? t("选中的模型只能用于新建特效，请移除模型或切换到新建")
    : wrongWith(models, files.models) || (new Set(files.models).size < files.models.length ? t("同一模型只需选择一次") : "");
  const canSubmit = !modelError && !disabled && !waits && !starting && !files.uploading && (answers
    ? answering.ready(prompt) && !answering.busy && !filesStay
    : Boolean(prompt.trim()) || files.attachments.length > 0);

  const start = async () => {
    const chosen = await chosenWorkflow(workshop);
    if (chosen === null) return; // its start form has opened meanwhile, with the price
    const text = prompt.trim();
    const attachments = toAttachmentPayloads(files.attachments);
    const about = Object.fromEntries(Object.entries({ ...context, ...(mark.on ? markContext : {}) })
      .filter(([, value]) => value !== undefined && value !== null && value !== ""));
    await startStudioRun(chosen, {
      prompt: text,
      attachments,
      ...(files.models.length ? { modelIds: files.models } : {}),
      ...(Object.keys(about).length > 0 ? { context: about } : {}),
    }, text || attachments[0].name);
    files.sent(text, attachments, null, files.models);
  };

  const submit = async () => {
    if (sending.current) return;
    sending.current = true;
    setStarting(true);
    setStartError("");
    try {
      if (answers) await answering.send(prompt);
      else await start();
    } catch (err) {
      setStartError(err instanceof Error ? err.message : String(err));
    } finally {
      sending.current = false;
      setStarting(false);
    }
  };

  return (
    <section
      className={`plate composer wa-composer${!form && hasAttachments ? " has-files" : ""}${drag ? " is-drag" : ""}${className ? " " + className : ""}`}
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
        if (dropped.length > 0) takeFiles(dropped);
      }}
      onPaste={(e) => {
        const pasted = extractFilesFromTransfer(e.clipboardData);
        if (pasted.length > 0) {
          e.preventDefault();
          takeFiles(pasted);
        }
      }}
    >
      <WorkflowSlot name="top" />
      {!form && startError && (
        <div className="banner error" role="alert">
          <div className="fill"><div className="b">{startError}</div></div>
          <button type="button" className="ibtn" aria-label={t("关闭提示")} onClick={() => setStartError("")}><X className="i sm" /></button>
        </div>
      )}
      {!form && files.models.length > 0 && (
        <div className="vfx-models">
          <div className="vfx-models-heading">
            <Box className="i sm" aria-hidden="true" />
            <span className="fill">{t("直接使用所选模型，无需重新建模")}</span>
            <button type="button" className="btn btn-quiet" disabled={starting} onClick={() => files.setModels([])}>{t("清空")}</button>
          </div>
          <FieldControl field={models} value={files.models} onChange={files.setModels} disabled={disabled || starting} />
          {modelError && <span className="wf-field-said" role="status">{modelError}</span>}
        </div>
      )}
      {!form && hasAttachments && (
        <div className="wa-attach-tray">
          {files.attachments.map((att) => <AttachmentChip key={att.id} file={att} onRemove={() => files.remove(att.id)} />)}
          {files.uploading && (
            <span className="tag outline wa-attach-chip">
              <Loader2 className="i xs spin" aria-hidden="true" />
              <span>{t("正在添加文件…")}</span>
            </span>
          )}
          {files.attachments.length > 1 && (
            <button type="button" className="btn btn-quiet" onClick={files.clear}>
              {t("清空")}
            </button>
          )}
          {filesStay && <span className="tag warn" role="status">{t("答复不能带附件：移除附件，或把它改成新的要求")}</span>}
        </div>
      )}
      <Marks domain={workshop} paid={form?.paid} refused={form?.unmarked} mark={mark} item={item} things={things} answering={answering} onClearThings={onClearThings} disabled={starting || form?.starting}>
        {!answers && mark.on && (!form || form.mark) && notice && <span className="tag warn" title={notice.title}>{notice.label}</span>}
      </Marks>
      {form ? <StartForm state={form} prompt={prompt} onPrompt={onPrompt} inputRef={inputRef} disabled={disabled} waits={waits} /> : <>
        <input
          ref={fileInputRef}
          type="file"
          multiple
          hidden
          onChange={(e) => {
            const picked = Array.from(e.target.files ?? []);
            if (picked.length > 0) void files.addFiles(picked);
            e.target.value = "";
          }}
        />
        <form
          className="wa-composer-row"
          onSubmit={(e) => {
            e.preventDefault();
            if (canSubmit) void submit();
          }}
        >
          <button
            type="button"
            className="ibtn"
            title={t("附加图片、视频或文件（也可直接 Ctrl+V 粘贴或拖入输入框）")}
            aria-label={t("附加文件")}
            disabled={disabled || starting || files.uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {files.uploading ? <Loader2 className="i spin" /> : <Paperclip className="i" />}
          </button>
          {canChooseModels && !files.models.length && (
            <button type="button" className="ibtn" title={t("从素材库选模型")} aria-label={t("从素材库选模型")}
              disabled={disabled || starting} onClick={() => files.setModels([null])}>
              <Box className="i" />
            </button>
          )}
          <QuickMenu groups={menuGroups} title={menuTitle} disabled={disabled || starting} onPick={(text) => { onPrompt(text); inputRef.current?.focus(); }} />

          <label className="input fill">
            <input
              ref={inputRef}
              type="text"
              aria-label={ariaLabel}
              placeholder={shownPlaceholder}
              value={prompt}
              disabled={disabled || starting}
              onChange={(e) => onPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.nativeEvent.isComposing && canSubmit) {
                  e.preventDefault();
                  void submit();
                }
              }}
            />
          </label>

          {!answers && <WorkflowPicker choice={workflow} disabled={disabled || starting} />}
          <button type="submit" className="btn btn-primary has-icon" disabled={!canSubmit}>
            {starting ? <Loader2 className="i spin" aria-hidden="true"/> : <Send className="i" />}
            {starting ? <span role="status">{t("提交中")}</span>
              : answers ? t("答复") : t("交给 Agent")}
          </button>
        </form>
      </>}
    </section>
  );
}
