import { useEffect, useRef, useState } from "react";
import { Loader2, Paperclip, Plus, Send, Sparkles, X } from "lucide-react";
import { AttachmentChip } from "./AttachmentChip";
import { extractFilesFromTransfer, hasDraggedFiles, toAttachmentPayloads, useAgentAttachments } from "./agentAttachments";
import { useT } from "./i18n";
import { projectDraftKey } from "./projects";
import { STANDARD_VFX, chosenWorkflow, useWorkflowChoice } from "./workflow/definitions";
import { startStudioRun } from "./workflow/start";
import { useTabChoice } from "./workflow/tabChoice";
import type { WorkflowDomain, WorkflowRunDetail } from "./workflow/types";
import { useFollowedRun, useStartsNext, WorkflowSlot } from "./workflow/WorkflowLayer";
import { WorkflowSelect } from "./workflow/WorkflowPicker";
import StartForm, { useStartForm } from "./workflow/StartForm";

/** One line about a finished run, for the workshop's notice. */
export function runNotice(run: WorkflowRunDetail, fallback: string): string {
  const said = typeof run.digest?.summary === "string" ? run.digest.summary.replace(/[#*`]/g, "").trim() : "";
  return said ? said.slice(0, 72) : fallback;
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
 * The input box at the bottom of every workshop. A request about the attached item starts the workshop's workflow for
 * changes, a request without one (or with the item detached) its workflow for something new. The run itself is shown
 * by the workshop's WorkflowLayer.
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
  context,
  editContext,
  activeTarget = null,
  tags = [],
  menuGroups = [],
  associationKey,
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
  /** What the run is told besides the text, and what only a change of the attached item is told (the item first of all). */
  context?: Record<string, unknown>;
  editContext?: Record<string, unknown>;
  associationKey?: string;
  activeTarget?: WorkshopComposerActiveTarget | null;
  tags?: WorkshopComposerTag[];
  menuGroups?: WorkshopComposerMenuGroup[];
  menuTitle?: string;
}) {
  const t = useT();
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState("");
  const [assembly, setAssembly] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const target = activeTarget?.key;
  const [detachedFor, setDetachedFor] = useTabChoice(associationKey, "");
  const detached = !!target && detachedFor === target;
  const setDetached = (value:boolean) => setDetachedFor(value && target ? target : "");
  const priorTarget = useRef(target);
  const [drag, setDrag] = useState(false);
  const menuHostRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const typed = useRef(prompt);
  typed.current = prompt;
  const run = useFollowedRun();
  const draftKey = projectDraftKey("composer." + JSON.stringify([workshop, run ?? null, detached ? null : target ?? null]));
  const files = useAgentAttachments({ onError: setStartError, draftKey });
  const priorKey = useRef<string | null>(null);
  const activeKey = useRef(draftKey);
  activeKey.current = draftKey;
  // Restore on explicit changes of task/target. Never rewrite a controlled input on a status update.
  useEffect(() => {
    const previous = priorKey.current;
    priorKey.current = draftKey;
    try {
      if (previous !== draftKey) {
        const saved = sessionStorage.getItem(draftKey);
        if (saved !== null || previous !== null) {
          onPrompt(saved ?? "");
          return;
        }
      }
      if (prompt) sessionStorage.setItem(draftKey, prompt);
      else sessionStorage.removeItem(draftKey);
    } catch (error) { setStartError(String(error)); }
  }, [draftKey, prompt, onPrompt]);
  const hasAttachments = files.attachments.length > 0 || files.uploading;
  const nonEmptyGroups = menuGroups.filter((g) => g.items.length > 0);
  const effectiveDetached = !activeTarget || detached;
  const starts = effectiveDetached ? "prompt" : "edit";
  const workflow = useWorkflowChoice(workshop, starts);
  useStartsNext(starts);
  // A paid workflow has a start form of its own in place of what the free ones take.
  const paid = useStartForm(workflow, { prompt, onPrompt });
  const takeFiles = (picked: File[]) => { if (paid) paid.files.take(picked); else void files.addFiles(picked); };
  const effectivePlaceholder = effectiveDetached && placeholderNew ? placeholderNew : placeholder;
  const canSubmit = !disabled && !starting && !files.uploading && (Boolean(prompt.trim()) || files.attachments.length > 0);

  useEffect(() => {
    // A reload hydrates the scene asynchronously. Only clear an explicit
    // "new" choice after leaving its actual target for a different asset.
    if (target && priorTarget.current && priorTarget.current !== target && priorTarget.current === detachedFor) setDetachedFor("");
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

  const submit = async () => {
    const text = prompt.trim();
    const attachments = toAttachmentPayloads(files.attachments);
    const about = Object.fromEntries(Object.entries({ ...context, ...(effectiveDetached ? {} : editContext) })
      .filter(([, value]) => value !== undefined && value !== null && value !== ""));
    setStarting(true);
    setStartError("");
    try {
      const chosen = await chosenWorkflow(workshop, starts);
      if (chosen === null) return; // its start form has opened meanwhile, with the price
      await startStudioRun(chosen, {
        prompt: text,
        attachments,
        ...(chosen === STANDARD_VFX && assembly ? { assembly: "plan" } : {}),
        ...(Object.keys(about).length > 0 ? { context: about } : {}),
      }, (text || attachments[0].name).slice(0, 40));
      // What was typed in the meantime stays.
      if (activeKey.current === draftKey && typed.current.trim() === text) onPrompt("");
      for (const file of attachments) files.remove(file.id);
    } catch (err) {
      setStartError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  return (
    <section
      className={`plate composer wa-composer${hasAttachments ? " has-files" : ""}${drag ? " is-drag" : ""}${className ? " " + className : ""}`}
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
      {paid ? <StartForm state={paid} prompt={prompt} onPrompt={onPrompt} inputRef={inputRef} disabled={disabled} /> : <>
        {startError && (
          <div className="banner error" role="alert">
            <div className="fill"><div className="b">{startError}</div></div>
            <button type="button" className="ibtn" aria-label={t("关闭提示")} onClick={() => setStartError("")}><X className="i sm" /></button>
          </div>
        )}
        {hasAttachments && (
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
          </div>
        )}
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
        {workflow.chosen === STANDARD_VFX && (
          <label className="wa-composer-option">
            <input type="checkbox" checked={assembly} onChange={(event) => setAssembly(event.target.checked)} />
            {t("分组件设计（会增加模型调用）")}
          </label>
        )}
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
          {nonEmptyGroups.length > 0 && (
            <div className="wa-composer-quick" ref={menuHostRef}>
              <button
                type="button"
                className={"ibtn" + (menuOpen ? " is-active" : "")}
                title={menuTitle ?? t("快捷修改或新建示例")}
                aria-label={menuTitle ?? t("快捷修改或新建示例")}
                aria-haspopup="menu"
                aria-expanded={menuOpen}
                disabled={disabled || starting}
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

          <label className="input fill">
            <input
              ref={inputRef}
              type="text"
              aria-label={ariaLabel}
              placeholder={effectivePlaceholder}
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

          <WorkflowSelect choice={workflow} disabled={disabled || starting} />
          <button type="submit" className="btn btn-primary has-icon" disabled={!canSubmit}>
            {starting ? <Loader2 className="i spin" aria-hidden="true"/> : <Send className="i" />}
            {starting ? <span role="status">{t("提交中")}</span>
              : t("交给 Agent")}
          </button>
        </form>
      </>}
    </section>
  );
}
