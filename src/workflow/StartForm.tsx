import { useEffect, useRef, useState, type RefObject } from "react";
import { ChevronDown, ChevronUp, Loader2, Paperclip } from "lucide-react";
import { errorCode, errorPayload } from "../coreApi";
import { useT } from "../i18n";
import { messageOf } from "../useProduction";
import { FileChips, filesOf, LabelledField, useFiles, type Change } from "./AskedFields";
import { useCredits } from "./credits";
import { markUse, type WorkflowChoice } from "./definitions";
import { declaredField, handedIn, isOpen, wrongWith, type AskedField } from "./fields";
import { requestWorkflowChart } from "./open";
import { priceRule, SentButton } from "./PaidFacts";
import { PaidStart, RefusalBanner, refusalOf, shortOf, type Refusal } from "./PaidStart";
import { startStudioRun } from "./start";
import { chosenOnly, useFilledForm, valueOf, type ChangeForm, type FilledForm } from "./startForms";
import type { PaidWorkflow } from "./types";
import WorkflowPicker from "./WorkflowPicker";

export interface StartFormState {
  paid: PaidWorkflow;
  form: FilledForm;
  change: ChangeForm;
  choice: WorkflowChoice;
  /** The field that is the text box of the workshop, the one of the paper clip, the one that gets what the line over the box
   *  shows as marked, and all others. */
  prompt: AskedField | null;
  pictures: AskedField | null;
  mark: AskedField | null;
  fields: AskedField[];
  /** A start was refused, because it needs an item and none is marked: the line over the box says it. */
  unmarked: boolean;
  value: (field: AskedField) => unknown;
  put: (field: AskedField) => Change;
  /** What is wrong with a field, once a start was tried. */
  said: (field: AskedField) => string;
  /** Files that were dropped or pasted on the box, or picked with the paper clip. */
  files: ReturnType<typeof useFiles>;
  credits: ReturnType<typeof useCredits>;
  starting: boolean;
  forget: () => void;
  start: () => void;
}

/**
 * The start form of the paid workflow that a workshop's picker shows, or null while a free one is chosen. The text box
 * is the workshop's own: what stands in it stays there when another workflow is picked.
 */
export function useStartForm(choice: WorkflowChoice, box: {
  prompt: string;
  /** These words were taken. */
  sent: (text: string) => void;
  /** The item that is marked in the workshop, null when none is. */
  marked: string | null;
}): StartFormState | null {
  const t = useT();
  const paid = choice.offered.find((one) => one.id === choice.chosen)?.paid ?? null;
  const [form, change] = useFilledForm(paid);
  const credits = useCredits(!!paid && paid.access !== "login");
  const [starting, setStarting] = useState(false);
  const going = useRef(false);
  // Picked just now, its form is open; one that comes back with its workshop is as it was left.
  const last = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    if (!choice.chosen && !choice.error) return;  // the lists are still being read
    if (last.current !== undefined && last.current !== choice.chosen) change({ open: true, refusal: null });
    last.current = choice.chosen;
  }, [choice.chosen, choice.error, change]);

  const all = paid ? Object.entries(paid.front.input).map(([id, field]) => declaredField(id, field)) : [];
  const promptField = all.find((f) => f.id === paid!.front.promptField) ?? null;
  const pictures = all.find((f) => f.id !== promptField?.id && paid!.front.input[f.id].box === "pictures") ?? null;
  const marks = paid && markUse(paid), markField = all.find((f) => f.id === marks?.field) ?? null;
  const put = (field: AskedField): Change => (next) => change((now) => ({
    values: { ...now.values, [field.id]: typeof next === "function" ? next(valueOf(now, field)) : next },
  }));
  const files = useFiles(pictures, pictures && form ? valueOf(form, pictures) : null, pictures ? put(pictures) : () => {});
  if (!paid || !form) return null;

  const value = (field: AskedField) => (field === promptField ? box.prompt.trim() : field === markField ? box.marked : valueOf(form, field));
  const wrong = (field: AskedField) => (field === markField ? "" : wrongWith(field, value(field))), unmarked = marks!.needed && !box.marked;
  const said = (field: AskedField) => {
    const told = form.said[field.id];
    return (form.tried && wrong(field)) || (told && told.value === value(field) ? told.reason : "");
  };

  const refuse = async (err: unknown, handed: Record<string, unknown>): Promise<Refusal | null> => {
    if (errorCode(err) !== "WORKFLOW_FORM") return refusalOf(err, paid, credits);
    // The fields say it themselves; what is about none of them is said above.
    const reasons = errorPayload(err)!.fields as Record<string, string>;
    const here = all.filter((f) => f.id in reasons);
    change({ open: true, tried: true, said: Object.fromEntries(here.map((f) => [f.id, { value: handed[f.id], reason: reasons[f.id] }])) });
    return here.length === Object.keys(reasons).length ? null : { text: messageOf(err) };
  };

  const start = async () => {
    // One send is one run and one payment: a second press before the first is answered does nothing.
    if (going.current || files.busy || paid.access !== "per_use" || shortOf(paid, credits.credits) > 0) return;
    change({ refusal: null });
    if (unmarked || all.some(wrong)) return change({ open: true, tried: true });
    going.current = true;
    const handed = Object.fromEntries(all.map((f) => [f.id, value(f)]));
    setStarting(true);
    try {
      const text = box.prompt.trim();
      await startStudioRun(paid.id, {
        ...Object.fromEntries(all.filter((f) => f !== markField).map((f) => [f.id, handedIn(f, handed[f.id])])),
        ...(markField && box.marked ? { context: { assetId: box.marked } } : {}), expectedCredits: paid.price,
      },
        promptField && text ? text.slice(0, 40) : paid.name);
      if (promptField) box.sent(text);
      change((now) => ({ values: chosenOnly(now, all), said: {}, tried: false, open: false }));
    } catch (err) {
      const refusal = await refuse(err, handed);
      change({ refusal });
    } finally {
      going.current = false;
      setStarting(false);
    }
  };

  return {
    paid, form, change, choice, prompt: promptField, pictures, mark: markField, fields: all.filter((f) => f !== promptField && f !== pictures && f !== markField), unmarked: unmarked && form.tried,
    value, put, said, files, credits, starting, forget: () => { change({ refusal: null }); files.clearError(); }, start: () => void start(),
  };
}

/** The start form in the plate of a workshop's box: the tray with the fields, and below it the row that starts. */
export default function StartForm({ state: s, prompt, onPrompt, inputRef, disabled, waits }: {
  state: StartFormState;
  prompt: string;
  onPrompt: (text: string) => void;
  inputRef: RefObject<HTMLInputElement | null>;
  disabled?: boolean;
  /** It can be filled in, but not started yet. */
  waits?: boolean;
}) {
  const t = useT();
  const { paid, form, pictures, files } = s;
  const picker = useRef<HTMLInputElement>(null);
  const root = useRef<HTMLDivElement>(null);
  const off = disabled || s.starting;
  const open = s.fields.filter((f) => isOpen(f, s.value(f))).length;
  const rule = priceRule(paid, t);
  const Fold = form.open ? ChevronDown : ChevronUp;
  // The fields that stand in the row, or over the box, have no room of their own for this.
  const told = [s.mark, s.prompt, pictures].flatMap((f) => (f && s.said(f) ? [t("{field}：{reason}", { field: f.label, reason: s.said(f) })] : []));

  // What has to be corrected comes into view.
  const refused = form.open ? s.fields.find((f) => s.said(f))?.id : undefined;
  useEffect(() => {
    if (refused) root.current?.querySelector(`[data-field="${CSS.escape(refused)}"]`)?.scrollIntoView({ block: "nearest" });
  }, [refused]);

  return (
    <div className="wf-start" ref={root}>
      <RefusalBanner refusal={form.refusal} more={files.error} onClose={s.forget} />
      <section className="wf-start-tray" aria-label={t("「{name}」的表单", { name: paid.name })}>
        <header className="wf-start-head">
          <b className="trunc" title={paid.name}>{paid.name}</b>
          <span className={"wf-start-about " + (form.open ? "trunc" : "wf-start-rule")} title={form.open ? paid.description : undefined}>{form.open ? paid.description : rule}</span>
          {s.credits.credits !== null && <span className="wf-start-balance num">{t("余额 {n} 点", { n: s.credits.credits })}</span>}
          {s.credits.error && <button type="button" className="tag bad" title={s.credits.error} onClick={s.credits.read}>{t("余额没有读到")}</button>}
          <button type="button" className="btn btn-quiet has-icon wf-start-fold" aria-expanded={form.open} aria-label={form.open ? t("收起表单") : open ? t("展开表单，还有 {n} 项要填", { n: open }) : t("展开表单")}
            onClick={() => s.change({ open: !form.open })}><Fold className="i" />{form.open ? t("收起") : open ? t("还有 {n} 项要填", { n: open }) : t("展开")}</button>
        </header>
        {form.open && (
          <>
            {s.fields.length > 0 && (
              <div className="wf-start-fields">
                {s.fields.map((f) => <LabelledField key={f.id} field={f} value={s.value(f)} said={s.said(f)} disabled={off} onChange={s.put(f)} />)}
              </div>
            )}
            <footer className="wf-start-foot">
              <span>{rule}</span>
              <span className="wf-start-links">
                <SentButton front={paid.front} />
                <button type="button" className="btn btn-quiet" 
                  onClick={() => { s.change({ open: false }); requestWorkflowChart({ domain: paid.domain, workflow: paid.id }); }}>{t("流程图")}</button>
              </span>
            </footer>
          </>
        )}
      </section>
      {told.length > 0 && <p className="wf-field-said" role="alert">{told.join("\n")}</p>}
      {pictures && (files.busy || filesOf(s.value(pictures)).length > 0) && (
        <div className="wa-attach-tray"><FileChips value={s.value(pictures)} busy={files.busy} disabled={off} onChange={s.put(pictures)} /></div>
      )}
      <form className="wa-composer-row" onSubmit={(e) => { e.preventDefault(); s.start(); }}>
        {pictures && (
          <>
            <button type="button" className={"ibtn" + (s.said(pictures) ? " is-refused" : "")} title={pictures.label} aria-label={t("选择文件：{name}", { name: pictures.label })} disabled={off || files.busy} onClick={() => picker.current?.click()}>
              {files.busy ? <Loader2 className="i spin" /> : <Paperclip className="i" />}
            </button>
            <input ref={picker} type="file" hidden multiple={pictures.many} accept="image/*"
              onChange={(e) => { const picked = Array.from(e.target.files ?? []); e.target.value = ""; files.take(picked); }} />
          </>
        )}
        {s.prompt ? (
          <label className={"input fill" + (s.said(s.prompt) ? " is-invalid" : "")}>
            <input ref={inputRef} type="text" autoComplete="off" aria-label={s.prompt.label} aria-invalid={!!s.said(s.prompt) || undefined} placeholder={s.prompt.label} title={s.prompt.label} value={prompt} disabled={off} onChange={(e) => onPrompt(e.target.value)} />
          </label>
        ) : <span className="spacer" />}
        <WorkflowPicker choice={s.choice} disabled={off} />
        <PaidStart paid={paid} credits={s.credits.credits} starting={s.starting} disabled={disabled || waits || files.busy} />
      </form>
    </div>
  );
}
