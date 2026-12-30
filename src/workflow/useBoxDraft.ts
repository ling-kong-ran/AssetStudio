import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { useAgentAttachments } from "../agentAttachments";
import { projectDraftKey, useProjects } from "../projects";
import type { WorkflowDomain } from "./types";
import type { WorkflowController } from "./useWorkflow";

/** What a draft is about: the run that is followed and the item that is marked, in a project. */
interface Place {
  key: string;
  project: string;
  run: string | null;
  mark: string | null;
  question?: string;
  step?: string;
  parallel?: string[];
}

/** The one picture that has a place of its own in the box of the 3D workshop. */
export interface SlotPicture { name: string; dataUrl: string }
/** By draft. A picture is too large for the storage of the tab, so a reload loses it. */
interface DraftSlot { picture: SlotPicture | null; models: (string | null)[] }
const newSlot = (): DraftSlot => ({ picture: null, models: [] });
const slots = new Map<string, DraftSlot>();

/** A review belongs to the waiting task, independently of what the library happens to show. */
export function reviewDraftKey(domain: WorkflowDomain, run: string, question: string): string {
  return projectDraftKey("composer." + JSON.stringify([domain, run, null, question]));
}

/**
 * What stands in a workshop's box, words and files, kept for this tab: one draft for each run and each marked item. When
 * another item is marked or another run is followed, their own draft comes up and this one waits for the person to come
 * back. It goes along while the same work goes on: the mark is taken off or put back, a run is begun here or put away, or
 * the run marks what it has made. Words that already wait there come up first; the others come back with what they were
 * written about. A workshop that is opened again has its draft where the person left it.
 */
export function useBoxDraft({ domain, wf, marked, prompt, onPrompt, onError }: {
  domain: WorkflowDomain;
  /** Undefined where no runs are shown. */
  wf: WorkflowController | undefined;
  marked: string | null;
  prompt: string;
  onPrompt: (text: string) => void;
  onError: (message: string) => void;
}) {
  const { loaded } = useProjects();
  // A run that is still being read is not there yet: until then the box is where it was. Undefined before anything was read.
  const followed = !wf || wf.run || wf.idle ? wf?.run?.id ?? null : undefined;
  const project = projectDraftKey(""), box = projectDraftKey("composer." + domain);
  const place = useRef<Place | null | undefined>(undefined);
  if (loaded && place.current === undefined) place.current = lastPlace(box);
  // First what was left comes back, then it goes where the box is now: another run may be shown than when the person left.
  const [back, setBack] = useState(false), arriving = useRef(true);
  const before = place.current ?? null, run = back ? followed : undefined;
  const question = run && run === wf?.run?.id ? wf.selectedQuestion : undefined;
  const pending = wf?.run?.interrupts;
  const current = question && pending?.find(item => item.interruptId === question);
  const step = current ? JSON.stringify([current.runId, current.nodeId]) : undefined;
  // An unanswered draft goes along to a replacement question at the same step.
  // Two coexisting questions always own different drafts, even within one step.
  const parallel = current ? pending?.map(item => item.interruptId) : undefined;
  const switched = before?.question && question && before.question !== question && (
    !step || step !== before.step || pending?.some(item => item.interruptId === before.question)
    || before.parallel?.includes(question)
  );
  const aside = before && (!!before.question !== !!question) &&
    (question || pending?.some(item => item.interruptId === before.question));
  const key = run === undefined ? before?.key : question && run ? reviewDraftKey(domain, run, question)
    : projectDraftKey("composer." + JSON.stringify([domain, run, marked]));
  const made = [wf?.run?.assetId, wf?.run?.digest?.resultId];
  const goesOn = !back || !before || (before.project === project
    && !switched && !aside
    && (!(before.question || question) || before.run === run)
    && (arriving.current || !before.run || !run || before.run === run || run === wf?.began)
    && (question || !before.mark || !marked || before.mark === marked || made.includes(marked)));
  const moved = run !== undefined && before?.key !== key, there = moved ? kept(key!) : null;
  // Words, files and the picture stay together: where other words wait already, nothing goes along.
  const along = !!goesOn && (there === null || there === prompt || (!before && !!prompt));
  const files = useAgentAttachments({ onError, draftKey: key, along });
  const told = useRef(onError), typed = useRef(prompt), came = useRef(prompt);
  told.current = onError;
  typed.current = prompt;

  const [, redraw] = useState(0);
  const slot = useRef<DraftSlot>(newSlot()), slotKey = useRef<string | undefined>(undefined);
  useLayoutEffect(() => {
    const from = slotKey.current;
    if (from === key || key === undefined) return;
    slotKey.current = key;
    const waits = slots.get(key);
    if (!along || waits?.picture || waits?.models.length) slot.current = waits ?? newSlot();
    else if (from !== undefined) slots.delete(from);
    slots.set(key, slot.current);
    redraw((n) => n + 1);
  }, [key, along]);
  /** Puts a picture there, or takes it away. One that is still being read belongs to the draft it was picked for. */
  const setPicture = useCallback((picture: SlotPicture | null | Promise<SlotPicture>) => {
    const held = slot.current;
    void Promise.resolve(picture).then((read) => { held.picture = read; redraw((n) => n + 1); }, (error) => told.current(String(error)));
  }, []);

  const setModels = useCallback((next: unknown) => {
    const value = typeof next === "function" ? next(slot.current.models) : next;
    if (!Array.isArray(value) || value.some(key => key !== null && typeof key !== "string")) {
      throw new TypeError("Expected a list of model ids");
    }
    slot.current.models = value;
    redraw(n => n + 1);
  }, []);

  const { remove } = files;
  // A late reply must never clear another task's draft, even if it has exactly the same text.
  const clearSent = useCallback((words: string, target: string | undefined) => {
    try {
      if (target && sessionStorage.getItem(target)?.trim() === words) sessionStorage.removeItem(target);
    } catch (error) { told.current(String(error)); }
    window.dispatchEvent(new CustomEvent("studio:draft-sent", { detail: { box, words, target } }));
  }, [box]);
  /** What a run has taken leaves the box, also when the workshop was left or opened again meanwhile. What came into it since
   *  stays. */
  const sent = useCallback((words: string, taken: { id: string }[] = [], picture: SlotPicture | null = null, models?: DraftSlot["models"]) => {
    for (const file of taken) remove(file.id);
    if (picture && slot.current.picture === picture) slot.current.picture = null;
    if (models?.length) {
      // The form is usable before the first project/run has loaded and assigned the draft a key.
      if (slot.current.models === models) slot.current.models = [];
      else for (const held of slots.values()) if (held.models === models) held.models = [];
    }
    const last = lastPlace(box);
    clearSent(words, last?.question ? key : last?.key);
  }, [box, remove, clearSent, key]);
  useEffect(() => {
    const clear = (event: Event) => {
      const gone = (event as CustomEvent<{ box: string; words: string; target?: string }>).detail;
      if (gone.box !== box || gone.target !== place.current?.key) return;
      if (typed.current.trim() === gone.words) onPrompt("");
      redraw((n) => n + 1);
    };
    window.addEventListener("studio:draft-sent", clear);
    return () => window.removeEventListener("studio:draft-sent", clear);
  }, [box, onPrompt]);

  useEffect(() => {
    if (!loaded) return;
    try {
      if (!back) {
        if (before) {
          // What was written while the page was loading comes after what was left.
          const words = [sessionStorage.getItem(before.key), prompt === came.current ? "" : prompt].filter(Boolean).join(" ");
          if (words !== prompt) onPrompt(words);
        }
        return setBack(true);
      }
      if (key === undefined) return;
      if (run === undefined) return keepWords(key, prompt);
      place.current = { key, project, run, mark: marked, question, step, parallel };
      arriving.current = false;
      sessionStorage.setItem(box, JSON.stringify(place.current));
      if (moved) {
        if (before) {
          if (along) sessionStorage.removeItem(before.key);
          else if (before.project === project) keepWords(before.key, prompt);
        }
        if (!along) return onPrompt(there ?? "");
      }
      keepWords(key, prompt);
    } catch (error) { told.current(String(error)); }
  }, [loaded, back, key, prompt, onPrompt, step, pending]);
  return { ...files, picture: slot.current.picture, setPicture, models: slot.current.models, setModels, sent, answered: clearSent };
}

/** Without storage nothing was kept; writing says so. */
function kept(key: string): string | null {
  try { return sessionStorage.getItem(key); } catch { return null; }
}

/** Where the box of a workshop was last in this tab. */
const lastPlace = (box: string) => JSON.parse(kept(box) ?? "null") as Place | null;

function keepWords(key: string, words: string): void {
  if (words) sessionStorage.setItem(key, words);
  else sessionStorage.removeItem(key);
}
