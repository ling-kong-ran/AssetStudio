import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { apiJson, errorCode, errorPayload, post } from "./coreApi";
import { t } from "./i18n";
import { assign, assigned, isAssignment } from "./uivector/edits";
import type { UiDocument, UiOperation, UiProblem, UiReply } from "./uivector/model";

/** Changes that only assign a value are shown at once and saved a moment later. What was assigned together is saved or
 * refused together; what belongs to one gesture, by `step`, is undone together. */
type Assignment = UiOperation & { step: string; together: number; about?: About };
/** The thing and the fields a person changed, so that a refusal can be shown there. */
export interface About { id: string; names: string[] }
export interface Refusal { operations: UiOperation[]; problems: UiProblem[]; message: string; about?: About }
const session = Math.random().toString(36).slice(2);

// Keep rapid tab switches from reading stale data while the previous editor unmounts.
let previousSave: Promise<boolean> = Promise.resolve(true);
// The UI workbench unmounts when the user opens another studio. Retain only
// unacknowledged field assignments, isolated by project, for this tab's lifetime.
const failedEdits = new Map<string, Assignment[]>();

function warnBeforeClose(event: BeforeUnloadEvent) {
  event.preventDefault();
}

function clearFailure(projectId: string) {
  failedEdits.delete(projectId);
  if (!failedEdits.size) window.removeEventListener("beforeunload", warnBeforeClose);
}

// The server may have committed a write whose acknowledgement was lost.
// Return its original object when all assignments are already reflected.
function replay(server: UiDocument, edits: Assignment[]) {
  const next = structuredClone(server);
  let allPresent = true;
  for (const op of edits) if (!assign(next, op)) allPresent = false;
  return allPresent && JSON.stringify(next) === JSON.stringify(server) ? server : next;
}

const target = (op: Assignment) => JSON.stringify([op.step, op.on, op.artboardId, op.componentId, op.id, op.name]);
function coalesce(queue: Assignment[], op: Assignment) {
  const earlier = queue.find((one) => target(one) === target(op));
  if (!earlier) return void queue.push({ ...op });
  if (earlier.about && op.about?.id === earlier.about.id) earlier.about = { ...op.about, names: [...new Set([...earlier.about.names, ...op.about.names])] };
  if (op.fields) earlier.fields = { ...earlier.fields, ...op.fields };
  else earlier.value = op.on === "texts" ? { ...(earlier.value as object), ...(op.value as object) } : op.value;
}

/** Neighbours that have the same value there. */
function runs(queue: Assignment[], by: "step" | "together"): Assignment[][] {
  const out: Assignment[][] = [];
  for (const op of queue) {
    if (out.at(-1)?.[0][by] === op[by]) out.at(-1)!.push(op);
    else out.push([op]);
  }
  return out;
}
/** What was typed while `done` was carried out, for the entries as they are called now. Those that are gone take it with them. */
function followed(edits: Assignment[], done: UiOperation[]): Assignment[] {
  return edits.flatMap((edit) => {
    const now = edit.name === undefined ? undefined : done.find(({ on, op, name }) => on === edit.on && name === edit.name && (op === "rename" || op === "remove"));
    return !now ? [edit] : now.op === "rename" ? [{ ...edit, name: now.to as string }] : [];
  });
}
const plain = ({ step: _step, together: _together, about: _about, ...op }: Assignment): UiOperation => op;

export function useUiDraft(
  doc: UiDocument | null, setDoc: Dispatch<SetStateAction<UiDocument | null>>,
  onSaved: (reply: UiReply) => void, onError?: (message: string) => void,
  /** The format does not take these changes; they are gone. */
  onRefused?: (refusal: Refusal) => void,
  /** The document was deleted elsewhere, and its changes with it. */
  onGone?: (message: string) => void,
) {
  const [status, setStatus] = useState<"saved" | "pending" | "saving" | "error">("saved");
  const pending = useRef<Assignment[]>([]);
  const timer = useRef<number | undefined>(undefined);
  const inFlight = useRef<Promise<boolean> | null>(null);
  const project = useRef<string | undefined>(undefined);
  const needsRetry = useRef(false);
  const version = useRef(0);
  const callbacks = useRef({ onSaved, onError, onRefused, onGone });
  callbacks.current = { onSaved, onError, onRefused, onGone };
  const gesture = useRef(0);
  const together = useRef(0);
  /** What is changed from now on is a step of its own. */
  const nextStep = useCallback(() => { gesture.current++; }, []);

  /** The document as it is shown: with what is not saved yet. `done`: the changes that the daemon answers with it. */
  const restore = useCallback((server: UiDocument, done: UiOperation[] = []) => {
    const edits = failedEdits.get(server.projectId);
    if (!edits?.length) {
      if (project.current !== server.projectId || !pending.current.length) return server;
      pending.current = followed(pending.current, done);
      return replay(server, pending.current);
    }
    const next = replay(server, edits);
    if (next === server) {
      clearFailure(server.projectId);
      return server;
    }
    project.current = server.projectId;
    pending.current = edits;
    needsRetry.current = true;
    setStatus("error");
    return next;
  }, []);

  const flush = useCallback((retry = true): Promise<boolean> => {
    clearTimeout(timer.current);
    if (inFlight.current) return inFlight.current;
    const projectId = project.current;
    if (!projectId || !pending.current.length) return previousSave.then(() => true);
    if (!retry && needsRetry.current) return Promise.resolve(false);
    const state = () => apiJson<UiReply>(`/ui/state?projectId=${encodeURIComponent(projectId)}`);
    /** Saves changes of one step. What the format refuses can never be saved: it is given up and said, the rest is kept. */
    const save = async (operations: Assignment[]): Promise<UiReply> => {
      try {
        return await apiJson<UiReply>("/ui/operations", post({ projectId, operations: operations.map(plain), step: operations[0].step }));
      } catch (error) {
        if (errorCode(error) !== "UI_FORMAT") throw error;
        const parts = runs(operations, "together");
        if (parts.length === 1) callbacks.current.onRefused?.({ operations: operations.map(plain), problems: (errorPayload(error)?.problems as UiProblem[] | undefined) ?? [], message: (error as Error).message, about: operations[0].about });
        for (const part of parts.length > 1 ? parts : []) await save(part);
        return state();
      }
    };
    const run = async () => {
      setStatus("saving");
      while (pending.current.length) {
        let operations = pending.current;
        pending.current = [];
        try {
          const current = failedEdits.has(projectId) ? await state() : null;
          let reply = current && replay(current.document, operations) === current.document ? current : null;
          for (const step of reply ? [] : runs(operations, "step")) {
            reply = await save(step);
            operations = operations.slice(step.length);
          }
          needsRetry.current = false;
          clearFailure(projectId);
          // A response only acknowledges its own batch. Never overwrite newer keystrokes.
          if (!pending.current.length) {
            const saved = reply!;
            setDoc((cur) => cur?.projectId === projectId ? saved.document : cur);
            callbacks.current.onSaved(saved);
          }
        } catch (error) {
          clearTimeout(timer.current);
          // There is no place left to save them: kept as unsaved, they would hold up everything else the person does.
          if (errorCode(error) === "UI_PROJECT") {
            pending.current = [];
            needsRetry.current = false;
            clearFailure(projectId);
            setStatus("saved");
            callbacks.current.onGone?.((error as Error).message);
            return true;
          }
          for (const edit of pending.current) coalesce(operations, edit);
          pending.current = operations;
          needsRetry.current = true;
          failedEdits.set(projectId, operations);
          window.addEventListener("beforeunload", warnBeforeClose);
          setStatus("error");
          callbacks.current.onError?.(error instanceof Error ? error.message : t("保存失败，请重试"));
          return false;
        }
      }
      setStatus("saved");
      return true;
    };
    previousSave = inFlight.current = previousSave.then(run).finally(() => { inFlight.current = null; });
    return inFlight.current;
  }, [setDoc]);

  /** Runs a request that does more than assign values: after everything that was changed before it, and before what is typed
   * meanwhile is saved. Null when something could not be saved. */
  const alone = useCallback(async <T,>(work: () => Promise<T>): Promise<T | null> => {
    if (!(await flush())) return null;
    version.current++;
    const done = previousSave.then(work);
    previousSave = done.then(() => true, () => true);
    return done;
  }, [flush]);

  const enqueue = useCallback((operations: UiOperation[], about?: About) => {
    if (!doc) return;
    if (!operations.every(isAssignment)) throw new Error("Only assignments can be shown before they are saved");
    project.current = doc.projectId;
    version.current++;
    together.current++;
    setDoc((cur) => (cur?.projectId === doc.projectId ? assigned(cur, operations) : cur));
    for (const op of operations) coalesce(pending.current, { ...op, step: `${session}:${gesture.current}`, together: together.current, about });
    needsRetry.current = false;
    setStatus("pending");
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void flush(), 220);
  }, [doc?.projectId, flush, setDoc]);

  useEffect(() => {
    const save = () => { void flush(false); };
    const beforeClose = (e: BeforeUnloadEvent) => {
      if (!pending.current.length && !inFlight.current) return;
      save();
      e.preventDefault();
    };
    window.addEventListener("beforeunload", beforeClose);
    return () => {
      window.removeEventListener("beforeunload", beforeClose);
      save();
    };
  }, [flush]);
  return { status, flush, alone, enqueue, nextStep, version, restore };
}
