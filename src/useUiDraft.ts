import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { apiJson, post } from "./coreApi";
import { t } from "./i18n";
import type { UiDocument, UiNode } from "./UiVectorStudio";

type Operation = Record<string, unknown>;
type Reply = { document: UiDocument };

// Keep rapid tab switches from reading stale data while the previous editor unmounts.
let previousSave: Promise<boolean> = Promise.resolve(true);
// The UI workbench unmounts when the user opens another studio. Retain only
// unacknowledged field assignments, isolated by project, for this tab's lifetime.
const failedEdits = new Map<string, Operation[]>();

function warnBeforeClose(event: BeforeUnloadEvent) {
  event.preventDefault();
}

function clearFailure(projectId: string) {
  failedEdits.delete(projectId);
  if (!failedEdits.size) window.removeEventListener("beforeunload", warnBeforeClose);
}

function findNode(node: UiNode, id: unknown): UiNode | null {
  if (node.id === id) return node;
  for (const child of node.children ?? []) {
    const match = findNode(child, id);
    if (match) return match;
  }
  return null;
}

function assignField(next: UiDocument, op: Operation) {
  if (op.op === "set_tokens") {
    Object.assign(next.tokens, op.tokens);
  } else if (op.op === "update_node") {
    for (const ab of next.artboards) {
      const node = findNode(ab.root, op.nodeId);
      if (node) {
        Object.assign(node, op.patch);
        return true;
      }
    }
    return false;
  } else if (op.op === "update_artboard") {
    const ab = next.artboards.find((item) => item.id === op.artboardId);
    if (ab) {
      const { op: _, artboardId: __, ...fields } = op;
      Object.assign(ab, fields);
      if ("width" in fields) ab.root.width = ab.width;
      if ("height" in fields) ab.root.height = ab.height;
    } else return false;
  }
  return true;
}

// The server may have committed a write whose acknowledgement was lost.
// Return its original object when all assignments are already reflected.
function replay(server: UiDocument, edits: Operation[]) {
  const next = structuredClone(server);
  let allPresent = true;
  for (const op of edits) if (!assignField(next, op)) allPresent = false;
  return allPresent && JSON.stringify(next) === JSON.stringify(server) ? server : next;
}

function coalesce(queue: Operation[], op: Operation) {
  const last = queue.at(-1);
  if (last?.op === op.op && last?.nodeId === op.nodeId && last?.artboardId === op.artboardId && last) {
    if (op.op === "update_node") Object.assign(last.patch as object, op.patch);
    else if (op.op === "set_tokens") Object.assign(last.tokens as object, op.tokens);
    else Object.assign(last, op);
  } else queue.push(op);
}

export function useUiDraft<R extends Reply>(
  doc: UiDocument | null, setDoc: Dispatch<SetStateAction<UiDocument | null>>,
  onSaved: (response: R) => void, onError?: (message: string) => void,
) {
  const [status, setStatus] = useState<"saved" | "pending" | "saving" | "error">("saved");
  const pending = useRef<Operation[]>([]);
  const timer = useRef<number | undefined>(undefined);
  const inFlight = useRef<Promise<boolean> | null>(null);
  const project = useRef<string | undefined>(undefined);
  const needsRetry = useRef(false);
  const version = useRef(0);
  const callbacks = useRef({ onSaved, onError });
  callbacks.current = { onSaved, onError };

  const restore = useCallback((server: UiDocument) => {
    const edits = failedEdits.get(server.projectId);
    if (!edits?.length) return server;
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
    const run = async () => {
      setStatus("saving");
      while (pending.current.length) {
        const operations = pending.current;
        pending.current = [];
        try {
          const current = failedEdits.has(projectId) ? await apiJson<R>("/ui/state") : null;
          const reply = current?.document.projectId === projectId &&
            replay(current.document, operations) === current.document
            ? current : await apiJson<R>("/ui/mutate", post({ projectId, operations }));
          needsRetry.current = false;
          clearFailure(projectId);
          // A response only acknowledges its own batch. Never overwrite newer keystrokes.
          if (!pending.current.length) {
            setDoc((cur) => cur?.projectId === projectId ? reply.document : cur);
            callbacks.current.onSaved(reply);
          }
        } catch (error) {
          clearTimeout(timer.current);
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

  const enqueue = useCallback((op: Operation) => {
    if (!doc || !["update_node", "update_artboard", "set_tokens"].includes(String(op.op))) return false;
    project.current = doc.projectId;
    version.current++;
    setDoc((cur) => {
      if (cur?.projectId !== doc.projectId) return cur;
      const next = structuredClone(cur);
      assignField(next, op);
      return next;
    });
    coalesce(pending.current, op);
    needsRetry.current = false;
    setStatus("pending");
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void flush(), 220);
    return true;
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
  return { status, flush, enqueue, version, restore };
}
