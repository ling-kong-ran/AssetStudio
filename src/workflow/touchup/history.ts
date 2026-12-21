import type { EditOp } from "../types";

/** Snapshot history of the whole record list: one undo step is one drag, one stroke or one button. */
export interface History {
  past: EditOp[][];
  present: EditOp[];
  future: EditOp[][];
}

const LIMIT = 200;

export const fresh = (edits: EditOp[] = []): History => ({ past: [], present: edits, future: [] });
export const commit = (h: History, next: EditOp[]): History => ({ past: [...h.past, h.present].slice(-LIMIT), present: next, future: [] });
export const undo = (h: History): History => (h.past.length ? { past: h.past.slice(0, -1), present: h.past[h.past.length - 1], future: [h.present, ...h.future] } : h);
export const redo = (h: History): History => (h.future.length ? { past: [...h.past, h.present], present: h.future[0], future: h.future.slice(1) } : h);

export const uid = (() => {
  let n = 0;
  return () => `e${Date.now().toString(36)}${(n++).toString(36)}`;
})();
