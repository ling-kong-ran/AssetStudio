import { useCallback, useEffect, useRef, useState } from "react";
import { apiJson, post } from "./coreApi";

export type FrameNoteStatus =
  | "open"
  | "in_progress"
  | "resolved"
  | "accepted"
  | "reverted";

export interface FrameNoteStep {
  ts: number;
  message: string;
}

export type FrameNoteScope = "vfx" | "scene";

export interface FrameNote {
  id: string;
  frame: number;
  itemId: string | null;
  itemName: string | null;
  layerId: string | null;
  layerName: string | null;
  comment: string;
  status: FrameNoteStatus;
  beforeRevision: string | null;
  afterRevision: string | null;
  progress: string | null;
  steps: FrameNoteStep[];
  reply: string | null;
  scope?: FrameNoteScope;
  createdAt: number;
  updatedAt: number;
}

export interface CreateFrameNoteInput {
  frame: number;
  comment: string;
  itemId?: string | null;
  itemName?: string | null;
  layerId?: string | null;
  layerName?: string | null;
  beforeRevision?: string | null;
  scope?: FrameNoteScope;
}

export interface UpdateFrameNoteInput {
  status?: FrameNoteStatus;
  progress?: string | null;
  stepMessage?: string | null;
  reply?: string | null;
  beforeRevision?: string | null;
  afterRevision?: string | null;
}

export function useFrameNotes(pollFast: boolean, onError?: (message: string) => void) {
  const [notes, setNotes] = useState<FrameNote[]>([]);
  const [backendReady, setBackendReady] = useState(true);
  const busyRef = useRef(false);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const refresh = useCallback(async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    try {
      const res = await apiJson<{ notes: FrameNote[] }>("/notes");
      if (Array.isArray(res?.notes)) {
        setNotes(res.notes);
        setBackendReady(true);
      }
    } catch (err) {
      setBackendReady(false);
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      busyRef.current = false;
    }
  }, []);

  useEffect(() => {
    void refresh();
    const onProject = () => { void refresh(); };
    window.addEventListener("studio-project-changed", onProject);
    window.addEventListener("studio-project-items-changed", onProject);
    const interval = setInterval(
      () => {
        void refresh();
      },
      pollFast ? 900 : 3500,
    );
    return () => {
      clearInterval(interval);
      window.removeEventListener("studio-project-changed", onProject);
      window.removeEventListener("studio-project-items-changed", onProject);
    };
  }, [pollFast, refresh]);

  const addNote = useCallback(async (input: CreateFrameNoteInput) => {
    try {
      const res = await apiJson<{ ok: boolean; note: FrameNote }>(
        "/notes",
        post(input),
      );
      if (res?.note) {
        setNotes((prev) =>
          [...prev.filter((n) => n.id !== res.note.id), res.note].sort(
            (a, b) => a.frame - b.frame || a.createdAt - b.createdAt,
          ),
        );
        setBackendReady(true);
        return res.note;
      }
    } catch (err) {
      setBackendReady(false);
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    }
    return null;
  }, []);

  const updateNote = useCallback(
    async (id: string, patch: UpdateFrameNoteInput) => {
      try {
        const res = await apiJson<{ ok: boolean; note: FrameNote }>(
          `/notes/${encodeURIComponent(id)}/progress`,
          post(patch),
        );
        if (res?.note) {
          setNotes((prev) =>
            prev.map((n) => (n.id === id ? res.note : n)),
          );
          return res.note;
        }
      } catch (err) {
        setBackendReady(false);
        onErrorRef.current?.(err instanceof Error ? err.message : String(err));
      }
      return null;
    },
    [],
  );

  const deleteNote = useCallback(async (id: string) => {
    try {
      await apiJson(`/notes/${encodeURIComponent(id)}/delete`, post({}));
      setNotes((prev) => prev.filter((n) => n.id !== id));
    } catch (err) {
      setBackendReady(false);
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    }
  }, []);

  return {
    notes,
    backendReady,
    refresh,
    addNote,
    updateNote,
    deleteNote,
  };
}
