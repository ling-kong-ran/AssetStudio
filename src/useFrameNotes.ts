import { useCallback, useEffect, useRef, useState } from "react";
import { apiJson, post } from "./coreApi";
import { projectDraftKey } from "./projects";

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

const LOCAL_KEY = "asset-studio.v1.frame-notes";

function localKey(): string {
  return projectDraftKey(LOCAL_KEY);
}

function readLocalNotes(): FrameNote[] {
  try {
    const raw = localStorage.getItem(localKey());
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeLocalNotes(notes: FrameNote[]) {
  try {
    localStorage.setItem(localKey(), JSON.stringify(notes));
  } catch {
    // ignore quota errors
  }
}

export function useFrameNotes(pollFast: boolean) {
  const [notes, setNotes] = useState<FrameNote[]>([]);
  const [backendReady, setBackendReady] = useState(true);
  const busyRef = useRef(false);

  const refresh = useCallback(async () => {
    if (busyRef.current) return;
    busyRef.current = true;
    try {
      const res = await apiJson<{ notes: FrameNote[] }>("/notes");
      if (Array.isArray(res?.notes)) {
        setNotes(res.notes);
        setBackendReady(true);
      }
    } catch {
      setBackendReady(false);
      setNotes((prev) => (prev.length ? prev : readLocalNotes()));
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
    } catch {
      // Offline fallback for standalone web preview
      const now = Date.now() / 1000;
      const localNote: FrameNote = {
        id: "note_" + Math.random().toString(16).slice(2, 14),
        frame: input.frame,
        itemId: input.itemId ?? null,
        itemName: input.itemName ?? null,
        layerId: input.layerId ?? null,
        layerName: input.layerName ?? null,
        comment: input.comment.trim(),
        status: "open",
        beforeRevision: input.beforeRevision ?? null,
        afterRevision: null,
        progress: null,
        steps: [],
        reply: null,
        scope: input.scope ?? "vfx",
        createdAt: now,
        updatedAt: now,
      };
      setNotes((prev) => {
        const next = [...prev, localNote].sort(
          (a, b) => a.frame - b.frame || a.createdAt - b.createdAt,
        );
        writeLocalNotes(next);
        return next;
      });
      setBackendReady(false);
      return localNote;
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
      } catch {
        setNotes((prev) => {
          const next = prev.map((n) => {
            if (n.id !== id) return n;
            const steps = patch.stepMessage
              ? [...n.steps, { ts: Date.now() / 1000, message: patch.stepMessage }]
              : n.steps;
            return {
              ...n,
              status: patch.status ?? n.status,
              progress: patch.progress !== undefined ? patch.progress : n.progress,
              reply: patch.reply !== undefined ? patch.reply : n.reply,
              beforeRevision:
                patch.beforeRevision !== undefined
                  ? patch.beforeRevision
                  : n.beforeRevision,
              afterRevision:
                patch.afterRevision !== undefined
                  ? patch.afterRevision
                  : n.afterRevision,
              steps,
              updatedAt: Date.now() / 1000,
            };
          });
          writeLocalNotes(next);
          return next;
        });
      }
      return null;
    },
    [],
  );

  const deleteNote = useCallback(async (id: string) => {
    try {
      await apiJson(`/notes/${encodeURIComponent(id)}/delete`, post({}));
    } catch {
      // fall through to local removal
    }
    setNotes((prev) => {
      const next = prev.filter((n) => n.id !== id);
      writeLocalNotes(next);
      return next;
    });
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
