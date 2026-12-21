import { useSyncExternalStore } from "react";
import type { DragEvent as ReactDragEvent } from "react";
import type { ActorRole, AudioCategory } from "./types";
import { t } from "./i18n";

export const STUDIO_DRAG_MIME = "application/x-assetstudio-drag";

export type CrossStudioDragPayload =
  | {
      kind: "model";
      id: string;
      name: string;
      role?: ActorRole;
    }
  | {
      kind: "motion";
      id: string;
      name: string;
      role?: ActorRole;
    }
  | {
      kind: "vfx";
      id: string;
      name: string;
      color?: string;
    }
  | {
      kind: "sfx";
      id: string;
      name: string;
      url: string;
      durationSec: number;
      category?: AudioCategory;
      prompt?: string;
      waveform?: number[];
    };

let activeDrag: CrossStudioDragPayload | null = null;
const listeners = new Set<() => void>();
let globalListenersAttached = false;

function emit() {
  for (const fn of listeners) fn();
}

function ensureGlobalCleanup() {
  if (globalListenersAttached || typeof window === "undefined") return;
  globalListenersAttached = true;
  const clear = () => {
    if (activeDrag !== null) {
      activeDrag = null;
      emit();
    }
  };
  window.addEventListener("dragend", clear, true);
  window.addEventListener("drop", () => {
    // Allow target drop handlers in bubbling phase to read activeDrag first
    setTimeout(clear, 40);
  });
}

export function getActiveStudioDrag(): CrossStudioDragPayload | null {
  return activeDrag;
}

export function clearActiveStudioDrag() {
  if (activeDrag !== null) {
    activeDrag = null;
    emit();
  }
}

export function useActiveStudioDrag(): CrossStudioDragPayload | null {
  return useSyncExternalStore(
    (cb) => {
      listeners.add(cb);
      return () => {
        listeners.delete(cb);
      };
    },
    () => activeDrag,
    () => null,
  );
}

/**
 * Start a unified cross-studio HTML5 drag operation that works seamlessly with:
 * - Top navbar spring-loaded "场景合成" tab
 * - Floating magnetic "拖入场景合成" dual drop portal
 * - Direct 3D stage raycast drop (Viewport.tsx via `text/asset-id`)
 * - Sequencer 4-track timeline drop
 */
export function startStudioDrag(
  e: ReactDragEvent,
  payload: CrossStudioDragPayload,
) {
  ensureGlobalCleanup();
  activeDrag = payload;
  emit();

  try {
    e.dataTransfer.effectAllowed = "copy";
    e.dataTransfer.setData(STUDIO_DRAG_MIME, JSON.stringify(payload));
    if (payload.kind === "vfx") {
      e.dataTransfer.setData("text/asset-id", payload.id);
    } else if (payload.kind === "model" || payload.kind === "motion") {
      e.dataTransfer.setData("text/asset-id", `__sd_model__:${payload.id}`);
    } else if (payload.kind === "sfx") {
      e.dataTransfer.setData("text/asset-id", `__sd_sfx__:${payload.id}`);
    }
    e.dataTransfer.setData("text/plain", payload.name);
  } catch {
    // Ignore restricted dataTransfer environments
  }
}

export function readStudioDrag(
  e?: ReactDragEvent | DragEvent | null,
): CrossStudioDragPayload | null {
  if (e?.dataTransfer) {
    try {
      const raw = e.dataTransfer.getData(STUDIO_DRAG_MIME);
      if (raw) {
        const parsed = JSON.parse(raw) as CrossStudioDragPayload;
        if (parsed && typeof parsed === "object" && "kind" in parsed) {
          return parsed;
        }
      }
    } catch {
      // Fall back to in-memory active payload
    }
  }
  return activeDrag;
}

export function dragKindLabel(kind: CrossStudioDragPayload["kind"]): string {
  switch (kind) {
    case "model":
      return t("3D 模型");
    case "motion":
      return t("角色动作");
    case "vfx":
      return t("VFX 特效");
    case "sfx":
      return t("SFX 音效");
  }
}

type SendToSceneListener = (
  payload: CrossStudioDragPayload,
  switchToScene: boolean,
) => void;

const sendListeners = new Set<SendToSceneListener>();

export function subscribeSendAssetToScene(listener: SendToSceneListener): () => void {
  sendListeners.add(listener);
  return () => {
    sendListeners.delete(listener);
  };
}

export function dispatchSendAssetToScene(
  payload: CrossStudioDragPayload,
  switchToScene: boolean,
) {
  for (const fn of sendListeners) fn(payload, switchToScene);
}
