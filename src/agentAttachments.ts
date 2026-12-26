import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { apiJson } from "./coreApi";
import { t } from "./i18n";

export interface AgentAttachment {
  id: string;
  name: string;
  path: string;
  size: number;
  mime: string;
  kind: "image" | "model" | "audio" | "video" | "text" | "file";
  /** Local data URL for the thumbnail of a raster image, or of a moment of a video. */
  previewUrl?: string;
  /** Length of a video the browser can read. */
  seconds?: number;
}

export type AgentAttachmentPayload = Pick<AgentAttachment, "id" | "name" | "path" | "size" | "mime" | "kind">;

const RASTER_IMG_RE = /\.(png|jpe?g|webp|gif|bmp)$/i;

export function isRasterImageFile(file: File): boolean {
  if (file.type && /^image\/(png|jpe?g|webp|gif|bmp)$/i.test(file.type)) return true;
  return RASTER_IMG_RE.test(file.name || "");
}

export function isVideoFile(file: File): boolean {
  return /^video\//i.test(file.type) || /\.(mp4|mov|webm|mkv|avi)$/i.test(file.name || "");
}

/** A picture from the middle of a video and its length. Nothing for a format this browser cannot play: the daemon reads more of them. */
async function videoPreview(file: File): Promise<{ previewUrl?: string; seconds?: number }> {
  const video = document.createElement("video");
  const url = URL.createObjectURL(file);
  const arrives = (event: string) =>
    new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(event)), 4000);
      video.addEventListener(event, () => (clearTimeout(timer), resolve()), { once: true });
      video.addEventListener("error", () => (clearTimeout(timer), reject(new Error("unreadable"))), { once: true });
    });
  try {
    video.muted = true;
    video.preload = "auto";
    const loaded = arrives("loadeddata");
    video.src = url;
    await loaded;
    const seconds = Number.isFinite(video.duration) ? video.duration : undefined;
    if (seconds) {
      const there = arrives("seeked");
      video.currentTime = seconds / 2;
      await there;
    }
    const canvas = document.createElement("canvas");
    canvas.width = 96;
    canvas.height = Math.max(1, Math.round((96 * video.videoHeight) / video.videoWidth));
    canvas.getContext("2d")!.drawImage(video, 0, 0, canvas.width, canvas.height);
    return { previewUrl: canvas.toDataURL("image/png"), seconds };
  } catch {
    return {};
  } finally {
    video.removeAttribute("src");
    URL.revokeObjectURL(url);
  }
}

/** True only when a drag event carries real OS files (not internal workspace card drags). */
export function hasDraggedFiles(dt: DataTransfer | null | undefined): boolean {
  if (!dt) return false;
  if (dt.files && dt.files.length > 0) return true;
  if (dt.types && Array.from(dt.types).includes("Files")) return true;
  return false;
}

/** Extract all unique File objects from either clipboardData or drag-and-drop DataTransfer. */
export function extractFilesFromTransfer(dt: DataTransfer | null | undefined): File[] {
  if (!dt) return [];
  const out: File[] = [];
  const seen = new Set<string>();
  const push = (f: File | null | undefined) => {
    if (!f) return;
    // Omit lastModified because Chrome/Windows item.getAsFile() creates a fresh timestamp per call.
    const key = `${f.name}:${f.size}:${f.type}`;
    if (seen.has(key)) return;
    seen.add(key);
    out.push(f);
  };
  if (dt.files && dt.files.length > 0) {
    for (const f of Array.from(dt.files)) push(f);
    if (out.length > 0) return out;
  }
  if (dt.items && dt.items.length > 0) {
    for (const item of Array.from(dt.items)) {
      if (item.kind === "file") push(item.getAsFile());
    }
  }
  return out;
}

/** A file as a data URL. Rejects when it cannot be read. */
export function readDataUrl(file: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

/** A PNG that the app has as a data URL, such as a capture, as a file to attach. */
export function pictureFile(dataUrl: string, name: string): File {
  return new File([Uint8Array.from(atob(dataUrl.slice(dataUrl.indexOf(",") + 1)), (c) => c.charCodeAt(0))], name, { type: "image/png" });
}

export async function uploadAgentAttachment(file: File): Promise<AgentAttachment> {
  const video = isVideoFile(file);
  const safeName = file.name && file.name.trim() ? file.name.trim() : `pasted_${Date.now()}.${file.type.split("/")[1] || "bin"}`;
  const [res, preview] = await Promise.all([
    apiJson<{ ok: boolean; attachment: AgentAttachmentPayload }>(
      `/production/agent-attachments?name=${encodeURIComponent(safeName)}`,
      {
        method: "POST",
        body: file,
        headers: { "Content-Type": file.type || "application/octet-stream" },
      },
    ),
    video ? videoPreview(file)
      : isRasterImageFile(file) && file.size <= 12 * 1024 * 1024 ? readDataUrl(file).then((previewUrl) => ({ previewUrl }), () => ({})) : {}, // only the small picture on the chip
  ]);
  return { ...res.attachment, ...preview };
}

export function toAttachmentPayloads(items: AgentAttachment[]): AgentAttachmentPayload[] {
  return items.map(({ id, name, path, size, mime, kind }) => ({ id, name, path, size, mime, kind }));
}

// Only the daemon's scoped file references survive a reload, never thumbnails or file data.
function readDraft(key?: string): { files: AgentAttachment[]; error?: string } {
  if (!key) return { files: [] };
  try {
    const value: unknown = JSON.parse(sessionStorage.getItem(key) ?? "[]");
    if (!Array.isArray(value) || !value.every((item) => item && typeof item.id === "string" &&
      typeof item.name === "string" && typeof item.path === "string" && typeof item.size === "number" &&
      typeof item.mime === "string" && typeof item.kind === "string")) throw new Error(t("文件信息无效"));
    return { files: value };
  } catch (error) { return { files: [], error: String(error) }; }
}

/** The files of one box as they are now, for uploads that are still running too. */
interface FilesDraft { key?: string; files: AgentAttachment[]; running: number }

export function useAgentAttachments(options?: {
  onError?: (msg: string) => void;
  /** Where the list is kept for this tab. Under another key another list comes up. */
  draftKey?: string;
  /** With a new `draftKey` this list goes along to it and joins what is there. */
  along?: boolean;
}) {
  const onErrorRef = useRef(options?.onError);
  onErrorRef.current = options?.onError;
  const key = options?.draftKey && options.draftKey + ".files", along = !!options?.along;
  const [, refresh] = useState(0);
  const held = useRef<FilesDraft>({ files: [], running: 0 });
  const keep = useCallback((draft: FilesDraft, files: AgentAttachment[]) => {
    draft.files = files;
    refresh((n) => n + 1);
    if (!draft.key) return;
    try {
      if (files.length) sessionStorage.setItem(draft.key, JSON.stringify(toAttachmentPayloads(files)));
      else sessionStorage.removeItem(draft.key);
      window.dispatchEvent(new CustomEvent("studio:draft-files", { detail: { key: draft.key, source: draft, files } }));
    } catch (error) { onErrorRef.current?.(String(error)); }
  }, []);
  // Before the screen is painted: the files of another draft are never seen under this one.
  useLayoutEffect(() => {
    const before = held.current;
    if (before.key === key) return;
    const there = readDraft(key);
    if (there.error) onErrorRef.current?.(there.error);
    if (along) {
      const files = before.files;
      keep(before, []);
      before.key = key;
      keep(before, [...there.files, ...files.filter((a) => !there.files.some((b) => b.id === a.id))]);
    } else {
      held.current = { key, files: there.files, running: 0 };
      refresh((n) => n + 1);
    }
  }, [key, along, keep]);
  useEffect(() => {
    if (!key) return;
    const reload = (event: Event) => {
      const change = (event as CustomEvent).detail;
      if (change.key === key && change.source !== held.current) {
        held.current.files = change.files;
        refresh((n) => n + 1);
      }
    };
    window.addEventListener("studio:draft-files", reload);
    return () => window.removeEventListener("studio:draft-files", reload);
  }, [key]);
  const { files: attachments, running } = held.current, uploading = running > 0;

  const addFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      const draft = held.current;
      draft.running += 1;
      refresh((n) => n + 1);
      const problems: string[] = [];
      for (const f of files) {
        try {
          const added = await uploadAgentAttachment(f);
          keep(draft, [...draft.files, added]);
        } catch (err) {
          problems.push(err instanceof Error ? err.message : String(err));
        }
      }
      draft.running -= 1;
      refresh((n) => n + 1);
      if (problems.length > 0) onErrorRef.current?.(problems.join("\n"));
    },
    [keep],
  );

  const remove = useCallback((id: string) => {
    keep(held.current, held.current.files.filter((a) => a.id !== id));
  }, [keep]);

  const clear = useCallback(() => {
    keep(held.current, []);
  }, [keep]);

  /** Puts files back that a request did not take, for the next try. */
  const restore = useCallback((files: AgentAttachment[]) => {
    keep(held.current, [...files, ...held.current.files.filter((a) => !files.some((f) => f.id === a.id))]);
  }, [keep]);

  return { attachments, uploading, addFiles, remove, clear, restore };
}
