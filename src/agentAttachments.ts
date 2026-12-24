import { useCallback, useRef, useState } from "react";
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
const MAX_ATTACHMENT_MB = 50;
const MAX_VIDEO_MB = 200;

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

export async function uploadAgentAttachment(file: File): Promise<AgentAttachment> {
  const video = isVideoFile(file), limit = video ? MAX_VIDEO_MB : MAX_ATTACHMENT_MB;
  if (file.size > limit * 1024 * 1024) {
    throw new Error(t("文件「{name}」超过 {limit} MB 限制", { name: file.name || t("未命名文件"), limit }));
  }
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

export function useAgentAttachments(options?: { maxFiles?: number; onError?: (msg: string) => void }) {
  const maxFiles = options?.maxFiles ?? 6;
  const onErrorRef = useRef(options?.onError);
  onErrorRef.current = options?.onError;
  const [attachments, setAttachments] = useState<AgentAttachment[]>([]);
  const [uploading, setUploading] = useState(false);
  const kept = useRef<AgentAttachment[]>([]); // the list as it is now, for uploads that are still running
  const running = useRef(0);
  const keep = useCallback((files: AgentAttachment[]) => {
    kept.current = files;
    setAttachments(files);
  }, []);

  const addFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      running.current += 1;
      setUploading(true);
      const problems: string[] = [];
      const left: string[] = [];
      for (const f of files) {
        try {
          const added = kept.current.length < maxFiles ? await uploadAgentAttachment(f) : null;
          // Asked again: files dropped meanwhile may have taken the last place.
          if (added && kept.current.length < maxFiles) keep([...kept.current, added]);
          else left.push(f.name || t("未命名文件"));
        } catch (err) {
          problems.push(err instanceof Error ? err.message : String(err));
        }
      }
      running.current -= 1;
      setUploading(running.current > 0);
      if (left.length > 0) problems.push(t("一次最多附加 {n} 个文件，没有加入：{names}", { n: maxFiles, names: left.join(", ") }));
      if (problems.length > 0) onErrorRef.current?.(problems.join("\n"));
    },
    [keep, maxFiles],
  );

  const remove = useCallback((id: string) => {
    keep(kept.current.filter((a) => a.id !== id));
  }, [keep]);

  const clear = useCallback(() => {
    keep([]);
  }, [keep]);

  /** Puts files back that a request did not take, for the next try. */
  const restore = useCallback((files: AgentAttachment[]) => {
    keep([...files, ...kept.current.filter((a) => !files.some((f) => f.id === a.id))]);
  }, [keep]);

  return { attachments, uploading, addFiles, remove, clear, restore };
}
