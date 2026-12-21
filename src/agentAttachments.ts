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
  /** Local object/data URL for inline thumbnail preview of raster images. */
  previewUrl?: string;
}

export type AgentAttachmentPayload = Pick<AgentAttachment, "id" | "name" | "path" | "size" | "mime" | "kind">;

const RASTER_IMG_RE = /\.(png|jpe?g|webp|gif|bmp)$/i;
const MAX_ATTACHMENT_BYTES = 50 * 1024 * 1024;

export function isRasterImageFile(file: File): boolean {
  if (file.type && /^image\/(png|jpe?g|webp|gif|bmp)$/i.test(file.type)) return true;
  return RASTER_IMG_RE.test(file.name || "");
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

function readAsDataUrl(file: File): Promise<string | undefined> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : undefined);
    reader.onerror = () => resolve(undefined);
    reader.readAsDataURL(file);
  });
}

export async function uploadAgentAttachment(file: File): Promise<AgentAttachment> {
  if (file.size > MAX_ATTACHMENT_BYTES) {
    throw new Error(t("文件「{name}」超过 50 MB 限制", { name: file.name || t("未命名文件") }));
  }
  const safeName = file.name && file.name.trim() ? file.name.trim() : `pasted_${Date.now()}.${file.type.split("/")[1] || "bin"}`;
  const [res, previewUrl] = await Promise.all([
    apiJson<{ ok: boolean; attachment: AgentAttachmentPayload }>(
      `/production/agent-attachments?name=${encodeURIComponent(safeName)}`,
      {
        method: "POST",
        body: file,
        headers: { "Content-Type": file.type || "application/octet-stream" },
      },
    ),
    isRasterImageFile(file) && file.size <= 12 * 1024 * 1024 ? readAsDataUrl(file) : Promise.resolve(undefined),
  ]);
  return {
    ...res.attachment,
    ...(previewUrl ? { previewUrl } : {}),
  };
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

  const addFiles = useCallback(
    async (files: File[]) => {
      if (!files.length) return;
      setUploading(true);
      try {
        const added: AgentAttachment[] = [];
        for (const f of files.slice(0, maxFiles)) {
          try {
            added.push(await uploadAgentAttachment(f));
          } catch (err) {
            onErrorRef.current?.(err instanceof Error ? err.message : String(err));
          }
        }
        if (added.length > 0) {
          setAttachments((prev) => [...prev, ...added].slice(-maxFiles));
        }
      } finally {
        setUploading(false);
      }
    },
    [maxFiles],
  );

  const remove = useCallback((id: string) => {
    setAttachments((prev) => prev.filter((a) => a.id !== id));
  }, []);

  const clear = useCallback(() => {
    setAttachments([]);
  }, []);

  return { attachments, uploading, addFiles, remove, clear };
}
