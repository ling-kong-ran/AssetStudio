/**
 * Drafts live in the browser's small text store, and a design may carry several megabytes of pictures. The command bus
 * is synchronous, so a picture is first put into IndexedDB; drafts written after that name it by its digest. Commands,
 * exports and saved scenes always carry the picture itself.
 */
import type { VfxGraph } from "./vfx";

const prefix = "data:image/png;base64,";
const scheme = "draft-texture:";
const ref = /"url":"draft-texture:([a-f0-9]{64})"/g;
const dbName = "asset-studio-draft-textures";
const urls = new Map<string, string>();
const digests = new Map<string, string>();

function openStore(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("png");
    };
    request.onblocked = request.onerror = () => reject(new Error("TEXTURE_CACHE_UNAVAILABLE"));
    request.onsuccess = () => resolve(request.result);
  });
}

async function digestOf(url: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(url));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function keep(id: string, url: string) {
  urls.set(id, url);
  digests.set(url, id);
}

/** Stores the pictures of a design before a command brings it into a draft. */
export async function rememberTextures(graph: Pick<VfxGraph, "textures">) {
  const fresh = Object.values(graph.textures ?? {}).map((x) => x.url).filter((url) => url.startsWith(prefix) && !digests.has(url));
  if (!fresh.length) return;
  try {
    const rows = await Promise.all(fresh.map(async (url) => [await digestOf(url), url] as const));
    const db = await openStore();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction("png", "readwrite");
        tx.oncomplete = () => resolve();
        tx.onabort = tx.onerror = () => reject(tx.error);
        for (const [id, url] of rows) tx.objectStore("png").put(url, id);
      });
      for (const [id, url] of rows) keep(id, url);
    } finally {
      db.close();
    }
  } catch {
    // Without this store (private browsing, a full disk) the draft carries the picture itself.
  }
}

/** Loads the pictures that drafts refer to, before one is read. */
export async function warmDrafts(changed?: string) {
  const ids = new Set<string>();
  const scan = (text: string) => {
    for (const [, id] of text.matchAll(ref)) if (!urls.has(id)) ids.add(id);
  };
  try {
    if (changed !== undefined) scan(changed);
    else
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i);
        if (key?.startsWith("asset-studio.v1.")) scan(localStorage.getItem(key) ?? "");
      }
    if (!ids.size) return;
    const db = await openStore();
    try {
      const table = db.transaction("png", "readonly").objectStore("png");
      await Promise.all(
        [...ids].map(async (id) => {
          const url = await new Promise<unknown>((resolve, reject) => {
            const get = table.get(id);
            get.onsuccess = () => resolve(get.result);
            get.onerror = () => reject(get.error);
          });
          if (typeof url === "string" && (await digestOf(url)) === id) keep(id, url);
        }),
      );
    } finally {
      db.close();
    }
  } catch {
    // Reading the draft reports what is missing and leaves the stored draft as it is.
  }
}

export function serializeDraft(value: unknown): string {
  return JSON.stringify(value, (key, item) => {
    if (key !== "url" || typeof item !== "string") return item;
    const id = digests.get(item);
    return id ? scheme + id : item;
  });
}

export function parseDraft(text: string): unknown {
  if (!text.includes(scheme)) return JSON.parse(text);
  return JSON.parse(text, (key, item) => {
    if (key !== "url" || typeof item !== "string" || !item.startsWith(scheme)) return item;
    const url = urls.get(item.slice(scheme.length));
    if (!url) throw new Error("TEXTURE_CACHE_MISSING");
    return url;
  });
}
