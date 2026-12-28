/**
 * Drafts live in the browser's small text store. Pictures, mesh buffers and poses go into the existing IndexedDB
 * store first so the synchronous command bus can write their digests. Commands, exports and saved scenes still
 * carry the original data. Keep the database and store names so earlier drafts remain readable.
 */
import type { VfxGraph } from "./vfx";

const scheme = "draft-texture:";
const meshScheme = "draft-mesh:";
const ref = /(?:"url":"draft-texture:|"data":"draft-mesh:)([a-f0-9]{64})"/g;
const dbName = "asset-studio-draft-textures";
const values = new Map<string, string>();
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

async function digestOf(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

function keep(id: string, value: string) {
  values.set(id, value);
  digests.set(value, id);
}

/** Store only the binary fields declared by the effect format, never arbitrary command text. */
export async function rememberVfxData(graph: Pick<VfxGraph, "textures" | "meshes">) {
  const fresh = new Set<string>();
  const add = (value?: string) => {
    if (value && !digests.has(value)) fresh.add(value);
  };
  const image = (url?: string) => {
    if (url?.startsWith("data:image/")) add(url);
  };
  for (const texture of Object.values(graph.textures ?? {})) image(texture.url);
  for (const mesh of Object.values(graph.meshes ?? {})) {
    add(mesh.data);
    add(mesh.poses?.data);
    for (const surface of mesh.surfaces ?? []) {
      image(surface.url);
      image(surface.metalRough?.url);
      image(surface.detailNormal?.url);
      image(surface.occlusion?.url);
    }
  }
  if (!fresh.size) return;
  try {
    const rows = await Promise.all(Array.from(fresh, async (value) => [await digestOf(value), value] as const));
    const db = await openStore();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction("png", "readwrite");
        tx.oncomplete = () => resolve();
        tx.onabort = tx.onerror = () => reject(tx.error);
        for (const [id, value] of rows) tx.objectStore("png").put(value, id);
      });
      for (const [id, value] of rows) keep(id, value);
    } finally {
      db.close();
    }
  } catch {
    // The draft retains the full data inline. WorkspaceBus reports any failure to save it.
  }
}

/** Load and verify referenced data before reading the draft. */
export async function warmDrafts(changed?: string) {
  const ids = new Set<string>();
  const scan = (text: string) => {
    for (const [, id] of text.matchAll(ref)) if (!values.has(id)) ids.add(id);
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
          const value = await new Promise<unknown>((resolve, reject) => {
            const get = table.get(id);
            get.onsuccess = () => resolve(get.result);
            get.onerror = () => reject(get.error);
          });
          if (typeof value === "string" && (await digestOf(value)) === id) keep(id, value);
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
    if ((key !== "url" && key !== "data") || typeof item !== "string") return item;
    const id = digests.get(item);
    return id ? (key === "url" ? scheme : meshScheme) + id : item;
  });
}

export function parseDraft(text: string): unknown {
  if (!text.includes(scheme) && !text.includes(meshScheme)) return JSON.parse(text);
  return JSON.parse(text, (key, item) => {
    const prefix = key === "url" ? scheme : key === "data" ? meshScheme : null;
    if (!prefix || typeof item !== "string" || !item.startsWith(prefix)) return item;
    const value = values.get(item.slice(prefix.length));
    if (!value) throw new Error(key === "url" ? "TEXTURE_CACHE_MISSING" : "MESH_CACHE_MISSING");
    return value;
  });
}
