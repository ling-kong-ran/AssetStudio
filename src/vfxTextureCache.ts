import * as THREE from "three";

const dummyData = new Uint8Array([0, 0, 0, 0]);
export const DUMMY_VFX_TEXTURE = new THREE.DataTexture(
  dummyData,
  1,
  1,
  THREE.RGBAFormat,
);
DUMMY_VFX_TEXTURE.needsUpdate = true;

interface CacheEntry {
  texture: THREE.Texture;
  loaded: boolean;
  /** The image could not be loaded; callers decide how to report it. */
  failed: boolean;
  waiters: Set<() => void>;
  lastUsed: number;
}

const MAX_CACHE = 64;
const cache = new Map<string, CacheEntry>();

function evictOldest() {
  if (cache.size <= MAX_CACHE) return;
  let oldestKey: string | null = null;
  let oldestTime = Infinity;
  for (const [k, v] of cache) {
    if (v.lastUsed < oldestTime) {
      oldestTime = v.lastUsed;
      oldestKey = k;
    }
  }
  if (oldestKey) {
    const entry = cache.get(oldestKey);
    entry?.texture.dispose();
    cache.delete(oldestKey);
  }
}

/**
 * Resolve a custom VFX layer texture URL (`data:image/...` or local `/vfx/textures/...`)
 * into a cached THREE.Texture and trigger `onLoaded` once decoded so paused viewports redraw.
 */
export function resolveVfxTexture(
  url: string,
  onLoaded?: () => void,
): { texture: THREE.Texture; ready: boolean; failed: boolean } {
  let entry = cache.get(url);
  if (entry) {
    entry.lastUsed = Date.now();
    if (!entry.loaded && onLoaded) entry.waiters.add(onLoaded);
    return {
      texture: entry.loaded ? entry.texture : DUMMY_VFX_TEXTURE,
      ready: entry.loaded,
      failed: entry.failed,
    };
  }

  const texture = new THREE.Texture();
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.RepeatWrapping;
  texture.generateMipmaps = true;
  texture.minFilter = THREE.LinearMipmapLinearFilter;
  texture.magFilter = THREE.LinearFilter;
  texture.anisotropy = 4;

  const next: CacheEntry = {
    texture,
    loaded: false,
    failed: false,
    waiters: new Set(onLoaded ? [onLoaded] : []),
    lastUsed: Date.now(),
  };
  cache.set(url, next);
  evictOldest();

  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    texture.image = img;
    texture.needsUpdate = true;
    next.loaded = true;
    for (const fn of next.waiters) fn();
    next.waiters.clear();
  };
  img.onerror = () => {
    next.failed = true;
    for (const fn of next.waiters) fn();
    next.waiters.clear();
  };
  img.src = url;

  return { texture: DUMMY_VFX_TEXTURE, ready: false, failed: false };
}
