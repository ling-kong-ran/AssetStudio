import * as THREE from "three";
import { apiBytes, apiJson } from "../coreApi";
import { t } from "../i18n";

/** Entry of a recorded gas sequence; size is X, Y, Z in voxels. */
export type GasEntry = { file: string; size: [number, number, number]; frames: number };
export type GasSource = (name: string) => Promise<{ entry: GasEntry; png: Blob }>;
type GasListing = { name: string; bundled: boolean; entry: GasEntry };

/**
 * The two recordings that ship with the app are static files. The daemon downloads and decrypts the others of the library
 * and simulates what a design describes by numbers, once, which takes some seconds.
 */
export const daemonGas: GasSource = async (name) => {
  const found = await apiJson<GasListing>("/production/vfx/volumes/" + encodeURIComponent(name));
  if (found.bundled) {
    const reply = await fetch("./vfx/volume/" + found.entry.file);
    if (!reply.ok) throw new Error(t("无法载入气体录像 {file}", { file: found.entry.file }));
    return { entry: found.entry, png: await reply.blob() };
  }
  const bytes = await apiBytes("/production/vfx/volumes/" + encodeURIComponent(name) + "/png?preview=1");
  return { entry: found.entry, png: new Blob([bytes], { type: "image/png" }) };
};

/**
 * Writes into the fourth channel how far every voxel is at least from the nearest gas, as a share of the box, 255 for all
 * of it. The same as `room` of core_daemon/vfx/native.py, which does it for the engines: in blocks of two voxels, up to a
 * third of the shortest side, and always a little too small, because a picture is read between voxels.
 */
function markRoom(voxels: Uint8Array, sides: [number, number, number]) {
  const reach = 12;
  const [a, b, c] = sides, [ca, cb, cc] = sides.map((n) => Math.ceil(n / 2));
  let way = new Float32Array(ca * cb * cc).fill(Infinity);
  for (let k = 0, i = 0; k < c; k++)
    for (let j = 0; j < b; j++)
      for (let n = 0; n < a; n++, i += 4) if (voxels[i] || voxels[i + 1]) way[((k >> 1) * cb + (j >> 1)) * ca + (n >> 1)] = 0;
  [[ca, 1, a], [cb, ca, b], [cc, ca * cb, c]].forEach(([count, stride, side]) => {
    const near = way.slice();
    for (let step = 1; step <= Math.min(reach, count - 1); step++) {
      const apart = (((step - 1) * 2) / side) ** 2, ahead = step * stride;
      for (let i = 0; i < way.length; i++) {
        if (Math.floor(i / stride) % count >= count - step) continue;
        near[i] = Math.min(near[i], way[i + ahead] + apart);
        near[i + ahead] = Math.min(near[i + ahead], way[i] + apart);
      }
    }
    way = near;
  });
  const most = (reach * 2) / Math.max(...sides), between = Math.sqrt(3) / Math.min(...sides);
  const far = Uint8Array.from(way, (v) => Math.max(0, Math.min(Math.sqrt(v), most, 1) - between) * 255);
  for (let k = 0, i = 3; k < c; k++)
    for (let j = 0; j < b; j++) for (let n = 0; n < a; n++, i += 4) voxels[i] = far[((k >> 1) * cb + (j >> 1)) * ca + (n >> 1)];
}

// The picture holds X within Z along a line and frames below each other, so a frame already is a 3D texture (X, Z, Y).
async function decode(entry: GasEntry, png: Blob) {
  const [x, y, z] = entry.size;
  const bitmap = await createImageBitmap(png, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  if (bitmap.width !== x * z || bitmap.height !== y * entry.frames)
    throw new Error(t("气体录像 {file} 的尺寸不对", { file: entry.file }));
  const canvas = document.createElement("canvas");
  canvas.width = x * z;
  canvas.height = y;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const frames = Array.from({ length: entry.frames }, (_, i) => {
    ctx.clearRect(0, 0, x * z, y);
    ctx.drawImage(bitmap, 0, i * y, x * z, y, 0, 0, x * z, y);
    const voxels = new Uint8Array(ctx.getImageData(0, 0, x * z, y).data.buffer);
    markRoom(voxels, [x, z, y]);
    const texture = new THREE.Data3DTexture(voxels, x, z, y);
    texture.minFilter = texture.magFilter = THREE.LinearFilter;
    texture.needsUpdate = true;
    return texture;
  });
  bitmap.close();
  return frames;
}

type Held = { users: number; frames: Promise<THREE.Data3DTexture[]> };
const held = new Map<string, Held>();

/** Shared between every player that shows the same recording. */
export function holdGas(name: string, source: GasSource) {
  let entry = held.get(name);
  if (!entry) {
    entry = { users: 0, frames: source(name).then(({ entry, png }) => decode(entry, png)) };
    held.set(name, entry);
    // A failed download is asked for again by the next effect that needs it.
    entry.frames.catch(() => held.delete(name));
  }
  const mine = entry;
  mine.users++;
  return {
    frames: mine.frames,
    release() {
      if (--mine.users) return;
      if (held.get(name) === mine) held.delete(name);
      mine.frames.then((all) => all.forEach((f) => f.dispose()), () => undefined);
    },
  };
}
