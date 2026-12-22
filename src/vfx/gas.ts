import * as THREE from "three";
import { apiBytes, apiJson } from "../coreApi";
import { t } from "../i18n";

/** Entry of a recorded gas sequence; size is X, Y, Z in voxels. */
export type GasEntry = { file: string; size: [number, number, number]; frames: number };
export type GasSource = (name: string) => Promise<{ entry: GasEntry; png: Blob }>;
type GasListing = { name: string; bundled: boolean; entry: GasEntry };

/** The two recordings that ship with the app are static files; the daemon downloads and decrypts all others. */
export const daemonGas: GasSource = async (name) => {
  const { volumes } = await apiJson<{ volumes: GasListing[] }>("/production/vfx/volumes");
  const found = volumes.find((v) => v.name === name);
  if (!found) throw new Error(t("没有名为 {name} 的三维烟火数据", { name }));
  if (found.bundled) {
    const reply = await fetch("./vfx/volume/" + found.entry.file);
    if (!reply.ok) throw new Error(t("无法载入三维烟火数据 {file}", { file: found.entry.file }));
    return { entry: found.entry, png: await reply.blob() };
  }
  const bytes = await apiBytes("/production/vfx/volumes/" + encodeURIComponent(name) + "/png?preview=1");
  return { entry: found.entry, png: new Blob([bytes], { type: "image/png" }) };
};

// The picture holds X within Z along a line and frames below each other, so a frame already is a 3D texture (X, Z, Y).
async function decode(entry: GasEntry, png: Blob) {
  const [x, y, z] = entry.size;
  const bitmap = await createImageBitmap(png, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  if (bitmap.width !== x * z || bitmap.height !== y * entry.frames)
    throw new Error(t("三维烟火数据 {file} 的尺寸不对", { file: entry.file }));
  const canvas = document.createElement("canvas");
  canvas.width = x * z;
  canvas.height = y;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  const frames = Array.from({ length: entry.frames }, (_, i) => {
    ctx.clearRect(0, 0, x * z, y);
    ctx.drawImage(bitmap, 0, i * y, x * z, y, 0, 0, x * z, y);
    const texture = new THREE.Data3DTexture(new Uint8Array(ctx.getImageData(0, 0, x * z, y).data.buffer), x, z, y);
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
