import { apiBytes, apiJson, post } from "./coreApi";
import type { VfxGraph, VfxTexture } from "./vfx";

const dataUrl = (bytes: ArrayBuffer) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(new Blob([bytes], { type: "image/png" }));
  });

/** A design whose textures are named by `textureId`, with their pictures from the texture archive. */
export async function withDrawnTextures(graph: VfxGraph): Promise<VfxGraph> {
  const rows = Object.entries(graph.textures ?? {});
  if (!rows.length) return graph;
  const drawn = await Promise.all(
    rows.map(async ([name, entry]): Promise<[string, VfxTexture]> => {
      if (entry.url || !entry.textureId) return [name, entry];
      return [name, { ...entry, url: await dataUrl(await apiBytes("/vfx/textures/" + encodeURIComponent(entry.textureId))) }];
    }),
  );
  return { ...graph, textures: Object.fromEntries(drawn) };
}

type Made = VfxTexture & { textureId: string; prompt: string; warning?: string };
const entry = ({ url, prompt, textureId }: Made): VfxTexture => ({ url, prompt, textureId });

/** Draws a texture from words with the user's picture channel. `warning`: the picture came out smaller than it should. */
export async function drawTexture(prompt: string, grid?: [number, number]): Promise<{ texture: VfxTexture; warning?: string }> {
  const made = await apiJson<Made>("/vfx/textures/generate", post({ prompt, ...(grid ? { grid } : {}) }));
  return { texture: entry(made), warning: made.warning };
}

/** Brings a picture file into the texture archive; `shows` says what is on it. */
export async function importTexture(file: Blob, shows: string): Promise<{ texture: VfxTexture }> {
  const imageBase64 = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
  return { texture: entry(await apiJson<Made>("/vfx/textures/import", post({ prompt: shows, imageBase64 }))) };
}
