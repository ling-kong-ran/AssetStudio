import { readDataUrl, toAttachmentPayloads, type AgentAttachment } from "./agentAttachments";
import { apiBytes, apiJson, post } from "./coreApi";
import type { VfxGraph, VfxLayer, VfxTexture } from "./vfx";

/** A design whose textures are named by `textureId`, with their pictures from the texture archive. */
export async function withDrawnTextures(graph: VfxGraph): Promise<VfxGraph> {
  const rows = Object.entries(graph.textures ?? {});
  if (!rows.length) return graph;
  const drawn = await Promise.all(
    rows.map(async ([name, entry]): Promise<[string, VfxTexture]> => {
      if (entry.url || !entry.textureId) return [name, entry];
      return [name, { ...entry, url: await readDataUrl(new Blob([await apiBytes("/vfx/textures/" + encodeURIComponent(entry.textureId))], { type: "image/png" })) }];
    }),
  );
  return { ...graph, textures: Object.fromEntries(drawn) };
}

type Made = VfxTexture & { textureId: string; prompt: string; warning?: string };
const entry = ({ url, prompt, textureId, rgba }: Made): VfxTexture => ({ url, prompt, textureId, ...(rgba !== undefined && { rgba }) });

/** Draws a texture with the user's picture channel: from words, from files that show what is wanted, and after `soFar`, the picture it
 *  replaces. The `layers` that use the texture `name` decide how it is painted. `warning`: the picture came out smaller than it should. */
export async function drawTexture(name: string, layers: VfxLayer[], prompt: string, files: AgentAttachment[], soFar?: string, rgba?: boolean): Promise<{ texture: VfxTexture; warning?: string }> {
  const made = await apiJson<Made>("/vfx/textures/generate", post({ prompt, name, layers, rgba, attachments: toAttachmentPayloads(files), ...(soFar ? { soFar } : {}) }));
  return { texture: entry(made), warning: made.warning };
}

/** Brings a picture file into the texture archive; `shows` says what is on it. */
export async function importTexture(file: Blob, shows: string, rgba?: boolean): Promise<{ texture: VfxTexture }> {
  const imageBase64 = await readDataUrl(file);
  return { texture: entry(await apiJson<Made>("/vfx/textures/import", post({ prompt: shows, imageBase64, rgba }))) };
}
