import { apiJson, errorCode, errorPayload } from "./coreApi";
import { rememberVfxData } from "./draftTextures";
import { t } from "./i18n";
import type { PresetEntry } from "./presets";
import type { Asset, VfxCategory } from "./types";
import type { VfxGraph } from "./vfx";

/**
 * Finished VFX presets: the ones that ship with the app, free and always ready, and the cloud presets of the family `vfx`
 * (core_daemon/vfx_library.py, docs/PRESET_DELIVERY.md).
 * Before a cloud preset is granted the workshop knows its public thumbnail, name and description and nothing else; using one
 * fetches its design through the preset store, and the placed effect carries that design as the user's own scene data.
 */
export interface VfxPreset extends PresetEntry {
  /** Slug, the id inside the family. `assetId` is the cloud id (`vfx.<slug>`), what a tile and a drag carry. */
  id: string;
  assetId: string;
  /** Canonical Chinese description; `i18n` has the per-language text. */
  description: string;
  color: string;
  category: VfxCategory;
  tags: string[];
  /** Its phases, and the named moments sounds and scenes can hang on to. */
  phases: { id: string; frames: number; loop: boolean }[];
  markers: string[];
  /** Places outside the effect that a game has to provide, such as the two ends of a line. */
  points: string[];
  bodies: string[];
}

export const VFX_PRESET_PREFIX = "vfx.";
// Nothing here imports React (the hook is src/useVfxPresets.ts), so the module loads anywhere, tests included.
export const VFX_PRESETS_ROUTE = "/production/presets?family=vfx";
const route = "/production/vfx/presets"; // what only an effect has: its design and the preview of it

export const isPresetId = (id: string) => id.startsWith(VFX_PRESET_PREFIX);

/** Route of the public thumbnail of a preset (served from the daemon's cache of the catalogue's pictures), for DaemonImage. */
export function presetThumbUrl(p: Pick<PresetEntry, "assetId" | "thumb">): string | undefined {
  return p.thumb && p.assetId ? `/production/presets/${encodeURIComponent(p.assetId)}/thumbnail` : undefined;
}

/** The design of a preset, decrypted in memory by the daemon. Throws with the preset store's codes. */
export function loadPresetDesign(assetId: string) {
  const slug = assetId.startsWith(VFX_PRESET_PREFIX) ? assetId.slice(VFX_PRESET_PREFIX.length) : assetId;
  return apiJson<{ preset: VfxPreset; graph: VfxGraph }>(`${route}/${encodeURIComponent(slug)}/design`);
}

/** Live 3D viewport preview of any VFX preset (works without login; marks `previewOnly` when unentitled so export stays gated). */
export async function loadPresetPreview(assetId: string, signal?: AbortSignal) {
  const slug = assetId.startsWith(VFX_PRESET_PREFIX) ? assetId.slice(VFX_PRESET_PREFIX.length) : assetId;
  const source = await apiJson<{ preset: VfxPreset; graph: VfxGraph; previewOnly?: boolean }>(`${route}/${encodeURIComponent(slug)}/preview`, { signal });
  if (source.preset?.assetId !== VFX_PRESET_PREFIX + slug) throw new Error(t("素材与所选特效不符"));
  if (!source.graph?.design || !source.graph.layers?.length) throw new Error(t("无法读取这个特效的源文件"));
  if (!signal?.aborted && !source.previewOnly && source.preset.tier === "free") await rememberVfxData(source.graph);
  return source;
}

export type LoadedPreset = Awaited<ReturnType<typeof loadPresetPreview>>;

const hasText = (value: unknown): value is string => typeof value === "string" && value.trim() !== "";
const isDesign = (value: unknown) => value !== null && typeof value === "object";

/**
 * Commands and saved scenes that reach the app from an agent name a paid preset by reference (`originPreset`) and carry
 * no design: a paid design never travels through MCP or the command queue. The app fetches it here, with its own
 * session, before it runs the command. An `item.add` fails with the preset store's code when the design cannot be
 * fetched; the items of a `scene.load` that cannot be opened get an `unavailable` record like a scene loaded from the
 * library.
 */
export async function withPresetDesigns(command: Record<string, unknown>): Promise<Record<string, unknown>> {
  if (command.type === "item.add" && hasText(command.originPreset) && !isDesign(command.vfx)) {
    const { graph } = await loadPresetDesign(command.originPreset);
    return { ...command, vfx: graph };
  }
  const scene = command.scene as { items?: Array<Record<string, unknown>> } | undefined;
  if (command.type !== "scene.load" || !scene || !Array.isArray(scene.items)) return command;
  const open = (item: Record<string, unknown>) => hasText(item.originPreset) && !isDesign(item.vfx) && !isDesign(item.unavailable);
  const wanted = [...new Set(scene.items.filter(open).map((item) => String(item.originPreset)))];
  if (wanted.length === 0) return command;
  const designs = new Map<string, { graph?: VfxGraph; unavailable?: Record<string, unknown> }>();
  await Promise.all(
    wanted.map(async (assetId) => {
      try {
        designs.set(assetId, { graph: (await loadPresetDesign(assetId)).graph });
      } catch (err) {
        designs.set(assetId, {
          unavailable: {
            ...(errorPayload(err) ?? {}),
            code: errorCode(err) ?? "UNAVAILABLE",
            detail: err instanceof Error ? err.message : String(err),
            assetId,
          },
        });
      }
    }),
  );
  const items = scene.items.map((item) => {
    if (!open(item)) return item;
    const found = designs.get(String(item.originPreset))!;
    return found.graph ? { ...item, vfx: found.graph } : { ...item, vfx: null, unavailable: found.unavailable };
  });
  return { ...command, scene: { ...scene, items } };
}

/** A preset as a library tile: the id is the cloud id, `preset` says what it is for this account. */
export type PresetAsset = Asset & { preset?: VfxPreset };

export function presetAsAsset(p: VfxPreset): PresetAsset {
  return { id: p.assetId, name: p.name, color: p.color, category: p.category, tags: p.tags, description: p.description, preset: p };
}

/** What `item.add` needs to make a scene item of a preset that is not in any bundled catalogue. */
export function presetFields(p: VfxPreset) {
  return { name: p.name, color: p.color, category: p.category, tags: p.tags, description: p.description };
}
