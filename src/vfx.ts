/**
 * The layered design of an effect (core_daemon/vfx/schema.py is the contract). The workshop edits it and the daemon
 * checks and compiles it; what is drawn comes from the compiled form (src/vfx/).
 */
import { WORKSHOP_FRAMES } from "./sceneLimits";

export interface VfxPhase {
  id: string;
  frames: number;
  loop: boolean;
  /** How often the preview plays it. */
  repeats: number;
  fade: number;
  travel: [number, number, number];
}
/** A place outside the effect that the game moves. What is written here is its movement in the preview. */
export interface VfxPoint {
  phase: string;
  /** Everything else; the forms read it with the definitions of the format. */
  [field: string]: unknown;
}
export interface VfxDesign {
  radius: number;
  color: string;
  seed: number;
  phases: VfxPhase[];
  markers: Record<string, { phase: string; frame: number }>;
  points?: Record<string, VfxPoint>;
  /** Models outside the effect that the game gives. What is written here stands in for them in the preview. */
  bodies?: Record<string, VfxPoint>;
  /** Design fields a revision has to keep. */
  locks?: string[];
}
export interface VfxLayer {
  id: string;
  name: string;
  kind: string;
  phase: string;
  /** Marker that `start` counts from; without one it counts from the beginning of the phase. */
  marker?: string | null;
  start: number;
  length: number;
  visible?: boolean;
  locked?: boolean;
  /** Everything a kind adds; the forms read it with the definitions of the format. */
  [field: string]: unknown;
}
/** An embedded PNG. `textureId` names it in the texture archive. */
export interface VfxTexture {
  url: string;
  prompt?: string;
  textureId?: string;
  rgba?: boolean;
}
export interface VfxGraph {
  version: 2;
  design: VfxDesign;
  layers: VfxLayer[];
  textures?: Record<string, VfxTexture>;
  meshes?: Record<string, {
    vertices: number; indices: number; uv: boolean; data: string;
    poses?: { count: number; data: string };
    surfaces?: {color: number[]; alpha: number; metallic: number; roughness: number; spans: number[][]; url?: string; matrix?: number[]; repeat?: boolean; cutout?: [number, number];
      metalRough?: {url: string; repeat: boolean; matrix: number[]};
      detailNormal?: {url: string; repeat: boolean; matrix: number[]; scale: number};
      occlusion?: {url: string; repeat: boolean; matrix: number[]; strength: number}}[];
  }>;
}

const isRow = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const isCount = (value: unknown, least: number) => Number.isInteger(value) && (value as number) >= least;

/** Whether a value has the shape every part of the workshop relies on. Its fields are the daemon's to check. */
export function isGraph(value: unknown): value is VfxGraph {
  if (!isRow(value) || value.version !== 2 || !isRow(value.design) || !Array.isArray(value.layers) || !value.layers.length)
    return false;
  const { phases, markers, points, bodies, radius, color } = value.design;
  if (typeof radius !== "number" || typeof color !== "string" || !isRow(markers) || !Array.isArray(phases) || !phases.length)
    return false;
  const names = new Set<unknown>();
  for (const phase of phases) {
    if (!isRow(phase) || typeof phase.id !== "string" || !isCount(phase.frames, 1) || !isCount(phase.repeats, 1) || typeof phase.loop !== "boolean")
      return false;
    names.add(phase.id);
  }
  return (
    Object.values(markers).every((m) => isRow(m) && names.has(m.phase) && isCount(m.frame, 0)) &&
    [points, bodies].every((given) => given === undefined || (isRow(given) && Object.values(given).every((one) => isRow(one) && names.has(one.phase)))) &&
    value.layers.every(
      (l) =>
        isRow(l) && typeof l.id === "string" && typeof l.name === "string" && typeof l.kind === "string" &&
        names.has(l.phase) && Number.isInteger(l.start) && isCount(l.length, 1) &&
        (l.marker == null || Object.hasOwn(markers, l.marker as string)),
    ) &&
    (value.textures === undefined || (isRow(value.textures) && Object.values(value.textures).every((x) => isRow(x) && typeof x.url === "string")))
  );
}

/** Frames of the whole preview, where every loop runs its `repeats`. */
export function previewLength(design: VfxDesign): number {
  return design.phases.reduce((sum, phase) => sum + phase.frames * phase.repeats, 0);
}

/** Exclusive playback end. Hidden instances keep their editing space but contribute no playback. */
export function contentLength(items: { visible: boolean; startFrame: number; vfx?: VfxGraph | null }[]): number {
  return items.reduce((end, item) => item.visible && item.vfx
    ? Math.max(end, item.startFrame + previewLength(item.vfx.design)) : end, 0);
}

/** Last frame of the time line of the effect workshop: everything on it ends before. */
export function workshopEnd(items: { startFrame: number; vfx?: VfxGraph | null }[]): number {
  const needed = items.map((item) => item.startFrame + Math.max(1, item.vfx ? previewLength(item.vfx.design) : 0));
  return Math.max(1, Math.ceil(Math.max(0, ...needed) / WORKSHOP_FRAMES)) * WORKSHOP_FRAMES - 1;
}

/** First preview frame of a phase. */
export function phaseStart(design: VfxDesign, id: string): number {
  let at = 0;
  for (const phase of design.phases) {
    if (phase.id === id) return at;
    at += phase.frames * phase.repeats;
  }
  throw new Error(`No phase ${id}`);
}

/** Preview frame at which a marker comes up for the first time. */
export function markerFrame(design: VfxDesign, name: string): number {
  const marker = design.markers[name];
  return phaseStart(design, marker.phase) + marker.frame;
}

/** First frame and length of a layer in the preview, the first time its phase plays. */
export function layerSpan(design: VfxDesign, layer: VfxLayer): { start: number; length: number } {
  const from = layer.marker ? markerFrame(design, layer.marker) : phaseStart(design, layer.phase);
  return { start: from + layer.start, length: layer.length };
}

type Holder = Record<string, unknown> | unknown[];

/** The value at a dotted path such as `look.glow` or `position.0`, or undefined. */
export function fieldAt(root: unknown, path: string): unknown {
  let at: unknown = root;
  for (const key of path.split(".")) {
    if (at === null || typeof at !== "object") return undefined;
    at = (at as Record<string, unknown>)[key];
  }
  return at;
}

/** A copy of `root` with the value at a dotted path replaced; undefined removes the field. */
export function withField<T extends object>(root: T, path: string, value: unknown): T {
  const [key, ...rest] = path.split(".");
  const copy = (Array.isArray(root) ? [...root] : { ...root }) as Holder;
  const held = copy as Record<string, unknown>;
  if (!rest.length) {
    if (value !== undefined) held[key] = value;
    else if (Array.isArray(copy)) copy.splice(Number(key), 1);
    else delete held[key];
    return copy as T;
  }
  const next = held[key];
  if (next === null || typeof next !== "object") throw new Error(`No field ${key}`);
  held[key] = withField(next as object, rest.join("."), value);
  return copy as T;
}

/** The design with one layer changed. */
export function withLayer(graph: VfxGraph, id: string, change: (layer: VfxLayer) => VfxLayer): VfxGraph {
  return { ...graph, layers: graph.layers.map((layer) => (layer.id === id ? change(layer) : layer)) };
}

/** Ids of the layers that need another one: they move along with it, are carried by it, or are released by its particles. */
export function dependents(graph: VfxGraph, id: string): string[] {
  return graph.layers.filter((l) => l.follow === id || fieldAt(l, "carriedBy") === id || fieldAt(l, "source.layer") === id).map((l) => l.id);
}

/** An id for a copy that no layer of the design has. */
export function freeId(taken: readonly string[], base: string): string {
  for (let n = 2; ; n++) {
    const id = `${base.slice(0, 20).replace(/_\d+$/, "")}_${n}`;
    if (!taken.includes(id)) return id;
  }
}

/** Layers by the name of the texture their pattern comes from. */
export function textureUsers(graph: VfxGraph, name: string): VfxLayer[] {
  return graph.layers.filter((layer) => {
    const mask = fieldAt(layer, "look.mask");
    const kind = fieldAt(mask, "type");
    if (kind === "image" && fieldAt(mask, "texture") === name) return true;
    if (kind !== "stack" && kind !== "image") return false;
    const uses = (operand: unknown) => fieldAt(operand, "type") === "pixels" && fieldAt(operand, "texture") === name;
    const ops = fieldAt(mask, "operations");
    return uses(fieldAt(mask, "base")) || (Array.isArray(ops) && ops.some(row => uses(fieldAt(row, "apply.mask"))));
  });
}

/** The design as text for an AI that edits it: everything but the bytes of its pictures. */
export function withoutPictures(graph: VfxGraph) {
  const { textures, meshes, ...rest } = graph;
  return { ...rest, textures: Object.fromEntries(Object.entries(textures ?? {}).map(([name, { url: _url, ...info }]) => [name, info])),
    ...(meshes && { meshes: Object.fromEntries(Object.entries(meshes).map(([key, { vertices, indices, uv }]) => [key, { vertices, indices, uv }])) }) };
}
