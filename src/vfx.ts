import library from "../core_daemon/data/vfx_motion.json" with {type:"json"};
import { FPS } from "./sceneLimits";
import { tc } from "./i18n";

export interface VfxLayerTexture {
  url: string;
  textureId?: string;
  label?: string;
  strength: number;
  tile: number;
  alphaFromLuma: boolean;
}
export type VfxLock="radius"|"frames"|"loop"|"event"|"style";
export interface VfxDesign {
  surface?: "flow" | "classic";
  spatial?: boolean;
  event?:number;
  roof?:{width:number;height:number;depth:number};
  locks?:VfxLock[];
  excludeParticles?:boolean;
  version: 1;
  frames: number;
  radius: number;
  seed: number;
  loop: boolean;
}
import { boundSource, isMedium, type Medium } from "./vfxMedium";

export interface VfxGraph {
  materialAtlas?: {layout: "material-grid-v1"; id: string; url: string; thickness?: string; features?: {angle:number;elongation:number;mouth:number}};
  design?: VfxDesign;
  version: 1;
  layers: VfxLayer[];
}
export interface VfxLayer {
  tint?: string;
  medium?: Medium;
  emitter?: Partial<typeof library.emitter>;
  impactResponse?: "burst";
  locked?:boolean;
  shape?: string;
  layout?: string;
  motion?: string;
  order?: string;
  tone?: string;
  id: string;
  name: string;
  visible: boolean;
  texture?: VfxLayerTexture;
  /** Gas of a volume layer: the name of a basic volume or of a delivered one (see vfxVolume.ts volumeLibrary). */
  volume?: string;
  /** Bolt layers: branch count, branch length (fraction of the channel), extra channel above (radii), width factor. */
  bolt?: { branches?: number; reach?: number; top?: number; width?: number };
  /** Placement of everything the layer draws: Ry(yaw) Rx(pitch) Rz(roll) in degrees, then lifted by `lift` radii. */
  place?: { pitch?: number; yaw?: number; roll?: number; lift?: number };
  /** Drawn as solid meshes instead of quads: tumbling rocks, or swords along the quad's height. */
  solid?: "rock" | "blade";
  art?: "cluster" | "ice" | "gate" | "outer" | "throat" | "lens" | "plates" | "disc" | "ribbons" | "debris" | "dust" | "star" | "frost" | "ground";
  atmosphere?: "embers" | "sparks" | "flash" | "dust";
  ignition?: number;
  smokeCover?: number;
  nodes: VfxNode[];
}
export interface VfxKey {
  frame: number;
  value: number;
}
export interface VfxNode {
  id: string;
  kind: string;
  name: string;
  params: Record<string, number>;
  keys: Record<string, VfxKey[]>;
}

const FORM_BASE = {
  shape: {...library.shapes,glow:"柔光", ring:"刻度环", wake:"弧形拖尾", koi:"锦鲤", cell:"六边形", petal:"花瓣", star:"星尘", shard:"晶片"}, // i18n-content: stored form labels, shown through tc()
  layout: {center:"居中", radial:"环形", grid:"蜂巢", scatter:"散布"}, // i18n-content: stored form labels, shown through tc()
  motion: {...library.motions,pulse:"脉动", open:"展开", chase:"追逐", rise:"上升", burst:"迸发", sweep:"扫过"}, // i18n-content: stored form labels, shown through tc()
  order: {all:"同时", sequence:"逐个", left:"从左到右", right:"从右到左", out:"从内到外", in:"从外到内"}, // i18n-content: stored form labels, shown through tc()
  tone: {base:"主色", light:"亮色", gold:"金色", deep:"暗色", neutral:"中性灰", char:"焦黑"}, // i18n-content: stored form labels, shown through tc()
};

// Labels of built-in form choices are content data (the daemon's shape and motion tables carry Chinese).
function localizedChoices(field: keyof typeof FORM_BASE): Record<string, string> {
  return Object.fromEntries(Object.entries(FORM_BASE[field] as Record<string, string>).map(([k, v]) => [k, tc(v)]));
}

/** Stored (canonical) name of a form shape, for a layer renamed after its shape. Display it with tc(). */
export function formShapeName(shape: string): string {
  return (FORM_BASE.shape as Record<string, string>)[shape] ?? shape;
}

export const formChoices: Record<"shape" | "layout" | "motion" | "order" | "tone", Record<string, string>> = {
  get shape() { return localizedChoices("shape"); },
  get layout() { return localizedChoices("layout"); },
  get motion() { return localizedChoices("motion"); },
  get order() { return localizedChoices("order"); },
  get tone() { return localizedChoices("tone"); },
};

export const VFX_LAST_FRAME = 179;
/** Parameters of a design layer (core_daemon/vfx_design.py LIMITS). */
export const parameterRanges: Record<string, readonly [number, number]> = {
  opacity: [0, 1],
  size: [0.05, 4],
  spin: [-3, 3],
  count: [0, 64],
  speed: [0, 5],
};

function node(
  id: string,
  name: string,
  params: Record<string, number>,
): VfxNode {
  return { id, kind: id, name, params, keys: {} };
}

/** Bounds of a bolt layer's structure (core_daemon/vfx_design.py BOLT). */
/** Bounds of a layer's placement (core_daemon/vfx_design.py PLACE). */
export const PLACE_LIMITS = { pitch: [-90, 90], yaw: [-180, 180], roll: [-90, 90], lift: [0, 3] } as const;

export const BOLT_LIMITS = { branches: [0, 8], reach: [0.05, 0.9], top: [0, 6], width: [0.1, 2] } as const;

/** No layers: an item whose design has not arrived yet (a vault preset before preview or delivery). */
/**
 * A scene item keeps its design in `vfx`; the bake and engine package endpoints take it in `graph`. This is the only
 * place that turns one into the other. An item without a design is sent as it is, and the daemon names it.
 */
export function bakeItem<T extends { vfx?: VfxGraph }>(item: T): Omit<T, "vfx"> & { graph?: VfxGraph } {
  const { vfx, ...rest } = item;
  return { ...rest, graph: vfx };
}
export function emptyGraph(): VfxGraph {
  return { version: 1, layers: [] };
}

function object(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

function validEmitter(input: unknown): input is NonNullable<VfxLayer["emitter"]> {
  const data = object(input);
  if (!data) return false;
  const vector = (v: unknown, limit: number) =>
    Array.isArray(v) && v.length === 3 &&
    v.every((c) => typeof c === "number" && Math.abs(c) <= limit);
  return Object.entries(data).every(([key, value]) => {
    if (key === "contain") return typeof value === "boolean";
    if (key === "followStream") return typeof value === "string" && /^form[0-9]$/.test(value);
    if (key === "mode") return value === "flow" || value === "burst" || value === "trail";
    if (key === "path")
      return Array.isArray(value) && value.length >= 1 && value.length <= 8 &&
        value.every((v) => vector(v, 4));
    if (key === "velocity" || key === "acceleration")
      return vector(value, key === "velocity" ? 8 : 24);
    if (!Object.hasOwn(library.emitterLimits, key) || typeof value !== "number") return false;
      if (key === "maxBounces" && !Number.isInteger(value)) return false;
    const [lo, hi] = library.emitterLimits[key as keyof typeof library.emitterLimits];
    return lo <= value && value <= hi;
  });
}
function byId(value: unknown, id: string) {
  if (!Array.isArray(value)) return undefined;
  return value
    .slice(0, 32)
    .map(object)
    .find((row) => row?.id === id);
}
function normalizeNumber(key: string, value: unknown, fallback: number) {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  const [lo, hi] = parameterRanges[key];
  const result = Math.min(hi, Math.max(lo, value));
  return key === "count" ? Math.round(result) : result;
}

const SAFE_TEXTURE_URL =
  /^(data:image\/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=]+|\/vfx\/textures\/[0-9a-f]{16}|http:\/\/127\.0\.0\.1:\d+\/vfx\/textures\/[0-9a-f]{16})$/;

export function normalizeLayerTexture(
  input: unknown,
): VfxLayerTexture | undefined {
  const data = object(input);
  if (!data || typeof data.url !== "string") return undefined;
  const url = data.url.trim();
  if (!url || url.length > 1_600_000 || !SAFE_TEXTURE_URL.test(url)) {
    return undefined;
  }
  const strength =
    typeof data.strength === "number" && Number.isFinite(data.strength)
      ? Math.min(1, Math.max(0, data.strength))
      : 1;
  const tile =
    typeof data.tile === "number" && Number.isFinite(data.tile)
      ? Math.min(8, Math.max(0.25, data.tile))
      : 1;
  const alphaFromLuma =
    typeof data.alphaFromLuma === "boolean" ? data.alphaFromLuma : true;
  const out: VfxLayerTexture = { url, strength, tile, alphaFromLuma };
  if (
    typeof data.textureId === "string" &&
    /^[0-9a-fA-F_-]{4,64}$/.test(data.textureId.trim())
  ) {
    out.textureId = data.textureId.trim();
  }
  if (typeof data.label === "string" && data.label.trim()) {
    out.label = data.label.trim().slice(0, 120);
  }
  return out;
}

/** A layered design with the registered layer/node contract and finite, bounded values;
 * anything else becomes the empty graph. */
export function normalizeGraph(input: unknown): VfxGraph {
  const graph = emptyGraph(),
    data = object(input);
  const design = object(data?.design);
  if (data?.version !== 1 || !design) return graph;
  const {radius, frames, seed, loop} = design;
  if (design.version !== 1 || typeof radius !== "number" || !Number.isFinite(radius) ||
      radius < .1 || radius > 50 || typeof frames !== "number" || !Number.isInteger(frames) ||
      frames < 6 || frames > 179 || typeof seed !== "number" || !Number.isInteger(seed) ||
      seed < 0 || seed > 65535 || typeof loop !== "boolean" || !Array.isArray(data.layers) ||
      !data.layers.length || data.layers.length > 10) return graph;
  const layers: VfxLayer[] = [];
  for (const [i, row] of data.layers.entries()) {
    const l = object(row), id = "form" + i;
    const n = l && byId(l.nodes, id);
    if (!l || !n || l.id !== id || typeof n.name !== "string" || typeof l.name !== "string") return graph;
    const params = object(n.params);
    if (typeof l.visible !== "boolean" || n.kind !== "form" || !params || !object(n.keys) ||
        Object.keys(params).length !== Object.keys(parameterRanges).length ||
        Object.entries(parameterRanges).some(([key, [lo, hi]]) => {
          const value = params[key];
          return typeof value !== "number" || !Number.isFinite(value) || value < lo || value > hi ||
            (key === "count" && !Number.isInteger(value));
        })) return graph;
    const {shape,layout,motion,order,tone} = l;
    if (typeof shape !== "string" || !Object.keys(formChoices.shape).includes(shape)
        || typeof layout !== "string" || !Object.keys(formChoices.layout).includes(layout)
        || typeof motion !== "string" || !Object.keys(formChoices.motion).includes(motion)
        || typeof order !== "string" || !Object.keys(formChoices.order).includes(order)
        || typeof tone !== "string" || !Object.keys(formChoices.tone).includes(tone)) return graph;
    layers.push({id, shape, layout, motion, order, tone,...(typeof l.locked==="boolean"?{locked:l.locked}:{}), name:l.name.slice(0,60), visible:true,
      nodes:[{...node(id,n.name.slice(0,60),{...params} as Record<string, number>),kind:"form"}]});
    if (l.medium !== undefined) {
      if (!isMedium(l.medium) || l.medium.end > frames) return graph;
      layers[i].medium = structuredClone(l.medium);
    }
    if (l.impactResponse !== undefined) {
      if (l.impactResponse !== "burst" || motion !== "stream") return graph;
      layers[i].impactResponse = "burst";
    }
    if (l.emitter !== undefined) {
      if (!validEmitter(l.emitter)) return graph;
      layers[i].emitter = structuredClone(l.emitter);
    }
    if (typeof l.volume === "string" && /^[a-z][a-z0-9_]{0,31}$/.test(l.volume))
      layers[i].volume = l.volume;
    if (l.bolt !== undefined) {
      const b = object(l.bolt);
      if (shape !== "bolt" || !b || !Object.keys(b).length) return graph;
      const out: NonNullable<VfxLayer["bolt"]> = {};
      for (const [key, value] of Object.entries(b)) {
        const range = BOLT_LIMITS[key as keyof typeof BOLT_LIMITS];
        if (!range || typeof value !== "number" || value < range[0] || value > range[1] ||
            (key === "branches" && !Number.isInteger(value))) return graph;
        out[key as keyof typeof BOLT_LIMITS] = value;
      }
      layers[i].bolt = out;
    }
    const passes = ["solid", "volume", "art", "atmosphere"].filter(k => l[k] !== undefined);
    if (passes.length > 1 || (passes.length && (design.spatial !== true || design.surface !== "flow" ||
        ["fall","splash","stream"].includes(motion)))) return graph;
    for (const key of ["art", "atmosphere"] as const) {
      if (l[key] === undefined) continue;
      if (typeof l[key] !== "string" || !library.renderers[key].includes(l[key])) return graph;
      Object.assign(layers[i], {[key]: l[key]});
    }
    for (const key of ["ignition", "smokeCover"] as const) {
      const value = l[key];
      if (value === undefined) continue;
      if (!layers[i].volume || typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) return graph;
      layers[i][key] = value;
    }
    if (l.solid !== undefined) {
      if ((l.solid !== "rock" && l.solid !== "blade") || ["fall", "splash", "stream"].includes(motion)) return graph;
      layers[i].solid = l.solid;
    }
    if (l.place !== undefined) {
      const p = object(l.place);
      if (!p || !Object.keys(p).length || ["fall", "splash", "stream"].includes(motion)) return graph;
      const out: NonNullable<VfxLayer["place"]> = {};
      for (const [key, value] of Object.entries(p)) {
        const range = PLACE_LIMITS[key as keyof typeof PLACE_LIMITS];
        if (!range || typeof value !== "number" || value < range[0] || value > range[1]) return graph;
        out[key as keyof typeof PLACE_LIMITS] = value;
      }
      layers[i].place = out;
    }
  }
  if (layers.some(layer => layer.emitter?.followStream &&
      (layer.motion !== "advect" || !layers.some(source => source.id === layer.emitter?.followStream &&
        source.motion === "stream")))) return graph;
  if (layers.some(layer=>layer.medium?.bind && !boundSource(layers,layer,true))) return graph;
  const atlas = object(data.materialAtlas);
  if (atlas?.layout === "material-grid-v1" && typeof atlas.id === "string" && /^[a-f0-9]{64}$/.test(atlas.id) &&
      typeof atlas.url === "string" && atlas.url.startsWith("data:image/png;base64,") && atlas.url.length <= 1500000) {
    graph.materialAtlas = {layout: atlas.layout, id: atlas.id, url: atlas.url};
    if(typeof atlas.thickness==="string" && atlas.thickness.length===21848 &&
        /^[A-Za-z0-9+/]{21846}==$/.test(atlas.thickness)){
      graph.materialAtlas.thickness=atlas.thickness;
    }
    const info=object(atlas.features);
    if(info && typeof info.angle==="number" && Math.abs(info.angle)<=1.571 &&
      typeof info.elongation==="number" && info.elongation>=0 && info.elongation<=1 &&
      typeof info.mouth==="number" && info.mouth>=0 && info.mouth<=1){
      graph.materialAtlas.features={angle:info.angle,elongation:info.elongation,mouth:info.mouth};
    }
  }
  graph.design = {version:1, radius, frames, seed, loop};
  if (typeof design.spatial === "boolean") graph.design.spatial = design.spatial;
  if (design.surface === "flow" || design.surface === "classic") graph.design.surface = design.surface;
  if (typeof design.event==="number" && Number.isInteger(design.event) && design.event>0 && design.event<frames) graph.design.event=design.event;
  if(Array.isArray(design.locks)) graph.design.locks=design.locks.filter(k=>["radius","frames","loop","event","style"].includes(k));
  if(design.excludeParticles===true)graph.design.excludeParticles=true;
  const cover=object(design.roof);
  if(cover && ["width","height","depth"].every(k=>typeof cover[k]==="number" && cover[k]>=.01 && cover[k]<=(k==="height"?1.6:1)))
    graph.design.roof={width:Number(cover.width),height:Number(cover.height),depth:Number(cover.depth)};
  graph.layers = layers;
  for (const layer of graph.layers) {
    const source = byId(data.layers, layer.id);
    if (!source) continue;
    if (typeof source.visible === "boolean") layer.visible = source.visible;
    if (typeof source.tint === "string" && /^#[0-9a-f]{6}$/i.test(source.tint)) layer.tint = source.tint;
    const tex = normalizeLayerTexture(source.texture);
    if (tex && tex.url.startsWith("data:image/png;base64,") && tex.url.length<=420000) layer.texture = tex;
    for (const target of layer.nodes) {
      const value = byId(source.nodes, target.id);
      if (!value) continue;
      const keys = object(value.keys);
      for (const key of Object.keys(target.params)) {
        const curve = keys?.[key];
        if (!Array.isArray(curve)) continue;
        const samples = new Map<number, number>();
        for (const entry of curve.slice(0, 2 * (VFX_LAST_FRAME + 1))) {
          const sample = object(entry);
          if (
            !sample ||
            typeof sample.frame !== "number" ||
            !Number.isInteger(sample.frame) ||
            sample.frame < 0 ||
            sample.frame > VFX_LAST_FRAME ||
            typeof sample.value !== "number" ||
            !Number.isFinite(sample.value)
          )
            continue;
          samples.set(
            sample.frame,
            normalizeNumber(key, sample.value, target.params[key]),
          );
        }
        if (samples.size)
          target.keys[key] = Array.from(samples, ([frame, value]) => ({
            frame,
            value,
          })).sort((a, b) => a.frame - b.frame);
      }
    }
  }
  if (!validFormBudget(graph)) return emptyGraph();
  return graph;
}

/** Preserve references when the compact form slots are renumbered. */
export function removeVfxLayer(graph: VfxGraph, id: string): VfxGraph {
  const target = graph.layers.find(layer => layer.id === id);
  if (!target || target.locked || graph.layers.length === 1 ||
      graph.layers.some(layer => layer.locked && (layer.medium?.bind?.source === id || layer.emitter?.followStream === id))) return graph;
  const kept = graph.layers.filter(layer => layer.id !== id);
  const slots = new Map(kept.map((layer, i) => [layer.id, "form" + i]));
  const layers = kept.map(layer => {
    const next = structuredClone(layer);
    next.id = slots.get(layer.id)!;
    for (const node of next.nodes) node.id = next.id;
    if (next.emitter?.followStream) {
      const source = slots.get(next.emitter.followStream);
      if (source) next.emitter.followStream = source;
      else delete next.emitter.followStream;
    }
    if (next.medium?.bind) {
      const source = slots.get(next.medium.bind.source);
      if (source) next.medium.bind.source = source;
      else delete next.medium.bind;
    }
    return next;
  });
  return { ...graph, layers };
}

export function validFormBudget(graph: VfxGraph) {
  let sum = 0;
  for (const layer of graph.layers) {
    const n = layer.nodes[0];
    const count = Math.max(n.params.count,...(n.keys.count ?? []).map(k=>k.value));
    if (count > 64) return false;
    sum += count;
  }
  return sum <= 192;
}

/** Linear interpolation from the base at frame zero; the final key holds its value. */
export function evaluateParam(
  node: VfxNode,
  key: string,
  localFrame: number,
): number {
  const base = node.params[key] ?? 0;
  const keys = node.keys[key];
  if (!keys?.length) return base;
  const frame = Math.max(0, Math.min(VFX_LAST_FRAME, localFrame));
  let previous = { frame: 0, value: base };
  for (const next of keys) {
    if (frame === next.frame) return next.value;
    if (frame < next.frame) {
      const mix = (frame - previous.frame) / (next.frame - previous.frame);
      const value = previous.value + (next.value - previous.value) * mix;
      return key === "count" ? Math.round(value) : value;
    }
    previous = next;
  }
  return previous.value;
}

/** Area under a linearly interpolated rate, independent of playback and seek order. */
export function integratedRate(node: VfxNode, key: "speed" | "spin", frame: number) {
  let at = 0, value = node.params[key], total = 0;
  for (const next of node.keys[key] ?? []) {
    if (next.frame > frame) {
      const end = value + (next.value - value) * (frame - at) / (next.frame - at);
      return (total + (frame - at) * (value + end) / 2) / FPS;
    }
    total += (next.frame - at) * (value + next.value) / 2;
    at = next.frame;
    value = next.value;
  }
  return (total + (frame - at) * value) / FPS;
}
