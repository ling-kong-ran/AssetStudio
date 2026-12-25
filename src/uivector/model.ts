import { useEffect, useState } from "react";
import { apiJson } from "../coreApi";
import type { FieldSpec, FieldSpecs } from "../shell/FormatFields";

/** Shapes of an interface document as the renderer reads them. The format itself, with every limit and explanation, is
 * in core_daemon/ui_design/schema.py and comes from `GET /ui/format`. */
export type UiAmount = number | string;
export type UiPaint = string | { type: "linear" | "radial"; angle?: number; stops: [number, string][] };
export type UiStroke = { color?: string; width: UiAmount | UiAmount[] };
export type UiShadow = { x: number; y: number; blur?: number; spread?: number; color: string };
export type UiPart = { size?: UiAmount; width?: UiAmount; height?: UiAmount; fill: UiPaint; stroke?: UiStroke; radius?: UiAmount | UiAmount[]; shadow?: UiShadow };
export type UiPatch = { fill?: UiPaint; stroke?: UiStroke; ink?: string; shadow?: UiShadow; opacity?: number; scale?: number; move?: [number, number] };
export type UiPatches = Record<string, Record<string, unknown>>;
export type UiType = "box" | "text" | "image" | "vector" | "control" | "use" | "repeat";

export interface UiNode {
  id: string;
  type: UiType;
  name?: string;
  code?: string;
  width?: UiAmount;
  height?: UiAmount;
  share?: number;
  min?: (UiAmount | null)[];
  max?: (UiAmount | null)[];
  place?: { x?: string; y?: string; dx?: UiAmount; dy?: UiAmount };
  opacity?: number;
  hidden?: boolean;
  turn?: number;
  // box
  layout?: "row" | "column" | "grid" | "stack";
  gap?: UiAmount | UiAmount[];
  padding?: UiAmount | UiAmount[];
  justify?: string;
  align?: string;
  wrap?: boolean;
  columns?: number;
  scroll?: "x" | "y";
  ink?: string;
  fill?: UiPaint;
  stroke?: UiStroke;
  radius?: UiAmount | UiAmount[];
  shadow?: UiShadow;
  blur?: number;
  clip?: boolean;
  children?: UiNode[];
  // text
  text?: string;
  key?: string;
  style?: string;
  color?: string;
  lines?: number;
  overflow?: "clip" | "ellipsis" | "shrink";
  outline?: { color: string; width: number };
  // image
  asset?: string;
  shows?: string;
  fit?: "cover" | "contain" | "stretch" | "slice";
  slice?: UiAmount | UiAmount[];
  tint?: string;
  // vector
  icon?: string;
  view?: [number, number];
  paths?: UiPath[];
  // control
  role?: "button" | "toggle" | "slider" | "progress" | "input";
  disabled?: boolean;
  states?: Record<string, UiPatch & { parts?: Record<string, UiPatch> }>;
  focus?: Record<string, string>;
  on?: boolean;
  group?: string;
  range?: [number, number];
  value?: number;
  toward?: "right" | "left" | "up" | "down";
  track?: UiPart;
  bar?: UiPart;
  thumb?: UiPart;
  placeholder?: string;
  placeholderColor?: string;
  // instances
  component?: string;
  set?: UiPatches;
  items?: UiPatches[];
  /** Component an expanded instance was made from. */
  from?: string;
  [field: string]: unknown;
}
export interface UiPath {
  d: string;
  fill?: string;
  stroke?: { color?: string; width: number; cap?: "butt" | "round" | "square"; join?: "miter" | "round" | "bevel" };
  evenodd?: boolean;
}

export type UiBackdrop = UiPaint | { type: "picture"; asset: string };
export interface UiArtboard {
  id: string;
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  also?: [number, number][];
  safe?: [number, number, number, number];
  target?: number;
  focus?: string;
  backdrop?: UiBackdrop;
  root: UiNode;
}
export interface UiTextStyle { font?: string; size: number; weight: number; lineHeight?: number; spacing?: number; upper?: boolean }
export interface UiComponent { id: string; name: string; root: UiNode }
export interface UiDocument {
  version: 2;
  projectId: string;
  name: string;
  gameTag: string;
  revision: number;
  updatedAt: number;
  colors: Record<string, string>;
  numbers: Record<string, number>;
  fonts: Record<string, { file: string }>;
  textStyles: Record<string, UiTextStyle>;
  texts: Record<string, Record<string, string>>;
  components: UiComponent[];
  artboards: UiArtboard[];
}

/** A change of a document (`operations` in core_daemon/ui_design/operations.py). */
export interface UiOperation {
  on: string;
  op: string;
  artboardId?: string;
  componentId?: string;
  id?: string;
  name?: string;
  to?: string;
  fields?: Record<string, unknown>;
  value?: unknown;
  parent?: string;
  index?: number;
  node?: UiNode;
  /** The document the node is from when it is another one. */
  source?: Omit<UiDocument, "artboards">;
  artboard?: UiArtboard;
  /** Id of the component a node becomes. */
  component?: string;
}
/** A place of a document that is not in order, as the check names it. */
export interface UiProblem { path: string; message: string }
/** Something a player could not read, reach or see (`POST /ui/check`). */
export interface UiFinding {
  level: "failed" | "said";
  kind: string;
  artboardId: string;
  /** Ids in the expanded tree. */
  nodes: string[];
  message: string;
  where: { size: [number, number]; locale: string | null }[];
}
/** What a file of a document says about itself (`GET /ui/files/{id}/about`). */
export interface UiFile { id: string; kind: "font" | "picture"; family?: string; weight?: number; embeddable?: boolean; licence?: string; width?: number; height?: number }
export interface UiProjectCard {
  projectId: string;
  name: string;
  gameTag: string;
  artboardCount: number;
  totalNodes: number;
  revision: number;
  updatedAt: number;
  /** The first colors of its table. */
  colors: string[];
  active: boolean;
  studioProjectId?: string | null;
}
export interface UiExample { id: string; name: string; description: string; thumbUrl: string; tags: string[]; artboardCount: number }
export interface UiReply {
  document: UiDocument;
  projects?: UiProjectCard[];
  canUndo?: boolean;
  canRedo?: boolean;
  undoCount?: number;
  /** What went along with the change, or what a conversion left out. */
  notes?: string[];
  applied?: { on: string; op: string; id?: string }[];
  addedArtboardIds?: string[];
}
export type UiState = Omit<UiReply, "document"> & { document: UiDocument | null; examples: UiExample[] };

/** The engines the daemon makes an interface package for. */
export const ENGINES = { unity: "Unity", godot: "Godot", unreal: "Unreal" } as const;
export type UiEngine = keyof typeof ENGINES;
export type UiExportFormat = UiEngine | "svg" | "png" | "json";
export interface UiExport { format: UiExportFormat; filename: string; mime: string; path: string; bytes: number; contentBase64: string; notes: string[] }

export type UiIcons = Record<string, { view: [number, number]; paths: UiPath[] }>;

export type UiFields = FieldSpecs;
export interface UiFormat {
  version: number;
  /** `of` is what an entry of a table has to be. */
  document: Record<string, FieldSpec & { of?: FieldSpec }>;
  textStyle: UiFields;
  artboard: UiFields;
  component: UiFields;
  common: UiFields;
  types: Record<UiType, UiFields>;
  roles: Record<string, UiFields>;
  closed: Record<string, string[]>;
  /** States a role can be shown in. */
  states: Record<string, string[]>;
  /** What a state changes on the control, and on a node inside of it. */
  state: UiFields;
  part: UiFields;
  gradient: UiFields;
  icons: UiIcons;
  /** File ids of the default font, by weight. */
  faces: Record<string, string>;
}

let loaded: Promise<UiFormat> | undefined;
/** The format, null until it has arrived: nothing can be drawn without it, so it is asked for until it is there. `error`: why it
 * has not, once it failed twice; a daemon that is just starting needs no word. */
export function useUiFormat(): { format: UiFormat | null; error: string } {
  const [state, setState] = useState<{ format: UiFormat | null; error: string }>({ format: null, error: "" });
  useEffect(() => {
    let live = true, timer = 0, failures = 0;
    const load = () => {
      loaded ??= apiJson<UiFormat>("/ui/format").catch((error) => {
        loaded = undefined;
        throw error;
      });
      loaded.then(
        (format) => live && setState({ format, error: "" }),
        (error) => {
          if (!live) return;
          if (++failures > 1) setState({ format: null, error: error instanceof Error ? error.message : String(error) });
          timer = window.setTimeout(load, 2000);
        },
      );
    };
    load();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, []);
  return state;
}

/** Fields a node can have by its type and role, as the check has them. */
export function fieldsOf(format: UiFormat, node: UiNode): UiFields {
  const fields = { ...format.common, ...format.types[node.type], ...(node.role ? format.roles[node.role] : {}) };
  for (const name of (node.role && format.closed[node.role]) || []) delete fields[name];
  return fields;
}

export const countNodes = (node: UiNode): number => 1 + (node.children ?? []).reduce((sum, child) => sum + countNodes(child), 0);
