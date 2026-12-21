import type { CSSProperties } from "react";

/* ============================================================================
   Types matching core_daemon/ui_vector.py, and pure helpers of the UI vector workshop
   ============================================================================ */

export interface UiNode {
  id: string;
  type: "frame" | "rect" | "ellipse" | "path" | "text" | "progress" | "radial" | "slot_grid";
  name?: string;
  layout?: "horizontal" | "vertical" | "grid" | "absolute" | "overlay";
  width?: number | string;
  height?: number | string;
  flex?: number;
  x?: number;
  y?: number;
  gap?: number;
  padding?: number | [number, number, number, number];
  align?: "start" | "center" | "end" | "stretch";
  justify?: "start" | "center" | "end" | "between";
  fill?: string;
  stroke?: string;
  strokeWidth?: number;
  radius?: number | string;
  blur?: number;
  opacity?: number;
  text?: string;
  fontSize?: number;
  fontWeight?: number;
  color?: string;
  mono?: boolean;
  icon?: string;
  d?: string;
  size?: number;
  label?: string;
  value?: number;
  max?: number;
  showText?: boolean;
  trackFill?: string;
  innerRadius?: number;
  outerRadius?: number;
  centerTitle?: string;
  centerSubtitle?: string;
  activeIndex?: number;
  slices?: Array<{ label: string; icon?: string; badge?: string }>;
  columns?: number;
  rows?: number;
  slotSize?: number;
  cells?: Array<{
    index: number;
    label?: string;
    icon?: string;
    qty?: number;
    active?: boolean;
    rarity?: string;
  }>;
  children?: UiNode[];
}

export interface UiArtboard {
  id: string;
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  backdrop?: string;
  root: UiNode;
}

export interface UiDocument {
  projectId: string;
  name: string;
  gameTag?: string;
  templateId?: string;
  themeId: string;
  revision: number;
  updatedAt?: number;
  tokens: Record<string, string | number>;
  artboards: UiArtboard[];
}

export interface UiProjectCard {
  projectId: string;
  name: string;
  gameTag: string;
  templateId?: string;
  themeId: string;
  artboardCount: number;
  totalNodes: number;
  revision: number;
  updatedAt: number;
  accent: string;
  bg: string;
  active: boolean;
  studioProjectId?: string;
}

export interface UiTemplateMeta {
  id: string;
  name: string;
  category: string;
  themeId: string;
  desc: string;
  artboardCount: number;
}

export interface UiThemeMeta {
  id: string;
  name: string;
  desc: string;
  tokens: Record<string, string | number>;
}

export interface UiStatePayload {
  ok: boolean;
  document: UiDocument | null;
  activeProjectId: string;
  projects: UiProjectCard[];
  canUndo?: boolean;
  canRedo?: boolean;
  undoCount?: number;
  redoCount?: number;
  templates: UiTemplateMeta[];
  themes: UiThemeMeta[];
  icons: Record<string, string>;
}

export interface UiProjectMutationPayload {
  ok: boolean;
  document: UiDocument;
  activeProjectId: string;
  projects: UiProjectCard[];
  addedArtboardIds?: string[];
  canUndo?: boolean;
  canRedo?: boolean;
  undoCount?: number;
  redoCount?: number;
}

export interface ExportResult {
  ok: boolean;
  format: string;
  filename: string;
  mime: string;
  path: string;
  bytes: number;
  content: string;
  files?: Array<{ filename: string; path: string; bytes: number }>;
  archiveBase64?: string;
  archivePath?: string;
  archiveBytes?: number;
}

export type ExportFormat = "svg" | "ue5" | "unity" | "godot" | "json";
export type EngineFormat = "ue5" | "unity" | "godot";
export type QuickNodeType = "frame" | "text" | "progress" | "radial" | "slot_grid" | "path";

export function resolveTok(
  val: string | number | undefined,
  tokens: Record<string, string | number>,
  fallback = "",
): string {
  if (val === undefined || val === null) return fallback;
  if (typeof val === "number") return `${val}px`;
  if (val.startsWith("$")) {
    const resolved = tokens[val.slice(1)];
    if (typeof resolved === "number") return `${resolved}px`;
    return resolved !== undefined ? String(resolved) : fallback;
  }
  return val;
}

export function padToCss(p: number | [number, number, number, number] | undefined): string | undefined {
  if (p === undefined) return undefined;
  if (typeof p === "number") return `${p}px`;
  if (Array.isArray(p) && p.length === 4) return `${p[0]}px ${p[1]}px ${p[2]}px ${p[3]}px`;
  return undefined;
}

export function flexAlign(v?: string): string | undefined {
  if (v === "start") return "flex-start";
  if (v === "end") return "flex-end";
  if (v === "center") return "center";
  if (v === "stretch") return "stretch";
  return undefined;
}

export function flexJustify(v?: string): string | undefined {
  if (v === "start") return "flex-start";
  if (v === "end") return "flex-end";
  if (v === "center") return "center";
  if (v === "between") return "space-between";
  return undefined;
}

export function findNodeInTree(node: UiNode, id: string): UiNode | null {
  if (node.id === id) return node;
  for (const ch of node.children ?? []) {
    const found = findNodeInTree(ch, id);
    if (found) return found;
  }
  return null;
}

export function countTreeNodes(node: UiNode): number {
  let total = 1;
  for (const ch of node.children ?? []) total += countTreeNodes(ch);
  return total;
}

export function radialSectorPath(cx: number, cy: number, rIn: number, rOut: number, a0: number, a1: number): string {
  const x1 = cx + rOut * Math.cos(a0);
  const y1 = cy + rOut * Math.sin(a0);
  const x2 = cx + rOut * Math.cos(a1);
  const y2 = cy + rOut * Math.sin(a1);
  const x3 = cx + rIn * Math.cos(a1);
  const y3 = cy + rIn * Math.sin(a1);
  const x4 = cx + rIn * Math.cos(a0);
  const y4 = cy + rIn * Math.sin(a0);
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${rOut.toFixed(2)} ${rOut.toFixed(2)} 0 ${large} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} L ${x3.toFixed(2)} ${y3.toFixed(2)} A ${rIn.toFixed(2)} ${rIn.toFixed(2)} 0 ${large} 0 ${x4.toFixed(2)} ${y4.toFixed(2)} Z`;
}

/* The values below are the user's game UI (artboard content), not app chrome: they keep their own colours in
   both themes, like the environment swatches. */
export function rarityStroke(rarity: string | undefined, fallback: string): string {
  if (rarity === "legendary") return "#f59e0b";
  if (rarity === "epic") return "#a855f7";
  if (rarity === "rare") return "#38bdf8";
  return fallback;
}

export const ARTBOARD_BACKDROPS: Record<string, CSSProperties> = {
  factory: {
    background:
      "radial-gradient(circle at 22% 18%, rgba(56, 189, 248, 0.16), transparent 46%), " +
      "radial-gradient(circle at 78% 74%, rgba(245, 158, 11, 0.14), transparent 52%), " +
      "linear-gradient(145deg, #1b222c 0%, #0e131b 52%, #191716 100%)",
  },
  dark_scene: {
    background:
      "radial-gradient(circle at 50% 30%, rgba(99, 102, 241, 0.15), transparent 55%), linear-gradient(180deg, #121824 0%, #090c12 100%)",
  },
  void: { background: "#080a0f" },
};

export async function svgStringToPngDataUrl(svg: string, width: number, height: number): Promise<string> {
  const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("SVG rasterize failed"));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("2D canvas unavailable");
    ctx.drawImage(img, 0, 0, width, height);
    return canvas.toDataURL("image/png");
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function downloadExport(exp: ExportResult) {
  const blob = exp.archiveBase64
    ? new Blob([Uint8Array.from(atob(exp.archiveBase64), (c) => c.charCodeAt(0))], { type: "application/zip" })
    : new Blob([exp.content], { type: exp.mime || "text/plain;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = exp.archiveBase64 ? exp.filename.replace(/\.[^.]+$/, ".zip") : exp.filename;
  a.click();
  URL.revokeObjectURL(url);
}
