import { createRoot, type Root } from "react-dom/client";
import { bytes } from "../headlessBytes";
import { flushSync } from "react-dom";
import { familyOf, loadFonts } from "./fonts";
import type { UiDocument, UiIcons, UiNode } from "./model";
import NodeView, { backdropCss, type NodeEnv } from "./NodeView";
import { drawing, type Drawing } from "./svg";
import { expand, walk } from "./tree";

/** The page behind core_daemon/ui_design/look.py: draws one artboard at its real size and measures it. */
export interface Shown {
  document: UiDocument;
  artboard: string;
  width: number;
  height: number;
  locale?: string;
  states?: Record<string, string[]>;
  icons: UiIcons;
  /** Pictures and fonts that are there, by id. */
  files: string[];
  faces: Record<string, string>;
  flat?: boolean;
}
type Rect = [number, number, number, number];
export interface Measured {
  id: string;
  type: string;
  role?: string;
  rect: Rect;
  /** What of it is not cut off by a box around it; null when nothing is. */
  visible: Rect | null;
  /** It lies in a box that scrolls. */
  scrolled?: true;
  /** Text: a rectangle for every line, whether its own box cuts it, whether it runs over the painted box around it, whether a word is torn apart at the end of a line. */
  lines?: Rect[];
  cut?: true;
  spills?: true;
  torn?: true;
  text?: string;
  /** Scale that `shrink` arrived at. */
  shrunk?: number;
  missing?: true;
}

const STYLE = `html,body{margin:0;background:transparent}
#stage{position:relative;overflow:hidden;pointer-events:auto}
#backdrop{position:absolute;inset:0}
.letterless [data-text],.letterless [data-placeholder]{visibility:hidden}
.alone *{visibility:hidden!important;opacity:1!important;backdrop-filter:none!important}
.alone :not([data-chosen]){overflow:visible!important}
.alone [data-chosen],.alone [data-chosen]>[data-own]:not([data-placeholder]),.alone [data-chosen]>[data-own] *,.alone [data-chosen]>span:not([data-node]) *{visibility:visible!important}`;

let root: Root | undefined;
let stage: HTMLElement;
let tree: UiNode;
let now: Shown;

function environment(shown: Shown): NodeEnv {
  const files = new Set(shown.files);
  return {
    document: shown.document, icons: shown.icons, picture: (id) => (files.has(id) ? `/files/${id}` : undefined), family: familyOf(shown.document.fonts),
    locale: shown.locale, states: shown.states, flat: shown.flat,
  };
}

export async function show(shown: Shown): Promise<void> {
  if (!root) {
    document.head.append(Object.assign(document.createElement("style"), { textContent: STYLE }));
    stage = document.body.appendChild(Object.assign(document.createElement("div"), { id: "stage" }));
    root = createRoot(stage);
  }
  now = shown;
  const board = shown.document.artboards.find((one) => one.id === shown.artboard)!;
  tree = expand(shown.document, board.root);
  const fonts = Object.values(shown.document.fonts).map((font) => font.file).filter((file) => shown.files.includes(file));
  await loadFonts(shown.faces, [...new Set(fonts)], (file) => bytes(`/files/${file}`));
  const pictures = new Set(walk(tree).flatMap((node) => (node.asset && shown.files.includes(node.asset) ? [node.asset] : [])));
  if (typeof board.backdrop === "object" && board.backdrop.type === "picture" && shown.files.includes(board.backdrop.asset)) pictures.add(board.backdrop.asset);
  await Promise.all([...pictures].map((id) => Object.assign(new Image(), { src: `/files/${id}` }).decode()));
  Object.assign(stage.style, { width: `${shown.width}px`, height: `${shown.height}px` });
  stage.className = "";
  const env = environment(shown);
  flushSync(() => root!.render(
    <>
      <div id="backdrop" style={backdropCss(env, board)} />
      <NodeView key={`${shown.artboard} ${Math.random()}`} node={tree} env={env} />
    </>));
  await Promise.all([...stage.querySelectorAll("img")].map((picture) => picture.decode()));
  await new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)));
}

/** Shows or hides all letters, so that the two pictures tell what lies behind them. */
export function letters(on: boolean): void {
  stage.classList.toggle("letterless", !on);
}

const elementOf = (id: string) => stage.querySelector<HTMLElement>(`[data-node="${CSS.escape(id)}"]`);
const rectOf = (at: DOMRect): Rect => [at.x, at.y, at.width, at.height];
const meet = (a: Rect, b: Rect): Rect | null => {
  const x = Math.max(a[0], b[0]), y = Math.max(a[1], b[1]);
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - x, h = Math.min(a[1] + a[3], b[1] + b[3]) - y;
  return w > 0 && h > 0 ? [x, y, w, h] : null;
};

/** The lines of a text as rectangles, each as high as its letters may be. */
function linesOf(element: Element): Rect[] {
  const range = document.createRange();
  range.selectNodeContents(element);
  const lines: Rect[] = [];
  for (const piece of range.getClientRects()) {
    if (!piece.width) continue;
    const last = lines.at(-1);
    if (last && piece.y < last[1] + last[3] / 2 && piece.y + piece.height > last[1] + last[3] / 2) {
      const right = Math.max(last[0] + last[2], piece.right), top = Math.min(last[1], piece.y), bottom = Math.max(last[1] + last[3], piece.bottom);
      last[0] = Math.min(last[0], piece.x);
      last.splice(1, 3, top, right - last[0], bottom - top);
    } else lines.push(rectOf(piece));
  }
  return lines;
}

/** Whether a word is wider than the text, which is then broken anywhere. */
function torn(element: HTMLElement): boolean {
  const { overflowWrap } = element.style;
  element.style.overflowWrap = "normal";
  const wide = element.scrollWidth > element.clientWidth + 1;
  element.style.overflowWrap = overflowWrap;
  return wide;
}

const alphaOf = (color: string) => {
  const parts = color.match(/[\d.]+/g) ?? [];
  return parts.length > 3 ? Number(parts[3]) : 1;
};
const painted = (element: Element) => {
  const style = getComputedStyle(element);
  return style.backgroundImage !== "none" || alphaOf(style.backgroundColor) > 0 || !!element.querySelector(":scope > span[data-own]");
};
const opaque = (element: Element) => {
  const style = getComputedStyle(element);
  return Number(style.opacity) > 0.95 && (alphaOf(style.backgroundColor) > 0.95 || (style.backgroundImage !== "none" && !/rgba\(/.test(style.backgroundImage)));
};
const seen = (element: Element | null): boolean => !element || element === stage || (Number(getComputedStyle(element).opacity) > 0.05 && seen(element.parentElement));
/** Letters rarely fill the height of their line, so a little of it may stick out or touch. */
const core = ([x, y, w, h]: Rect): Rect => [x + 0.5, y + h * 0.2, Math.max(0, w - 1), h * 0.6];
const inside = (a: Rect, b: Rect) => a[0] >= b[0] - 0.5 && a[1] >= b[1] - 0.5 && a[0] + a[2] <= b[0] + b[2] + 0.5 && a[1] + a[3] <= b[1] + b[3] + 0.5;

export interface Report {
  nodes: Measured[];
  /** Pairs that lie on each other where a person sees both. */
  texts: { ids: [string, string]; rect: Rect }[];
  controls: { ids: [string, string]; rect: Rect }[];
}

/** Rectangles are those of the layout: show it `flat` first. */
export function measure(): Report {
  const nodes: Measured[] = [], letterings: { id: string; element: HTMLElement; lines: Rect[] }[] = [], controls: { id: string; element: HTMLElement; rect: Rect }[] = [];
  const scrolling = new Set(walk(tree).filter((node) => node.scroll).map((node) => node.id));
  for (const node of walk(tree)) {
    const element = elementOf(node.id);
    if (!element) continue; // hidden
    const rect = rectOf(element.getBoundingClientRect());
    const out: Measured = { id: node.id, type: node.type, rect, visible: rect };
    if (node.role) out.role = node.role;
    for (let above = element.parentElement; above && above !== stage; above = above.parentElement) {
      if (getComputedStyle(above).overflowX !== "clip") continue;
      out.visible = out.visible && meet(out.visible, rectOf(above.getBoundingClientRect()));
      if (scrolling.has(above.dataset.node!)) out.scrolled = true;
    }
    if (element.dataset.missing !== undefined) out.missing = true;
    if (node.type === "text") {
      out.lines = linesOf(element);
      out.text = element.textContent ?? "";
      const cores = out.lines.map(core);
      if (element.dataset.text && cores.some((line) => !inside(line, rect))) out.cut = true;
      if (node.wrap && torn(element)) out.torn = true;
      if (element.dataset.text === "shrink") out.shrunk = parseFloat(getComputedStyle(element).fontSize) / now.document.textStyles[node.style!].size;
      let around = element.parentElement;
      while (around && around !== stage && !painted(around)) around = around.parentElement;
      const written = element.dataset.text ? cores.map((line) => meet(line, rect)).filter((line) => line !== null) : cores;
      if (around && around !== stage && !out.scrolled && written.some((line) => !inside(line, rectOf(around!.getBoundingClientRect())))) out.spills = true;
      const window = out.visible && (element.dataset.text ? meet(out.visible, rect) : out.scrolled || out.visible !== rect ? out.visible : null);
      if (seen(element)) letterings.push({ id: node.id, element, lines: window ? cores.map((line) => meet(line, window)).filter((line) => line !== null) : out.visible ? cores : [] });
    }
    if (node.type === "control" && node.role !== "progress" && out.visible && seen(element)) controls.push({ id: node.id, element, rect: out.visible });
    nodes.push(out);
  }
  /** Something that hides the lower one lies between the two: a panel over a page, not the upper thing itself. */
  const covered = (lower: Element, upper: Element, at: Rect, self: boolean) => {
    for (const element of document.elementsFromPoint(at[0] + at[2] / 2, at[1] + at[3] / 2)) {
      if (element === lower) return false;
      if (element.contains(lower) || (!self && (element === upper || upper.contains(element)))) continue;
      if (opaque(element)) return true;
    }
    return false;
  };
  const report: Report = { nodes, texts: [], controls: [] };
  letterings.forEach((a, i) => letterings.slice(i + 1).forEach((b) => {
    for (const one of a.lines) for (const other of b.lines) {
      const rect = meet(one, other);
      if (rect && rect[2] > 1 && rect[3] > 1 && !covered(a.element, b.element, rect, true)) return void report.texts.push({ ids: [a.id, b.id], rect });
    }
  }));
  controls.forEach((a, i) => controls.slice(i + 1).forEach((b) => {
    const rect = meet(a.rect, b.rect);
    if (rect && rect[2] > 1 && rect[3] > 1 && !a.element.contains(b.element) && !covered(a.element, b.element, rect, false)) report.controls.push({ ids: [a.id, b.id], rect });
  }));
  return report;
}

/** Leaves only the paint of one node, without its children, and says where it is, its shadow included. */
export function alone(id: string): { rect: Rect; around: Rect } | null {
  stage.querySelector("[data-chosen]")?.removeAttribute("data-chosen");
  const element = elementOf(id);
  stage.classList.toggle("alone", !!element);
  if (!element) return null;
  element.setAttribute("data-chosen", "");
  const rect = rectOf(element.getBoundingClientRect());
  const shadow = getComputedStyle(element).boxShadow.replace(/rgba?\([^)]*\)/, "").match(/-?[\d.]+(?=px)/g)?.map(Number) ?? [0, 0, 0, 0];
  const reach = 1.5 * shadow[2] + shadow[3]; // three standard deviations, which are half a blur each
  const pieces = [rect, ...(shadow.some(Boolean) ? [[rect[0] + shadow[0] - reach, rect[1] + shadow[1] - reach, rect[2] + 2 * reach, rect[3] + 2 * reach] as Rect] : []),
    ...[...element.querySelectorAll(":scope>[data-own],:scope>[data-own] path,:scope>span:not([data-node]) *")].map((one) => rectOf(one.getBoundingClientRect())),
    ...(element.dataset.text !== undefined ? linesOf(element) : [])];
  const left = Math.floor(Math.min(...pieces.map((p) => p[0]))), top = Math.floor(Math.min(...pieces.map((p) => p[1])));
  return { rect, around: [left, top, Math.ceil(Math.max(...pieces.map((p) => p[0] + p[2]))) - left, Math.ceil(Math.max(...pieces.map((p) => p[1] + p[3]))) - top] };
}

/** The artboard as an SVG with real shapes and texts. Show it `flat` first. */
export function svg(): Promise<Drawing> {
  return drawing(stage, now.width, now.height);
}
