import { t } from "../i18n";
import type { FieldSpec } from "../shell/FormatFields";
import type { UiDocument, UiNode, UiOperation, UiArtboard } from "./model";
import { homeOf, type Home } from "./places";
import { walk } from "./tree";

/** The plain parts a person adds by hand. They bring no theme, only greys and one plain text style. */
export const PARTS = ["box", "text", "image", "vector", "button", "toggle", "slider", "progress", "input"] as const;
export type PartKind = (typeof PARTS)[number];

const LINE = "#80808080", FILL = "#8080804D", FULL = "#C0C0C0", LETTERS = { size: 18, weight: 400 };

function body(kind: PartKind, style: string): Omit<UiNode, "id"> {
  const label = (id: string, text: string): UiNode => ({ id, type: "text", width: "hug", height: "hug", text, style, color: FULL });
  if (kind === "box") return { type: "box", width: 240, height: 120, layout: "column", padding: 16, gap: 8, fill: FILL };
  if (kind === "text") return { type: "text", width: "hug", height: "hug", text: t("文本"), style, color: FULL };
  if (kind === "image") return { type: "image", width: 160, height: 120, fit: "cover", shows: t("图片") };
  if (kind === "vector") return { type: "vector", width: 32, height: 32, view: [24, 24], paths: [{ d: "M4 4h16v16h-16z" }], ink: FULL };
  if (kind === "button") return { type: "control", role: "button", width: "hug", height: "hug", layout: "row", padding: [24, 12, 24, 12], justify: "center", align: "center", fill: FILL, stroke: { color: LINE, width: 1 }, children: [label("label", t("按钮"))] };
  if (kind === "toggle") return { type: "control", role: "toggle", width: 48, height: 48, layout: "stack", stroke: { color: LINE, width: 2 },
    states: { selected: { fill: FULL } } };
  const bar = { range: [0, 100] as [number, number], value: 50, track: { size: 8, fill: FILL }, bar: { fill: FULL } };
  if (kind === "slider") return { type: "control", role: "slider", width: 240, height: 48, ...bar, thumb: { width: 24, height: 24, fill: FULL } };
  if (kind === "progress") return { type: "control", role: "progress", width: 240, height: 8, ...bar };
  return { type: "control", role: "input", width: 240, height: 48, padding: [16, 0, 16, 0], fill: FILL, stroke: { color: LINE, width: 1 }, ink: FULL, style, placeholder: t("输入框") };
}

/** What a field begins with when a person adds it by hand: grey, thin, or changing nothing yet. Undefined opens it empty. */
export function firstValue(owner: string, name: string, spec: FieldSpec): unknown {
  if (name === "shadow") return { x: 0, y: 2, ...(spec.fields!.blur ? { blur: 8 } : {}), color: "#00000080" };
  if (spec.type === "tone" || spec.type === "paint" || spec.type === "backdrop") return "#808080";
  if (name === "width" && (owner === "stroke" || owner === "outline")) return 1;
  if (name === "opacity" || name === "scale" || name === "share") return 1;
  if (spec.type === "sides" || spec.type === "corners" || spec.type === "gaps") return 0;
  if ((spec.type === "number" || spec.type === "amount") && (spec.min ?? 0) <= 0) return 0;
  if (spec.type === "vector") return Array<number>(spec.size!).fill(Math.max(spec.min ?? 0, 0));
  return spec.type === "flag" ? true : undefined;
}

/** A name with a number that is not taken yet, and is from now on. */
export function free(name: string, taken: Set<string>): string {
  let n = 1;
  while (taken.has(`${name}-${n}`)) n++;
  taken.add(`${name}-${n}`);
  return `${name}-${n}`;
}

/** What to do to put a part into a box of an artboard or component, and the id it gets. */
export function adding(document: UiDocument, home: Home, parent: UiNode, kind: PartKind): { id: string; operations: UiOperation[] } {
  const operations: UiOperation[] = [];
  let style = Object.keys(document.textStyles).find((name) => JSON.stringify(document.textStyles[name]) === JSON.stringify(LETTERS));
  if (!style) {
    style = free("plain", new Set(Object.keys(document.textStyles)));
    operations.push({ on: "textStyles", op: "set", name: style, value: LETTERS });
  }
  if (!parent.layout) operations.push({ on: "node", op: "set", ...homeOf(home), id: parent.id, fields: { layout: "column" } });
  const taken = new Set(walk(home.root).map((node) => node.id));
  const node: UiNode = { ...body(kind, style), id: free(kind, taken) } as UiNode;
  for (const inner of node.children ?? []) inner.id = free(inner.id, taken);
  operations.push({ on: "node", op: "add", ...homeOf(home), parent: parent.id, node: { ...node, ...beside(parent) } });
  return { id: node.id, operations };
}

/** An instance of a component of the document. */
export function using(home: Home, parent: UiNode, component: string): { id: string; operations: UiOperation[] } {
  const id = free(component, new Set(walk(home.root).map((node) => node.id)));
  const operations: UiOperation[] = parent.layout ? [] : [{ on: "node", op: "set", ...homeOf(home), id: parent.id, fields: { layout: "column" } }];
  return { id, operations: [...operations, { on: "node", op: "add", ...homeOf(home), parent: parent.id, node: { id, type: "use", component, ...beside(parent) } }] };
}

/** Where things lie over each other a new one does not hide the one before. */
function beside(parent: UiNode): Partial<UiNode> {
  const step = 24 * (1 + ((parent.children ?? []).length % 12));
  return parent.layout === "stack" ? { place: { dx: step, dy: step } } : {};
}

/** An empty artboard beside the others, for the given screen: of another artboard, or only its size. */
export function emptyArtboard(document: UiDocument, name: string, screen: Pick<UiArtboard, "width" | "height"> & Partial<UiArtboard>, at?: [number, number]): UiArtboard {
  const right = Math.max(-60, ...document.artboards.map((board) => board.x + board.width)) + 60;
  const [x, y] = at ?? [right, Math.min(0, ...document.artboards.map((board) => board.y))];
  const { width, height, also, safe, target, backdrop, root } = screen;
  return {
    id: free("screen", new Set(document.artboards.map((board) => board.id))), name, x, y, width, height,
    ...(also && { also }), ...(safe && { safe }), ...(target !== undefined && { target }), ...(backdrop !== undefined && { backdrop }),
    root: { id: "root", type: "box", width: "fill", height: "fill", layout: "stack", ...(root?.ink !== undefined && { ink: root.ink }), children: [] },
  };
}

/** Whether something can be put into a node by hand. */
export const holds = (node: UiNode) => node.type === "box" || (node.type === "control" && node.role !== "slider" && node.role !== "input");
