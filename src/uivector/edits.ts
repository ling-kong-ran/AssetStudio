import type { UiAmount, UiDocument, UiNode, UiOperation, UiPatches } from "./model";
import { numberOf } from "./NodeView";
import { free } from "./parts";
import { homeOf, wordingsOf, type Home, type Subject, type Wording } from "./places";
import { findNode, parentOf, walk } from "./tree";

/** What to do to a document for the things a person does in one go. Every list is one step. */
type Fields = Record<string, unknown>;
export interface Rect { x: number; y: number; width: number; height: number }
export type Measure = (id: string) => Rect | undefined;

const setting = (home: Home, id: string, fields: Fields): UiOperation => ({ on: "node", op: "set", ...homeOf(home), id, fields });
const moving = (home: Home, id: string, parent: string, index?: number): UiOperation => ({ on: "node", op: "move", ...homeOf(home), id, parent, ...(index === undefined ? {} : { index }) });
const ids = (home: Home) => new Set(walk(home.root).map((node) => node.id));

// ---------------------------------------------------------------------------------------------------- moving
/** Moved by some px in a parent that lets its children lie where they want. An amount with a name becomes a number. */
export function shifted(document: UiDocument, node: UiNode, dx: number, dy: number): Fields {
  const place = { ...node.place };
  for (const [way, by] of [["dx", dx], ["dy", dy]] as const) {
    if (!by) continue;
    const next = Math.round(numberOf(document, (place[way] ?? 0) as UiAmount) + by);
    if (next) place[way] = next;
    else delete place[way];
  }
  return { place: Object.keys(place).length ? place : null };
}

/** The items of a repeat in another order; `order` has the old place of each, several times for copies. Links into the
 * items go along, those into an item that is gone are taken away. */
export function rearranged(document: UiDocument, home: Home, list: Subject, order: number[]): UiOperation[] {
  const front = `${list.own}/`;
  const seen = (target: string): string | null => {
    if (!list.own || !target.startsWith(front)) return target;
    const [index, ...rest] = target.slice(front.length).split("/"), at = order.indexOf(Number(index));
    return at < 0 ? null : [list.own, at, ...rest].join("/");
  };
  const aims = (focus: Record<string, string>): Record<string, string> | null => {
    const next = Object.entries(focus).flatMap(([way, target]) => (seen(target) === null ? [] : [[way, seen(target)!]]));
    return next.length ? Object.fromEntries(next) : null;
  };
  const patched = (table: UiPatches): UiPatches =>
    Object.fromEntries(Object.entries(table).map(([name, changes]) => [name, changes.focus ? { ...changes, focus: aims(changes.focus as Record<string, string>) } : changes]));
  const items = list.node.items!.map(patched);
  const out: UiOperation[] = [];
  for (const node of walk(home.root)) {
    if (node.id === list.own) continue;
    const fields: Fields = {};
    if (node.focus) fields.focus = aims(node.focus);
    if (node.set) fields.set = patched(node.set);
    if (node.items) fields.items = node.items.map(patched);
    const changed = Object.entries(fields).filter(([field, value]) => JSON.stringify(value) !== JSON.stringify(node[field]));
    if (changed.length) out.push(setting(home, node.id, Object.fromEntries(changed)));
  }
  const start = home.focus;
  if (start && seen(start) !== start) out.push({ on: "artboard", op: "set", artboardId: home.id, fields: { focus: seen(start) } });
  const texts = ownTexts(document);
  const placed = order.map((i, at) => (order.indexOf(i) === at ? items[i] : texts.patched(items[i])));
  return [...texts.operations, ...list.write({ items: placed }), ...out];
}

// ---------------------------------------------------------------------------------------------------- together and apart
/** Some siblings in a box of their own, which lies where they were. */
export function grouped(home: Home, names: string[], measure: Measure, document: UiDocument): { id: string; operations: UiOperation[] } | null {
  const parent = parentOf(home.root, names[0]);
  const children = parent?.children ?? [], some = children.filter((child) => names.includes(child.id));
  if (!parent || some.length !== names.length) return null;
  const id = free("group", ids(home)), at = Math.min(...some.map((child) => children.indexOf(child)));
  const box: UiNode = { id, type: "box", layout: parent.layout === "grid" ? "row" : parent.layout, width: "hug", height: "hug" };
  if (parent.gap !== undefined && !Array.isArray(parent.gap)) box.gap = parent.gap;
  if (parent.align && parent.layout !== "grid") box.align = parent.align;
  const across = parent.layout === "row" ? "height" : "width", along = parent.layout === "row" ? "width" : "height";
  for (const side of parent.layout === "row" || parent.layout === "column" ? ([across, along] as const) : []) if (some.some((child) => child[side] === "fill")) box[side] = "fill";
  const placed: UiOperation[] = [];
  if (parent.layout === "stack") {
    const rects = some.map((child) => measure(child.id)), around = measure(parent.id);
    if (!around || rects.some((rect) => !rect)) return null;
    const left = Math.min(...rects.map((rect) => rect!.x)), top = Math.min(...rects.map((rect) => rect!.y));
    box.width = Math.round(Math.max(...rects.map((rect) => rect!.x + rect!.width)) - left);
    box.height = Math.round(Math.max(...rects.map((rect) => rect!.y + rect!.height)) - top);
    const inset = Array.isArray(parent.padding) ? parent.padding : [parent.padding ?? 0, parent.padding ?? 0];
    box.place = { dx: Math.round(left - around.x - numberOf(document, inset[0])), dy: Math.round(top - around.y - numberOf(document, inset[1])) };
    some.forEach((child, i) => placed.push(setting(home, child.id, {
      place: { dx: Math.round(rects[i]!.x - left), dy: Math.round(rects[i]!.y - top) },
      ...Object.fromEntries((["width", "height"] as const).filter((side) => child[side] === "fill").map((side) => [side, Math.round(rects[i]![side])])),
    })));
  }
  return { id, operations: [{ on: "node", op: "add", ...homeOf(home), parent: parent.id, index: at, node: box }, ...some.map((child) => moving(home, child.id, id)), ...placed] };
}

/** What a box holds in the place of the box. */
export function ungrouped(document: UiDocument, home: Home, id: string): UiOperation[] | null {
  const node = findNode(home.root, id), parent = parentOf(home.root, id);
  if (!parent || node?.type !== "box" || !node.children?.length) return null;
  const at = parent.children!.findIndex((child) => child.id === id);
  const back = parent.layout === "stack" && node.layout === "stack"
    ? node.children.map((child) => setting(home, child.id, shifted(document, child, numberOf(document, node.place?.dx ?? 0), numberOf(document, node.place?.dy ?? 0)))) : [];
  return [...node.children.map((child, i) => moving(home, child.id, parent.id, at + i)), ...back, { on: "node", op: "remove", ...homeOf(home), id }];
}

// ---------------------------------------------------------------------------------------------------- copies
/** What a place still says in a box of another layout: only the edges in a grid, nothing in a row or column. */
export function placeIn(layout: string | undefined, place: UiNode["place"]): UiNode["place"] {
  if (layout === "stack" || !place) return place;
  const { x, y } = place;
  return layout === "grid" && (x || y) ? { ...(x && { x }), ...(y && { y }) } : undefined;
}

/** Places for copies in a box whose children lie freely: where they lay, and a step further where something lies already. */
export function placesApart(document: UiDocument, box: UiNode, places: UiNode["place"][]): UiNode["place"][] {
  const spot = (place: UiNode["place"]) => [place?.x, place?.y, place?.dx ?? 0, place?.dy ?? 0].join();
  const taken = new Set((box.children ?? []).map((child) => spot(child.place)));
  return places.map((place) => {
    while (taken.has(spot(place))) place = { ...place, dx: numberOf(document, place?.dx ?? 0) + 24, dy: numberOf(document, place?.dy ?? 0) + 24 };
    taken.add(spot(place));
    return place;
  });
}

/** Texts of a copy, which can be changed without those of the original: under new keys, the same in every language. Of
 * another document only the text itself is known. */
function ownTexts(document: UiDocument) {
  const taken = keysOf(document), fresh = new Map<string, string>(), operations: UiOperation[] = [];
  const own = <T extends { key?: unknown }>(one: T): T => {
    if (typeof one.key !== "string") return one;
    const tables = Object.entries(document.texts).filter(([, table]) => (one.key as string) in table);
    if (!tables.length) {
      const { key: _, ...rest } = one;
      return rest as T;
    }
    if (!fresh.has(one.key)) {
      const key = free(one.key.replace(/-\d+$/, ""), taken);
      fresh.set(one.key, key);
      for (const [name, table] of tables) operations.push({ on: "texts", op: "set", name, value: { [key]: table[one.key] } });
    }
    return { ...one, key: fresh.get(one.key) };
  };
  return { operations, own, patched: (table: UiPatches): UiPatches => Object.fromEntries(Object.entries(table).map(([name, changes]) => [name, own(changes)])) };
}

/** Nodes for another place, with ids that are free there. Names for the code, the chosen one of a group and links that
 * lead out of the copy stay behind. */
export function copied(document: UiDocument, nodes: UiNode[], home: Home): { nodes: UiNode[]; operations: UiOperation[] } {
  const texts = ownTexts(document);
  const taken = ids(home), fresh = new Map<string, string>();
  for (const node of nodes.flatMap(walk)) {
    const id = taken.has(node.id) ? free(node.id.replace(/-\d+$/, ""), taken) : node.id;
    taken.add(id);
    fresh.set(node.id, id);
  }
  const aims = (focus?: Record<string, string>) => {
    const next = Object.entries(focus ?? {}).flatMap(([way, target]) => {
      const [head, ...rest] = target.split("/");
      return fresh.has(head) ? [[way, [fresh.get(head), ...rest].join("/")]] : [];
    });
    return next.length ? { focus: Object.fromEntries(next) as Record<string, string> } : {};
  };
  const table = (changes: UiPatches): UiPatches => Object.fromEntries(Object.entries(texts.patched(changes)).map(([name, { focus, ...rest }]) => [name, { ...rest, ...aims(focus as Record<string, string> | undefined) }]));
  const copy = ({ focus, code: _, on, ...node }: UiNode): UiNode => ({
    ...texts.own(node), id: fresh.get(node.id)!, ...aims(focus), ...(on && !node.group ? { on } : {}),
    ...(node.states ? { states: Object.fromEntries(Object.entries(node.states).map(([state, { parts, ...look }]) =>
      [state, { ...look, ...(parts ? { parts: Object.fromEntries(Object.entries(parts).map(([name, patch]) => [fresh.get(name)!, patch])) } : {}) }])) } : {}),
    ...(node.set ? { set: table(node.set) } : {}), ...(node.items ? { items: node.items.map(table) } : {}),
    ...(node.children ? { children: node.children.map(copy) } : {}),
  });
  return { nodes: structuredClone(nodes).map(copy), operations: texts.operations };
}

// ---------------------------------------------------------------------------------------------------- texts
const keysOf = (document: UiDocument) => new Set(Object.values(document.texts).flatMap(Object.keys));

/** A text in one more language, or without it when it is empty. The first translation gives the text its key. */
export function translated(document: UiDocument, { id, key, put }: Pick<Wording, "id" | "key" | "put">, language: string, text: string): UiOperation[] {
  const set = (name: string, value: string | null): UiOperation => ({ on: "texts", op: "set", name: language, value: { [name]: value } });
  if (key && text) return [set(key, text)];
  if (key) return [...(Object.entries(document.texts).some(([name, table]) => name !== language && key in table) ? [] : put({ key: null })), set(key, null)];
  if (!text) return [];
  const made = freshKey(document, id);
  return [set(made, text), ...put({ key: made })];
}

/** A key made from where a text stands, not used yet. */
function freshKey(document: UiDocument, id: string): string {
  const taken = keysOf(document);
  const wanted = id.replace(/[^A-Za-z0-9_.-]+/g, ".");
  let n = 1, key = wanted;
  while (taken.has(key)) key = `${wanted}-${++n}`;
  return key;
}

/** Another name for a key, in every language and everywhere it is used. */
export function keyRenamed(document: UiDocument, from: string, to: string): UiOperation[] {
  const tables = Object.entries(document.texts).filter(([, table]) => from in table);
  const out: UiOperation[] = tables.map(([name, table]) => ({ on: "texts", op: "set", name, value: { [to]: table[from] } }));
  // Several texts can stand in the items of one repeat, so each one is changed in what the one before left.
  for (let now = document, next; (next = wordingsOf(now).find((one) => one.key === from)); ) {
    const operations = next.put({ key: to });
    out.push(...operations);
    now = assigned(now, operations);
  }
  return [...out, ...tables.map(([name]) => ({ on: "texts", op: "set", name, value: { [from]: null } }))];
}

// ---------------------------------------------------------------------------------------------------- assignments
const ROWS = ["node", "artboard", "component", "document"];
/** Operations that only give something a value. They can be shown before they are saved, and sent again without harm. */
export const isAssignment = (operation: UiOperation) => operation.op === "set";

/** Carries out an assignment on a document; false when what it is about is not there. */
export function assign(document: UiDocument, operation: UiOperation): boolean {
  const table = operation.on === "texts" ? ((document.texts[operation.name!] ??= {}) as Fields) : (document as unknown as Record<string, Fields>)[operation.on];
  let row: Fields | null | undefined = table, fields = operation.on === "texts" ? (operation.value as Fields) : { [operation.name!]: operation.value };
  if (ROWS.includes(operation.on)) {
    const part = operation.componentId ? document.components.find((one) => one.id === operation.componentId) : document.artboards.find((one) => one.id === operation.artboardId);
    row = (operation.on === "document" ? document : operation.on === "node" ? part && findNode(part.root, operation.id!) : part) as Fields | null | undefined;
    fields = operation.fields!;
  }
  if (!row) return false;
  for (const [name, value] of Object.entries(fields)) {
    if (value === null) delete row[name];
    else row[name] = value;
  }
  return true;
}

/** The document with assignments carried out. What they do not touch stays the same object. */
export function assigned(document: UiDocument, operations: UiOperation[]): UiDocument {
  const next = { ...document };
  for (const operation of operations) {
    if (operation.on === "texts") next.texts = { ...next.texts, [operation.name!]: { ...next.texts[operation.name!] } };
    else if (operation.componentId) next.components = next.components.map((one) => (one.id === operation.componentId ? structuredClone(one) : one));
    else if (operation.artboardId) next.artboards = next.artboards.map((one) => (one.id === operation.artboardId ? structuredClone(one) : one));
    else if (operation.on !== "document") Object.assign(next, { [operation.on]: { ...(next as unknown as Record<string, Fields>)[operation.on] } });
    assign(next, operation);
  }
  return next;
}
