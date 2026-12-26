import type { UiAmount, UiDocument, UiNode, UiOperation, UiPatches, UiPath } from "./model";
import { numberOf } from "./NodeView";
import { free } from "./parts";
import { homeOf, wordingsOf, type Home, type Place, type Subject, type Wording } from "./places";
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

/** Boxes as large as what is in them stay as large as they are when all of it goes. */
export function emptied(some: Subject[], measure: Measure): UiOperation[] {
  const { home } = some[0], gone = some.map((one) => one.own);
  const boxes = new Map(some.map((one) => [parentOf(home.root, one.own!)!, one.place.parent!.id]));
  return [...boxes].flatMap(([box, id]) => {
    const rect = measure(id), sides = (["width", "height"] as const).filter((side) => box[side] === "hug");
    if (!rect || !sides.length || box.children!.some((child) => !gone.includes(child.id))) return [];
    return [setting(home, box.id, Object.fromEntries(sides.map((side) => [side, Math.round(rect[side])])))];
  });
}

const inkOf = (place: Place | undefined): string | undefined => place && (place.node.ink ?? inkOf(place.parent));
const ownColor = (path: UiPath) => path.fill !== undefined || path.stroke?.color !== undefined;
/** Whether something in it has its color from outside. */
const takesInk = (node: UiNode): boolean => node.ink === undefined && (
  node.type === "text" ? node.color === undefined
    : node.type === "vector" ? !node.paths?.every(ownColor)
      : node.role === "input" || (node.children ?? []).some(takesInk));

/** What a thing has from the boxes around it and would not get in another box: a color, and room to fill. It keeps what it
 * had. `rect`: where it lies now. */
export function lacking(one: Subject, into: Subject, rect: Rect | undefined): Fields {
  const box = into.node, ink = inkOf(one.place.parent), fields: Fields = {};
  if (ink !== undefined && inkOf(into.place) === undefined && takesInk(one.place.node)) fields[one.node.type === "text" ? "color" : "ink"] = ink;
  for (const [side, i, along] of [["width", 0, "row"], ["height", 1, "column"]] as const) {
    const follows = (box.layout ?? "column") === along;
    const room = box.scroll !== "xy"[i] && !(follows && ((side === "width" && box.wrap) || (box[side] === "hug" && (box.min?.[i] ?? null) === null)));
    if (one.node[side] === "fill" && !room && rect) fields[side] = Math.round(rect[side]);
  }
  return fields;
}
const keeping = (one: Subject, into: Subject, measure: Measure): UiOperation[] => {
  const fields = lacking(one, into, measure(one.id));
  return Object.keys(fields).length ? one.write(fields) : [];
};
/** What has to be said before things go into a box, so that they and the box they leave stay as they are. */
export function carried(some: Subject[], into: Subject, measure: Measure): UiOperation[] {
  const others = some.filter((one) => one.place.parent!.id !== into.id);
  return others.length ? [...emptied(others, measure), ...others.flatMap((one) => keeping(one, into, measure))] : [];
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
  const placed = order.map((i, at) => (order.indexOf(i) === at ? items[i] : texts.patched(list.node.component!, items[i])));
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

/** What a box holds in the place of the box. `subjectFor`: by the id on the canvas. */
export function ungrouped(document: UiDocument, one: Subject, subjectFor: (id: string) => Subject | null, measure: Measure): UiOperation[] | null {
  const { home, own: id } = one, node = findNode(home.root, id!), parent = parentOf(home.root, id!);
  if (!parent || node?.type !== "box" || !node.children?.length) return null;
  const into = subjectFor(one.place.parent!.id)!;
  const at = parent.children!.findIndex((child) => child.id === id);
  const back = parent.layout === "stack" && node.layout === "stack"
    ? node.children.map((child) => setting(home, child.id, shifted(document, child, numberOf(document, node.place?.dx ?? 0), numberOf(document, node.place?.dy ?? 0)))) : [];
  const kept = one.place.node.children!.flatMap((child) => keeping(subjectFor(child.id)!, into, measure));
  return [...kept, ...node.children.map((child, i) => moving(home, child.id, parent.id, at + i)), ...back, { on: "node", op: "remove", ...homeOf(home), id }];
}

// ---------------------------------------------------------------------------------------------------- copies
/** What a place still says in a box of another layout: only the edges in a grid, nothing in a row or column. */
export function placeIn(layout: string | undefined, place: UiNode["place"]): UiNode["place"] {
  if (layout === "stack" || !place) return place;
  const { x, y } = place;
  return layout === "grid" && (x || y) ? { ...(x && { x }), ...(y && { y }) } : undefined;
}

/** Places for copies in a box whose children lie freely: where they lay, and a step further where something lies already.
 * `document`: the one they are from. */
export function placesApart(document: UiDocument, box: UiNode, places: UiNode["place"][]): UiNode["place"][] {
  const spot = (place: UiNode["place"]) => [place?.x, place?.y, place?.dx ?? 0, place?.dy ?? 0].join();
  const taken = new Set((box.children ?? []).map((child) => spot(child.place)));
  return places.map((place) => {
    while (taken.has(spot(place))) place = { ...place, dx: numberOf(document, place?.dx ?? 0) + 24, dy: numberOf(document, place?.dy ?? 0) + 24 };
    taken.add(spot(place));
    return place;
  });
}

/** What an instance has different, each piece as `change` makes it; also what it changes on an instance inside of it.
 * `shared`: whether a group of the node counts where the instance stands, as in core_daemon/ui_design/tree.py. `level`: 0 for
 * the instance itself, 1 for one that is the root of its component, 2 for others inside. */
function repatched(document: UiDocument, component: string, table: UiPatches, change: (changes: Fields, origin: UiNode, shared: boolean) => Fields, level = 0): UiPatches {
  const root = document.components.find((one) => one.id === component)?.root;
  return Object.fromEntries(Object.entries(table).map(([name, changes]) => {
    const origin = root && findNode(root, name);
    if (!origin) return [name, changes]; // of a component that is gone: the daemon says so
    const top = level < 2 && origin === root, below = top && origin.type === "use" ? 1 : 2;
    const next = change(changes, origin, top || (level === 0 && !!changes.group)), inner = (next.component ?? origin.component) as string;
    return [name, {
      ...next,
      ...(next.set ? { set: repatched(document, inner, next.set as UiPatches, change, below) } : {}),
      ...(next.items ? { items: (next.items as UiPatches[]).map((item) => repatched(document, inner, item, change, below)) } : {}),
    }];
  }));
}

/** Texts of a copy, which can be changed without those of the original: under new keys, the same in every language. For
 * another document (`leaves`) they keep their keys. A name for the code and the chosen one of a group exist only once. */
function ownTexts(document: UiDocument, leaves = false) {
  const taken = keysOf(document), fresh = new Map<string, string>(), operations: UiOperation[] = [];
  const own = <T extends { key?: unknown }>(one: T): T => {
    if (leaves || typeof one.key !== "string") return one;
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
  const patched = (component: string, table: UiPatches) => repatched(document, component, table, (changes, origin, shared) => {
    const { on, code: _, ...rest } = own(changes);
    return on === undefined || (on && shared && { ...origin, ...rest }.group) ? rest : { ...rest, on };
  });
  return { operations, own, patched };
}

/** Nodes of a document for another place, also one in another document (`leaves`), with ids that are free there. Names
 * for the code, the chosen one of a group and links that lead out of the copy stay behind. */
export function copied(document: UiDocument, nodes: UiNode[], home: Home, leaves = false): { nodes: UiNode[]; operations: UiOperation[] } {
  const texts = ownTexts(document, leaves);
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
  const table = (component: string, changes: UiPatches): UiPatches => {
    const root = document.components.find((one) => one.id === component)?.root;
    return Object.fromEntries(Object.entries(texts.patched(component, changes)).map(([name, { focus, ...rest }]) => {
      const next = aims(focus as Record<string, string> | undefined), from = focus !== undefined && root && findNode(root, name)?.focus;
      return [name, { ...rest, ...(from && !next.focus ? { focus: null } : next) }]; // without links of its own it would have those of the component
    }));
  };
  const copy = ({ focus, code: _, on, ...node }: UiNode): UiNode => ({
    ...texts.own(node), id: fresh.get(node.id)!, ...aims(focus), ...(on && !node.group ? { on } : {}),
    ...(node.states ? { states: Object.fromEntries(Object.entries(node.states).map(([state, { parts, ...look }]) =>
      [state, { ...look, ...(parts ? { parts: Object.fromEntries(Object.entries(parts).map(([name, patch]) => [fresh.get(name)!, patch])) } : {}) }])) } : {}),
    ...(node.set ? { set: table(node.component!, node.set) } : {}), ...(node.items ? { items: node.items.map((item) => table(node.component!, item)) } : {}),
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
