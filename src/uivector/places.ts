import type { UiArtboard, UiComponent, UiDocument, UiNode, UiOperation, UiPatches, UiProblem } from "./model";
import { expand, findNode, OWN, walk } from "./tree";

/**
 * Where a thing on the canvas is written. The canvas shows the expanded tree (tree.ts): `main/label` is the node `label`
 * of a component, as the instance `main` has it. A change of it belongs into the `set` of that instance, or, while the
 * component is open, into the component.
 */
export interface Place {
  /** Id in the expanded tree. */
  id: string;
  node: UiNode;
  parent?: Place;
  /** An item is one of a repeat. */
  kind: "node" | "use" | "repeat" | "item";
  /** What a use, repeat or item is an instance of. */
  component?: UiComponent;
}
export type Places = Map<string, Place>;

const componentOf = (document: UiDocument, id: string) => document.components.find((one) => one.id === id)!;

/** Everything on an artboard in the order of the tree, by its id. */
export function placesOf(document: UiDocument, board: Pick<UiArtboard, "root">): Places {
  const out: Places = new Map();
  const visit = (node: UiNode, raw: UiNode, parent: Place | undefined, kind: Place["kind"], component?: UiComponent) => {
    const place: Place = { id: node.id, node, parent, kind, component };
    out.set(node.id, place);
    let inner = raw;
    while (inner.type === "use") inner = componentOf(document, inner.component!).root;
    const repeated = inner.type === "repeat" ? componentOf(document, inner.component!) : null;
    (node.children ?? []).forEach((child, i) => (repeated ? visit(child, repeated.root, place, "item", repeated) : enter(child, inner.children![i], place)));
  };
  const enter = (node: UiNode, raw: UiNode, parent?: Place) =>
    visit(node, raw, parent, raw.type === "use" || raw.type === "repeat" ? raw.type : "node", raw.component ? componentOf(document, raw.component) : undefined);
  enter(expand(document, board.root), board.root);
  return out;
}

/** From the outermost one down to the place itself. */
export function pathTo(place: Place | undefined): Place[] {
  return place ? [...pathTo(place.parent), place] : [];
}

/** Things a click means as a whole until they are entered. */
const closed = (place: Place) => place.kind === "use" || place.kind === "item" || place.node.type === "control";

/** What a click on a place means: the outermost closed thing the person is not already in. `deeper` goes into that one. */
export function meant(places: Places, hit: string, selected: string | null, opened: string | null, deeper = false): Place {
  const path = pathTo(places.get(hit));
  const from = opened ? path.findIndex((place) => place.id === opened) : -1;
  if (opened && from < 0) return pathOutside(path);
  const within = path.slice(from + 1);
  if (!within.length) return path[from];
  const entered = new Set(pathTo(places.get(selected ?? "")?.parent).map((place) => place.id));
  const stops = within.filter((place) => closed(place) && !entered.has(place.id));
  return stops[deeper ? 1 : 0] ?? within.at(-1)!;
}
const pathOutside = (path: Place[]) => path.find(closed) ?? path.at(-1)!;

// ---------------------------------------------------------------------------------------------------- writing
/** The artboard or component a change goes to. */
export interface Home {
  kind: "artboard" | "component";
  id: string;
  name: string;
  root: UiNode;
  /** Where the focus begins on an artboard. */
  focus?: string;
}
type Fields = Record<string, unknown>;
export const homeOf = (home: Home) => (home.kind === "artboard" ? { artboardId: home.id } : { componentId: home.id });

export interface Subject {
  id: string;
  home: Home;
  place: Place;
  /** What is in force here, with the type of what is drawn. */
  node: UiNode;
  /** Id in its home when it stands there itself, so that it can be moved and removed. */
  own?: string;
  /** The component this is an instance or a part of, when a change is one of the instance only. */
  instance?: UiComponent;
  /** Fields this instance has different from its component. */
  differs: string[];
  /** Undefined brings the value of the component back, null goes without the field. */
  write: (fields: Fields) => UiOperation[];
  /** What was said about places of this one, by the field. */
  said: (problems: UiProblem[]) => Record<string, string>;
  /** The id a link written here has to use for something on the canvas, null when it cannot lead there. */
  local: (id: string) => string | null;
}

interface Layer {
  id: string;
  raw: UiNode;
  /** The same without what this instance changes. */
  before?: UiNode;
  /** Stands in front of the ids of the tree this node belongs to, and of the ids its links use. */
  tree: string;
  links: string;
  path: string;
  up?: { layer: Layer; fields: (changes: Fields) => Fields };
  differs: string[];
}

const same = (a: unknown, b: unknown) => a === b || JSON.stringify(a) === JSON.stringify(b);
const merged = (node: UiNode, changes: Fields | undefined): UiNode =>
  Object.fromEntries(Object.entries({ ...node, ...changes }).filter(([, value]) => value !== null && value !== undefined)) as unknown as UiNode;

function inside(document: UiDocument, layer: Layer, segments: string[]): Layer {
  if (!segments.length) return layer;
  const { raw, before } = layer, root = componentOf(document, raw.component!).root;
  let table: UiPatches, earlier: UiPatches | undefined, save: (next: UiPatches) => Fields, rest = segments, path = layer.path, id = layer.id;
  if (raw.type === "repeat") {
    const at = Number(segments[0]), items = raw.items!;
    table = items[at];
    earlier = before?.items?.[at];
    save = (next) => ({ items: items.map((item, i) => (i === at ? next : item)) });
    path += `.items[${at}]`;
    id += `/${at}`;
    rest = segments.slice(1);
  } else {
    table = raw.set ?? {};
    earlier = before?.set;
    save = (next) => ({ set: Object.keys(next).length ? next : null });
    path += ".set";
  }
  const name = rest[0] ?? root.id, origin = findNode(root, name)!, given = table[name] ?? {}, kept = earlier?.[name] ?? {};
  return inside(document, {
    id: name === root.id ? id : `${id}/${name}`, raw: merged(origin, given), before: merged(origin, kept), tree: `${id}/`, links: layer.tree, path: `${path}.${name}`,
    differs: [...new Set([...Object.keys(given), ...Object.keys(kept)])].filter((field) => !same(given[field], kept[field])),
    up: {
      layer, fields: (changes) => {
        const next: Fields = { ...given };
        for (const [field, value] of Object.entries(changes)) {
          if (value === undefined && field in kept) next[field] = kept[field];
          else if (value === undefined || (value === null ? !(field in origin) : same(value, origin[field]))) delete next[field];
          else next[field] = value;
        }
        const { [name]: _, ...others } = table;
        return save(Object.keys(next).length ? { ...others, [name]: next } : others);
      },
    },
  }, rest.slice(1));
}

/** Fields only the instance itself has; its width and the like go before those of the component. */
const PLACED = ["name", "code", "place", "share", "hidden"];

export function subjectOf(document: UiDocument, board: UiArtboard, places: Places, id: string, opened: string | null): Subject | null {
  const place = places.get(id);
  if (!place) return null;
  const open = opened !== null && (id === opened || id.startsWith(`${opened}/`)) ? places.get(opened)?.component : undefined;
  const home: Home = open ? { kind: "component", ...open } : { kind: "artboard", id: board.id, name: board.name, root: board.root, focus: board.focus };
  const tree = open ? `${opened}/` : "";
  const [first, ...rest] = open && id === opened ? [open.root.id] : id.slice(tree.length).split("/");
  const raw = findNode(home.root, first)!;
  const layer = inside(document, { id: tree + first, raw, tree, links: tree, path: `${home.kind}s.${home.id}.${first}`, differs: [] }, rest);

  const rootOf = (one: Layer) => inside(document, one, [componentOf(document, one.raw.component!).root.id]);
  /** An instance as its root, which is what is seen. */
  const seen = (one: Layer): { node: UiNode; differs: string[]; paths: string[]; fields: (changes: Fields) => Fields } => {
    if (one.raw.type !== "use") return { node: one.raw, differs: one.differs, paths: [one.path], fields: (changes) => changes };
    const inner = rootOf(one), below = seen(inner), own = OWN.filter((field) => one.raw[field] !== undefined);
    return {
      node: { ...below.node, ...Object.fromEntries(own.map((field) => [field, one.raw[field]])) },
      differs: [...new Set([...below.differs, ...own.filter((field) => !PLACED.includes(field))])], paths: [...below.paths, one.path],
      fields: (changes) => {
        const [mine, others] = [true, false].map((which) => Object.fromEntries(Object.entries(changes).filter(([field]) => (OWN as readonly string[]).includes(field) === which)));
        return { ...mine, ...(Object.keys(others).length ? inner.up!.fields(below.fields(others)) : {}) };
      },
    };
  };
  const { node, differs, paths, fields } = seen(layer);
  const written = (one: Layer, changes: Fields): Fields => (one.up ? written(one.up.layer, one.up.fields(changes)) : changes);
  return {
    id, home, place, node, own: rest.length ? undefined : first, differs,
    instance: rest.length ? pathTo(place).reverse().find((one) => one.kind === "use" || one.kind === "item")?.component : place.component,
    write: (changes) => [{ on: "node", op: "set", ...homeOf(home), id: first, fields: Object.fromEntries(Object.entries(written(layer, fields(changes))).map(([field, value]) => [field, value ?? null])) }],
    said: (problems) => Object.fromEntries(problems.flatMap(({ path, message }) => {
      const front = paths.find((one) => path === one || path.startsWith(`${one}.`));
      return front === undefined ? [] : [[path.slice(front.length + 1), message]];
    })),
    local: (target) => {
      if (`${target}/` === layer.links) return places.get(target)!.component!.root.id;
      return target.startsWith(layer.links) ? target.slice(layer.links.length) : null;
    },
  };
}

// ---------------------------------------------------------------------------------------------------- texts
/** A text a player reads, where it is written, and how it is translated. */
export interface Wording {
  /** Id on the artboard it is written on, or in its component. */
  id: string;
  home: Home;
  field: "text" | "placeholder";
  text: string;
  key?: string;
  put: (fields: Record<string, unknown>) => UiOperation[];
}

/** Every text of a document once, artboards first. */
export function wordingsOf(document: UiDocument): Wording[] {
  const homes: Home[] = [...document.artboards.map((board) => ({ kind: "artboard" as const, ...board })), ...document.components.map((one) => ({ kind: "component" as const, ...one }))];
  const field = (one: Fields) => (one.text ? "text" : one.placeholder ? "placeholder" : null);
  return homes.flatMap((home) => walk(home.root).flatMap((node) => {
    const put = (fields: Fields): UiOperation[] => [{ on: "node", op: "set", ...homeOf(home), id: node.id, fields }];
    const own = field(node);
    const out: Wording[] = own ? [{ id: node.id, home, field: own, text: node[own]!, key: node.key, put }] : [];
    /** What an instance says different, and what it makes an instance inside of it say. */
    const differing = ({ type, component, set, items }: Pick<UiNode, "type" | "component" | "set" | "items">, front: string, save: Wording["put"]) => (type === "repeat" ? items! : [set ?? {}]).forEach((table, i) => {
      const { root } = componentOf(document, component!), at = type === "repeat" ? `${front}/${i}` : front;
      for (const [name, changes] of Object.entries(table)) {
        const origin = findNode(root, name)!, now = { ...origin, ...changes } as UiNode;
        const here = ["text", "placeholder", "key"].some((one) => changes[one] !== undefined) ? field(now) : null;
        const putHere = (fields: Fields) => {
          const next = { ...table, [name]: { ...changes, ...fields } };
          return save(type === "repeat" ? { items: items!.map((item, j) => (j === i ? next : item)) } : { set: next });
        };
        if (here) out.push({ id: `${at}/${name}`, home, field: here, text: now[here]!, key: now.key ?? undefined, put: putHere });
        if (changes.set || changes.items) differing({ type: origin.type, component: now.component, set: changes.set as UiPatches | undefined, items: changes.items as UiPatches[] | undefined }, name === root.id ? at : `${at}/${name}`, putHere);
      }
    });
    if (node.component) differing(node, node.id, put);
    return out;
  }));
}
