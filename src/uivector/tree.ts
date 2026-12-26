import type { UiDocument, UiNode, UiPatches } from "./model";

/** What an instance says about itself goes before what the root of its component says. */
export const OWN = ["name", "code", "width", "height", "share", "min", "max", "place", "opacity", "hidden", "turn"] as const;

export function walk(node: UiNode): UiNode[] {
  return [node, ...(node.children ?? []).flatMap(walk)];
}

export function findNode(root: UiNode, id: string): UiNode | null {
  return walk(root).find((node) => node.id === id) ?? null;
}

export function parentOf(root: UiNode, id: string): UiNode | null {
  return walk(root).find((node) => node.children?.some((child) => child.id === id)) ?? null;
}

/**
 * A copy of the tree with every component in its place, as `expand` in core_daemon/ui_design/tree.py makes it. The root of
 * an instance has the id of the instance, a node inside it `instance/node`, an item of a repeat `repeat/0`.
 */
export function expand(document: UiDocument, root: UiNode): UiNode {
  const parts = new Map(document.components.map((part) => [part.id, part.root]));
  return put(structuredClone(root), parts, "");
}

const prefixed = <T,>(table: Record<string, T>, front: string) =>
  Object.fromEntries(Object.entries(table).map(([name, value]) => [front + name, value]));
const aimed = (focus: Record<string, string>, front: string) =>
  Object.fromEntries(Object.entries(focus).map(([way, target]) => [way, front + target]));

function put(node: UiNode, parts: Map<string, UiNode>, inner: string): UiNode {
  node.id = inner + node.id;
  if (node.focus) node.focus = aimed(node.focus, inner);
  if (node.states) {
    node.states = Object.fromEntries(Object.entries(node.states).map(([state, look]) =>
      [state, look.parts ? { ...look, parts: prefixed(look.parts, inner) } : look]));
  }
  if (node.group !== undefined) node.group = inner + node.group;
  if (node.type === "use") {
    const own = Object.fromEntries(OWN.filter((field) => node[field] !== undefined).map((field) => [field, node[field]]));
    return { ...instance(parts, node.component!, node.set ?? {}, node.id, inner), ...own };
  }
  if (node.type === "repeat") {
    const { items, component, ...rest } = node;
    return { ...rest, type: "box", from: component, children: items!.map((item, i) => instance(parts, component!, item, `${node.id}/${i}`, inner)) };
  }
  if (node.children) node.children = node.children.map((child) => put(child, parts, inner));
  return node;
}

function instance(parts: Map<string, UiNode>, component: string, changes: UiPatches, name: string, outer: string): UiNode {
  const root = structuredClone(parts.get(component)!);
  const own = `${name}/${root.id}`;
  const aims = new Map<string, Record<string, string>>(), groups = new Map<string, string>();
  for (const node of walk(root)) {
    const { focus, ...change } = structuredClone(changes[node.id] ?? {}) as Partial<UiNode>;
    if (focus !== undefined) aims.set(`${name}/${node.id}`, aimed(focus ?? {}, outer));
    if (change.group) groups.set(`${name}/${node.id}`, outer + change.group);
    Object.assign(node, change);
    for (const field of Object.keys(node)) if (node[field] === null) delete node[field];
  }
  const placed = put(root, parts, `${name}/`);
  if (placed.group !== undefined) placed.group = outer + placed.group.slice(name.length + 1);
  const fresh = (id: string) => (id === own ? name : id);
  for (const node of walk(placed)) {
    if (aims.has(node.id)) node.focus = aims.get(node.id);
    if (groups.has(node.id)) node.group = groups.get(node.id);
    node.id = fresh(node.id);
    if (node.focus) node.focus = Object.fromEntries(Object.entries(node.focus).map(([way, target]) => [way, fresh(target)]));
  }
  return { ...placed, from: component };
}
