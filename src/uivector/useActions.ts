import { useRef, type RefObject } from "react";
import { useT } from "../i18n";
import { carried, copied, emptied, grouped, lacking, placeIn, placesApart, rearranged, ungrouped, type Rect } from "./edits";
import { kindLabel, placeLabel } from "./labels";
import type { UiArtboard, UiDocument, UiNode, UiOperation, UiReply } from "./model";
import { adding, free, holds, using, type PartKind } from "./parts";
import { homeOf, pathTo, type Subject } from "./places";
import type { Drop } from "./UiLayers";
import { findNode, parentOf } from "./tree";
import { moved, rectOf } from "./useCanvasEdit";
import type { Selection } from "./useSelection";

/** What was copied, for other artboards, components and documents, and how it lay there. */
let clipboard: { from: UiDocument; things: { node: UiNode; one: Subject; rect?: Rect }[] } | null = null;
export const hasCopy = () => clipboard !== null;

interface Work {
  document: UiDocument | null;
  selection: Selection;
  stageRef: RefObject<HTMLElement | null>;
  /** Null when it was refused, which was said already. */
  mutate: (operations: UiOperation[], toast?: string) => Promise<UiReply | null>;
  /** Selects what came out of a change that was saved. */
  onMade: (board: UiArtboard, ids: string[]) => void;
  /** Changes one thing, so that a refusal can be shown at its field. */
  onWrite: (subject: Subject, names: string[], operations: UiOperation[]) => void;
  notice: (message: string) => void;
  /** After something with the keyboard went away. */
  onGone: () => void;
  onRemoveBoard: (ab: UiArtboard) => void;
  onDuplicateBoard: (ab: UiArtboard) => void;
}

/** What a person does with what is selected. Everything is one step of undo. */
export function useActions({ document, selection, stageRef, mutate, onMade, onWrite, notice, onGone, onRemoveBoard, onDuplicateBoard }: Work) {
  const t = useT();
  const { board, subjects, subject, isRoot, inside, subjectFor, select, seenAs, setItem, setSelected, ids } = selection;

  /** What is selected when all of it stands where it is itself; null when some belongs to an instance. */
  const ownOnes = (): Subject[] | null => {
    const some = subjects.filter((one) => one.own && one.own !== one.home.root.id);
    return some.length && some.length === subjects.length ? some : null;
  };
  const measure = (id: string) => rectOf(stageRef.current, board!.id, id);
  const partOf = () => notice(t("它是组件的一部分。先「编辑组件」，再移动、复制或删除里面的东西"));
  const nowhere = () => notice(t("这里放不进东西，请先选一块面板"));

  const listOf = (one: Subject) => subjectFor(board!, one.place.parent!.id)!;
  const orderOf = (list: Subject) => list.node.items!.map((_, i) => i);
  /** `order` has the old place of every item. */
  const arrange = (list: Subject, order: number[], open: number | null) => {
    onWrite(list, ["items"], rearranged(document!, list.home, list, order));
    setItem(open);
    if (open !== null && !ids.includes(list.id)) setSelected([`${list.id}/${open}`]);
  };

  const remove = () => {
    if (!board || !subjects.length) return;
    if (isRoot) return onRemoveBoard(board);
    const [first] = subjects;
    if (subjects.every((one) => one.place.kind === "item" && one.place.parent === first.place.parent)) {
      const list = listOf(first), gone = subjects.map((one) => Number(one.id.split("/").at(-1))), order = orderOf(list).filter((i) => !gone.includes(i));
      if (!order.length) return notice(t("至少留一项。要去掉整个列表，先选中列表"));
      select(board, [list.id]);
      onWrite(list, ["items"], rearranged(document!, list.home, list, order));
      return;
    }
    const some = ownOnes();
    if (!some) return partOf();
    const above = first.place.parent!.id;
    void mutate([
      ...emptied(some, measure),
      ...some.map((one) => ({ on: "node", op: "remove", ...homeOf(one.home), id: one.own })),
    ]).then((reply) => {
      if (reply) onMade(board, [above]);
      onGone();
    });
  };
  const duplicate = () => {
    if (!board || !subjects.length) return;
    if (isRoot) return onDuplicateBoard(board);
    const [first] = subjects;
    if (subjects.length === 1 && first.place.kind === "item") {
      const list = listOf(first), order = orderOf(list), at = Number(first.id.split("/").at(-1));
      return arrange(list, [...order.slice(0, at + 1), at, ...order.slice(at + 1)], at + 1);
    }
    const some = ownOnes();
    if (!some) return partOf();
    void mutate(some.map((one) => ({ on: "node", op: "duplicate", ...homeOf(one.home), id: one.own }))).then((reply) => {
      if (reply) onMade(board, reply.applied!.map((done) => seenAs(first.home, done.id!)));
    });
  };

  /** The box something new goes into: the selected one or the nearest around it. */
  const target = (from: Subject | null = subjects[0] ?? null): Subject | null => {
    if (!board) return null;
    for (const id of [...pathTo(from?.place).reverse().map((place) => place.id), inside ?? board.root.id]) {
      const one = subjectFor(board, id);
      if (one?.own && one.home.kind === (inside ? "component" : "artboard") && holds(findNode(one.home.root, one.own)!)) return one;
    }
    return null;
  };
  const insert = async (into: Subject | null, make: (box: UiNode, into: Subject) => { id: string; operations: UiOperation[] }, toast?: string) => {
    if (!into) return nowhere();
    const { id, operations } = make(findNode(into.home.root, into.own!)!, into);
    if (await mutate(operations, toast)) onMade(board!, [seenAs(into.home, id)]);
  };
  const addPart = (kind: PartKind, from?: Subject) => insert(target(from), (box, into) => adding(document!, into.home, box, kind), t("已添加 {name}", { name: kindLabel(kind) }));
  const placeComponent = (component: string) => insert(target(), (box, into) => using(into.home, box, component));

  const copy = (): boolean => {
    const some = ownOnes();
    if (!some) {
      if (subjects.length && !isRoot) partOf();
      return false;
    }
    clipboard = { from: document!, things: some.map((one) => ({ node: structuredClone(findNode(one.home.root, one.own!)!), one, rect: measure(one.id) })) };
    return true;
  };
  const cut = () => { if (copy()) remove(); };
  const paste = async () => {
    if (!clipboard || !board) return;
    // Beside what was copied while that is selected, else into what is selected.
    const beside = subject?.own && clipboard.things.some(({ node }) => node.id === subject.own) ? subject.place.parent : undefined, into = target(beside ? subjectFor(board, beside.id) : undefined);
    if (!into) return nowhere();
    const leaves = clipboard.from.projectId !== document!.projectId, from = leaves ? clipboard.from : document!, { artboards: _, ...source } = from;
    const whole = clipboard.things.map(({ node, one, rect }) => {
      const fields = lacking(one, into, rect);
      return Object.keys(fields).length ? ({ ...node, ...one.write(fields)[0].fields } as UiNode) : node;
    });
    const { home } = into, box = findNode(home.root, into.own!)!, copy = copied(from, whole, home, leaves);
    const lay = copy.nodes.map((node) => placeIn(box.layout, node.place)), places = box.layout === "stack" ? placesApart(from, box, lay) : lay;
    const nodes = copy.nodes.map(({ place: __, ...node }, i) => (places[i] ? { ...node, place: places[i] } : node));
    const reply = await mutate([
      ...copy.operations,
      ...(box.layout ? [] : [{ on: "node", op: "set", ...homeOf(home), id: box.id, fields: { layout: "column" } }]),
      ...nodes.map((node) => ({ on: "node", op: "add", ...homeOf(home), parent: box.id, node, ...(leaves ? { source } : {}) })),
    ]);
    if (reply) onMade(board, nodes.map((node) => seenAs(home, node.id)));
  };

  const together = () => {
    const some = ownOnes();
    if (!some) return void partOf();
    const { home } = some[0], made = grouped(home, some.map((one) => one.own!), (id) => measure(seenAs(home, id)), document!);
    if (!made) return void notice(t("只能编组同一层里的节点"));
    return { ...made, home };
  };
  const group = async () => {
    const made = together();
    if (made && (await mutate(made.operations))) onMade(board!, [seenAs(made.home, made.id)]);
  };
  const ungroup = async () => {
    const operations = document && subject?.own ? ungrouped(document, subject, (id) => subjectFor(board!, id), measure) : null;
    if (!operations) return notice(t("选中一块装着东西的面板，才能拆开编组"));
    const inner = findNode(subject!.home.root, subject!.own!)!.children!.map((child) => seenAs(subject!.home, child.id));
    if (await mutate(operations)) onMade(board!, inner);
  };

  /** What is selected becomes a component; several things are put into a box first. */
  const makeComponent = async () => {
    const some = ownOnes();
    if (!some) return partOf();
    const made = some.length > 1 ? together() : { id: some[0].own!, operations: [], home: some[0].home };
    if (!made) return;
    const taken = new Set(document!.components.map((one) => one.id)), component = taken.has(made.id) ? free(made.id.replace(/-\d+$/, ""), taken) : made.id;
    const name = some.length > 1 ? t("组件 {index}", { index: String(document!.components.length + 1) }) : placeLabel(some[0].place);
    const reply = await mutate([...made.operations, { on: "node", op: "extract", ...homeOf(made.home), id: made.id, component, name }], t("已做成组件。以后改组件，用到它的地方一起变"));
    if (reply) onMade(board!, [seenAs(made.home, made.id)]);
  };
  const detach = async () => {
    if (!subject?.own) return partOf();
    if (await mutate([{ on: "node", op: "detach", ...homeOf(subject.home), id: subject.own }])) onMade(board!, [subject.id]);
  };

  /** A row of the layers was let go at another one. */
  const drop = (id: string, { id: over, where }: Drop) => {
    const one = subjectFor(board!, id)!, at = subjectFor(board!, over)!;
    if (one.place.kind === "item") {
      const list = listOf(one), from = Number(id.split("/").at(-1)), order = orderOf(list).filter((i) => i !== from), to = order.indexOf(Number(over.split("/").at(-1))) + (where === "after" ? 1 : 0);
      if (to !== from) arrange(list, [...order.slice(0, to), from, ...order.slice(to)], to);
      return;
    }
    const into = where === "into" ? at : subjectFor(board!, at.place.parent!.id)!;
    if (!one.own || one.own === one.home.root.id) return partOf();
    if (!into.own || into.home.kind !== one.home.kind || into.home.id !== one.home.id) return notice(t("不能拖进组件里面。先「编辑组件」，再用剪切和粘贴"));
    const some = (ids.includes(id) && ownOnes()) || [one], own = some.map((other) => other.own!), box = findNode(one.home.root, into.own)!;
    const others = (box.children ?? []).filter((child) => !own.includes(child.id)), index = where === "into" ? others.length : others.findIndex((child) => child.id === at.own) + (where === "after" ? 1 : 0);
    if (own.includes(into.own) || own.includes(at.own!)) return;
    void mutate([...carried(some, into, measure), ...moved(one, own, into.own, index)]);
  };
  /** In front of everything beside it, or behind. */
  const toEnd = (front: boolean) => {
    const one = subject?.own ? subject : null, box = one && parentOf(one.home.root, one.own!);
    if (box) void mutate(moved(one, [one.own!], box.id, front ? box.children!.length - 1 : 0));
  };

  const actions = { remove, duplicate, copy, cut, paste, group, ungroup, makeComponent, detach, toEnd, addPart };
  // A menu acts on what is selected when an entry is chosen, which opening the menu may have changed.
  const latest = useRef(actions);
  latest.current = actions;
  return { ...actions, latest, target, arrange, placeComponent, drop };
}
