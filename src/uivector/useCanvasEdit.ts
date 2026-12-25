import { useEffect, useRef, useState, type PointerEvent as ReactPointerEvent, type RefObject } from "react";
import { carried, placeIn, shifted, type Rect } from "./edits";
import type { UiArtboard, UiDocument, UiNode, UiOperation } from "./model";
import { homeOf, meant, pathTo, type Places, type Subject } from "./places";
import { findNode, parentOf } from "./tree";

/** Moving, ordering and resizing on the canvas. */
export interface Line { x1: number; y1: number; x2: number; y2: number }
export type Gesture =
  | { kind: "move" | "size"; lines: Line[] }
  /** The things that are moved follow the pointer as outlines; the line is where they will go. */
  | { kind: "order"; lines: Line[]; ghosts: Rect[]; into: Rect };

/** Where a node of an artboard lies in px of the artboard. A turned one is given as it is before it is turned. */
export function rectOf(stage: HTMLElement | null, board: string, id: string): Rect | undefined {
  const frame = stage?.querySelector<HTMLElement>(`[data-artboard="${board}"]`), at = frame?.querySelector<HTMLElement>(`[data-node="${id}"]`);
  if (!frame || !at) return undefined;
  const around = frame.getBoundingClientRect(), box = at.getBoundingClientRect(), zoom = around.width / frame.offsetWidth;
  const [width, height] = [at.offsetWidth, at.offsetHeight];
  return { x: ((box.left + box.right) / 2 - around.left) / zoom - width / 2, y: ((box.top + box.bottom) / 2 - around.top) / zoom - height / 2, width, height };
}

/** Moves the lists that scroll until something in them is seen; those it does not stand in show their beginning again. */
export function reveal(stage: HTMLElement | null, board: string, id: string | undefined): void {
  const at = id === undefined ? null : stage?.querySelector<HTMLElement>(`[data-artboard="${board}"] [data-node="${id}"]`);
  for (const list of stage?.querySelectorAll<HTMLElement>("[data-scroll]") ?? []) {
    if (list === at) continue;
    if (!at || !list.contains(at)) {
      list.scrollTo(0, 0);
      continue;
    }
    const around = list.getBoundingClientRect(), box = at.getBoundingClientRect(), zoom = around.width / list.offsetWidth || 1;
    const by = (low: number, high: number, from: number, to: number) => (low < from || high - low > to - from ? low - from : high > to ? high - to : 0) / zoom;
    list.scrollBy(by(box.left, box.right, around.left, around.right), by(box.top, box.bottom, around.top, around.bottom));
  }
}

const START = 4, SNAP = 6;
const middle = (rect: Rect): [number, number] => [rect.x + rect.width / 2, rect.y + rect.height / 2];

interface Work {
  document: UiDocument | null;
  zoom: number;
  stageRef: RefObject<HTMLElement | null>;
  board: string | null;
  selected: string[];
  opened: string | null;
  placesOf: (board: UiArtboard) => Places;
  subjectOf: (board: UiArtboard, id: string) => Subject | null;
  onSelect: (board: UiArtboard, ids: string[]) => void;
  /** Shows a change at once; many of one gesture are one step. */
  onAssign: (operations: UiOperation[]) => void;
  onOperations: (operations: UiOperation[]) => void;
  onItems: (list: Subject, order: number[], open: number | null) => void;
}

export function useCanvasEdit(work: Work) {
  const now = useRef(work);
  now.current = work;
  const [gesture, setGesture] = useState<Gesture | null>(null);
  const stop = useRef<(() => void) | null>(null);
  useEffect(() => () => stop.current?.(), []);
  /** A click after something was dragged is the end of that. */
  const dragged = useRef(false);

  /** Follows the pointer until it is let go; Escape brings back what was there. */
  const follow = (e: ReactPointerEvent, step: (dx: number, dy: number, event: PointerEvent) => void, done: (moved: boolean) => void, back: () => void) => {
    stop.current?.();
    let moved = false;
    const [x, y] = [e.clientX, e.clientY], { zoom } = now.current;
    const move = (event: PointerEvent) => {
      if (!moved && Math.hypot(event.clientX - x, event.clientY - y) < START) return;
      moved = true;
      dragged.current = true;
      step((event.clientX - x) / zoom, (event.clientY - y) / zoom, event);
    };
    const end = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("keydown", key, true);
      stop.current = null;
      setGesture(null);
    };
    const up = () => { end(); done(moved); };
    const key = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      end();
      back();
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("keydown", key, true);
    stop.current = end;
  };

  const onPointerDown = (e: ReactPointerEvent, board: UiArtboard) => {
    dragged.current = false;
    const hit = (e.target as HTMLElement).closest<HTMLElement>("[data-node]")?.dataset.node;
    if (e.button !== 0 || e.shiftKey || !hit) return;
    const { document, stageRef, subjectOf, placesOf } = now.current;
    const rect = (id: string) => rectOf(stageRef.current, board.id, id);
    let drag: { step: (dx: number, dy: number, event: PointerEvent) => void; done: () => void; back: () => void } | null | undefined;

    const begin = () => {
      const { selected, opened, board: current } = now.current, places = placesOf(board), path = pathTo(places.get(hit)).map((place) => place.id);
      const ids = current === board.id && selected.some((id) => path.includes(id)) ? selected : [meant(places, hit, current === board.id ? selected[0] : null, opened).id];
      const subjects = ids.map((id) => subjectOf(board, id)!), parent = subjects[0]?.place.parent;
      const free = subjects.every((one) => one && one.place.parent === parent && (one.own ? one.own !== one.home.root.id : one.place.kind === "item"));
      if (!parent || !free) return null;
      if (ids !== selected) now.current.onSelect(board, ids);
      /** The box it would go into: with Ctrl the innermost one of the same artboard or component under the pointer. */
      const over = (event: PointerEvent): UiNode => {
        if (!(event.ctrlKey || event.metaKey) || subjects[0].place.kind === "item") return parent.node;
        const under = window.document.elementsFromPoint(event.clientX, event.clientY).flatMap((one) => (one as HTMLElement).dataset?.node ?? []);
        const other = under.map((id) => places.get(id)).find((place) => place && place.node.type === "box" && place.kind === "node" && !pathTo(place).some((one) => ids.includes(one.id)));
        const inside = other && subjectOf(board, other.id), { home } = subjects[0];
        return inside?.own && inside.home.id === home.id && inside.home.kind === home.kind ? other!.node : parent.node;
      };
      const into = ordering(ids, subjects, parent.node, over);
      if (parent.node.layout !== "stack" || !subjects[0].own) return into;
      // What lies freely is moved where it is, and with Ctrl into another box.
      const about = moving(ids, subjects, parent.node);
      let way: typeof about | typeof into | undefined;
      return {
        step: (dx: number, dy: number, event: PointerEvent) => {
          const next = over(event) === parent.node ? about : into;
          if (way !== next) way?.back();
          way = next;
          way.step(dx, dy, event);
        },
        done: () => way?.done(),
        back: () => way?.back(),
      };
    };

    const moving = (ids: string[], subjects: Subject[], parent: UiNode) => {
      const rects = ids.map((id) => rect(id)!), around = rect(parent.id)!;
      const others = [around, ...parent.children!.filter((child) => !ids.includes(child.id)).flatMap((child) => rect(child.id) ?? [])];
      const edges = (from: number, size: number) => [from, from + size / 2, from + size];
      const stops = { x: others.flatMap((one) => edges(one.x, one.width)), y: others.flatMap((one) => edges(one.y, one.height)) };
      const left = Math.min(...rects.map((one) => one.x)), top = Math.min(...rects.map((one) => one.y));
      const whole = { x: left, y: top, width: Math.max(...rects.map((one) => one.x + one.width)) - left, height: Math.max(...rects.map((one) => one.y + one.height)) - top };
      const snap = (at: number, size: number, to: number[]) => {
        let best = 0, line: number | null = null, least = SNAP / now.current.zoom;
        for (const edge of edges(at, size)) for (const one of to) if (Math.abs(one - edge) < least) [best, line, least] = [one - edge, one, Math.abs(one - edge)];
        return { by: best, line };
      };
      const put = (dx: number, dy: number) => now.current.onAssign(subjects.flatMap((one) => one.write(shifted(document!, one.node, dx, dy))));
      return {
        step: (dx: number, dy: number, event: PointerEvent) => {
          if (event.shiftKey) [dx, dy] = Math.abs(dx) > Math.abs(dy) ? [dx, 0] : [0, dy];
          const none = { by: 0, line: null }, x = event.altKey || !dx ? none : snap(whole.x + dx, whole.width, stops.x), y = event.altKey || !dy ? none : snap(whole.y + dy, whole.height, stops.y);
          put(dx + x.by, dy + y.by);
          setGesture({ kind: "move", lines: [
            ...(x.line === null ? [] : [{ x1: x.line, x2: x.line, y1: around.y, y2: around.y + around.height }]), ...(y.line === null ? [] : [{ y1: y.line, y2: y.line, x1: around.x, x2: around.x + around.width }]),
          ] });
        },
        done: () => {},
        back: () => now.current.onAssign(subjects.flatMap((one) => one.write({ place: one.node.place ?? null }))),
      };
    };

    const ordering = (ids: string[], subjects: Subject[], parent: UiNode, over: (event: PointerEvent) => UiNode) => {
      const rects = ids.map((id) => rect(id)!), item = subjects[0].place.kind === "item";
      let to: { parent: string; index: number; at?: [number, number] } | null = null;
      /** The gap between the children of a box that is nearest to a point. */
      const gapIn = (box: UiNode, point: [number, number]) => {
        const children = (box.children ?? []).filter((child) => !ids.includes(child.id)), across = box.layout === "column";
        const seen = children.flatMap((child, i) => { const at = rect(child.id); return at ? [{ at, i }] : []; });
        const around = rect(box.id)!;
        if (!seen.length) return { index: 0, line: across ? { x1: around.x, x2: around.x + around.width, y1: around.y + 1, y2: around.y + 1 } : { x1: around.x + 1, x2: around.x + 1, y1: around.y, y2: around.y + around.height } };
        const far = ({ at }: (typeof seen)[number]) => Math.hypot(Math.max(at.x - point[0], 0, point[0] - at.x - at.width), Math.max(at.y - point[1], 0, point[1] - at.y - at.height));
        const { at, i } = seen.reduce((best, one) => (far(one) < far(best) ? one : best)), after = across ? point[1] > middle(at)[1] : point[0] > middle(at)[0];
        const edge = across ? at.y + (after ? at.height + 2 : -2) : at.x + (after ? at.width + 2 : -2);
        return { index: i + (after ? 1 : 0), line: across ? { x1: at.x, x2: at.x + at.width, y1: edge, y2: edge } : { x1: edge, x2: edge, y1: at.y, y2: at.y + at.height } };
      };
      return {
        step: (dx: number, dy: number, event: PointerEvent) => {
          const frame = stageRef.current!.querySelector(`[data-artboard="${board.id}"]`)!.getBoundingClientRect(), { zoom } = now.current;
          const point: [number, number] = [(event.clientX - frame.left) / zoom, (event.clientY - frame.top) / zoom];
          const box = over(event), free = box.layout === "stack", { index, line } = gapIn(box, point), around = rect(box.id)!;
          to = { parent: box.id, index: free ? (box.children ?? []).length : index, ...(free ? { at: [Math.round(rects[0].x + dx - around.x), Math.round(rects[0].y + dy - around.y)] } : {}) };
          setGesture({ kind: "order", lines: free ? [] : [line], ghosts: rects.map((one) => ({ ...one, x: one.x + dx, y: one.y + dy })), into: around });
        },
        done: () => {
          if (!to) return;
          if (item) {
            const list = subjectOf(board, parent.id)!, from = Number(ids[0].split("/").at(-1)), order = list.node.items!.map((_, i) => i).filter((i) => i !== from);
            order.splice(to.index, 0, from);
            if (to.index !== from) now.current.onItems(list, order, to.index);
            return;
          }
          const into = subjectOf(board, to.parent)!;
          now.current.onOperations([...carried(subjects, into, rect), ...moved(subjects[0], subjects.map((one) => one.own!), into.own!, to.index, to.at)]);
        },
        back: () => {},
      };
    };

    follow(e, (dx, dy, event) => {
      if (drag === undefined) drag = begin();
      drag?.step(dx, dy, event);
    }, (was) => was && drag?.done(), () => drag?.back());
  };

  /** Resizes from an edge or corner: `x` and `y` are -1 for the edge at the beginning, 1 for that at the end, 0 for none. */
  const onHandle = (e: ReactPointerEvent, board: UiArtboard, id: string, x: number, y: number) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    dragged.current = false;
    const subject = now.current.subjectOf(board, id)!, start = rectOf(now.current.stageRef.current, board.id, id)!, { node } = subject;
    const { place } = node, both = (way?: string) => (subject.place.parent?.node.layout === "stack" && way === "center" ? 2 : 1);
    follow(e, (dx, dy, event) => {
      let width = Math.max(1, start.width + dx * x * both(place?.x)), height = Math.max(1, start.height + dy * y * both(place?.y));
      if (event.shiftKey && x && y) {
        const by = Math.max(width / start.width, height / start.height);
        [width, height] = [start.width * by, start.height * by];
      }
      now.current.onAssign(subject.write({
        ...(x ? { width: Math.round(width) } : {}), ...(y ? { height: Math.round(height) } : {}),
        // A text that is given a width is meant to stay within it.
        ...(x && node.type === "text" && !node.wrap && !node.overflow ? { wrap: true } : {}),
      }));
      setGesture({ kind: "size", lines: [] });
    }, () => {}, () => now.current.onAssign(subject.write({ width: node.width ?? null, height: node.height ?? null, ...(node.type === "text" ? { wrap: node.wrap ?? null } : {}) })));
  };

  return { gesture, onPointerDown, onHandle, dragged };
}

/** Nodes in front of the child that has `index` when they are not counted. */
export function moved(one: Subject, own: string[], parent: string, index: number, at?: [number, number]): UiOperation[] {
  const home = one.home, box = findNode(home.root, parent)!, next = (box.children ?? []).filter((child) => !own.includes(child.id))[index]?.id;
  let order = (box.children ?? []).map((child) => child.id);
  const moves = own.flatMap((id, i) => {
    order = order.filter((other) => other !== id);
    const to = next ? order.indexOf(next) : order.length;
    order.splice(to, 0, id);
    const { place } = findNode(home.root, id)!, kept = placeIn(box.layout, place);
    return [
      ...(JSON.stringify(kept) === JSON.stringify(place) ? [] : [{ on: "node", op: "set", ...homeOf(home), id, fields: { place: kept ?? null } }]),
      { on: "node", op: "move", ...homeOf(home), id, parent, index: to },
      ...(at ? [{ on: "node", op: "set", ...homeOf(home), id, fields: { place: { dx: at[0] + i * 24, dy: at[1] + i * 24 } } }] : []),
    ];
  });
  return box.layout ? moves : [{ on: "node", op: "set", ...homeOf(home), id: parent, fields: { layout: "column" } }, ...moves];
}

/** Moves with the arrow keys: some px where children lie freely, one place where they follow each other. */
export function nudged(document: UiDocument, subjects: Subject[], key: string, far: boolean): { assign?: UiOperation[]; operations?: UiOperation[]; items?: { list: string; order: number[]; open: number } } | null {
  const [one] = subjects, parent = one?.place.parent;
  if (!parent || subjects.some((other) => other.place.parent !== parent)) return null;
  const { layout } = parent.node, by = key === "ArrowLeft" || key === "ArrowUp" ? -1 : 1, along = key === "ArrowLeft" || key === "ArrowRight";
  if (layout === "stack" && subjects.every((other) => other.own && other.own !== other.home.root.id)) {
    const px = by * (far ? 10 : 1);
    return { assign: subjects.flatMap((other) => other.write(shifted(document, other.node, along ? px : 0, along ? 0 : px))) };
  }
  if (subjects.length > 1 || !layout || layout === "stack") return null;
  const step = layout === "grid" && !along ? by * parent.node.columns! : along === (layout !== "column") ? by : 0;
  const count = parent.node.children!.length, from = parent.node.children!.findIndex((child) => child.id === one.id), to = from + step;
  if (!step || to < 0 || to >= count) return null;
  if (one.place.kind === "item") {
    const order = Array.from({ length: count }, (_, i) => i).filter((i) => i !== from);
    order.splice(to, 0, from);
    return { items: { list: parent.id, order, open: to } };
  }
  if (!one.own || one.own === one.home.root.id) return null;
  return { operations: moved(one, [one.own], parentOf(one.home.root, one.own)!.id, to) };
}
