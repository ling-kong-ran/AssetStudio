import { useCallback, useMemo, useState } from "react";
import type { UiArtboard, UiDocument } from "./model";
import { pathTo, placesOf, subjectOf, type Home, type Places, type Subject } from "./places";

/** What is selected, by its id on the canvas (places.ts), and how it is shown. What is gone from the document is no
 * longer selected. */
export function useSelection(doc: UiDocument | null) {
  const [boardId, setBoardId] = useState<string | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  /** The instance whose component is edited in place. */
  const [opened, setOpened] = useState<string | null>(null);
  /** The control that is shown in a state. */
  const [state, setState] = useState<{ control: string; state: string } | null>(null);
  /** The item of the selected repeat that is unfolded. */
  const [item, setItem] = useState<number | null>(null);

  const board = useMemo(() => doc?.artboards.find((ab) => ab.id === boardId) ?? doc?.artboards[0] ?? null, [doc, boardId]);
  /** Everything on an artboard, found once for each version of the document. */
  const placed = useMemo(() => {
    const known = new Map<string, Places>();
    return (ab: UiArtboard): Places => {
      if (!known.has(ab.id)) known.set(ab.id, placesOf(doc!, ab));
      return known.get(ab.id)!;
    };
  }, [doc]);
  const places = board ? placed(board) : null;
  const ids = places ? selected.filter((id) => places.has(id)) : [];
  const inside = opened && places?.get(opened)?.component ? opened : null;
  const subjectFor = (ab: UiArtboard, id: string): Subject | null => (doc ? subjectOf(doc, ab, placed(ab), id, ab.id === board?.id ? inside : null) : null);
  const subjects = board ? ids.map((id) => subjectFor(board, id)!) : [];
  const subject = subjects.length === 1 ? subjects[0] : null;

  const select = (ab: UiArtboard, next: string[]) => {
    const here = ab.id === board?.id;
    const under = (outer: string) => here && next.length > 0 && next.every((id) => id === outer || id.startsWith(`${outer}/`));
    setBoardId(ab.id);
    setSelected(next);
    setItem(null);
    setOpened((cur) => (cur && under(cur) ? cur : null));
    setState((cur) => (cur && here && next.length === 1 && pathTo(placed(ab).get(next[0])).some((place) => place.id === cur.control) ? cur : null));
  };
  const clear = useCallback(() => {
    setSelected([]);
    setOpened(null);
    setState(null);
    setItem(null);
  }, []);
  /** Shows an instance so that its component is changed, with something inside of it selected. */
  const open = (ab: UiArtboard, instance: string, id = instance) => {
    select(ab, [id]);
    setOpened(instance);
  };
  const leave = () => {
    setSelected(inside ? [inside] : []);
    setOpened(null);
  };
  /** The id something of an artboard or component has on the canvas now. */
  const seenAs = (home: Home, id: string) => (home.kind === "artboard" ? id : id === home.root.id ? inside! : `${inside}/${id}`);

  return {
    board, setBoardId, placed, places, ids, subjects, subject, isRoot: !!board && subject?.id === board.root.id, inside, state: state && places?.has(state.control) ? state : null, setState, item, setItem,
    subjectFor, select, setSelected, clear, open, leave, seenAs,
  };
}
export type Selection = ReturnType<typeof useSelection>;
