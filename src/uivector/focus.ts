import type { Rect } from "./edits";
import type { Place, Places } from "./places";

/** Where keyboard and pad go, by the rule of core_daemon/ui_design/measure.py, which the engines are given as well. */
export const DIRECTIONS = ["up", "down", "left", "right"] as const;
type Direction = (typeof DIRECTIONS)[number];
export interface Link { way: Direction | "next"; to: string; own: boolean }
const SLACK = 0.5;

const shown = (place: Place): boolean => !place.node.hidden && (!place.parent || shown(place.parent));
export const isControl = (place: Place) => place.node.type === "control" && place.node.role !== "progress";
/** Controls a person can use now, in the order of the tree. */
export const usable = (places: Places): Place[] => [...places.values()].filter((place) => isControl(place) && !place.node.disabled && shown(place));

/** The control ahead of this one that is near, and rather straight ahead than aside. */
function nearest(rects: Map<string, Rect>, at: string, way: Direction): string | undefined {
  const across = way === "up" || way === "down", sign = way === "right" || way === "down" ? 1 : -1;
  const middle = (rect: Rect) => (across ? [rect.y + rect.height / 2, rect.x + rect.width / 2] : [rect.x + rect.width / 2, rect.y + rect.height / 2]);
  const here = middle(rects.get(at)!);
  let best: string | undefined, least = Infinity;
  for (const [id, rect] of rects) {
    const there = middle(rect), ahead = (there[0] - here[0]) * sign, far = ahead + 2 * Math.abs(there[1] - here[1]);
    if (id !== at && ahead > SLACK && far < least) [best, least] = [id, far];
  }
  return best;
}

/** Where the focus goes from a control that names no target; undefined where there is nothing. */
export function foundFrom(rects: Map<string, Rect>, id: string): Record<string, string | undefined> {
  const order = [...rects.keys()];
  if (!rects.has(id)) return {};
  return { next: order[(order.indexOf(id) + 1) % order.length], ...Object.fromEntries(DIRECTIONS.map((way) => [way, nearest(rects, id, way)])) };
}

export function linksOf(places: Places, rects: Map<string, Rect>, id: string): Link[] {
  const found = foundFrom(rects, id), aims = places.get(id)?.node.focus ?? {};
  if (!rects.has(id)) return [];
  return Object.entries({ ...found, ...aims }).flatMap(([way, to]) => (to && rects.has(to) && to !== id ? [{ way: way as Link["way"], to, own: way in aims }] : []));
}
