import { useLayoutEffect, useMemo, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent, type RefObject } from "react";
import { useT } from "../i18n";
import type { Rect } from "./edits";
import { linksOf, usable, type Link } from "./focus";
import { placeLabel } from "./labels";
import type { UiFinding } from "./model";
import type { Places } from "./places";
import { rectOf, type Gesture } from "./useCanvasEdit";

export interface OverlayProps {
  board: string;
  places: Places;
  zoom: number;
  stageRef: RefObject<HTMLElement | null>;
  selected: string[];
  hovered: string | null;
  opened: string | null;
  /** Edges of the selected thing that can be dragged, null for one that cannot be resized. */
  handles: { x: -1 | 1; y: -1 | 1 } | null;
  gesture: Gesture | null;
  /** Shows where keyboard and pad go. */
  focus: { start?: string } | null;
  /** A control is about to be clicked. */
  picking: boolean;
  /** Left, top, right, bottom that a screen may cover. */
  safe?: number[];
  findings: UiFinding[];
  onHandle: (e: ReactPointerEvent, x: number, y: number) => void;
  onFinding: (finding: UiFinding, node: string) => void;
}

/** Shorter than this on the screen, the handles stand outside, so that the thing itself can still be pressed. */
const ROOMY = 40;
const EDGES: Record<string, string> = { "1 0": "e", "-1 0": "w", "0 1": "s", "0 -1": "n", "1 1": "se", "-1 -1": "nw", "1 -1": "ne", "-1 1": "sw" };
const near = (from: Rect, to: Rect) => {
  const [x, y] = [from.x + from.width / 2, from.y + from.height / 2];
  return [Math.max(to.x, Math.min(to.x + to.width, x)), Math.max(to.y, Math.min(to.y + to.height, y))];
};
const EXITS: Record<Link["way"], (rect: Rect) => [number, number]> = {
  up: (r) => [r.x + r.width / 2, r.y], down: (r) => [r.x + r.width / 2, r.y + r.height], left: (r) => [r.x, r.y + r.height / 2], right: (r) => [r.x + r.width, r.y + r.height / 2],
  next: (r) => [r.x + r.width, r.y + r.height],
};

/** A handle that is pressed without being dragged only lies in the way: what is under it was meant. */
const through = (e: ReactMouseEvent) => {
  e.stopPropagation();
  e.preventDefault();
  window.document.elementsFromPoint(e.clientX, e.clientY).find((one) => !one.closest(".uiv-over"))?.dispatchEvent(new MouseEvent(e.type, e.nativeEvent));
};

/** Everything the workshop shows over an artboard. It is drawn beside it, so that nothing the artboard cuts off is cut here. */
export default function CanvasOverlay({ board, places, zoom, stageRef, selected, hovered, opened, handles, gesture, focus, picking, safe, findings, onHandle, onFinding }: OverlayProps) {
  const t = useT();
  const controls = useMemo(() => (focus || picking ? usable(places).map((place) => place.id) : []), [places, focus, picking]);
  const marked = useMemo(() => {
    const out = new Map<string, UiFinding[]>();
    for (const finding of findings) for (const id of finding.nodes.slice(0, 1)) out.set(id, [...(out.get(id) ?? []), finding]);
    return out;
  }, [findings]);
  const wanted = [...new Set([...selected, ...(hovered ? [hovered] : []), ...(opened ? [opened] : []), ...controls, ...marked.keys()])];

  // Measured after everything was laid out, and again when a picture arrives.
  const [rects, setRects] = useState<Record<string, Rect>>({});
  const [loaded, setLoaded] = useState(0);
  useLayoutEffect(() => {
    const next = Object.fromEntries(wanted.flatMap((id) => { const rect = rectOf(stageRef.current, board, id); return rect ? [[id, rect]] : []; }));
    setRects((cur) => (JSON.stringify(cur) === JSON.stringify(next) ? cur : next));
  });
  useLayoutEffect(() => {
    const stage = stageRef.current, again = () => setLoaded((n) => n + 1);
    stage?.addEventListener("load", again, true);
    stage?.addEventListener("scroll", again, true);
    return () => { stage?.removeEventListener("load", again, true); stage?.removeEventListener("scroll", again, true); };
  }, [stageRef, loaded]);

  const px = 1 / zoom;
  const at = (rect: Rect, turn?: number) => ({ left: rect.x, top: rect.y, width: rect.width, height: rect.height, rotate: turn ? `${turn}deg` : undefined });
  const one = selected.length === 1 ? rects[selected[0]] : undefined, turn = one && places.get(selected[0])?.node.turn;
  const small = !!one && Math.min(one.width, one.height) * zoom < ROOMY;
  const reach = new Map(controls.flatMap((id) => (rects[id] ? [[id, rects[id]] as const] : [])));
  const held = controls.find((id) => selected.some((name) => name === id || name.startsWith(`${id}/`)));
  const links = !focus ? [] : controls.flatMap((id) => linksOf(places, reach, id).filter((link) => link.own || id === held).map((link) => ({ ...link, from: id })));
  const start = focus && (focus.start && reach.has(focus.start) ? focus.start : [...reach.keys()][0]);
  return (
    <div className="uiv-over" data-over={board} style={{ ["--px" as string]: `${px}px` }}>
      {safe && <span className="uiv-over-safe" style={{ inset: `${safe[1]}px ${safe[2]}px ${safe[3]}px ${safe[0]}px` }} />}
      {opened && rects[opened] && <span className="uiv-over-dim"><span style={at(rects[opened])} /></span>}
      {hovered && !gesture && rects[hovered] && !selected.includes(hovered) && (
        <span className={"uiv-over-hover" + (picking ? " is-picking" : "")} style={at(rects[hovered], places.get(hovered)?.node.turn)}><em>{places.get(hovered) && placeLabel(places.get(hovered)!)}</em></span>
      )}
      {picking && controls.map((id) => rects[id] && <span key={id} className="uiv-over-pick" style={at(rects[id])} />)}
      {gesture?.kind !== "order" && selected.map((id) => rects[id] && <span key={id} className="uiv-over-box" data-selected={id} style={at(rects[id], places.get(id)?.node.turn)} />)}
      {gesture?.kind === "order" && <><span className="uiv-over-into" style={at(gesture.into)} />{gesture.ghosts.map((ghost, i) => <span key={i} className="uiv-over-ghost" style={at(ghost)} />)}</>}
      {one && gesture?.kind !== "order" && (
        <span className={"uiv-over-box is-quiet" + (small ? " is-small" : "")} style={at(one, turn)}>
          <em className="num">{Math.round(one.width)} × {Math.round(one.height)}</em>
          {handles && !turn && [[handles.x, 0], [0, handles.y], [handles.x, handles.y]].map(([x, y]) => (
            <i key={`${x} ${y}`} className="uiv-over-handle" data-edge={EDGES[`${x} ${y}`]} aria-hidden="true" onPointerDown={(e) => onHandle(e, x, y)}
              onClick={through} onDoubleClick={through} onContextMenu={through} />
          ))}
        </span>
      )}
      <svg className="uiv-over-lines" aria-hidden="true">
        <defs><marker id={`uiv-tip-${board}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0L8 4L0 8Z" /></marker></defs>
        {gesture?.lines.map((line, i) => <line key={i} className={gesture.kind === "order" ? "is-gap" : "is-guide"} strokeWidth={(gesture.kind === "order" ? 3 : 1) * px} {...line} />)}
        {links.map(({ from, way, to, own }) => {
          const [x, y] = EXITS[way](reach.get(from)!), [x2, y2] = near(reach.get(from)!, reach.get(to)!);
          return <path key={`${from} ${way}`} data-link={`${from} ${way} ${to}`} className={own ? "is-own" : "is-found"} strokeWidth={(own ? 2 : 1.5) * px} strokeDasharray={own ? undefined : `${5 * px} ${4 * px}`}
            d={`M${x} ${y}L${x2} ${y2}`} markerEnd={`url(#uiv-tip-${board})`} />;
        })}
      </svg>
      {start && rects[start] && <span className="uiv-over-tag is-start" style={{ left: rects[start].x, top: rects[start].y }}>{t("起点")}</span>}
      {[...marked].map(([id, found]) => rects[id] && (
        <button key={id} type="button" className={"uiv-over-mark" + (found.some((row) => row.level === "failed") ? " is-bad" : "")} style={{ left: rects[id].x + rects[id].width, top: rects[id].y }}
          title={found.map((row) => row.message).join("\n")} aria-label={found.map((row) => row.message).join(t("；"))}
          onClick={(e) => { e.stopPropagation(); onFinding(found[0], id); }}>{found.length > 1 ? found.length : "!"}</button>
      ))}
    </div>
  );
}
