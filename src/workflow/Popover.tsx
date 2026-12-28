import { createContext, useContext, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

/** The open panels, the innermost last: one can be opened from within another. */
const opened: HTMLElement[] = [];

/** Opening a panel from a modal keeps that panel in the modal's own stacking context. */
export const PopoverHost = createContext<HTMLElement | null>(null);

/**
 * A small panel at the control that opened it: below it, or above where there is no room below. It has the focus while it
 * is open and gives it back. Closes on Escape and on a press outside; presses on `keep` (a selector: the controls that
 * toggle it) are left to those controls. A press inside a panel that was opened from this one is no press outside, and Escape
 * closes the innermost.
 */
export function Popover({ anchor, onClose, children, label, wide, keep }: { anchor: DOMRect; onClose: () => void; children: ReactNode; label: string; wide?: boolean; keep: string }) {
  const host = useContext(PopoverHost);
  const ref = useRef<HTMLDivElement>(null);
  const inside = useRef(false);
  const [pos, setPos] = useState({ left: anchor.left, top: anchor.bottom + 6 });
  // Placed again when what stands in it changes its size: a question opens in it, or an answer of the daemon arrives.
  useLayoutEffect(() => {
    const panel = ref.current!;
    const place = () => {
      const w = panel.offsetWidth, h = panel.offsetHeight;
      const left = wide ? anchor.right - w : anchor.left;
      const below = anchor.bottom + 6;
      setPos({
        left: Math.max(8, Math.min(left, window.innerWidth - w - 8)),
        top: below + h + 8 <= window.innerHeight ? below : Math.max(8, anchor.top - h - 6),
      });
    };
    place();
    const sized = new ResizeObserver(place);
    sized.observe(panel);
    return () => sized.disconnect();
  }, [anchor, wide]);
  // Layout effects are undone while the panel is still in the page and may hold the focus.
  useLayoutEffect(() => {
    const panel = ref.current!, opener = document.activeElement as HTMLElement | null;
    (panel.querySelector<HTMLElement>("button, select, input") ?? panel).focus();
    opened.push(panel);
    return () => { opened.splice(opened.indexOf(panel), 1); if (panel.contains(document.activeElement)) opener?.focus(); };
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || opened[opened.length - 1] !== ref.current) return;
      // One press closes one panel: the outer one listens on the window, too, and may be the innermost by the time it is asked.
      e.stopImmediatePropagation();
      onClose();
    };
    const down = (e: MouseEvent) => {
      const own = inside.current;
      inside.current = false;
      if (!own && !(e.target as HTMLElement).closest?.(keep)) onClose();
    };
    window.addEventListener("keydown", key, true);
    document.addEventListener("mousedown", down);
    return () => { window.removeEventListener("keydown", key, true); document.removeEventListener("mousedown", down); };
  }, [onClose, keep]);
  const panel = <div ref={ref} className="wf-pop" role="dialog" tabIndex={-1} aria-label={label} style={pos} onMouseDownCapture={() => { inside.current = true; }}>{children}</div>;
  return host ? createPortal(panel, host) : createPortal(<div className="dr">{panel}</div>, document.body);
}
