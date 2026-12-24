import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";

/**
 * A small panel at the control that opened it: below it, or above where there is no room below. It has the focus while it
 * is open and gives it back. Closes on Escape and on a press outside; presses on `keep` (a selector: the controls that
 * toggle it) are left to those controls.
 */
export function Popover({ anchor, onClose, children, label, wide, keep }: { anchor: DOMRect; onClose: () => void; children: ReactNode; label: string; wide?: boolean; keep: string }) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState({ left: anchor.left, top: anchor.bottom + 6 });
  useLayoutEffect(() => {
    const w = ref.current?.offsetWidth ?? 288;
    const h = ref.current?.offsetHeight ?? 0;
    const left = wide ? anchor.right - w : anchor.left;
    const below = anchor.bottom + 6;
    setPos({
      left: Math.max(8, Math.min(left, window.innerWidth - w - 8)),
      top: below + h + 8 <= window.innerHeight ? below : Math.max(8, anchor.top - h - 6),
    });
  }, [anchor, wide]);
  // Layout effects are undone while the panel is still in the page and may hold the focus.
  useLayoutEffect(() => {
    const panel = ref.current!, opener = document.activeElement as HTMLElement | null;
    (panel.querySelector<HTMLElement>("button, select, input") ?? panel).focus();
    return () => { if (panel.contains(document.activeElement)) opener?.focus(); };
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); onClose(); } };
    const down = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node) && !(e.target as HTMLElement).closest?.(keep)) onClose(); };
    window.addEventListener("keydown", key, true);
    document.addEventListener("mousedown", down);
    return () => { window.removeEventListener("keydown", key, true); document.removeEventListener("mousedown", down); };
  }, [onClose, keep]);
  return createPortal(<div className="dr"><div ref={ref} className="wf-pop" role="dialog" tabIndex={-1} aria-label={label} style={pos}>{children}</div></div>, document.body);
}
