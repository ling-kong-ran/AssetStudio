import { createContext, useContext, useLayoutEffect, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";

export type StatusSlots = { selection: HTMLElement | null; counts: HTMLElement | null };

/** Provided by the app around the workshops; filled by <StatusLine> once it has mounted. */
export const StatusSlotContext = createContext<StatusSlots>({ selection: null, counts: null });

/**
 * Status line (SPEC §3): connection dot and text, then the current selection; counts on the right, all 11 px
 * --text-3. A workshop fills the selection and counts slots with <StatusSlot>, which portals into the line, so the
 * app does not re-render when the selection changes. `fallback` shows in the counts place while no workshop fills it.
 */
export function StatusLine({
  state,
  text,
  fallback,
  activity,
  onSlots,
}: {
  state: "ok" | "checking" | "down";
  text: string;
  fallback?: ReactNode;
  activity?: ReactNode;
  onSlots: (slots: StatusSlots) => void;
}) {
  const selection = useRef<HTMLSpanElement>(null);
  const counts = useRef<HTMLSpanElement>(null);
  const report = useRef(onSlots);
  report.current = onSlots;
  useLayoutEffect(() => {
    report.current({ selection: selection.current, counts: counts.current });
    return () => report.current({ selection: null, counts: null });
  }, []);
  return (
    <div className="dr shell-status">
    <footer className="statusline">
      <span className="item" role="status">
        <span className={"dot " + (state === "ok" ? "ok" : state === "down" ? "bad" : "")} />
        <span className={state === "down" ? "shell-status-error" : undefined}>{text}</span>
      </span>
      <span ref={selection} className="item shell-slot" />
      <span className="spacer" />
      {activity}
      <span ref={counts} className="item shell-slot shell-slot-counts" />
      {fallback && <span className="item shell-slot-fallback">{fallback}</span>}
    </footer>
    </div>
  );
}

/** Render children into the status line's selection or counts slot. */
export function StatusSlot({ slot, children }: { slot: keyof StatusSlots; children: ReactNode }) {
  const target = useContext(StatusSlotContext)[slot];
  return target ? createPortal(children, target) : null;
}
