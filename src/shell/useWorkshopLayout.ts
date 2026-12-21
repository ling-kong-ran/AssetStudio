import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { useRailCollapsed } from "./Rail";

const GUTTER = 6;
const RAIL_W = 68;
const RAIL_W_COLLAPSED = 44;

/**
 * Column plan of a workshop (SPEC §3 regions, §7 collapse priority) measured from the workshop's root:
 * 1. the rail collapses to 44; 2. the drawer closes while the window shrinks; 3. the inspector becomes a 44 px
 * strip of section icons. The stage keeps at least `stageMin` px. Same rules as the model workshop.
 */
export function useWorkshopLayout({
  drawerOpen,
  drawerW = 296,
  inspW = 300,
  stageMin = 480,
  closeDrawer,
}: {
  drawerOpen: boolean;
  drawerW?: number;
  inspW?: number;
  stageMin?: number;
  closeDrawer: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ w: 1440, h: 800 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setSize({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const [railPref, setRailPref] = useRailCollapsed();
  const [inspForced, setInspForced] = useState(false);
  const stageWidth = (rail: number, drawer: boolean, insp: number) =>
    size.w - 2 * GUTTER - rail - GUTTER - (drawer ? drawerW + GUTTER : 0) - (insp ? insp + GUTTER : 0);
  const railForced = stageWidth(RAIL_W, drawerOpen, inspW) < stageMin;
  const railCollapsed = railPref || railForced;
  const railW = railCollapsed ? RAIL_W_COLLAPSED : RAIL_W;
  const inspStrip = !inspForced && stageWidth(railW, drawerOpen, inspW) < stageMin;

  const lastWidth = useRef(size.w);
  const close = useRef(closeDrawer);
  close.current = closeDrawer;
  useEffect(() => {
    const shrinking = size.w < lastWidth.current;
    lastWidth.current = size.w;
    if (shrinking && drawerOpen && stageWidth(RAIL_W_COLLAPSED, true, inspW) < stageMin) close.current();
    // A user who expanded the strip gets it back when the window has no room for it.
    if (inspForced && stageWidth(railW, drawerOpen, inspW) < stageMin - 120) setInspForced(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size.w]);

  return {
    ref,
    size,
    railW,
    railCollapsed,
    /** The window forced the rail closed; its toggle is then disabled. */
    railForced: railForced && !railPref,
    setRailPref,
    inspStrip,
    /** The inspector was opened from its strip and may be closed back to it. */
    inspForced,
    expandInspector: () => {
      setInspForced(true);
      close.current();
    },
    collapseInspector: () => setInspForced(false),
  };
}
