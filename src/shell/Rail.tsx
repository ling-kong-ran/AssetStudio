import { useCallback, useState, type ReactNode } from "react";
import { PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { useT } from "../i18n";

export interface RailEntry {
  id: string;
  icon: ReactNode;
  label: string;
  /** Longer description for the tooltip; the label is used when absent. */
  tip?: string;
  shortcut?: string;
  active?: boolean;
  /** Small amber mark: something is running behind this item. */
  dot?: boolean;
  /** Draw the rail separator before this item. */
  separated?: boolean;
  /** The item opens a drawer (aria-expanded) rather than running a tool. */
  drawer?: boolean;
  onClick: () => void;
}

const RAIL_KEY = "asset-studio.rail-collapsed";

/** The rail's collapsed state is one user preference shared by every workshop (SPEC §3). */
export function useRailCollapsed(): [boolean, (next: boolean) => void] {
  const [collapsed, setCollapsed] = useState(() => {
    try { return localStorage.getItem(RAIL_KEY) === "1"; } catch { return false; }
  });
  const set = useCallback((next: boolean) => {
    setCollapsed(next);
    try { localStorage.setItem(RAIL_KEY, next ? "1" : "0"); } catch { /* private mode */ }
  }, []);
  return [collapsed, set];
}

/**
 * Workshop tool rail (SPEC §3): icon over a label of at most two lines, 68 px; collapsed to 44 px icons with
 * tooltips. The last item toggles the collapse. `collapsed` may also be forced by the narrow-window rules.
 */
export default function Rail({
  label,
  items,
  collapsed,
  forced,
  onCollapse,
  className = "",
}: {
  label: string;
  items: RailEntry[];
  collapsed: boolean;
  /** Collapsed by the window width; the toggle is then disabled. */
  forced?: boolean;
  onCollapse: (next: boolean) => void;
  className?: string;
}) {
  const t = useT();
  const toggleLabel = collapsed ? t("展开工具栏") : t("收起工具栏");
  return (
    <nav className={"plate rail " + (collapsed ? "is-collapsed " : "") + className} aria-label={label}>
      {items.map((item) => (
        <RailItemView key={item.id} item={item} />
      ))}
      <button
        type="button"
        className="rail-item rail-foot"
        aria-label={toggleLabel}
        disabled={forced}
        onClick={() => onCollapse(!collapsed)}
      >
        {collapsed ? <PanelLeftOpen className="i" /> : <PanelLeftClose className="i" />}
        <span className="tooltip">{forced ? t("窗口较窄，工具栏已自动收起") : toggleLabel}</span>
      </button>
    </nav>
  );
}

function RailItemView({ item }: { item: RailEntry }) {
  return (
    <>
      {item.separated && <span className="rail-sep" aria-hidden="true" />}
      <button
        type="button"
        className={"rail-item" + (item.active ? " is-active" : "") + (item.dot ? " has-dot" : "")}
        aria-label={item.tip ? `${item.label} · ${item.tip}` : item.label}
        aria-expanded={item.drawer ? !!item.active : undefined}
        aria-pressed={item.drawer ? undefined : !!item.active}
        onClick={item.onClick}
      >
        {item.icon}
        <span>{item.label}</span>
        <span className="tooltip" aria-hidden="true">
          {item.tip ?? item.label}
          {item.shortcut && <span className="kbd">{item.shortcut}</span>}
        </span>
      </button>
    </>
  );
}
