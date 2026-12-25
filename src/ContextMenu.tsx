import { useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from "react";
import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";
import { Check, ChevronRight } from "lucide-react";

export type ContextMenuEntry =
  | { type: "divider" }
  | { type: "header"; label: string }
  | {
      type: "submenu";
      label: string;
      icon?: ReactNode;
      disabled?: boolean;
      items: ContextMenuEntry[];
    }
  | {
      type?: "item";
      label: string;
      icon?: ReactNode;
      shortcut?: string;
      checked?: boolean;
      danger?: boolean;
      disabled?: boolean;
      onClick: () => void;
    };

interface ContextMenuState {
  x: number;
  y: number;
  items: ContextMenuEntry[];
}

let currentMenu: ContextMenuState | null = null;
const menuListeners = new Set<() => void>();

function emitMenu() {
  for (const fn of menuListeners) fn();
}

export function openContextMenu(
  e: ReactMouseEvent | MouseEvent,
  items: ContextMenuEntry[],
) {
  e.preventDefault();
  e.stopPropagation();
  const valid = items.filter((entry, idx, arr) => {
    if (entry.type === "divider") {
      if (idx === 0 || idx === arr.length - 1) return false;
      if (arr[idx - 1]?.type === "divider") return false;
    }
    return true;
  });
  if (!valid.length) return;
  currentMenu = { x: e.clientX, y: e.clientY, items: valid };
  emitMenu();
}

export function closeContextMenu() {
  if (currentMenu !== null) {
    currentMenu = null;
    emitMenu();
  }
}

function useContextMenuState(): ContextMenuState | null {
  return useSyncExternalStore(
    (cb) => {
      menuListeners.add(cb);
      return () => {
        menuListeners.delete(cb);
      };
    },
    () => currentMenu,
    () => null,
  );
}

function MenuItemsList({
  items,
  onSubmenuOpen,
  openSubIdx,
  subRef,
}: {
  items: ContextMenuEntry[];
  onSubmenuOpen?: (idx: number | null, anchor: HTMLElement | null) => void;
  openSubIdx?: number | null;
  subRef?: React.RefObject<HTMLDivElement | null>;
}) {
  return (
    <>
      {items.map((entry, idx) => {
        if (entry.type === "divider") {
          return <div key={`div-${idx}`} className="as-ctx-divider" role="separator" />;
        }
        if (entry.type === "header") {
          return (
            <div key={`hdr-${idx}`} className="as-ctx-header">
              {entry.label}
            </div>
          );
        }
        if (entry.type === "submenu") {
          const isOpen = openSubIdx === idx;
          return (
            <div
              key={`sub-${idx}-${entry.label}`}
              className={`as-ctx-sub-wrap${isOpen ? " is-open" : ""}`}
              onMouseEnter={(e) => {
                if (!entry.disabled) onSubmenuOpen?.(idx, e.currentTarget);
              }}
            >
              <button
                type="button"
                role="menuitem"
                aria-haspopup="menu"
                aria-expanded={isOpen}
                className="as-ctx-item"
                disabled={entry.disabled}
                onClick={(e) => {
                  e.stopPropagation();
                  if (!entry.disabled) onSubmenuOpen?.(idx, e.currentTarget.parentElement);
                }}
              >
                <span className="as-ctx-ico">{entry.icon ?? null}</span>
                <span className="as-ctx-label">{entry.label}</span>
                <ChevronRight size={13} className="as-ctx-sub-chev" aria-hidden="true" />
              </button>
              {isOpen && subRef && (
                <div ref={subRef} className="as-ctx-menu as-ctx-submenu" role="menu">
                  <MenuItemsList items={entry.items} />
                </div>
              )}
            </div>
          );
        }
        return (
          <button
            key={`item-${idx}-${entry.label}`}
            type="button"
            role="menuitem"
            className={`as-ctx-item${entry.danger ? " is-danger" : ""}`}
            disabled={entry.disabled}
            onMouseEnter={() => onSubmenuOpen?.(null, null)}
            onClick={() => {
              closeContextMenu();
              entry.onClick();
            }}
          >
            <span className="as-ctx-ico">{entry.icon ?? null}</span>
            <span className="as-ctx-label">{entry.label}</span>
            {entry.shortcut && <span className="as-ctx-kbd">{entry.shortcut}</span>}
            {entry.checked && <Check size={13} className="as-ctx-check" aria-hidden="true" />}
          </button>
        );
      })}
    </>
  );
}

export function GlobalContextMenu() {
  const menu = useContextMenuState();
  const ref = useRef<HTMLDivElement | null>(null);
  const subRef = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number }>({ left: 0, top: 0 });
  const [openSubIdx, setOpenSubIdx] = useState<number | null>(null);
  const [subAnchor, setSubAnchor] = useState<HTMLElement | null>(null);

  useEffect(() => {
    setOpenSubIdx(null);
    setSubAnchor(null);
  }, [menu]);

  useLayoutEffect(() => {
    if (!menu) return;
    const el = ref.current;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const rect = el ? el.getBoundingClientRect() : { width: 220, height: 240 };
    const margin = 8;
    const left = Math.max(margin, Math.min(menu.x, vw - rect.width - margin));
    const top = Math.max(margin, Math.min(menu.y, vh - rect.height - margin));
    setPos({ left, top });
  }, [menu]);

  useLayoutEffect(() => {
    const sub = subRef.current;
    if (!sub || !subAnchor) return;
    const rect = subAnchor.getBoundingClientRect();
    const subRect = sub.getBoundingClientRect();
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const margin = 8;
    const flipLeft = rect.right + subRect.width + margin > vw && rect.left - subRect.width - margin >= 0;
    const left = flipLeft ? Math.max(margin, rect.left - subRect.width - 2) : Math.min(vw - subRect.width - margin, rect.right + 2);
    const top = Math.max(margin, Math.min(rect.top - 4, vh - subRect.height - margin));
    sub.style.left = `${left}px`;
    sub.style.top = `${top}px`;
    // The menu's backdrop-filter makes it the containing block of its fixed children, so the coordinates above
    // land shifted by the menu's own position: measure where the submenu ended up and take that shift back out.
    const placed = sub.getBoundingClientRect();
    sub.style.left = `${2 * left - placed.left}px`;
    sub.style.top = `${2 * top - placed.top}px`;
  }, [openSubIdx, subAnchor]);

  useEffect(() => {
    if (!menu) return;
    const onOutsidePointer = (e: Event) => {
      const target = e.target as Node;
      if (ref.current && !ref.current.contains(target) && (!subRef.current || !subRef.current.contains(target))) {
        closeContextMenu();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation(); // it closes the menu, and does nothing to what lies below it
      closeContextMenu();
    };
    const onDismiss = () => closeContextMenu();

    window.addEventListener("pointerdown", onOutsidePointer, true);
    window.addEventListener("mousedown", onOutsidePointer, true);
    window.addEventListener("click", onOutsidePointer, true);
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("wheel", onDismiss, { capture: true, passive: true });
    window.addEventListener("resize", onDismiss);
    window.addEventListener("blur", onDismiss);
    return () => {
      window.removeEventListener("pointerdown", onOutsidePointer, true);
      window.removeEventListener("mousedown", onOutsidePointer, true);
      window.removeEventListener("click", onOutsidePointer, true);
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("wheel", onDismiss, true);
      window.removeEventListener("resize", onDismiss);
      window.removeEventListener("blur", onDismiss);
    };
  }, [menu]);

  if (!menu) return null;

  return (
    <div
      ref={ref}
      className="as-ctx-menu"
      role="menu"
      style={{ left: pos.left, top: pos.top }}
      onContextMenu={(e) => e.preventDefault()}
    >
      <MenuItemsList
        items={menu.items}
        openSubIdx={openSubIdx}
        subRef={subRef}
        onSubmenuOpen={(idx, anchor) => {
          setOpenSubIdx(idx);
          setSubAnchor(anchor);
        }}
      />
    </div>
  );
}
