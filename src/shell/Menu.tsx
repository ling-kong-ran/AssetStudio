import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { Check } from "lucide-react";

export type MenuEntry =
  | { type: "separator" }
  | { type: "label"; label: string }
  | {
      type?: "item";
      label: string;
      icon?: ReactNode;
      meta?: ReactNode;
      checked?: boolean;
      disabled?: boolean;
      danger?: boolean;
      lang?: string;
      onSelect: () => void;
    };

/**
 * A trigger with a popover `.menu` (Darkroom). Must be rendered inside a `.dr` element. The menu is fixed-positioned
 * under the trigger, closes on outside click, Escape, or after a choice, and moves focus with the arrow keys.
 */
export function MenuButton({
  className,
  label,
  title,
  children,
  entries,
  align = "end",
  pressed,
  onOpen,
}: {
  className: string;
  label: string;
  title?: string;
  children: ReactNode;
  entries: MenuEntry[];
  align?: "start" | "end";
  pressed?: boolean;
  /** Called as the menu opens. */
  onOpen?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const id = useId();

  useLayoutEffect(() => {
    const button = trigger.current, list = menu.current;
    if (!open || !button || !list) return;
    // A label, translated status or newly arrived run can change the menu after it opens.
    // Measure the popup itself, including its padding, before choosing an edge.
    const place = () => {
      const gap = 6, { clientWidth: width, clientHeight: height } = document.documentElement;
      const r = button.getBoundingClientRect();
      const below = height - r.bottom - gap * 2, above = r.top - gap * 2;
      const up = above > below && list.scrollHeight > below;
      list.style.setProperty("--menu-room", Math.max(0, up ? above : below) + "px");
      const box = list.getBoundingClientRect();
      const wanted = align === "end" ? r.right - box.width : r.left;
      list.style.left = Math.max(gap, Math.min(wanted, width - box.width - gap)) + "px";
      list.style.top = Math.max(gap, up ? r.top - gap - box.height : r.bottom + gap) + "px";
    };
    place();
    const observer = new ResizeObserver(place);
    observer.observe(list);
    observer.observe(button);
    window.addEventListener("resize", place);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", place);
    };
  }, [open, align]);

  useEffect(() => {
    if (!open) return;
    const first = menu.current?.querySelector<HTMLButtonElement>("button:not(:disabled)");
    first?.focus({ preventScroll: true });
    const onDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!menu.current?.contains(target) && !trigger.current?.contains(target)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.stopPropagation(); // it closes the menu, and does nothing to what lies below it
        setOpen(false);
        trigger.current?.focus();
      }
    };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
    };
  }, [open]);

  const move = (e: React.KeyboardEvent) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    if (e.target instanceof HTMLElement && (e.target.isContentEditable || e.target.closest("input,textarea,select"))) return;
    const items = [...(menu.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [])];
    if (!items.length) return;
    e.preventDefault();
    e.stopPropagation();
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const down = e.key === "ArrowDown";
    const index = e.key === "Home" ? 0 : e.key === "End" ? items.length - 1
      : at < 0 ? (down ? 0 : items.length - 1)
      : (at + (down ? 1 : -1) + items.length) % items.length;
    const next = items[index];
    next.focus({ preventScroll: true });
    if (menu.current && (e.key === "Home" || e.key === "End")) {
      menu.current.scrollTop = e.key === "Home" ? 0 : menu.current.scrollHeight;
    }
    next.scrollIntoView({ block: "nearest", inline: "nearest" });
  };

  return (
    <>
      <button
        ref={trigger}
        type="button"
        className={className + (open || pressed ? " is-on" : "")}
        aria-label={label}
        title={title}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => {
          if (!open) onOpen?.();
          setOpen(!open);
        }}
      >
        {children}
      </button>
      {open && (
        <div ref={menu} id={id} className="menu is-pop" role="menu" aria-label={label} onKeyDown={move}>
          {entries.map((entry, i) => {
            if (entry.type === "separator") return <div key={i} className="menu-sep" role="separator" />;
            if (entry.type === "label") return <div key={i} className="menu-label">{entry.label}</div>;
            return (
              <button
                key={i}
                type="button"
                role={entry.checked === undefined ? "menuitem" : "menuitemradio"}
                aria-checked={entry.checked}
                lang={entry.lang}
                className={"menu-item" + (entry.danger ? " is-danger" : "")}
                disabled={entry.disabled}
                onClick={() => {
                  setOpen(false);
                  entry.onSelect();
                }}
              >
                {entry.icon}
                <span>{entry.label}</span>
                {entry.meta && <span className="meta">{entry.meta}</span>}
                {entry.checked && <Check className="i sm check" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
      )}
    </>
  );
}
