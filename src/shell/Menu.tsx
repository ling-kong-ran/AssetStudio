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
  const [pos, setPos] = useState<{ top: number; left?: number; right?: number } | null>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  const id = useId();

  useLayoutEffect(() => {
    if (!open || !trigger.current) return;
    const r = trigger.current.getBoundingClientRect();
    setPos(align === "end" ? { top: r.bottom + 6, right: Math.max(6, window.innerWidth - r.right) } : { top: r.bottom + 6, left: r.left });
  }, [open, align]);

  useEffect(() => {
    if (!open) return;
    const first = menu.current?.querySelector<HTMLButtonElement>("button:not(:disabled)");
    first?.focus();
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
    const close = () => setOpen(false);
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("resize", close);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  const move = (e: React.KeyboardEvent) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = [...(menu.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [])];
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = items[(at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length];
    next?.focus();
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
      {open && pos && (
        <div ref={menu} id={id} className="menu is-pop" role="menu" aria-label={label} style={pos} onKeyDown={move}>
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
