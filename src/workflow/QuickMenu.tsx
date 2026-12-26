import { useEffect, useRef, useState } from "react";
import { Sparkles } from "lucide-react";
import { useT } from "../i18n";

export interface QuickGroup { label: string; items: Array<{ label: string; text: string }> }

/** Ready-made requests beside an input box. Picking one writes it into the box, where it can still be changed. */
export default function QuickMenu({ groups, title, disabled, onPick }: { groups: QuickGroup[]; title?: string; disabled?: boolean; onPick: (text: string) => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const host = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: PointerEvent) => { if (!host.current?.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);
  const filled = groups.filter((g) => g.items.length > 0);
  if (!filled.length) return null;
  const label = title ?? t("快捷修改或新建示例");
  return (
    <div className="wa-composer-quick" ref={host}>
      <button type="button" className={"ibtn" + (open ? " is-active" : "")} title={label} aria-label={label} aria-haspopup="menu" aria-expanded={open}
        disabled={disabled} onClick={() => setOpen((v) => !v)}>
        <Sparkles className="i" />
      </button>
      {open && (
        <div className="menu wa-composer-menu" role="menu">
          {filled.map((group, i) => (
            <div key={group.label}>
              {i > 0 && <div className="menu-sep" role="separator" />}
              <div className="menu-label">{group.label}</div>
              {group.items.map((item) => (
                <button key={item.label} type="button" role="menuitem" className="menu-item" title={item.text}
                  onClick={() => { setOpen(false); onPick(item.text); }}>
                  <span>{item.label}</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
