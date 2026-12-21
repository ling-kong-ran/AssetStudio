import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { Check, ChevronDown } from "lucide-react";
import { useT } from "../i18n";
import {
  ALL_PROJECTS_ID,
  createProject,
  selectProject,
  useProjects,
} from "../projects";

/**
 * Quiet project switcher in the top bar (PROJECTS_LIGHT §6):
 * truncated name (~16ch, full name in tooltip) + chevron.
 * Menu lists active projects with a check, divider, 全部项目, divider, 新建项目… (inline input) & 管理项目….
 * No colour dots, no avatars, no counts.
 */
export default function ProjectSwitcher({
  onManage,
  onError,
}: {
  onManage: () => void;
  onError?: (msg: string) => void;
}) {
  const t = useT();
  const snap = useProjects();
  const [open, setOpen] = useState(false);
  const [creating, setCreating] = useState(false);
  const [newName, setNewName] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number } | null>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const menuId = useId();

  const visibleProjects = snap.projects.filter((p) => !p.archived);
  const isAll = snap.selectedProjectId === ALL_PROJECTS_ID;
  const selectedProj = visibleProjects.find((p) => p.id === snap.selectedProjectId)
    ?? visibleProjects.find((p) => p.id === snap.activeProjectId)
    ?? visibleProjects[0];

  const currentLabel = isAll
    ? t("全部项目")
    : (selectedProj?.name ?? t("默认项目"));

  useLayoutEffect(() => {
    if (!open || !triggerRef.current) return;
    const r = triggerRef.current.getBoundingClientRect();
    setPos({ top: r.bottom + 6, left: r.left });
  }, [open]);

  useEffect(() => {
    if (!open) {
      setCreating(false);
      setNewName("");
      setSubmitting(false);
      return;
    }
    const onDown = (e: PointerEvent) => {
      const target = e.target as Node;
      if (!menuRef.current?.contains(target) && !triggerRef.current?.contains(target)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (creating) {
          e.preventDefault();
          e.stopPropagation();
          setCreating(false);
          setNewName("");
          return;
        }
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    const onResize = () => setOpen(false);
    window.addEventListener("pointerdown", onDown, true);
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("pointerdown", onDown, true);
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", onResize);
    };
  }, [open, creating]);

  useEffect(() => {
    if (open && creating) {
      inputRef.current?.focus();
    }
  }, [open, creating]);

  const handleCreateSubmit = async () => {
    const trimmed = newName.trim();
    if (!trimmed || submitting) return;
    setSubmitting(true);
    try {
      await createProject(trimmed, { activate: true });
      setOpen(false);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("创建项目失败"));
    } finally {
      setSubmitting(false);
    }
  };

  const handleMenuKeyDown = (e: React.KeyboardEvent) => {
    if (creating) return;
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    e.preventDefault();
    const items = [...(menuRef.current?.querySelectorAll<HTMLButtonElement>("button:not(:disabled)") ?? [])];
    const at = items.indexOf(document.activeElement as HTMLButtonElement);
    const next = items[(at + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length];
    next?.focus();
  };

  return (
    <div className="shell-proj-wrap">
      <button
        ref={triggerRef}
        type="button"
        className={"btn btn-quiet shell-proj-btn" + (open ? " is-on" : "")}
        data-testid="project-switcher"
        aria-label={t("切换项目：{name}", { name: currentLabel })}
        title={currentLabel}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="shell-proj-name">{currentLabel}</span>
        <ChevronDown className="i xs" aria-hidden="true" />
      </button>

      {open && pos && (
        <div
          ref={menuRef}
          id={menuId}
          className="menu is-pop shell-proj-menu"
          role="menu"
          aria-label={t("切换项目")}
          data-testid="project-switcher-menu"
          style={pos}
          onKeyDown={handleMenuKeyDown}
        >
          {visibleProjects.map((proj) => {
            const checked = !isAll && (snap.selectedProjectId === proj.id || (!snap.selectedProjectId && proj.active));
            return (
              <button
                key={proj.id}
                type="button"
                role="menuitemradio"
                aria-checked={checked}
                className="menu-item"
                title={proj.name}
                onClick={() => {
                  setOpen(false);
                  void selectProject(proj.id);
                }}
              >
                <span className="trunc">{proj.name}</span>
                {checked && <Check className="i sm check" aria-hidden="true" />}
              </button>
            );
          })}

          <div className="menu-sep" role="separator" />

          <button
            type="button"
            role="menuitemradio"
            aria-checked={isAll}
            className="menu-item"
            data-testid="project-option-all"
            onClick={() => {
              setOpen(false);
              void selectProject(ALL_PROJECTS_ID);
            }}
          >
            <span>{t("全部项目")}</span>
            {isAll && <Check className="i sm check" aria-hidden="true" />}
          </button>

          <div className="menu-sep" role="separator" />

          {creating ? (
            <div className="shell-proj-inline-create">
              <input
                ref={inputRef}
                type="text"
                className="input fill"
                data-testid="project-inline-input"
                maxLength={100}
                disabled={submitting}
                value={newName}
                placeholder={t("输入项目名称，按 Enter 创建")}
                aria-label={t("新项目名称")}
                onChange={(e) => setNewName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleCreateSubmit();
                  } else if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    setCreating(false);
                    setNewName("");
                  }
                }}
              />
            </div>
          ) : (
            <button
              type="button"
              role="menuitem"
              className="menu-item"
              data-testid="project-action-new"
              onClick={() => setCreating(true)}
            >
              <span>{t("新建项目…")}</span>
            </button>
          )}

          <button
            type="button"
            role="menuitem"
            className="menu-item"
            data-testid="project-action-manage"
            onClick={() => {
              setOpen(false);
              onManage();
            }}
          >
            <span>{t("管理项目…")}</span>
          </button>
        </div>
      )}
    </div>
  );
}
