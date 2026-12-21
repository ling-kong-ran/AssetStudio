import { Camera, History, Library, ListTree, PanelLeftClose, PanelLeftOpen, Sun, type LucideIcon } from "lucide-react";
import { useT } from "../i18n";
import { useDirectorContext } from "./useDirector";
import type { DrawerId } from "./model";

/** Rail (SPEC §3): the director's tools, each opening its drawer; history opens the revision tree. */
export default function DirectorRail() {
  const t = useT();
  const d = useDirectorContext();
  const items: Array<{ id: DrawerId; label: string; Icon: LucideIcon }> = [
    { id: "outline", label: t("大纲"), Icon: ListTree },
    { id: "assets", label: t("资产库"), Icon: Library },
    { id: "environment", label: t("环境", { _: "rail" }), Icon: Sun },
    { id: "camera", label: t("镜头"), Icon: Camera },
  ];
  const collapseLabel = d.railCollapsed ? t("展开工具栏") : t("收起工具栏");
  return (
    <nav className={`plate rail${d.railCollapsed ? " is-collapsed" : ""}`} aria-label={t("工具")}>
      {items.map(({ id, label, Icon }) => (
        <button
          key={id}
          type="button"
          className={`rail-item${d.drawer === id ? " is-active" : ""}`}
          title={label}
          aria-pressed={d.drawer === id}
          onClick={() => d.toggleDrawer(id)}
        >
          <Icon className="i" aria-hidden />
          <span>{label}</span>
        </button>
      ))}
      <span className="rail-sep" />
      <button
        type="button"
        className={`rail-item${d.docDialog === "history" ? " is-active" : ""}`}
        title={t("历史与分支")}
        onClick={() => d.setDocDialog("history")}
      >
        <History className="i" aria-hidden />
        <span>{t("历史")}</span>
      </button>
      <button
        type="button"
        className="rail-item rail-foot"
        title={collapseLabel}
        aria-label={collapseLabel}
        onClick={d.toggleRail}
      >
        {d.railCollapsed ? <PanelLeftOpen className="i" aria-hidden /> : <PanelLeftClose className="i" aria-hidden />}
      </button>
    </nav>
  );
}
