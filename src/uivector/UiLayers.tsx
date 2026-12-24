import { useEffect, useRef, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from "react";
import { ChevronDown, Eye, EyeOff } from "lucide-react";
import { formatNumber, useT } from "../i18n";
import { PlateHead, Select } from "../shell/Plate";
import { close, NodeIcon } from "./UiDrawers";
import { kindOf, nodeWords, placeLabel } from "./labels";
import type { UiArtboard } from "./model";
import { holds } from "./parts";
import { pathTo, type Place, type Places } from "./places";

/** Where a dragged row goes, seen from another one. */
export interface Drop { id: string; where: "before" | "after" | "into" }

/** The tree of the selected artboard with every component in its place. Rows can be dragged and renamed. */
export function LayersDrawer({ artboards, artboard, places, selected, opened, onSelect, onDrop, onRename, onHide, onMenu, onArtboard, onClose }: {
  artboards: UiArtboard[];
  artboard: UiArtboard | null;
  places: Places;
  selected: string[];
  opened: string | null;
  /** `more` adds it to what is selected. */
  onSelect: (id: string, more: boolean) => void;
  onDrop: (id: string, drop: Drop) => void;
  onRename: (id: string, name: string) => void;
  onHide: (id: string, hidden: boolean) => void;
  onMenu: (e: ReactMouseEvent, id: string) => void;
  onArtboard: (id: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const [folded, setFolded] = useState<Record<string, boolean>>({});
  const [naming, setNaming] = useState<string | null>(null);
  const [drop, setDrop] = useState<Drop | null>(null);
  const list = useRef<HTMLDivElement>(null);
  const key = (id: string) => `${artboard?.id} ${id}`;
  const around = new Set(selected.flatMap((id) => pathTo(places.get(id)?.parent).map((place) => place.id)));
  // An instance is one thing until a person looks into it.
  const isFolded = (place: Place) => folded[key(place.id)] ?? ((place.kind === "use" || place.kind === "item") && !around.has(place.id) && place.id !== opened);

  const last = selected.at(-1);
  useEffect(() => { list.current?.querySelector(`[data-layer="${last}"]`)?.scrollIntoView({ block: "nearest" }); }, [last]);

  const startDrag = (e: ReactPointerEvent, place: Place) => {
    if (e.button !== 0 || !place.parent || (e.target as HTMLElement).closest("input,.uiv-disc,.uiv-eye")) return;
    const { clientX, clientY } = e;
    let to: Drop | null = null, moving = false;
    const move = (event: PointerEvent) => {
      if (!moving && Math.hypot(event.clientX - clientX, event.clientY - clientY) < 5) return;
      moving = true;
      const row = document.elementFromPoint(event.clientX, event.clientY)?.closest<HTMLElement>("[data-layer]"), id = row?.dataset.layer, over = id === undefined ? undefined : places.get(id);
      to = null;
      if (row && over && over !== place && !pathTo(over).includes(place)) {
        const box = row.getBoundingClientRect(), part = (event.clientY - box.top) / box.height;
        const into = over.kind === "node" && holds(over.node) && place.kind !== "item";
        const beside = over.parent && (place.kind === "item" ? over.parent === place.parent : over.kind !== "item");
        if (into && (!beside || (part > 0.25 && part < 0.75))) to = { id: over.id, where: "into" };
        else if (beside) to = { id: over.id, where: part < 0.5 ? "before" : "after" };
      }
      setDrop(to);
    };
    const end = (event?: KeyboardEvent | PointerEvent) => {
      if (event instanceof KeyboardEvent) {
        if (event.key !== "Escape") return;
        event.stopPropagation();
        to = null;
      }
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", end);
      window.removeEventListener("keydown", end, true);
      setDrop(null);
      if (to) onDrop(place.id, to);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", end);
    window.addEventListener("keydown", end, true);
  };

  const rows = [...places.values()].filter((place) => pathTo(place.parent).every((one) => !isFolded(one)));
  return (
    <>
      <PlateHead title={t("图层")} count={artboard ? formatNumber(places.size) : undefined} onClose={onClose} closeLabel={close(t)} />
      {artboards.length > 1 && artboard && (
        <div className="drawer-tools">
          <Select label={t("画板")} value={artboard.id} onChange={onArtboard} options={artboards.map((ab) => ({ value: ab.id, label: ab.name }))} />
        </div>
      )}
      <div className="drawer-body uiv-layers">
        {!artboard ? <p className="drawer-note uiv-none">{t("暂无画板，点击上方「+」或右键画布新建。")}</p> : (
          <div className="list" ref={list}>
            {rows.map((place) => {
              const { id, node } = place, depth = pathTo(place).length - 1, isRoot = !place.parent, isSel = selected.includes(id), kids = !!node.children?.length, shut = isFolded(place);
              const label = isRoot ? artboard.name : placeLabel(place), own = place.kind === "node" && !nodeWords(node);
              const inside = place.parent && pathTo(place.parent).some((one) => one.kind !== "node" && one.kind !== "repeat") && !(opened && id.startsWith(`${opened}/`));
              return (
                <div key={id} data-layer={id} data-type={isRoot ? "artboard" : place.kind === "node" ? node.type : place.kind} style={{ paddingLeft: depth * 12 }}
                  className={"row uiv-layer-row" + (isSel ? " is-selected" : "") + (node.hidden ? " is-off" : "") + (inside ? " is-inside" : "") + (drop?.id === id ? ` is-drop-${drop.where}` : "")}
                  onContextMenu={(e) => onMenu(e, id)} onPointerDown={(e) => startDrag(e, place)} onClick={(e) => onSelect(id, e.shiftKey || e.ctrlKey || e.metaKey)} onDoubleClick={() => !inside && !isRoot && place.kind !== "item" && setNaming(id)}>
                  {kids ? (
                    <button type="button" className="uiv-disc" aria-label={shut ? t("展开") : t("折叠")} aria-expanded={!shut} onClick={(e) => { e.stopPropagation(); setFolded((cur) => ({ ...cur, [key(id)]: !shut })); }}>
                      <ChevronDown className={"i sm" + (shut ? " is-closed" : "")} />
                    </button>
                  ) : <span className="uiv-disc" aria-hidden="true" />}
                  {naming === id ? (
                    <input className="uiv-naming" autoFocus aria-label={t("名称")} defaultValue={node.name ?? ""} placeholder={label} maxLength={80} onClick={(e) => e.stopPropagation()} onDoubleClick={(e) => e.stopPropagation()}
                      onBlur={(e) => { setNaming(null); if (e.target.value !== (node.name ?? "")) onRename(id, e.target.value); }}
                      onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); if (e.key === "Escape") { e.stopPropagation(); e.currentTarget.value = node.name ?? ""; e.currentTarget.blur(); } }} />
                  ) : (
                    <button type="button" className="row-main" aria-pressed={isSel}>
                      <NodeIcon type={isRoot ? "artboard" : place.kind === "node" ? kindOf(node) : place.kind === "repeat" ? "repeat" : "use"} />
                      <span className="name" title={`${label} · ${id}`}>{label}{own && !isRoot && <span className="uiv-id">{id.split("/").at(-1)}</span>}</span>
                    </button>
                  )}
                  {!isRoot && place.kind !== "item" && (
                    <button type="button" className={"ibtn cmp uiv-eye" + (node.hidden ? " is-on" : "")} title={node.hidden ? t("显示") : t("隐藏")} aria-label={node.hidden ? t("显示 {name}", { name: label }) : t("隐藏 {name}", { name: label })}
                      onClick={(e) => { e.stopPropagation(); onHide(id, !node.hidden); }}>{node.hidden ? <EyeOff className="i sm" /> : <Eye className="i sm" />}</button>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
      <div className="drawer-foot">{t("拖动排序，双击改名，Shift 点选多个")}</div>
    </>
  );
}
