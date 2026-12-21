import type { ReactNode } from "react";
import { Footprints, Hand, MoveUp, PersonStanding, Plus, Search, Sparkle, Swords, Trash2, Wind, X } from "lucide-react";
import { contentIncludes, formatNumber, useT } from "../i18n";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import type { ProductionAsset } from "../useProduction";
import { classifyMotion, motionTitle, type MotionCategoryFilter, type MotionGlyph } from "./model";

const GLYPHS: Record<MotionGlyph, typeof Footprints> = {
  walk: Footprints,
  run: Wind,
  jump: MoveUp,
  combat: Swords,
  wave: Hand,
  pose: Sparkle,
  idle: PersonStanding,
};

function matchesMotion(asset: ProductionAsset, query: string): boolean {
  const q = query.trim().toLowerCase();
  return !q || asset.name.toLowerCase().includes(q) || contentIncludes(motionTitle(asset.name), q) || (asset.tags ?? []).some((tag) => tag.toLowerCase().includes(q));
}

/**
 * Motion library (drawer): search, category chips with counts, one row per motion. A row previews on click,
 * drags into the director, adds to the splice queue or deletes from its hover actions, and has a context menu.
 */
export default function MotionLibrary({
  assets,
  query,
  onQuery,
  category,
  onCategory,
  selected,
  onSelect,
  onAddToSequence,
  onDelete,
  rowProps,
  head,
}: {
  assets: ProductionAsset[];
  query: string;
  onQuery: (query: string) => void;
  category: MotionCategoryFilter;
  onCategory: (category: MotionCategoryFilter) => void;
  selected: string | null;
  onSelect: (id: string) => void;
  onAddToSequence: (asset: ProductionAsset) => void;
  onDelete: (asset: ProductionAsset) => void;
  /** Drag and context-menu handlers of one row. */
  rowProps: (asset: ProductionAsset) => React.HTMLAttributes<HTMLDivElement> & { draggable?: boolean };
  /** Optional head row above the search (title, count, actions) when the library shares the drawer. */
  head?: ReactNode;
}) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  const matching = assets.filter((a) => matchesMotion(a, query));
  const count = (id: MotionCategoryFilter) => (id === "all" ? matching.length : matching.filter((a) => classifyMotion(a).bucket === id).length);
  const shown = category === "all" ? matching : matching.filter((a) => classifyMotion(a).bucket === category);
  const cats: Array<[MotionCategoryFilter, string]> = [
    ["all", t("全部")],
    ["locomotion", t("移动")],
    ["combat", t("战斗")],
    ["interact", t("互动")],
    ["showcase", t("展示")],
    ["uncategorised", t("未分类")],
  ];
  return (
    <div className="mo-lib">
      {head}
      <label className="input">
        <Search className="i sm" aria-hidden="true" />
        <input type="text" placeholder={t("搜索动作")} aria-label={t("搜索动作")} value={query} onChange={(e) => onQuery(e.target.value)} />
        {query && (
          <button type="button" className="ibtn cmp" aria-label={t("清空搜索")} title={t("清空搜索")} onClick={() => onQuery("")}>
            <X className="i sm" />
          </button>
        )}
      </label>
      <div className="chips" role="radiogroup" aria-label={t("动作分类筛选")}>
        {cats.map(([id, label]) => (
          <button key={id} type="button" role="radio" aria-checked={category === id} className={"chip" + (category === id ? " is-active" : "")} onClick={() => onCategory(id)}>
            {label} <span className="n">{formatNumber(count(id))}</span>
          </button>
        ))}
      </div>
      <div className="list mo-lib-list">
        {shown.map((asset) => {
          const meta = classifyMotion(asset);
          const Glyph = GLYPHS[meta.glyph];
          const title = motionTitle(asset.name);
          return (
            <div
              key={asset.id}
              className={"row mo-lib-row" + (asset.id === selected ? " is-selected" : "")}
              title={t("{name} · 点击预览 · 拖拽入场 · 右键更多操作", { name: title })}
              {...rowProps(asset)}
            >
              <button type="button" className="mo-lib-main" aria-current={asset.id === selected || undefined} onClick={() => onSelect(asset.id)}>
                <Glyph className="i" aria-hidden="true" />
                <span className="name">{title}</span>
                {showProjectName && asset.projectId && (
                  <span className="proj-row-badge" title={projectNameById(asset.projectId)}>
                    {projectNameById(asset.projectId)}
                  </span>
                )}
                <span className="meta">{meta.badge}</span>
              </button>
              <span className="trail mo-lib-actions">
                <button type="button" className="ibtn cmp" title={t("加入动作拼接")} aria-label={t("加入动作拼接")} onClick={() => onAddToSequence(asset)}>
                  <Plus className="i sm" />
                </button>
                <button type="button" className="ibtn cmp" title={t("删除此动作")} aria-label={t("删除此动作")} onClick={() => onDelete(asset)}>
                  <Trash2 className="i sm" />
                </button>
              </span>
            </div>
          );
        })}
        {shown.length === 0 && (
          <p className="mo-lib-empty">
            {assets.length ? t("没有匹配的动作，试试其他关键词。") : t("正在展示行走示例。用上方的文字编排或模板创建第一段动作。")}
          </p>
        )}
      </div>
    </div>
  );
}
