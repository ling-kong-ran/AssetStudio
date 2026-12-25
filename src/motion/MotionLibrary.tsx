import { Fragment, type ReactNode } from "react";
import { Footprints, Hand, MoveUp, PersonStanding, Plus, Search, Sparkle, Swords, Trash2, Wind, X } from "lucide-react";
import { contentIncludes, formatNumber, useT } from "../i18n";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import type { ProductionAsset } from "../useProduction";
import { PresetMeter, PresetPrice, presetBlockLabel, presetDescription, presetName, presetStateHint, presetTagLabels } from "../presets";
import { classifyMotion, motionTitle, type MotionCategoryFilter, type MotionGlyph, type MotionPreset } from "./model";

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

function matchesPreset(preset: MotionPreset, query: string): boolean {
  const q = query.trim();
  return !q || contentIncludes(presetName(preset), q) || presetTagLabels(preset).some((tag) => contentIncludes(tag, q));
}

/**
 * Motion library (drawer): search, category chips with counts, one row per motion. A row previews on click,
 * drags into the director, adds to the splice queue or deletes from its hover actions, and has a context menu.
 * Below the user's own motions come the ones that ship with the app and those of the cloud: a click previews, + puts a
 * copy in the library. What keeps the account from using one is written on its row.
 */
export default function MotionLibrary({
  assets,
  presets,
  presetError,
  presetsSkipped,
  previewed,
  onPreview,
  onAdd,
  adding,
  fetching,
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
  presets: MotionPreset[];
  /** Why the cloud's motions could not be listed. */
  presetError: string | null;
  /** Says that some of the presets cannot be read, or null. */
  presetsSkipped: string | null;
  /** The preset on the stage. */
  previewed: string | null;
  onPreview: (preset: MotionPreset) => void;
  onAdd: (preset: MotionPreset) => void;
  adding: boolean;
  /** The preset being downloaded. */
  fetching: { id: string; fraction: number } | null;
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
  const matchingPresets = presets.filter((p) => matchesPreset(p, query));
  const inCategory = (id: MotionCategoryFilter) => (item: ProductionAsset | MotionPreset) => id === "all" || classifyMotion(item).bucket === id;
  const count = (id: MotionCategoryFilter) => matching.filter(inCategory(id)).length + matchingPresets.filter(inCategory(id)).length;
  const shown = matching.filter(inCategory(category));
  const shownPresets = matchingPresets.filter(inCategory(category));
  const groups: Array<[string, MotionPreset[]]> = [
    [t("内置动作"), shownPresets.filter((p) => p.bundled)],
    [t("云端动作"), shownPresets.filter((p) => !p.bundled)],
  ];
  const cats: Array<[MotionCategoryFilter, string]> = [
    ["all", t("全部")],
    ["locomotion", t("移动")],
    ["combat", t("战斗")],
    ["interact", t("互动")],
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
        {shown.length === 0 && (assets.length === 0 || shownPresets.length === 0) && (
          <p className="mo-lib-empty">
            {assets.length || query ? t("没有匹配的动作，试试其他关键词。") : t("动作库还是空的。用文字描述来生成动作，或从内置动作里添加。")}
          </p>
        )}
        {groups.map(([label, list]) => list.length > 0 && (
          <Fragment key={label}>
            <div className="mo-lib-head mo-lib-builtin">
              <span className="t">{label}</span>
              <span className="count num">{formatNumber(list.length)}</span>
            </div>
            {list.map((preset) => {
              const meta = classifyMotion(preset);
              const Glyph = GLYPHS[meta.glyph];
              const blocked = presetBlockLabel(preset);
              const hint = presetStateHint(preset);
              return (
                <div key={preset.id} className={"row mo-lib-row" + (preset.id === previewed ? " is-selected" : "")} title={[presetDescription(preset), hint].filter(Boolean).join("\n")}>
                  <button type="button" className="mo-lib-main" aria-current={preset.id === previewed || undefined} onClick={() => onPreview(preset)}>
                    <Glyph className="i" aria-hidden="true" />
                    <span className="name">{presetName(preset)}</span>
                    {fetching?.id === preset.id
                      ? <PresetMeter fraction={fetching.fraction} />
                      : <span className="meta">{preset.state === "locked" && preset.access === "credits" ? <PresetPrice price={preset.price} /> : blocked || meta.badge}</span>}
                  </button>
                  <span className="trail mo-lib-actions">
                    <button type="button" className="ibtn cmp" disabled={adding || preset.state === "offline"} title={hint || t("添加到动作库")} aria-label={t("添加到动作库")} onClick={() => onAdd(preset)}>
                      <Plus className="i sm" />
                    </button>
                  </span>
                </div>
              );
            })}
          </Fragment>
        ))}
        {presetError && <p className="mo-hint is-bad" role="alert">{t("云端动作没有读出来：{reason}", { reason: presetError })}</p>}
        {presetsSkipped && <p className="mo-hint" role="status">{presetsSkipped}</p>}
      </div>
    </div>
  );
}
