import { Fragment, useEffect, useMemo, useRef, useState, type DragEvent, type MouseEvent } from "react";
import { Box, CheckSquare, Copy, Eye, FolderInput, Layers3, LayoutGrid, List, ListChecks, Plus, Search, Send, Sparkles, Sword, Tag, Trash2, User, X } from "lucide-react";
import { getAssetThumbnail } from "./assetThumbCache";
import { openContextMenu, type ContextMenuEntry } from "./ContextMenu";
import { clearActiveStudioDrag, dispatchSendAssetToScene, startStudioDrag } from "./studioDragBridge";
import {
  ASSET_CATEGORIES,
  batchDeleteAssets,
  deleteAsset,
  quickAssetTags,
  updateAssetMeta,
} from "./coreApi";
import { contentIncludes, formatFixed, formatNumber, t, tcName, useT } from "./i18n";
import { messageOf, type ProductionAsset } from "./useProduction";
import { PlateHead, Prop, Select } from "./shell/Plate";
import { MenuButton } from "./shell/Menu";
import { ALL_PROJECTS_ID, moveItemsToProject, projectNameById, useProjects } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";

function AssetThumbPreview({ asset }: { asset: ProductionAsset }) {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    void getAssetThumbnail(asset.id).then((u) => {
      if (alive && u) setSrc(u);
    });
    return () => {
      alive = false;
    };
  }, [asset.id]);

  if (src) {
    return <img src={src} alt="" loading="lazy" draggable={false} />;
  }
  return <span className="lib-thumb-fallback">{renderAssetIcon(asset)}</span>;
}

const COMPACT_CAT_LABEL: Record<string, string> = {
  get character_anim() { return t("角色"); },
  get rigged_char() { return t("绑定"); },
  get weapon_prop() { return t("武器"); },
  get scene_prop() { return t("道具"); },
  get motion_clip() { return t("动作"); },
  get draft() { return t("草稿"); },
  get uncategorized() { return t("未分类"); },
};

function categoryShort(id: string): string | undefined {
  return ASSET_CATEGORIES.find((c) => c.id === id)?.short;
}

function formatSize(bytes?: number): string {
  if (!bytes || bytes <= 0) return "";
  if (bytes >= 1024 * 1024) return formatNumber(bytes / (1024 * 1024), { style: "unit", unit: "megabyte", minimumFractionDigits: 1, maximumFractionDigits: 1 });
  return formatNumber(Math.max(1, Math.round(bytes / 1024)), { style: "unit", unit: "kilobyte" });
}

function isBuiltInAsset(asset: ProductionAsset): boolean {
  return (
    asset.source === "builtin" ||
    asset.source === "polyhaven" ||
    asset.source === "procedural"
  );
}

function isMasterAIAsset(asset: ProductionAsset): boolean {
  const opKind =
    asset.operation && typeof asset.operation === "object"
      ? String((asset.operation as Record<string, unknown>).kind || "")
      : "";
  return asset.source === "agent_model" || opKind === "agent_model" || opKind === "blender_build";
}

function renderAssetIcon(asset: ProductionAsset) {
  if (isMasterAIAsset(asset)) return <Sparkles className="i" />;
  const cat = asset.category || "uncategorized";
  if (cat === "weapon_prop") return <Sword className="i" />;
  if (cat === "rigged_char" || cat === "character_anim") return <User className="i" />;
  return <Box className="i" />;
}

function buildSubtitle(asset: ProductionAsset, catShort: string): string {
  const parts: string[] = [];
  if (isMasterAIAsset(asset)) {
    parts.push(t("AI 精雕"));
    if (asset.versionCount) parts.push(t("{n} 个版本", { n: asset.versionCount }));
  } else {
    parts.push(catShort);
  }
  const sz = formatSize(asset.size);
  if (sz) parts.push(sz);
  return parts.join(" · ");
}

const roleOf = (asset: ProductionAsset) =>
  asset.category === "rigged_char" || asset.category === "character_anim" || asset.category === "motion_clip"
    ? "character"
    : "prop";

/**
 * Model library drawer (Darkroom): head with count and view toggle, search, category chips, cards or rows, and a
 * footer with the total and batch management. Cards drag into the director stage; right-click shows more actions.
 */
export default function AssetLibraryPanel({
  title,
  emptyHint,
  assets,
  selected,
  onSelect,
  onRefresh,
  onError,
  onNotice,
  onClose,
  defaultCategory = "all",
  allowedCategories,
}: {
  title: string;
  emptyHint: string;
  assets: ProductionAsset[];
  selected: string;
  onSelect: (id: string) => void;
  onRefresh: (focus?: string) => Promise<void>;
  onError: (msg: string) => void;
  onNotice: (msg: string) => void;
  onClose?: () => void;
  defaultCategory?: string;
  allowedCategories?: string[];
}) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  const activeProjects = projectsSnap.projects.filter((p) => !p.archived);
  const [categoryFilter, setCategoryFilter] = useState<string>(defaultCategory);
  const [query, setQuery] = useState("");
  const [viewMode, setViewMode] = useState<"grid" | "list">("grid");
  const [batchMode, setBatchMode] = useState(false);
  const [checkedIds, setCheckedIds] = useState<Set<string>>(new Set());
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");
  const [draftCategory, setDraftCategory] = useState("character_anim");
  const [draftTags, setDraftTags] = useState<string[]>([]);
  const [newTag, setNewTag] = useState("");
  const [busy, setBusy] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);

  // "/" focuses the search while the drawer is open, as the hint in the field says.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
      const el = e.target as HTMLElement | null;
      if (el && (el.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName))) return;
      e.preventDefault();
      searchRef.current?.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = { all: assets.length };
    for (const c of ASSET_CATEGORIES) counts[c.id] = 0;
    for (const a of assets) {
      const cat = a.category || "draft";
      counts[cat] = (counts[cat] ?? 0) + 1;
    }
    return counts;
  }, [assets]);

  const visibleCategories = useMemo(() => {
    const allowedSet = allowedCategories ? new Set(allowedCategories) : null;
    return ASSET_CATEGORIES.filter((c) => {
      if (allowedSet && !allowedSet.has(c.id)) return false;
      // Hide empty categories so the filter row stays short
      if ((categoryCounts[c.id] ?? 0) === 0 && categoryFilter !== c.id) return false;
      return true;
    });
  }, [allowedCategories, categoryCounts, categoryFilter]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return assets.filter((a) => {
      const cat = a.category || "draft";
      if (categoryFilter !== "all" && cat !== categoryFilter) return false;
      if (q) {
        const hit =
          contentIncludes(a.name, q) ||
          contentIncludes(tcName(a.name), q) ||
          a.source.toLowerCase().includes(q) ||
          cat.toLowerCase().includes(q) ||
          (a.tags ?? []).some((t) => t.toLowerCase().includes(q));
        if (!hit) return false;
      }
      return true;
    });
  }, [assets, categoryFilter, query]);

  const groupedSections = useMemo(() => {
    const custom: ProductionAsset[] = [];
    const builtin: ProductionAsset[] = [];
    for (const a of filtered) {
      if (isBuiltInAsset(a)) builtin.push(a);
      else custom.push(a);
    }
    if (custom.length > 0 && builtin.length > 0) {
      return [
        { key: "custom", label: t("我的作品"), items: custom },
        { key: "builtin", label: t("内置资产库"), items: builtin },
      ];
    }
    return [{ key: "all", label: "", items: filtered }];
  }, [filtered, t]);

  const totalBytes = useMemo(() => filtered.reduce((sum, a) => sum + (a.size ?? 0), 0), [filtered]);

  function openEditor(asset: ProductionAsset) {
    if (editingId === asset.id) {
      setEditingId(null);
      return;
    }
    setEditingId(asset.id);
    setDraftName(asset.name);
    setDraftCategory(asset.category || "draft");
    setDraftTags([...(asset.tags ?? [])]);
    setNewTag("");
  }

  function addDraftTag(raw: string) {
    const cleaned = raw.trim().slice(0, 32);
    if (!cleaned) return;
    if (!draftTags.some((tag) => tag.toLowerCase() === cleaned.toLowerCase())) {
      setDraftTags((prev) => [...prev.slice(0, 15), cleaned]);
    }
    setNewTag("");
  }

  async function saveMeta() {
    if (!editingId || busy) return;
    setBusy(true);
    onError("");
    try {
      await updateAssetMeta(editingId, {
        name: draftName.trim() || undefined,
        category: draftCategory,
        tags: draftTags,
      });
      setEditingId(null);
      window.dispatchEvent(new Event("studio-assets-changed"));
      await onRefresh(editingId);
      onNotice(t("已更新资产分类与标签"));
    } catch (err) {
      onError(messageOf(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleSingleDelete(asset: ProductionAsset) {
    if (confirmDeleteId !== asset.id) {
      setConfirmDeleteId(asset.id);
      return;
    }
    setBusy(true);
    onError("");
    try {
      const res = await deleteAsset(asset.id);
      setConfirmDeleteId(null);
      if (editingId === asset.id) setEditingId(null);
      window.dispatchEvent(new Event("studio-assets-changed"));
      await onRefresh();
      const mb = formatFixed(res.freedBytes / (1024 * 1024), 1);
      onNotice(t("已删除「{name}」（释放 {mb} MB）", { name: tcName(asset.name), mb }));
    } catch (err) {
      onError(messageOf(err));
    } finally {
      setBusy(false);
    }
  }

  async function handleBatchDelete() {
    const ids = Array.from(checkedIds);
    if (!ids.length || busy) return;
    setBusy(true);
    onError("");
    try {
      const res = await batchDeleteAssets(ids);
      setCheckedIds(new Set());
      setBatchMode(false);
      setEditingId(null);
      window.dispatchEvent(new Event("studio-assets-changed"));
      await onRefresh();
      const mb = formatFixed(res.freedBytes / (1024 * 1024), 1);
      onNotice(t("已批量删除 {n} 个残次/冗余资产（释放 {mb} MB）", { n: res.deleted.length, mb }));
    } catch (err) {
      onError(messageOf(err));
    } finally {
      setBusy(false);
    }
  }

  function toggleCheck(id: string) {
    setCheckedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  const dragStart = (asset: ProductionAsset) => (e: DragEvent) => {
    if (batchMode) return;
    startStudioDrag(e, { kind: "model", id: asset.id, name: asset.name.replace(/\.glb$/i, ""), role: roleOf(asset) });
  };
  const contextMenu = (asset: ProductionAsset) => (e: MouseEvent) => {
    const cleanName = asset.name.replace(/\.glb$/i, "");
    const role = roleOf(asset);
    const moveIds = batchMode && checkedIds.has(asset.id) && checkedIds.size > 1
      ? Array.from(checkedIds)
      : [asset.id];
    const moveEntry = buildMoveToProjectEntry("asset", moveIds, asset.projectId, {
      onMoved: (projName, count) => {
        if (moveIds.length > 1) {
          setCheckedIds(new Set());
          setBatchMode(false);
        }
        void onRefresh();
        onNotice(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
      },
      onError,
    });
    const entries: ContextMenuEntry[] = [
      { type: "header", label: tcName(cleanName) },
      {
        label: t("在 3D 视口中预览"),
        icon: <Eye size={13} />,
        onClick: () => {
          onSelect(asset.id);
          setConfirmDeleteId(null);
        },
      },
      {
        label: t("发送到场景合成（并切换）"),
        icon: <Send size={13} />,
        onClick: () => dispatchSendAssetToScene({ kind: "model", id: asset.id, name: cleanName, role }, true),
      },
      {
        label: t("加入场景合成（留在本页）"),
        icon: <Layers3 size={13} />,
        onClick: () => dispatchSendAssetToScene({ kind: "model", id: asset.id, name: cleanName, role }, false),
      },
      { type: "divider" },
      ...(moveEntry ? [moveEntry] : []),
      { label: t("重命名 / 编辑分类与标签"), icon: <Tag size={13} />, onClick: () => openEditor(asset) },
      {
        label: t("复制资产 ID"),
        icon: <Copy size={13} />,
        onClick: () => {
          void navigator.clipboard?.writeText(asset.id);
          onNotice(t("已复制资产 ID：{id}", { id: asset.id }));
        },
      },
      { type: "divider" },
      {
        label: t("删除该资产"),
        icon: <Trash2 size={13} />,
        danger: true,
        disabled: busy,
        onClick: () => {
          setConfirmDeleteId(asset.id);
          void deleteAsset(asset.id).then(async () => {
            setConfirmDeleteId(null);
            window.dispatchEvent(new Event("studio-assets-changed"));
            await onRefresh();
            onNotice(t("已删除「{name}」", { name: tcName(cleanName) }));
          });
        },
      },
    ];
    openContextMenu(e, entries);
  };

  const itemActions = (asset: ProductionAsset) => (
    <>
      <button
        type="button"
        className={"ibtn cmp" + (editingId === asset.id ? " is-on" : "")}
        title={t("编辑分类、名称与标签")}
        aria-label={t("编辑 {name} 的分类与标签", { name: tcName(asset.name) })}
        onClick={() => openEditor(asset)}
      >
        <Tag className="i sm" />
      </button>
      <button
        type="button"
        className={confirmDeleteId === asset.id ? "btn btn-danger lib-confirm" : "ibtn cmp"}
        title={confirmDeleteId === asset.id ? t("再次点击确认永久删除") : t("删除该资产")}
        aria-label={t("删除 {name}", { name: tcName(asset.name) })}
        disabled={busy}
        onClick={() => void handleSingleDelete(asset)}
      >
        {confirmDeleteId === asset.id ? t("确认") : <Trash2 className="i sm" />}
      </button>
    </>
  );

  return (
    <>
      <PlateHead
        title={title}
        count={filtered.length === assets.length ? formatNumber(assets.length) : `${formatNumber(filtered.length)}/${formatNumber(assets.length)}`}
        actions={
          <button
            type="button"
            className="ibtn"
            title={viewMode === "grid" ? t("紧凑列表视图") : t("缩略图网格视图")}
            aria-label={viewMode === "grid" ? t("紧凑列表视图") : t("缩略图网格视图")}
            onClick={() => setViewMode(viewMode === "grid" ? "list" : "grid")}
          >
            {viewMode === "grid" ? <List className="i" /> : <LayoutGrid className="i" />}
          </button>
        }
        onClose={onClose}
        closeLabel={t("收起左侧面板")}
      />
      <div className="drawer-body lib-body">
        <label className="input">
          <Search className="i" aria-hidden="true" />
          <input
            ref={searchRef}
            type="text"
            aria-label={t("搜索资产名称或标签")}
            placeholder={t("搜索名称或标签")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          {query ? (
            <button type="button" className="ibtn cmp" onClick={() => setQuery("")} aria-label={t("清空搜索")}>
              <X className="i sm" />
            </button>
          ) : <span className="kbd" aria-hidden="true">/</span>}
        </label>

        <div className="chips" role="group" aria-label={t("资产分类筛选")}>
          <button
            type="button"
            className={"chip" + (categoryFilter === "all" ? " is-active" : "")}
            aria-pressed={categoryFilter === "all"}
            onClick={() => setCategoryFilter("all")}
          >
            {t("全部")} <span className="n">{formatNumber(categoryCounts.all)}</span>
          </button>
          {visibleCategories.map((c) => (
            <button
              key={c.id}
              type="button"
              className={"chip" + (categoryFilter === c.id ? " is-active" : "")}
              aria-pressed={categoryFilter === c.id}
              title={c.label}
              onClick={() => setCategoryFilter(c.id)}
            >
              {COMPACT_CAT_LABEL[c.id] ?? c.short} <span className="n">{formatNumber(categoryCounts[c.id] ?? 0)}</span>
            </button>
          ))}
        </div>

        {batchMode && (
          <div className="lib-batch">
            <button type="button" className="btn btn-quiet" onClick={() => setCheckedIds(new Set(filtered.map((a) => a.id)))}>
              {t("全选当前 ({n})", { n: filtered.length })}
            </button>
            <button type="button" className="btn btn-quiet" onClick={() => setCheckedIds(new Set())}>
              {t("取消全选")}
            </button>
            {activeProjects.length > 0 && checkedIds.size > 0 && (
              <MenuButton
                className="btn btn-secondary has-icon"
                label={t("移动到项目")}
                title={t("将已选资产移动到其他项目")}
                align="start"
                entries={activeProjects.map((p) => ({
                  label: p.name,
                  onSelect: () => {
                    const ids = Array.from(checkedIds);
                    void moveItemsToProject(p.id, "asset", ids)
                      .then((res) => {
                        setCheckedIds(new Set());
                        setBatchMode(false);
                        void onRefresh();
                        onNotice(t("已将 {n} 项移动到「{project}」", { n: res.count, project: p.name }));
                      })
                      .catch((err) => onError(messageOf(err)));
                  },
                }))}
              >
                <FolderInput className="i" />{t("移动到项目")}
              </MenuButton>
            )}
            <button
              type="button"
              className="btn btn-danger has-icon"
              disabled={checkedIds.size === 0 || busy}
              onClick={() => void handleBatchDelete()}
            >
              <Trash2 className="i" />{t("删除已选 ({n})", { n: checkedIds.size })}
            </button>
          </div>
        )}

        <div className="lib-scroll">
          {groupedSections.map((sec) => (
            <Fragment key={sec.key}>
              {sec.label && (
                <div className="lib-group" aria-hidden="true">
                  <span>{sec.label}</span>
                  <span className="num">{formatNumber(sec.items.length)}</span>
                </div>
              )}
              <div className={viewMode === "grid" ? "cards" : "list lib-list"}>
                {sec.items.map((asset) => {
                  const isSelected = asset.id === selected;
                  const isEditing = editingId === asset.id;
                  const isChecked = checkedIds.has(asset.id);
                  const catShort = categoryShort(asset.category || "draft") || t("道具");
                  const name = tcName(asset.name.replace(/\.glb$/i, ""));
                  const tip = t("{name} · 点击预览 · 拖拽入场 · 右键更多操作", { name });
                  const pick = () => {
                    if (batchMode) toggleCheck(asset.id);
                    else onSelect(asset.id);
                    setConfirmDeleteId(null);
                  };
                  return (
                    <Fragment key={asset.id}>
                      {viewMode === "grid" ? (
                        <div className={"card lib-card" + (isSelected ? " is-selected" : "")}>
                          <button
                            type="button"
                            className="lib-card-main"
                            draggable={!batchMode}
                            onDragStart={dragStart(asset)}
                            onDragEnd={clearActiveStudioDrag}
                            onContextMenu={contextMenu(asset)}
                            title={tip}
                            aria-label={batchMode ? t("选择 {name}", { name }) : name}
                            aria-pressed={batchMode ? isChecked : isSelected}
                            onClick={pick}
                          >
                            <div className="thumb">
                              <AssetThumbPreview asset={asset} />
                              {isMasterAIAsset(asset) && <span className="tag lib-ai">AI</span>}
                              {batchMode && (
                                <span className={"cb lib-check" + (isChecked ? " is-on" : "")} aria-hidden="true">
                                  {isChecked && <CheckSquare className="i" />}
                                </span>
                              )}
                            </div>
                            <div className="info">
                              <div className="title">{name}</div>
                              <div className="meta">{buildSubtitle(asset, catShort)}</div>
                              {showProjectName && asset.projectId && (
                                <div className="proj-row-badge proj-card-badge" title={projectNameById(asset.projectId)}>
                                  {projectNameById(asset.projectId)}
                                </div>
                              )}
                            </div>
                          </button>
                          {!batchMode && <div className="lib-card-actions">{itemActions(asset)}</div>}
                        </div>
                      ) : (
                        <div className={"row lib-row" + (isSelected ? " is-selected" : "")}>
                          <button
                            type="button"
                            className="lib-row-main"
                            draggable={!batchMode}
                            onDragStart={dragStart(asset)}
                            onDragEnd={clearActiveStudioDrag}
                            onContextMenu={contextMenu(asset)}
                            title={tip}
                            aria-label={batchMode ? t("选择 {name}", { name }) : name}
                            aria-pressed={batchMode ? isChecked : isSelected}
                            onClick={pick}
                          >
                            {batchMode && (
                              <span className={"cb" + (isChecked ? " is-on" : "")} aria-hidden="true">
                                {isChecked && <CheckSquare className="i" />}
                              </span>
                            )}
                            <span className="lib-row-thumb"><AssetThumbPreview asset={asset} /></span>
                            <span className="name">{name}</span>
                            {showProjectName && asset.projectId && (
                              <span className="proj-row-badge" title={projectNameById(asset.projectId)}>
                                {projectNameById(asset.projectId)}
                              </span>
                            )}
                            <span className="meta trunc">{buildSubtitle(asset, catShort)}</span>
                          </button>
                          {!batchMode && <span className="trail">{itemActions(asset)}</span>}
                        </div>
                      )}
                      {isEditing && (
                        <div className="lib-editor">
                          <Prop label={t("名称")}>
                            <label className="input fill">
                              <input type="text" aria-label={t("名称")} value={draftName} onChange={(e) => setDraftName(e.target.value)} />
                            </label>
                          </Prop>
                          <Prop label={t("分类")}>
                            <Select
                              className="fill"
                              label={t("分类")}
                              value={draftCategory}
                              onChange={setDraftCategory}
                              options={ASSET_CATEGORIES.map((c) => ({ value: c.id, label: c.label }))}
                            />
                          </Prop>
                          <Prop label={t("标签")} top>
                            <div className="lib-tags">
                              {draftTags.length > 0 && (
                                <div className="chips">
                                  {draftTags.map((tag) => (
                                    <span key={tag} className="tag outline">
                                      #{tag}
                                      <button
                                        type="button"
                                        className="lib-tag-x"
                                        onClick={() => setDraftTags((prev) => prev.filter((x) => x !== tag))}
                                        aria-label={t("移除标签 {tag}", { tag })}
                                      >
                                        <X className="i" />
                                      </button>
                                    </span>
                                  ))}
                                </div>
                              )}
                              <label className="input">
                                <input
                                  type="text"
                                  aria-label={t("添加标签")}
                                  placeholder={t("输入标签回车添加…")}
                                  value={newTag}
                                  onChange={(e) => setNewTag(e.target.value)}
                                  onKeyDown={(e) => {
                                    if (e.key === "Enter") {
                                      e.preventDefault();
                                      addDraftTag(newTag);
                                    }
                                  }}
                                />
                                <button type="button" className="ibtn cmp" onClick={() => addDraftTag(newTag)} title={t("添加标签")} aria-label={t("添加标签")}>
                                  <Plus className="i sm" />
                                </button>
                              </label>
                              <div className="chips">
                                {quickAssetTags().map((qt) => (
                                  <button key={qt} type="button" className="chip outline" onClick={() => addDraftTag(qt)}>+{qt}</button>
                                ))}
                              </div>
                            </div>
                          </Prop>
                          <div className="lib-editor-foot">
                            <button type="button" className="btn btn-quiet" onClick={() => setEditingId(null)}>{t("取消")}</button>
                            <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => void saveMeta()}>
                              {t("保存分类与标签")}
                            </button>
                          </div>
                        </div>
                      )}
                    </Fragment>
                  );
                })}
              </div>
            </Fragment>
          ))}
          {filtered.length === 0 && <p className="lib-empty">{emptyHint}</p>}
        </div>
      </div>
      <div className="drawer-foot">
        <span>{t("{n} 项", { n: filtered.length })}{totalBytes > 0 && <> · <span className="num">{formatSize(totalBytes)}</span></>}</span>
        <span className="spacer" />
        <button
          type="button"
          className={"btn btn-quiet has-icon" + (batchMode ? " is-pressed" : "")}
          title={t("勾选多个残次品一键批量清理")}
          aria-pressed={batchMode}
          onClick={() => {
            setBatchMode((v) => !v);
            setCheckedIds(new Set());
            setConfirmDeleteId(null);
          }}
        >
          <ListChecks className="i" />{batchMode ? t("完成") : t("批量管理")}
        </button>
      </div>
    </>
  );
}
