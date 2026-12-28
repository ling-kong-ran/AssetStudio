import { useMemo, useState } from "react";
import type { ReactNode } from "react";
import { FinishedTile, useFinishedVfx, type FinishedEffect } from "./FinishedVfx";
import {
  Boxes,
  Check,
  Copy,
  FolderInput,
  Grip,
  Layers3,
  Loader2,
  Lock,
  MousePointer2,
  Play,
  Search,
  Send,
  Sparkles,
  Unlock,
  X,
} from "lucide-react";
import { presetAsAsset, presetThumbUrl, type VfxPreset } from "./vfxPresets";
import { useVfxPresets } from "./useVfxPresets";
import { LibraryPreview, type LibrarySelection, type OpenLibraryItem } from "./vfx/LibraryPreview";
import {
  openPlansDialog,
  presetBlockLabel,
  presetDescription,
  presetErrorText,
  presetName,
  presetTagLabels,
  presetSecondaryCreditPrice,
  presetStateHint,
  unlockPreset,
} from "./presets";
import type {
  ActorRole,
  Asset,
  EffectSource,
  SceneAudioClip,
  VfxCategory,
} from "./types";
import AssetThumb from "./AssetThumb";
import { openContextMenu, type ContextMenuEntry } from "./ContextMenu";
import { apiJson, post } from "./coreApi";
import { ALL_PROJECTS_ID, getEffectiveProjectId, projectDraftKey, projectNameById, useProjects } from "./projects";
import { clearActiveStudioDrag, dispatchSendAssetToScene, startStudioDrag } from "./studioDragBridge";
import { contentIncludes, tagLabels, tc, useT } from "./i18n";
import { localizeVfxCategory } from "./i18nTerms";
import "./library.css";

const filters: ReadonlyArray<{ label: string; category: VfxCategory | null }> = [
  { label: "全部", category: null }, // i18n-ignore: filter key compared with state and category data
  { label: "战斗", category: "战斗特效" }, // i18n-ignore: filter key compared with state and category data
  { label: "环境", category: "环境特效" }, // i18n-ignore: filter key compared with state and category data
  { label: "交互", category: "交互特效" }, // i18n-ignore: filter key compared with state and category data
];
type Filter = (typeof filters)[number]["label"];

export default function AssetLibrary({
  onAdd,
  onPreview,
  activeAssetId,
  preparingAssetId,
  customAssets = [],
  onOpenEffect,
  onPlaceLibrary,
  onOpenFinished,
  headerAction,
}: {
  onAdd: (id: string) => void;
  onPreview: (id: string) => Promise<void>;
  activeAssetId?: string;
  preparingAssetId?: string;
  onAddActor?: (assetId: string, name: string, role: ActorRole) => void;
  onAddAudio?: (audio: Omit<SceneAudioClip, "id">) => void;
  currentFrame?: number;
  customAssets?: Asset[];
  onOpenEffect: (effect: EffectSource) => void;
  onPlaceLibrary: OpenLibraryItem;
  onOpenFinished: (effect: FinishedEffect) => void;
  headerAction?: ReactNode;
}) {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  const activeProjects = projectsSnap.projects.filter((p) => !p.archived);
  const customOwnerMap = useMemo(() => {
    const map = new Map<string, string>();
    const effective = getEffectiveProjectId();
    for (const c of customAssets) map.set(c.id, effective);
    return map;
  }, [customAssets, projectsSnap.selectedProjectId, projectsSnap.activeProjectId]);

  function moveCustomVfxToProject(asset: Asset, targetProjectId: string) {
    const base = "asset-studio.v1.vfx-lab-draft";
    const srcKey = projectDraftKey(base);
    const dstKey = projectDraftKey(base, targetProjectId);
    if (srcKey === dstKey) return;
    try {
      const dstRaw = localStorage.getItem(dstKey);
      const dstObj = dstRaw ? JSON.parse(dstRaw) : { version: 1, name: "", items: [], customAssets: [] };
      const existing: Asset[] = Array.isArray(dstObj.customAssets) ? dstObj.customAssets : [];
      if (!existing.some((x) => x.id === asset.id)) {
        dstObj.customAssets = [asset, ...existing];
        localStorage.setItem(dstKey, JSON.stringify(dstObj));
      }
      const srcRaw = localStorage.getItem(srcKey);
      if (srcRaw) {
        const srcObj = JSON.parse(srcRaw);
        if (Array.isArray(srcObj.customAssets)) {
          srcObj.customAssets = srcObj.customAssets.filter((x: Asset) => x.id !== asset.id);
          localStorage.setItem(srcKey, JSON.stringify(srcObj));
        }
      }
      window.dispatchEvent(new StorageEvent("storage", { key: srcKey }));
    } catch (err) {
      setAiErr(err instanceof Error ? err.message : t("移动失败"));
    }
  }
  const [query, setQuery] = useState("");
  const [filter, setFilter] = useState<Filter>("全部"); // i18n-ignore: filter key
  const [unlockingId, setUnlockingId] = useState<string | null>(null);
  const [activeTag, setActiveTag] = useState<string | null>(null);
  const [dragId, setDragId] = useState<string | null>(null);
  const [aiErr, setAiErr] = useState("");

  // The finished presets are what ships with the app and the cloud catalogue (src/vfxPresets.ts); the user's own effects come first.
  const { presets, store, skipped, reload } = useVfxPresets();
  const byAsset = useMemo(() => new Map(presets.map((p) => [p.assetId, p])), [presets]);
  const [presetNotice, setPresetNotice] = useState("");
  const [preview, setPreview] = useState<LibrarySelection>();
  const [pending, setPending] = useState<{ id: string }>();
  async function showAsset(id: string) {
    const request = { id };
    setPending(request);
    try {
      await onPreview(id);
    } finally {
      setPending((active) => active === request ? undefined : active);
    }
  }
  const allAssets = useMemo(
    () => [
      ...customAssets,
      ...presets.map(presetAsAsset),
    ],
    [customAssets, presets],
  );
  // What to show for a tag value (the value itself is what filtering compares): the preset's own text in the interface
  // language, else English, else the bundled catalogue; "" when only Chinese is left in a non-Chinese interface.
  const tagText = useMemo(() => {
    const shown = new Map<string, string>();
    const fromPresets = new Set<string>();
    for (const preset of presets) {
      presetTagLabels(preset).forEach((text, index) => {
        const tag = preset.tags?.[index];
        if (!tag) return;
        fromPresets.add(tag);
        if (text && !shown.has(tag)) shown.set(tag, text);
      });
    }
    // A tag the user typed on their own asset is shown as typed (translated when the catalogue knows it).
    return (tag: string) => shown.get(tag) ?? (fromPresets.has(tag) ? tagLabels(undefined, [tag])[0] : tc(tag));
  }, [presets, t]); // t changes with the interface language
  const isPaid = (asset: Asset) => {
    const p = byAsset.get(asset.id);
    return p?.tier === "paid";
  };
  const activeCategory = filters.find((item) => item.label === filter)?.category ?? null;
  const { tagCounts, availableTags } = useMemo(() => {
    const counts = new Map<string, number>();
    const customTags = new Set<string>();
    for (const asset of customAssets) {
      if (activeCategory && asset.category !== activeCategory) continue;
      for (const tag of asset.tags ?? []) {
        customTags.add(tag);
      }
    }
    for (const asset of allAssets) {
      if (activeCategory && asset.category !== activeCategory) continue;
      for (const tag of asset.tags ?? []) {
        counts.set(tag, (counts.get(tag) ?? 0) + 1);
      }
    }
    const tags = Array.from(counts.entries())
      .sort((a, b) => {
        const ca = customTags.has(a[0]) ? 1 : 0;
        const cb = customTags.has(b[0]) ? 1 : 0;
        if (cb !== ca) return cb - ca;
        return b[1] - a[1] || a[0].localeCompare(b[0], "zh-CN");
      })
      .map(([tag]) => tag)
      .filter((tag) => tagText(tag))
      .slice(0, 12);
    return { tagCounts: counts, availableTags: tags };
  }, [allAssets, customAssets, activeCategory, tagText]);
  const selectedTag = activeTag && tagCounts.has(activeTag) ? activeTag : null;
  const search = query.trim().toLocaleLowerCase();
  const { items: releases, missing: releasesMissing, error: finishedError } = useFinishedVfx(projectsSnap.selectedProjectId || projectsSnap.activeProjectId);
  const [shelf,setShelf] = useState<"finished"|"catalogue">("finished");
  const showFinished = releases.length > 0 && shelf === "finished";
  const filteredReleases = releases.filter(row => !search ||
    [row.name,row.brief,row.runId].some(text=>text.toLocaleLowerCase().includes(search)));
  // What a preset is for this account comes from the cloud (access, state, price).
  function presetInfo(asset: Asset) {
    const preset = byAsset.get(asset.id);
    if (!preset) return { preset: undefined, isPremium: false, locked: false, unlocked: true, cost: 0, blocked: "" };
    const premium = isPaid(asset);
    return {
      preset,
      isPremium: premium,
      locked: preset.state === "locked",
      expired: preset.state === "expired",
      onlineRequired: preset.state === "online_required",
      unlocked: premium && preset.state !== "locked" && preset.state !== "login" && preset.state !== "expired" && preset.state !== "online_required",
      cost: preset.price ?? 0,
      secondaryPrice: presetSecondaryCreditPrice(preset),
      blocked: presetBlockLabel(preset),
      hint: presetStateHint(preset),
    };
  }
  async function unlock(preset: VfxPreset) {
    setPresetNotice("");
    try {
      await unlockPreset(preset);
    } catch (error) {
      setPresetNotice(presetErrorText(error));
    }
  }


  const visible = useMemo(
    () =>
      allAssets.filter((asset: Asset) => {
        const assetTags = asset.tags ?? [];
        const preset = byAsset.get(asset.id);
        return (
          (!activeCategory || asset.category === activeCategory) &&
          (!selectedTag || assetTags.includes(selectedTag)) &&
          (!search ||
            [asset.name, asset.category, ...assetTags, asset.description, ...(preset ? [presetName(preset), presetDescription(preset)] : [])]
              .some((text) => contentIncludes(text, search)))
        );
      }),
    [allAssets, byAsset, activeCategory, selectedTag, search, t],
  );

  async function openSource(file: File) {
    setAiErr("");
    try {
      onOpenEffect(await apiJson<EffectSource>("/production/vfx/source",post(JSON.parse(await file.text()))));
    } catch(e) {
      setAiErr(e instanceof SyntaxError ? t("请选择有效的 source.json 文件") : e instanceof Error ? e.message : t("特效导入失败"));
    }
  }

  return (
    <aside className="asset-library" aria-label={t("特效资产库")}>
      <header className="asset-library-heading">
        <h2>
          <Boxes aria-hidden="true" size={17} strokeWidth={1.7} />
          {t("特效资产库")}
        </h2>
        <span title={t("资产库")}>
          {showFinished ? `${filteredReleases.length}/${releases.length}` : visible.length === allAssets.length
            ? String(allAssets.length).padStart(2, "0")
            : `${visible.length}/${allAssets.length}`}
        </span>
        <label className="vfx-upload">{t("打开源文件")}<input type="file" accept=".json" onChange={e=>{const file=e.target.files?.[0]; if(file)void openSource(file); e.target.value=""}}/></label>
        {headerAction}
      </header>
      {store?.loggedIn && store.online === false && (
        <p className="mo-status-line" role="status">
          <span className="dot" />
          <span>{t("当前离线，只能使用已下载到本机的素材。")}</span>
          <button type="button" className="btn btn-quiet" onClick={() => reload(true)}>{t("重试")}</button>
        </p>
      )}
      {presetNotice && <p className="asset-ai-err">{presetNotice}</p>}
      {skipped && <p className="mo-status-line" role="status"><span className="dot" /><span>{skipped}</span></p>}
      {releasesMissing > 0 && <p className="mo-status-line" role="status"><span className="dot" /><span>{t("有 {n} 个已完成的特效找不到文件，没有列出。", { n: releasesMissing })}</span></p>}
      {finishedError && <p className="asset-ai-err" role="alert">{finishedError}</p>}
      {aiErr && <p className="asset-ai-err">{aiErr}</p>}
      <div className="asset-library-filters">
        {releases.length > 0 && (
          <div className="lib-mode-tabs finished-vfx-picker" role="group" aria-label={t("特效资产库")}>
            <button type="button" className={showFinished?"active":""} aria-pressed={showFinished}
              onClick={()=>setShelf("finished")}>{t("已入库")} {releases.length}</button>
            <button type="button" className={showFinished?"":"active"} aria-pressed={!showFinished}
              onClick={()=>setShelf("catalogue")}>{t("素材库")}</button>
          </div>
        )}
        <div className="asset-library-search">
          <Search size={14} aria-hidden="true" />
          <input
            aria-label={t("搜索资产…")}
            value={query}
            placeholder={t("搜索资产…")}
            onChange={(event) => setQuery(event.target.value)}
          />
          {query && (
            <button
              type="button"
              onClick={() => setQuery("")}
              title={t("清空搜索")}
              aria-label={t("清空搜索")}
            >
              <X size={13} />
            </button>
          )}
        </div>
        {!showFinished && <>
        <div className="asset-filter-row" role="group" aria-label={t("特效主分类")}>
          {filters.map(({ label, category }) => (
            <button
              key={label}
              type="button"
              title={category ? tc(category) : t("全部")}
              aria-pressed={filter === label}
              onClick={() => {
                setFilter(label);
                setActiveTag(null);
              }}
            >
              {label === "全部"
                ? t("全部")
                : label === "战斗"
                  ? t("战斗")
                  : label === "环境"
                    ? t("环境")
                    : t("交互")}
            </button>
          ))}
        </div>
        {availableTags.length > 0 && (
          <div className="asset-tag-row" role="group" aria-label={t("特效标签筛选")}>
            {availableTags.map((tag) => (
              <button
                key={tag}
                type="button"
                className="asset-tag-chip"
                aria-pressed={selectedTag === tag}
                onClick={() => setActiveTag((prev) => (prev === tag ? null : tag))}
              >
                #{tagText(tag)}
              </button>
            ))}
          </div>
        )}
        </>}
      </div>
      <div className="asset-library-scroll" key={showFinished ? "finished" : "assets"}>
        <div className={"asset-library-grid" + (showFinished ? " finished-vfx-grid" : "")}>
          {showFinished ? filteredReleases.map((effect, i)=>(
            <FinishedTile key={effect.id} effect={effect} eager={i<6} onOpen={onOpenFinished}/>
          )) : visible.map((asset) => {
            const rawTags = (asset.tags ?? []).filter((tag) => tagText(tag));
            const cardTags = rawTags[0] && rawTags[0].length > 2 ? rawTags.slice(0, 1) : rawTags.slice(0, 2);
            const info = presetInfo(asset);
            const loading = pending?.id === asset.id || preparingAssetId === asset.id;
            const preset = info.preset;
            const isLocked = info.locked || info.expired || info.onlineRequired || preset?.state === "login";
            const label = preset ? presetName(preset) : tc(asset.name);
            const description = preset ? presetDescription(preset) : tc(asset.description);
            const inspect = () => setPreview({ asset, label, description, presetId: preset?.assetId });
            const badgeClass = info.onlineRequired
              ? "as-vfx-price-badge is-online"
              : info.expired
                ? "as-vfx-price-badge is-expired"
                : "as-vfx-price-badge is-locked";
            return (
              <div
                key={asset.id}
                className={`as-vfx-tile-wrap ${isLocked ? "is-locked" : ""}`}
              >
                <button
                  type="button"
                  className={
                    "asset-tile" + (dragId === asset.id ? " is-dragging" : "")
                  }
                  aria-label={t("打开特效 {name}", { name: label })}
                  aria-pressed={asset.id === activeAssetId}
                  aria-busy={loading}
                  title={
                    info.hint
                      ? t("{desc} · {hint}", { desc: description, hint: info.hint })
                      : t("{desc} · {hint}", { desc: description, hint: t("单击切换预览，拖入可叠加") })
                  }
                  draggable
                  onDragStart={(event) => {
                    startStudioDrag(event, {
                      kind: "vfx",
                      id: asset.id,
                      name: asset.name,
                      color: asset.color,
                    });
                    setDragId(asset.id);
                  }}
                  onDragEnd={() => {
                    setDragId(null);
                    clearActiveStudioDrag();
                  }}
                  onContextMenu={(e) => {
                    const displayName = label;
                    const isCustom = customOwnerMap.has(asset.id);
                    const ownerId = customOwnerMap.get(asset.id);
                    const moveSubmenu: ContextMenuEntry[] = isCustom && activeProjects.length > 0
                      ? [
                          { type: "divider" },
                          {
                            type: "submenu",
                            label: t("移动到项目"),
                            icon: <FolderInput size={13} />,
                            items: activeProjects.map((p) => ({
                              label: p.name,
                              checked: ownerId === p.id,
                              disabled: ownerId === p.id,
                              onClick: () => moveCustomVfxToProject(asset, p.id),
                            })),
                          },
                        ]
                      : [];
                    openContextMenu(e, [
                      { type: "header", label: displayName },
                      { label: t("三维预览"), icon: <Play size={13}/>, onClick: inspect },
                      {
                        label: t("添加到当前特效预览"),
                        icon: <Sparkles size={13} />,
                        onClick: () => onAdd(asset.id),
                      },
                      {
                        label: t("发送到场景合成（并切换）"),
                        icon: <Send size={13} />,
                        onClick: () =>
                          dispatchSendAssetToScene(
                            { kind: "vfx", id: asset.id, name: asset.name, color: asset.color },
                            true,
                          ),
                      },
                      {
                        label: t("加入场景合成（留在本页）"),
                        icon: <Layers3 size={13} />,
                        onClick: () =>
                          dispatchSendAssetToScene(
                            { kind: "vfx", id: asset.id, name: asset.name, color: asset.color },
                            false,
                          ),
                      },
                      ...moveSubmenu,
                      { type: "divider" },
                      {
                        label: t("复制特效 ID"),
                        icon: <Copy size={13} />,
                        onClick: () => void navigator.clipboard?.writeText(asset.id),
                      },
                    ]);
                  }}
                  onClick={() => void showAsset(asset.id)}
                >
                  <span className="asset-tile-cover">
                    <AssetThumb color={asset.color} graph={asset.vfx} thumbUrl={preset ? presetThumbUrl(preset) : undefined} />
                    {isLocked || preset?.state === "offline" ? (
                      <span className={badgeClass} title={info.hint || info.blocked}>
                        <Lock size={9} />
                        <span className="as-vfx-badge-text">{info.blocked}</span>
                      </span>
                    ) : info.isPremium ? (
                      <span className="as-vfx-price-badge is-unlocked" title={t("商业授权有效期内可用")}>
                        <Check size={9} />
                        <span className="as-vfx-badge-text">{t("已解锁")}</span>
                      </span>
                    ) : null}
                    <span className="asset-tile-add">
                      {loading ? (
                        <Loader2 className="spin" size={14} aria-label={t("读取中…")} />
                      ) : dragId === asset.id ? (
                        <Check size={12} />
                      ) : (
                        <Play size={12} />
                      )}
                    </span>
                  </span>
                  <span className="asset-tile-caption">
                    <strong>{label}</strong>
                    <span className="asset-tile-meta">
                      <i style={{ backgroundColor: asset.color }} />
                      <span>{localizeVfxCategory(asset.category)}</span>
                      {!preset && <em className="asset-tile-tag">{t("项目")}</em>}
                      {preset?.tier === "free" && !isLocked && <em className="asset-tile-tag">{t("免费")}</em>}
                      {showProjectName && customOwnerMap.get(asset.id) && (
                        <span className="proj-row-badge" title={projectNameById(customOwnerMap.get(asset.id))}>
                          {projectNameById(customOwnerMap.get(asset.id))}
                        </span>
                      )}
                      {cardTags.map((tag) => (
                        <em key={tag} className="asset-tile-tag">
                          {tagText(tag)}
                        </em>
                      ))}
                    </span>
                  </span>
                </button>
                <button type="button" className="fx-library-inspect" onClick={inspect}
                  aria-label={t("三维预览 {name}", { name: label })}>
                  <Play size={12}/>{t("三维预览")}
                </button>
                {info.onlineRequired && (
                  <button
                    type="button"
                    className="as-vfx-unlock-bar"
                    title={t("付费内容需要联网使用，请联网后重试")}
                    onClick={() => reload(true)}
                  >
                    <span className="as-vfx-unlock-label">{t("重试")}</span>
                  </button>
                )}
                {info.expired && (
                  <button
                    type="button"
                    className="as-vfx-unlock-bar"
                    title={info.hint}
                    onClick={() => openPlansDialog()}
                  >
                    <Lock size={10} />
                    <span className="as-vfx-unlock-label">{t("续费商业授权")}</span>
                  </button>
                )}
                {info.locked && preset?.access === "credits" && (
                  <button
                    title={t("商业授权有效期内一次性解锁并使用，续费后自动恢复，无需重复扣点。")}
                    type="button"
                    className="as-vfx-unlock-bar"
                    disabled={unlockingId === asset.id}
                    onClick={async (e) => {
                      e.stopPropagation();
                      setUnlockingId(asset.id);
                      try {
                        await unlock(preset);
                      } finally {
                        setUnlockingId(null);
                      }
                    }}
                  >
                    <Unlock size={10} />
                    <span className="as-vfx-unlock-label">
                      {unlockingId === asset.id ? "…" : t("解锁 · {cost} 点", { cost: info.cost })}
                    </span>
                  </button>
                )}
                {info.locked && preset?.access === "plan" && (
                  <button
                    type="button"
                    className="as-vfx-unlock-bar"
                    title={info.hint}
                    onClick={() => openPlansDialog()}
                  >
                    <Lock size={10} />
                    <span className="as-vfx-unlock-label">
                      {t("需要商业授权")}
                      {info.secondaryPrice != null ? (
                        <>
                          {" "}
                          <span className="as-vfx-price-secondary">·{t("{price} 点", { price: info.secondaryPrice })}</span>
                        </>
                      ) : null}
                    </span>
                  </button>
                )}
              </div>
            );
          })}
        </div>
        {(showFinished?filteredReleases:visible).length === 0 && (
          <div className="asset-library-empty">
            <Search size={20} />
            <p>{t("没有匹配的资产")}</p>
            <button
              type="button"
              onClick={() => {
                setFilter("全部"); // i18n-ignore: filter key
                setActiveTag(null);
                setQuery("");
              }}
            >
              {t("查看全部资产")}
            </button>
          </div>
        )}
      </div>
      {preview && <LibraryPreview choice={preview} close={() => setPreview(undefined)} open={onPlaceLibrary}/>}
      <footer className="asset-library-footer">
        <span className="asset-library-grip">
          <Grip size={13} aria-hidden="true" />
        </span>
        <span>{showFinished?t("悬停预览，点击打开编辑"):t("单击切换预览，拖入可叠加")}</span>
        <MousePointer2 size={12} aria-hidden="true" />
      </footer>
    </aside>
  );
}
