import { useEffect, useState } from "react";
import { Box, ChevronDown, Copy, Link2, Play, Plus, RefreshCw, Search, X } from "lucide-react";
import AssetThumb from "../AssetThumb";
import { getAssetThumbnail } from "../assetThumbCache";
import { openContextMenu, type ContextMenuEntry } from "../ContextMenu";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import { buildMoveToProjectEntry } from "../projectMenu";
import { sceneAudioEngine } from "../audioEngine";
import { formatNumber, tc, tcName, useT } from "../i18n";
import { localizeVfxCategory } from "../i18nTerms";
import { VFX_CATEGORIES } from "../library";
import { presetErrorText, presetName } from "../presets";
import { isPresetId, presetThumbUrl } from "../vfxPresets";
import type { VfxCategory } from "../types";
import { WEIGHTS, classLabel, materialAvailable, materialChoiceLabel, weightLabel, type SoundClass } from "../sfx/model";
import { fNum, inferActorRole, isAnimatedModel, type AssetsTab } from "./model";
import { useDirectorContext } from "./useDirector";

function ModelThumb({ assetId, name }: { assetId: string; name: string }) {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    void getAssetThumbnail(assetId).then((res) => {
      if (alive && res) setUrl(res);
    });
    return () => {
      alive = false;
    };
  }, [assetId]);
  if (url) return <img src={url} alt={name} loading="lazy" />;
  return <Box className="i thumb-ph" aria-hidden />;
}

function Wave({ values }: { values: number[] }) {
  const bars = values.slice(0, 32);
  const w = 100 / Math.max(1, bars.length);
  return (
    <svg className="wave" viewBox="0 0 100 12" preserveAspectRatio="none" aria-hidden="true">
      <path
        d={bars
          .map((amp, i) => {
            const h = Math.max(1, Math.min(12, amp * 12));
            return `M${(i * w).toFixed(2)} ${((12 - h) / 2).toFixed(2)}h${(w * 0.6).toFixed(2)}v${h.toFixed(2)}h-${(w * 0.6).toFixed(2)}z`;
          })
          .join("")}
      />
    </svg>
  );
}

/** Assets drawer: the content browser docked in the drawer column. Cards drag onto the stage or the sound lane. */
export default function DirectorAssets() {
  const t = useT();
  const projectsSnap = useProjects();
  const showProjectName = projectsSnap.selectedProjectId === ALL_PROJECTS_ID;
  const d = useDirectorContext();
  const { studio, frame } = d;
  const tabs: Array<{ id: AssetsTab; label: string; n: number }> = [
    { id: "models", label: t("3D 模型"), n: d.collapsedModels.length },
    { id: "animated", label: t("动作角色"), n: d.animatedModelsCount },
    { id: "vfx", label: t("特效"), n: d.allVfxAssets.length },
    { id: "sfx", label: t("音效"), n: d.sfxLibrary.length },
  ];
  const tab = d.assetsTab;
  const [presetsOpen, setPresetsOpen] = useState(false);
  const showPresets = presetsOpen || d.sfxLibrary.length === 0;
  const loading = tab === "sfx" ? d.sfxLoading : d.modelsLoading;
  /** A class sound is rendered only after the material (when the class has any) and the weight are chosen. */
  const openSoundChoice = (e: React.MouseEvent, cls: SoundClass) => {
    const weights = (material: string): ContextMenuEntry[] => WEIGHTS.map((weight) => ({
      label: weightLabel(weight),
      onClick: () => void d.generateSingleSfx("", classLabel(cls.id), frame, "sfx", 1.8, { soundClass: cls.id, material, weight }),
    }));
    openContextMenu(e, cls.materials.length
      ? [{ type: "header", label: t("材质") }, ...cls.materials.map((m): ContextMenuEntry => ({
          type: "submenu", label: materialChoiceLabel(cls, m), disabled: !materialAvailable(cls, m), items: weights(m),
        }))]
      : [{ type: "header", label: t("轻重") }, ...weights("")]);
  };
  return (
    <section className="plate drawer assets" aria-label={t("资产库")}>
      <div className="plate-head">
        <span className="plate-title">{t("资产库")}</span>
        <span className="spacer" />
        {tab !== "vfx" && (
          <button
            type="button"
            className="ibtn"
            onClick={() => void (tab === "sfx" ? d.refreshSfxLibrary() : d.refreshModels())}
            title={tab === "sfx" ? t("刷新音效库") : t("刷新模型资产库")}
            aria-label={tab === "sfx" ? t("刷新音效库") : t("刷新模型资产库")}
          >
            <RefreshCw className={`i${loading ? " spin" : ""}`} aria-hidden />
          </button>
        )}
        <button
          type="button"
          className="ibtn"
          onClick={() => d.setDrawer("outline")}
          title={t("收起内容浏览器 ({shortcut})", { shortcut: "Esc" })}
          aria-label={t("收起内容浏览器 ({shortcut})", { shortcut: "Esc" })}
        >
          <X className="i" aria-hidden />
        </button>
      </div>
      <div className="drawer-tools">
        <div className="chips" role="tablist" aria-label={t("资产库")}>
          {tabs.map((it) => (
            <button
              key={it.id}
              type="button"
              role="tab"
              aria-selected={tab === it.id}
              className={`chip${tab === it.id ? " is-active" : ""}`}
              onClick={() => d.setAssetsTab(it.id)}
            >
              {it.label}
              <span className="n">{it.n}</span>
            </button>
          ))}
        </div>
        <label className="input search-field">
          <Search className="i sm" aria-hidden />
          <input
            type="search"
            value={d.searchQuery}
            onChange={(e) => d.setSearchQuery(e.target.value)}
            placeholder={
              tab === "models" || tab === "animated"
                ? t("搜索 3D 模型 / 动作角色…")
                : tab === "vfx"
                  ? t("搜索 VFX 特效预设…")
                  : t("搜索 SFX 音效…")
            }
          />
        </label>
        {tab === "vfx" && (
          <select
            className="fill"
            value={d.vfxCatFilter}
            aria-label={t("特效分类")}
            onChange={(e) => d.setVfxCatFilter(e.target.value as "all" | VfxCategory)}
          >
            <option value="all">{t("全部")}</option>
            {VFX_CATEGORIES.map((cat) => (
              <option key={cat} value={cat}>
                {localizeVfxCategory(cat)}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="drawer-body">
        {(tab === "models" || tab === "animated") && (
          <>
            <div className="cards">
              {d.filteredModels.map((model) => {
                const animated = isAnimatedModel(model);
                return (
                  <button
                    key={model.id}
                    type="button"
                    className="card"
                    draggable
                    onDragStart={(e) =>
                      d.startAssetDrag(e, { kind: "model", id: model.id, name: model.name, role: inferActorRole(model) })
                    }
                    onClick={() => d.addModelToStage(model)}
                    onContextMenu={(e) => {
                      const moveEntry = buildMoveToProjectEntry("asset", [model.id], model.projectId, {
                        onMoved: (projName, count) => {
                          void d.refreshModels();
                          d.onNotice?.(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
                        },
                        onError: d.onError,
                      });
                      openContextMenu(e, [
                        { type: "header", label: t("模型 · {name}", { name: model.name }) },
                        { label: t("放入 3D 舞台"), icon: <Plus size={13} />, onClick: () => d.addModelToStage(model) },
                        ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
                        {
                          label: t("复制资产 ID"),
                          icon: <Copy size={13} />,
                          onClick: () => {
                            void navigator.clipboard?.writeText(model.id);
                            d.onNotice?.(t("已复制资产 ID：{id}", { id: model.id }));
                          },
                        },
                      ]);
                    }}
                    title={t("点击放置或向上拖拽到 3D 导演监视器（支持右键菜单）")}
                  >
                    <span className="thumb">
                      <ModelThumb assetId={model.id} name={model.name} />
                      {animated ? (
                        <span className="tag badge">{t("▶ 动作")}</span>
                      ) : model.roundCount && model.roundCount > 1 ? (
                        <span className="tag badge">{t("{n} 版", { n: model.roundCount })}</span>
                      ) : null}
                    </span>
                    <span className="info">
                      <span className="title" title={tcName(model.name)}>{tcName(model.name)}</span>
                      <span className="meta">{animated ? t("带骨架 · 可挂载 VFX") : model.source || t("GLB 模型")}</span>
                      {showProjectName && model.projectId && (
                        <span className="proj-row-badge proj-card-badge" title={projectNameById(model.projectId)}>
                          {projectNameById(model.projectId)}
                        </span>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
            {d.filteredModels.length === 0 && (
              <div className="empty">
                <span className="b">
                  {tab === "animated"
                    ? t("暂无带动作的绑定角色，可前往「动作工坊」为 3D 模型绑定骨骼动作。")
                    : t("暂无匹配的 3D 模型资产，可前往「造模工坊」生成。")}
                </span>
                {d.onOpenTab && (
                  <div className="btn-row">
                    <button type="button" className="btn btn-secondary" onClick={() => d.onOpenTab?.("model")}>
                      {t("前往造模")}
                    </button>
                    <button type="button" className="btn btn-secondary" onClick={() => d.onOpenTab?.("motion")}>
                      {t("前往动作")}
                    </button>
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {tab === "vfx" && (
          <div className="cards">
            {d.filteredVfx.map((asset) => {
              const label = asset.preset ? presetName(asset.preset) : tc(asset.name);
              return (
              <button
                key={asset.id}
                type="button"
                className="card"
                draggable
                onDragStart={(e) => d.startAssetDrag(e, { kind: "vfx", id: asset.id, name: asset.name })}
                onClick={() => d.addVfxToStage(asset.id, 0, 0)}
                onContextMenu={(e) => {
                  const targetActor = d.selectedActor;
                  openContextMenu(e, [
                    { type: "header", label: t("特效 · {name}", { name: label }) },
                    { label: t("放入 3D 舞台中心"), icon: <Plus size={13} />, onClick: () => d.addVfxToStage(asset.id, 0, 0) },
                    ...(targetActor
                      ? [
                          {
                            label: t("放入并挂载到「{name}」骨骼…", { name: targetActor.name }),
                            icon: <Link2 size={13} />,
                            onClick: () => d.addVfxToStage(asset.id, targetActor.x, targetActor.z),
                          },
                        ]
                      : []),
                    {
                      label: t("复制特效 ID"),
                      icon: <Copy size={13} />,
                      onClick: () => {
                        void navigator.clipboard?.writeText(asset.id);
                        d.onNotice?.(t("已复制特效 ID：{id}", { id: asset.id }));
                      },
                    },
                  ]);
                }}
                title={t("点击添加或向上拖拽到 3D 监视器（支持右键菜单）")}
              >
                <span className="thumb fx">
                  <AssetThumb kind={asset.kind} color={asset.color} assetId={asset.id} graph={asset.vfx} thumbUrl={asset.preset ? presetThumbUrl(asset.preset) : undefined} />
                </span>
                <span className="info">
                  <span className="title" title={label}>{label}</span>
                  <span className="meta">{localizeVfxCategory(asset.category)}</span>
                </span>
              </button>
              );
            })}
          </div>
        )}

        {tab === "sfx" && (
          <>
            {d.sfxClasses.length > 0 && (
              <>
                <button
                  type="button"
                  className="grp-head presets-head"
                  aria-expanded={showPresets}
                  onClick={() => setPresetsOpen((v) => !v)}
                >
                  <ChevronDown className={`i disc${showPresets ? "" : " is-closed"}`} aria-hidden />
                  <span className="grp-title">{t("按类别生成：")}</span>
                  <span className="count">{d.sfxClasses.length}</span>
                </button>
                {showPresets && (
                  <div className="chips">
                    {d.sfxClasses.map((cls) => (
                      <button
                        key={cls.id}
                        type="button"
                        className="chip outline"
                        disabled={d.quickSfxBusy}
                        aria-haspopup="menu"
                        title={t("选择材质与轻重后生成")}
                        onClick={(e) => openSoundChoice(e, cls)}
                      >
                        <Plus className="i xs" aria-hidden />
                        {classLabel(cls.id)}
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}
            {d.onOpenTab && (
              <button type="button" className="btn btn-quiet block-start" onClick={() => d.onOpenTab?.("sfx")}>
                {t("打开音效工坊")}
              </button>
            )}
            <div className="list sfx-list">
              {d.filteredSfx.map((sfx) => (
                <div
                  key={sfx.id}
                  className="row sfx-row"
                  draggable
                  onDragStart={(e) =>
                    d.startAssetDrag(e, {
                      kind: "sfx",
                      id: sfx.id,
                      name: sfx.name,
                      url: sfx.url,
                      durationSec: sfx.durationSec,
                      category: sfx.category,
                      waveform: sfx.waveform,
                    })
                  }
                  onContextMenu={(e) => {
                    const moveEntry = buildMoveToProjectEntry("audio", [sfx.id], sfx.projectId, {
                      onMoved: (projName, count) => {
                        void d.refreshSfxLibrary();
                        d.onNotice?.(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
                      },
                      onError: d.onError,
                    });
                    openContextMenu(e, [
                      { type: "header", label: t("音效 · {name}", { name: sfx.name }) },
                      { label: t("立即试听"), icon: <Play size={13} />, onClick: () => void sceneAudioEngine.audition(sfx.url, 0.9).catch((err) => d.onError?.(err instanceof Error ? err.message : t("音频解码或加载失败"))) },
                      { label: t("插入时间轴 F{frame}", { frame: fNum(frame) }), icon: <Plus size={13} />, onClick: () => d.addSfxToTimeline(sfx, frame) },
                      ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
                      {
                        label: t("复制音效名称"),
                        icon: <Copy size={13} />,
                        onClick: () => {
                          void navigator.clipboard?.writeText(sfx.name);
                          d.onNotice?.(t("已复制：{name}", { name: sfx.name }));
                        },
                      },
                    ]);
                  }}
                  title={t("向下拖拽到 Sequencer 音效轨，或右键快捷操作")}
                >
                  <span className="sfx-main">
                    <span className="name" title={tcName(sfx.name)}>{tcName(sfx.name)}</span>
                    {showProjectName && sfx.projectId && (
                      <span className="proj-row-badge" title={projectNameById(sfx.projectId)}>
                        {projectNameById(sfx.projectId)}
                      </span>
                    )}
                    <Wave values={sfx.waveform} />
                  </span>
                  <span className="meta">{formatNumber(sfx.durationSec, { style: "unit", unit: "second", unitDisplay: "narrow", maximumFractionDigits: 1 })}</span>
                  <span className="trail">
                    <button
                      type="button"
                      className="ibtn cmp"
                      onClick={() => void sceneAudioEngine.audition(sfx.url, 0.9).catch((err) => d.onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")))}
                      title={t("试听")}
                      aria-label={t("试听")}
                    >
                      <Play className="i sm" aria-hidden />
                    </button>
                    <button
                      type="button"
                      className="ibtn cmp"
                      onClick={() => d.addSfxToTimeline(sfx, frame)}
                      title={t("插入 F{frame}", { frame: fNum(frame) })}
                      aria-label={t("插入 F{frame}", { frame: fNum(frame) })}
                    >
                      <Plus className="i sm" aria-hidden />
                    </button>
                  </span>
                </div>
              ))}
              {d.filteredSfx.length === 0 && (
                <div className="grp-empty">{t("音效库暂无已生成音频，请点击上方预设一键合成，或点击「✨ AI 自动卡点配音」。")}</div>
              )}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
