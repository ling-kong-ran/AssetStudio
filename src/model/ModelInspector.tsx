import { useEffect, useMemo, useState, type ReactNode } from "react";
import {
  AlertTriangle, Bone, Box, Check, CheckCircle2, ChevronDown, CircleAlert, Download, Eye, EyeOff, FolderOpen, History, Info,
  Loader2, PackageCheck, Sparkles, Stethoscope, X, XCircle,
} from "lucide-react";
import { formatDate, formatNumber, formatRelativeTime, tc, tcName, useT } from "../i18n";
import type { ModelInfo } from "../ModelViewer";
import { budgetCategories, gameBudgets, inspectGlb, type BudgetCategory } from "../ModelDelivery";
import { apiJson, saveMaster, type ModelMasters, type AssetRevision, type PublishTarget } from "../coreApi";
import type { ProductionAsset } from "../useProduction";
import type { EngineVersions } from "./deliveredVersions";
import type { JointTryoutState } from "../JointTryout";
import { jointKindLabel } from "../modelJoints";
import type { EngineFolders } from "./deliveryPrefs";
import { Prop, Section, Select } from "../shell/Plate";
import { LicenceNoticeLine } from "../LicenceNoticeLine";
import { AutoRigSection, type AutoRigState } from "./AutoRig";

export const ENGINE_LABELS: Record<PublishTarget, string> = {
  blender: "Blender",
  godot: "Godot",
  unity: "Unity",
  unreal: "Unreal",
};

export interface InspectReport {
  mesh_count?: number;
  total_vertices?: number;
  total_triangles?: number;
  part_names?: string[];
  has_rig?: boolean;
  has_animations?: boolean;
}

type Sections = { collapsed: (id: string) => boolean; set: (id: string, collapsed: boolean) => void; toggle: (id: string) => void };

/** Short triangle count for list rows: "18.6k". */
function kTris(n: number) {
  return n >= 1000 ? `${formatNumber(n / 1000, { maximumFractionDigits: 1 })}k` : formatNumber(n);
}

function ago(seconds: number) {
  const diff = Math.round(Date.now() / 1000 - seconds);
  if (diff < 60) return formatRelativeTime(0, "second");
  if (diff < 3600) return formatRelativeTime(-Math.round(diff / 60), "minute");
  if (diff < 86400) return formatRelativeTime(-Math.round(diff / 3600), "hour");
  if (diff < 86400 * 7) return formatRelativeTime(-Math.round(diff / 86400), "day");
  return formatDate(seconds * 1000, { dateStyle: "medium" });
}

export interface DeliveryState {
  onDerive?: (triangles: number) => Promise<void>;
  fileName?: string;
  onError?: (error: unknown) => void;
  category: BudgetCategory;
  setCategory: (c: BudgetCategory) => void;
  platform: "pc" | "mobile";
  setPlatform: (p: "pc" | "mobile") => void;
  /** Optional Agent-evaluated or user-edited triangle cap overriding the category table default. */
  customMaxTriangles?: number | null;
  lodLevels?: number[];
  onChangeMaxTriangles?: (next: number | null) => void;
  onEstimateBudget?: () => void;
  estimatingBudget?: boolean;
  engines: PublishTarget[];
  toggleEngine: (e: PublishTarget) => void;
  engineFolders: EngineFolders;
  pickProject: (e: PublishTarget) => void;
  clearProject: (e: PublishTarget) => void;
  deliveredVersions: { list: EngineVersions[]; choose: (e: PublishTarget, replaces: string | null) => void };
  publishing: string;
  onDecimateToBudget?: (targetTris: number) => void;
  decimating?: boolean;
}

export interface VersionsState {
  revisions: AssetRevision[];
  history: ProductionAsset[];
  selected: string;
  onSelect: (assetId: string) => void;
  parentName?: string;
  compareParent: boolean;
  showingParent: boolean;
  onCompare: () => void;
}

/**
 * The docked inspector of the model workshop (SPEC §3, §7): parts with visibility, try-on for rigged models,
 * delivery (budget, LOD and collider limits, engines), delivery checks, versions; 导出 and 交付 in the footer.
 * With `strip` it shrinks to a 44 px column of section icons (collapse priority 3).
 */
export default function ModelInspector({
  sections,
  strip,
  onExpand,
  info,
  bytes,
  hasModel,
  shortName,
  hiddenParts,
  onToggleHidden,
  onShowAll,
  selectedParts,
  onSelectPart,
  tryout,
  autoRig,
  delivery,
  inspect,
  versions,
  onExport,
  onDeliver,
}: {
  sections: Sections;
  strip: boolean;
  onExpand: (section: string) => void;
  info: ModelInfo | null;
  bytes: ArrayBuffer | null;
  hasModel: boolean;
  shortName: (name: string) => string;
  hiddenParts: string[];
  onToggleHidden: (part: string) => void;
  onShowAll: () => void;
  selectedParts: string[];
  onSelectPart: (part: string, opts: { ctrl: boolean; shift: boolean }) => void;
  tryout: JointTryoutState;
  autoRig: { state: AutoRigState; busy: boolean };
  delivery: DeliveryState;
  inspect: { report: InspectReport | null; busy: boolean; run: () => void };
  versions: VersionsState;
  onExport: () => void;
  onDeliver: () => void;
}) {
  const t = useT();
  const glb = useMemo(() => {
    if (!bytes) return null;
    try { return inspectGlb(bytes); } catch { return null; }
  }, [bytes]);
  const parts = info?.parts ?? [];
  const hidden = new Set(hiddenParts);
  const selectedSet = new Set(selectedParts);
  const [sources, setSources] = useState<{ id: string; files: ModelMasters } | null>(null);
  const [operation, setOperation] = useState<"engineering" | "exchange" | "derive" | null>(null);
  const id = hasModel ? versions.selected : "";
  const files = !versions.showingParent && sources?.id === id ? sources.files : null;
  useEffect(() => {
    if (!id) return;
    const controller = new AbortController();
    void apiJson<ModelMasters>("/assets/" + encodeURIComponent(id) + "/masters", { signal: controller.signal })
      .then((data) => {
        if (!controller.signal.aborted) setSources(data.available ? { id, files: data } : null);
      })
      .catch((error) => {
        if (!controller.signal.aborted) {
          setSources(null);
          delivery.onError?.(error);
        }
      });
    return () => controller.abort();
  }, [id, versions.revisions.length]);
  async function useSource(action: "engineering" | "exchange" | "derive") {
    if (!id || !files || operation) return;
    setOperation(action);
    try {
      if (action === "derive") await delivery.onDerive?.(max);
      else await saveMaster(id, action, delivery.fileName || id);
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) delivery.onError?.(error);
    } finally {
      setOperation(null);
    }
  }
  const budget = gameBudgets.categories[delivery.category];
  const max = delivery.customMaxTriangles && delivery.customMaxTriangles > 0
    ? delivery.customMaxTriangles
    : budget[delivery.platform];
  // An incomplete number is a normal part of typing. Do not replace its
  // first digit with 500 while the user is entering the next one.
  const [editingLimit, setEditingLimit] = useState<string | null>(null);
  useEffect(() => {
    setEditingLimit(null);
  }, [id, versions.showingParent, delivery.category, delivery.platform]);
  const tris = glb?.triangles ?? 0;
  const ratio = max > 0 ? tris / max : 0;
  const budgetState = ratio > 1 ? "bad" : ratio >= 0.9 ? "warn" : "ok";
  const lodLevels = delivery.lodLevels ?? (budget as { lodLevels?: number[] }).lodLevels ?? gameBudgets.lodRatios.default;
  const moving = tryout.moving;
  const unverified = moving.filter((j) => j.verified === false).length;
  const colliding = moving.filter((j) => j.verified !== false && (j.hits?.length ?? 0) > 0).length;

  type Check = { key: string; label: string; value: ReactNode; state: "ok" | "warn" | "bad" | "info" };
  const checks: Check[] = [];
  if (glb) {
    checks.push({
      key: "tris", label: t("三角面"), state: ratio > 1 ? "bad" : "ok",
      value: <><span className="num">{formatNumber(tris)}</span> / <span className="num">{formatNumber(max)}</span></>,
    });
    checks.push({ key: "normals", label: t("法线"), state: glb.missingNormals ? "warn" : "ok", value: glb.missingNormals ? t("部分缺失") : t("完整") });
    checks.push({ key: "uv", label: "UV0", state: glb.missingUv ? "warn" : "ok", value: glb.missingUv ? t("需要展开") : t("完整") });
    checks.push({ key: "refs", label: t("资源"), state: glb.externalRefs ? "warn" : "ok", value: glb.externalRefs ? t("有外部引用") : t("已嵌入") });
    if (moving.length) {
      checks.push({
        key: "joints", label: t("活动部件"), state: colliding ? "bad" : unverified ? "warn" : "ok",
        value: t("{done}/{total} 已校验", { done: moving.length - unverified, total: moving.length }),
      });
    }
  }
  const scored = checks.filter((c) => c.state !== "info");
  const passed = scored.filter((c) => c.state === "ok").length;

  const engineList: PublishTarget[] = ["blender", "godot", "unity", "unreal"];
  const deliverBlocked = !hasModel || versions.showingParent || !!delivery.publishing || delivery.engines.length === 0;

  // A skeleton can only be added to a model that has none and does not move by itself.
  const canRig = hasModel && !versions.showingParent && !!info && info.parts.length > 0 && info.bones.length === 0 && info.clips.length === 0;
  const sectionIcons: Array<{ id: string; icon: ReactNode; label: string }> = [
    { id: "parts", icon: <Box className="i" />, label: t("部件") },
    ...(canRig ? [{ id: "autorig", icon: <Bone className="i" />, label: t("自动绑骨") }] : []),
    { id: "delivery", icon: <PackageCheck className="i" />, label: t("交付") },
    { id: "checks", icon: <CheckCircle2 className="i" />, label: t("交付检查") },
    { id: "versions", icon: <History className="i" />, label: t("版本") },
  ];

  const footer = (
    <div className="plate-foot">
      <button type="button" className="btn btn-secondary has-icon" disabled={!bytes || versions.showingParent} onClick={onExport}
        title={bytes ? t("下载 GLB · {size}", { size: formatNumber(bytes.byteLength / 1048576, { style: "unit", unit: "megabyte", minimumFractionDigits: 2, maximumFractionDigits: 2 }) }) : undefined}>
        <Download className="i" />{t("导出")}
      </button>
      <button type="button" className="btn btn-primary has-icon" disabled={deliverBlocked} onClick={onDeliver}
        title={delivery.engines.length ? t("导入 {engine}", { engine: delivery.engines.map((e) => ENGINE_LABELS[e]).join(" · ") }) : t("先在交付里选择引擎")}>
        <PackageCheck className="i" />{delivery.publishing ? t("交付中…") : t("交付")}
      </button>
    </div>
  );

  if (strip) {
    return (
      <aside className="plate insp is-strip" aria-label={t("检查器")}>
        {sectionIcons.map((s) => (
          <button key={s.id} type="button" className="rail-item" aria-label={s.label} onClick={() => onExpand(s.id)}>
            {s.icon}
            <span className="tooltip" aria-hidden="true">{s.label}</span>
          </button>
        ))}
      </aside>
    );
  }

  return (
    <aside className="plate insp" aria-label={t("检查器")}>
      <div className="scroll insp-scroll">
        {!hasModel && (
          <div className="empty insp-empty">
            <div className="glyph"><Box className="i" /></div>
            <div className="b">{t("选择或生成模型后，这里显示部件、交付检查与版本。")}</div>
          </div>
        )}
        {hasModel && (
          <>
            <Section
              id="parts"
              first
              title={t("部件")}
              count={formatNumber(parts.length)}
              collapsed={sections.collapsed("parts")}
              onToggle={() => sections.toggle("parts")}
              summary={hiddenParts.length ? t("{n} 个已隐藏", { n: hiddenParts.length }) : undefined}
              actions={parts.length > 0 && (
                <button type="button" className="ibtn cmp" aria-label={t("全部显示")} title={t("全部显示")}
                  disabled={hiddenParts.length === 0} onClick={onShowAll}>
                  <Eye className="i" />
                </button>
              )}
            >
              <div className="list parts">
                {parts.map((part) => {
                  const joint = tryout.jointOf(part);
                  const isHidden = hidden.has(part);
                  const isSelected = selectedSet.has(part);
                  const triangles = info?.partTriangles?.[part];
                  const name = shortName(part);
                  return (
                    <div key={part} className={"row" + (isSelected ? " is-selected" : "") + (isHidden ? " is-hidden" : "")}>
                      <button
                        type="button"
                        className="row-main"
                        title={part}
                        aria-pressed={isSelected}
                        onMouseDown={(e) => {
                          if (e.shiftKey) e.preventDefault();
                        }}
                        onClick={(e) => onSelectPart(part, { ctrl: e.ctrlKey || e.metaKey, shift: e.shiftKey })}
                      >
                        <Box className="i" />
                        <span className="name">{name}</span>
                        {joint && <span className="tag">{jointKindLabel[joint.type]}</span>}
                      </button>
                      <span className="trail">
                        {triangles !== undefined && <span className="meta">{kTris(triangles)}</span>}
                        <button type="button" className="ibtn cmp" aria-pressed={!isHidden}
                          aria-label={isHidden ? t("显示 {name}（已隐藏）", { name }) : t("隐藏 {name}", { name })}
                          title={isHidden ? t("显示（已隐藏）") : t("隐藏")}
                          onClick={() => onToggleHidden(part)}>
                          {isHidden ? <EyeOff className="i" /> : <Eye className="i" />}
                        </button>
                      </span>
                    </div>
                  );
                })}
                {parts.length === 0 && <p className="section-note">{t("模型读取后在这里列出部件。")}</p>}
              </div>
            </Section>

            {canRig && (
              <AutoRigSection rig={autoRig.state} busy={autoRig.busy} collapsed={sections.collapsed("autorig")}
                onToggle={() => sections.toggle("autorig")} />
            )}

            <Section
              id="delivery"
              title={t("交付")}
              collapsed={sections.collapsed("delivery")}
              onToggle={() => sections.toggle("delivery")}
              summary={`${tc(budget.label)} · ${delivery.engines.map((e) => ENGINE_LABELS[e]).join(" · ")}`}
            >
              {files && (
                <Prop label={t("高模母版")} top>
                  <div className="budget">
                    {(["engineering", "exchange"] as const).map((key) => (
                      <button key={key} type="button" className="btn btn-secondary has-icon"
                        disabled={!!operation} onClick={() => void useSource(key)}>
                        {operation === key ? <Loader2 className="i sm spin" /> : <Download className="i sm" />}
                        {key === "engineering" ? t("工程 .blend") : t("交换 .glb")}
                        <span className="num">{Math.ceil(files[key === "engineering" ? "engineeringBytes" : "exchangeBytes"] / 1048576)} MiB</span>
                      </button>
                    ))}
                    {files.maxTexturePx && <small>{t("无损原图最高 {size} px", { size: formatNumber(files.maxTexturePx) })}</small>}
                  </div>
                </Prop>
              )}
              <Prop label={t("分类")}>
                <Select
                  className="fill"
                  label={t("面数预算类别")}
                  disabled={versions.showingParent}
                  value={delivery.category}
                  onChange={(v) => delivery.setCategory(v as BudgetCategory)}
                  options={budgetCategories.map((id) => ({ value: id, label: tc(gameBudgets.categories[id].label) }))}
                />
              </Prop>
              <Prop label={t("目标平台")}>
                <div className="seg" role="group" aria-label={t("目标平台")}>
                  {(["pc", "mobile"] as const).map((p) => (
                    <button key={p} type="button" className={delivery.platform === p ? "is-active" : undefined}
                      disabled={versions.showingParent} aria-pressed={delivery.platform === p} onClick={() => delivery.setPlatform(p)}>
                      {p === "pc" ? "PC" : t("移动端")}
                    </button>
                  ))}
                </div>
              </Prop>
              <Prop label={t("三角面预算")} top>
                <div className="budget">
                  <div style={{ display: "flex", alignItems: "center", gap: "var(--sp-2)", minWidth: 0 }}>
                    <label className="input fill" title={t("可直接输入自定义三角面预算，或点击右侧由 Agent 评估")}>
                      <input
                        type="number"
                        className="mono"
                        min={500}
                        max={250000}
                        step={1}
                        aria-label={t("三角面预算")}
                        disabled={versions.showingParent}
                        value={editingLimit ?? max}
                        onChange={(e) => {
                          setEditingLimit(e.target.value);
                          const n = e.target.valueAsNumber;
                          if (Number.isInteger(n) && n >= 500 && n <= 250000) {
                            delivery.onChangeMaxTriangles?.(n);
                          }
                        }}
                        onBlur={(e) => {
                          const n = e.target.valueAsNumber;
                          if (editingLimit !== null && Number.isFinite(n) && n > 0 && n !== max) {
                            delivery.onChangeMaxTriangles?.(Math.max(500, Math.min(250000, Math.round(n))));
                          }
                          setEditingLimit(null);
                        }}
                        onKeyDown={(e) => { if (e.key === "Enter") e.currentTarget.blur(); }}
                        style={{ textAlign: "right", width: "100%", minWidth: 0, background: "transparent", border: 0, outline: "none" }}
                      />
                    </label>
                    {delivery.onEstimateBudget && (
                      <button
                        type="button"
                        className="ibtn secondary"
                        disabled={delivery.estimatingBudget}
                        title={t("让 Agent 根据当前模型与平台动态评估面数预算")}
                        aria-label={t("Agent 评估面数预算")}
                        onClick={delivery.onEstimateBudget}
                      >
                        {delivery.estimatingBudget ? <Loader2 className="i sm spin" /> : <Sparkles className="i sm" />}
                      </button>
                    )}
                  </div>
                  <div className={"meter" + (budgetState === "ok" ? "" : " " + budgetState)} role="meter"
                    aria-label={t("静态三角面预算使用量")} aria-valuemin={0} aria-valuemax={max} aria-valuenow={Math.min(tris, max)}>
                    <i style={{ width: `${Math.min(100, ratio * 100)}%` }} />
                  </div>
                  <div className="cap">
                    {glb ? (
                      <span>
                        {ratio > 1
                          ? <>{t("当前")} <span className="num">{formatNumber(tris)}</span> · {t("超出")} <span className="num">{formatNumber(tris - max)}</span></>
                          : <>{t("当前")} <span className="num">{formatNumber(tris)}</span> · {t("余")} <span className="num">{formatNumber(max - tris)}</span></>}
                      </span>
                    ) : <span>{t("无法读取网格统计，请在引擎中确认。")}</span>}
                    {glb && (
                      <span className={"tag " + budgetState}>
                        {budgetState === "ok" ? <Check className="i" /> : budgetState === "warn" ? <AlertTriangle className="i" /> : <XCircle className="i" />}
                        {budgetState === "ok" ? t("符合预算") : budgetState === "warn" ? t("接近上限") : t("超出预算")}
                      </span>
                    )}
                    {files && delivery.onDerive && (
                      <button type="button" className="chip outline" disabled={!!operation || delivery.decimating}
                        title={t("保留工程和交换母版，按当前平台和面数重新生成游戏资产")}
                        onClick={() => void useSource("derive")}>
                        {operation === "derive" && <Loader2 className="i sm spin" />}
                        {delivery.platform === "pc" ? t("从母版生成 PC 版") : t("从母版生成移动版")}
                      </button>
                    )}
                    {!files && glb && ratio > 1 && delivery.onDecimateToBudget && (
                      <button
                        type="button"
                        className="chip outline"
                        disabled={delivery.decimating}
                        title={t("以当前高模为源，按 {max} 三角面预算减面并保留 UV 与法线烘焙", { max: formatNumber(max) })}
                        onClick={() => delivery.onDecimateToBudget?.(max)}
                      >
                        {delivery.decimating ? t("烘焙中…") : t("按预算拓扑烘焙")}
                      </button>
                    )}
                  </div>
                </div>
              </Prop>
              <Prop label="LOD">
                <span className="val-text" title={t("交付流程按这个比例生成多级细节")}>
                  {t("{n} 档", { n: lodLevels.length })} · <span className="num">{lodLevels.map((r) => formatNumber(r * 100)).join(" / ")}%</span>
                </span>
              </Prop>
              <Prop label={t("碰撞体")}>
                <span className="val-text" title={t("交付流程生成的碰撞体面数上限")}>
                  {t("每个 ≤ {n} 面", { n: gameBudgets.colliderMaxFaces })}
                </span>
              </Prop>
              <Prop label={t("引擎")} top>
                <div className="pills" role="group" aria-label={t("交付引擎")}>
                  {engineList.map((e) => {
                    const on = delivery.engines.includes(e);
                    return (
                      <button key={e} type="button" className={"pill" + (on ? " is-on" : "")} aria-pressed={on} onClick={() => delivery.toggleEngine(e)}>
                        <Check className="i" />{ENGINE_LABELS[e]}
                      </button>
                    );
                  })}
                </div>
              </Prop>
              {delivery.engines.length > 0 && (
                <SubDisclosure
                  title={t("工程目录")}
                  icon={<FolderOpen className="i sm" />}
                  open={!sections.collapsed("delivery-dirs")}
                  onToggle={() => sections.toggle("delivery-dirs")}
                >
                  <div className="engine-dirs">
                    {delivery.engines.map((e) => (
                      <div key={e} className="engine-dir">
                        <span className="engine-dir-name">{ENGINE_LABELS[e]}</span>
                        <span className="engine-dir-path trunc" title={delivery.engineFolders[e] ?? t("没有选择工程目录，交付到应用的导出文件夹")}>
                          {delivery.engineFolders[e] ?? t("应用的导出文件夹")}
                        </span>
                        {delivery.engineFolders[e] && (
                          <button type="button" className="ibtn cmp"
                            title={t("改为交付到应用的导出文件夹")}
                            aria-label={t("改为交付到应用的导出文件夹")}
                            onClick={() => delivery.clearProject(e)}>
                            <X className="i" />
                          </button>
                        )}
                        <button type="button" className="ibtn cmp"
                          title={delivery.engineFolders[e] ?? t("绑定 {engine} 工程目录", { engine: ENGINE_LABELS[e] })}
                          aria-label={t("选择 {engine} 工程目录", { engine: ENGINE_LABELS[e] })}
                          onClick={() => delivery.pickProject(e)}>
                          <FolderOpen className="i" />
                        </button>
                      </div>
                    ))}
                  </div>
                </SubDisclosure>
              )}
              {delivery.deliveredVersions.list.map(({ engine: e, options, error, replaces }) => {
                const engine = ENGINE_LABELS[e];
                if (error != null) {
                  return (
                    <p className="section-note" key={e}>
                      {t("无法读取 {engine} 工程里已交付的版本：{reason}", { engine, reason: error instanceof Error ? error.message : String(error) })}
                    </p>
                  );
                }
                return options.length > 0 && (
                  <Prop label={t("{engine} 工程", { engine })} top key={e}>
                    <div className="engine-update">
                      <Select
                        className="fill"
                        label={t("交付到 {engine} 的方式", { engine })}
                        disabled={versions.showingParent}
                        value={replaces ?? ""}
                        onChange={(v) => delivery.deliveredVersions.choose(e, v || null)}
                        options={[
                          ...options.map((o) => ({ value: o.assetId, label: t("更新 {name}", { name: o.name.replace(/\.glb$/i, "") }) })),
                          { value: "", label: t("作为新模型加入") },
                        ]}
                      />
                      <p className="section-note">
                        {replaces
                          ? t("替换工程里的这个版本，对它的引用和你在工程里做的修改都会保留。")
                          : t("工程里已有这个模型的其他版本，它们不会改变。")}
                      </p>
                    </div>
                  </Prop>
                );
              })}
              <LicenceNoticeLine />
            </Section>

            <Section
              id="checks"
              title={t("交付检查")}
              count={glb ? `${formatNumber(passed)}/${formatNumber(scored.length)}` : undefined}
              collapsed={sections.collapsed("checks")}
              onToggle={() => sections.toggle("checks")}
              actions={
                <button type="button" className="btn btn-quiet has-icon" disabled={inspect.busy || versions.showingParent} onClick={inspect.run}
                  title={t("读取网格拓扑、部件与骨骼信息。")}>
                  <Stethoscope className="i sm" />{inspect.busy ? t("体检中…") : t("网格体检")}
                </button>
              }
            >
              {checks.map((c) => (
                <div key={c.key} className="chk">
                  {c.state === "ok" ? <CheckCircle2 className="i ok" /> : c.state === "bad" ? <CircleAlert className="i bad" /> : <AlertTriangle className="i wn" />}
                  <span className="k">{c.label}</span>
                  <span className="v">{c.value}</span>
                </div>
              ))}
              {glb && (
                <div className="chk">
                  <Info className="i" />
                  <span className="k">{t("内容")}</span>
                  <span className="v">
                    {[t("{n} 材质", { n: glb.materials }), t("{n} 图像", { n: glb.textures }), t("{n} 动作", { n: glb.animations }), ...(glb.rigged ? [t("含蒙皮")] : [])].join(" · ")}
                  </span>
                </div>
              )}
              {inspect.report && (
                <div className="chk">
                  <Stethoscope className="i" />
                  <span className="k">{t("网格体检")}</span>
                  <span className="v">
                    {[t("{n} 网格", { n: inspect.report.mesh_count ?? 0 }), t("{n} 顶点", { n: inspect.report.total_vertices ?? 0 }), t("{n} 三角面", { n: inspect.report.total_triangles ?? 0 })].join(" · ")}
                  </span>
                </div>
              )}
              {glb && !glb.triangles && (
                <div className="chk is-note"><AlertTriangle className="i wn" /><span className="k">{t("没有三角面，检查是否仅包含动作。")}</span></div>
              )}
              {!glb && bytes && <div className="chk is-note"><AlertTriangle className="i wn" /><span className="k">{t("无法读取网格统计，请在引擎中确认。")}</span></div>}
              <p className="section-note">{t("按文件内网格合计，含多级细节和碰撞体。实际开销以引擎为准。")}</p>
            </Section>

            <Section
              id="versions"
              title={t("版本")}
              count={formatNumber(versions.revisions.length)}
              collapsed={sections.collapsed("versions")}
              onToggle={() => sections.toggle("versions")}
              actions={versions.parentName !== undefined && (
                <button type="button" className={"btn btn-quiet" + (versions.compareParent ? " is-pressed" : "")}
                  aria-pressed={versions.compareParent} title={versions.parentName} onClick={versions.onCompare}>
                  {versions.showingParent ? t("返回当前") : versions.compareParent ? t("读取中…") : t("对比上一版")}
                </button>
              )}
            >
              {versions.revisions.map((rev, i) => {
                const opObj = typeof rev.operation === "object" && rev.operation ? rev.operation : null;
                const desc = opObj ? String(opObj.kind || opObj.type || "import") : String(rev.operation);
                const current = rev.asset === versions.selected;
                return (
                  <button key={rev.id} type="button" className={"ver" + (current ? " cur" : "")} aria-current={current || undefined}
                    title={`${tcName(rev.name)} · ${desc} · ${formatDate(rev.created * 1000, { dateStyle: "medium", timeStyle: "medium" })}`}
                    onClick={() => versions.onSelect(rev.asset)}>
                    <span className="id">v{versions.revisions.length - i}</span>
                    <span className="d">{tcName(rev.name)} · {desc}</span>
                    <span className="t">{current ? t("当前") : ago(rev.created)}</span>
                  </button>
                );
              })}
              {versions.revisions.length === 0 && versions.history.length === 0 && (
                <p className="section-note">{t("选择模型后可在此查看版本历史。")}</p>
              )}
              {(() => {
                const revAssetIds = new Set(versions.revisions.map((r) => r.asset));
                const extraHistory = versions.history.filter((item) => !revAssetIds.has(item.id));
                const showList = extraHistory.length > 0 ? versions.history : [];
                if (showList.length <= 1) return null;
                return (
                  <>
                    <div className="menu-label insp-sublabel">{t("模型历史产物（点击切换预览）")} <span className="num">{formatNumber(showList.length)}</span></div>
                    {showList.map((item, idx) => {
                      const op = item.operation && typeof item.operation === "object"
                        ? (item.operation as Record<string, unknown>)
                        : null;
                      const roundNum =
                        typeof item.round === "number"
                          ? item.round
                          : typeof op?.round === "number"
                            ? op.round
                            : null;
                      const scoreVal =
                        typeof item.score === "number"
                          ? item.score
                          : typeof op?.score === "number"
                            ? op.score
                            : null;
                      const roundTag = roundNum !== null ? `R${roundNum}` : null;
                      const current = item.id === versions.selected;
                      return (
                        <button key={item.id} type="button" className={"ver" + (current ? " cur" : "")} onClick={() => versions.onSelect(item.id)}>
                          <span className="id">{roundTag ?? `v${showList.length - idx}`}</span>
                          <span className="d">
                            {roundTag ? t("{round} 轮产物", { round: roundTag }) : tcName(item.name)}
                            {idx === 0 ? " · " + t("最新成品") : ""}
                            {scoreVal !== null ? ` · ${t("评分 {score}", { score: formatNumber(scoreVal) })}` : ""}
                          </span>
                          <span className="t">{item.createdAt ? ago(item.createdAt) : ""}</span>
                        </button>
                      );
                    })}
                  </>
                );
              })()}
            </Section>
          </>
        )}
      </div>
      {footer}
    </aside>
  );
}

/** Disclosure inside a section (weapon mount). */
export function SubDisclosure({ title, icon, open, onToggle, children }: {
  title: string; icon: ReactNode; open: boolean; onToggle: () => void; children: ReactNode;
}) {
  return (
    <div className={"sub-disc" + (open ? " is-open" : "")}>
      <button type="button" className="sub-disc-head" aria-expanded={open} onClick={onToggle}>
        <ChevronDown className="i sm disc" aria-hidden="true" />{icon}<span>{title}</span>
      </button>
      {open && <div className="sub-disc-body">{children}</div>}
    </div>
  );
}
