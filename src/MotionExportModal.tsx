import { useState } from "react";
import { AlertTriangle, Check, Download, FolderOpen, Send, X } from "lucide-react";
import { apiBytes, apiJson, chooseProject, type PublishTarget } from "./coreApi";
import { jsonPost, messageOf, type ProductionAsset } from "./useProduction";
import { formatNumber, useT } from "./i18n";
import { CheckRow, Prop, Select } from "./shell/Plate";
import { Seg } from "./motion/controls";
import { LicenceNoticeLine } from "./LicenceNoticeLine";
import { PaidExportNotice, type PaidExportPreflight } from "./PaidExportNotice";

export interface MotionExportModalProps {
  open: boolean;
  onClose: () => void;
  selectedMotionId: string | null;
  motions: ProductionAsset[];
  riggedModels: ProductionAsset[];
  defaultModelId?: string;
  onNotice: (msg: string) => void;
  onError: (msg: string) => void;
}

export default function MotionExportModal({
  open,
  onClose,
  selectedMotionId,
  motions,
  riggedModels,
  defaultModelId = "",
  onNotice,
  onError,
}: MotionExportModalProps) {
  const t = useT();
  const [format, setFormat] = useState<"fbx" | "glb" | "bvh">("fbx");
  const [skeletonStandard, setSkeletonStandard] = useState<"source" | "ue5" | "unity" | "mixamo">("ue5");
  const [fps, setFps] = useState<30 | 60>(30);
  const [rootMotionMode, setRootMotionMode] = useState<"in_place" | "root_motion">("in_place");
  const [onlyAnimation, setOnlyAnimation] = useState(false);
  const [modelId, setModelId] = useState(defaultModelId);
  const [extraMotionIds, setExtraMotionIds] = useState<string[]>([]);
  const [projectPaths, setProjectPaths] = useState<Record<string, string>>({});
  const [busyAction, setBusyAction] = useState("");
  const [lastResult, setLastResult] = useState<string>("");
  const [lastFailed, setLastFailed] = useState(false);
  const [preflight, setPreflight] = useState<PaidExportPreflight | null>(null);
  const [preflightTick, setPreflightTick] = useState(0);

  if (!open) return null;

  const activeMotionIds = Array.from(
    new Set([selectedMotionId, ...extraMotionIds].filter((id): id is string => Boolean(id))),
  );
  const selectedMotion = motions.find((m) => m.id === selectedMotionId);
  const cleanTitle = (name: string) =>
    name
      .replace(/\.glb$/i, "")
      .replace(/（2-Bone IK防滑）|（通用空手）|（互动动作）|（叉腰回眸）/g, "") // i18n-ignore: strips suffixes of stored motion names
      .trim();

  function toggleExtraMotion(id: string) {
    setExtraMotionIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }

  async function pickProject(target: PublishTarget) {
    const dir = await chooseProject(target);
    if (dir) setProjectPaths((prev) => ({ ...prev, [target]: dir }));
  }

  async function runExport(targetEngine: PublishTarget | null) {
    if (activeMotionIds.length === 0 || busyAction) return;
    setBusyAction(targetEngine || "download");
    setLastResult("");
    setLastFailed(false);
    onError("");
    try {
      const baseName = cleanTitle(selectedMotion?.name || "MotionExport").slice(0, 40);
      const res = await apiJson<{
        ok: boolean;
        downloadUrl?: string;
        filename?: string;
        path?: string;
        format?: string;
        size?: number;
        clipCount?: number;
        target?: string;
      }>(
        "/production/motion/export",
        jsonPost({
          motionIds: activeMotionIds,
          modelId: !onlyAnimation && format !== "bvh" && modelId ? modelId : null,
          format,
          skeletonStandard,
          fps,
          rootMotionMode,
          onlyAnimation: format === "bvh" ? true : onlyAnimation,
          targetEngine,
          projectPath: targetEngine ? projectPaths[targetEngine] || null : null,
          name: `${baseName}_${skeletonStandard}_${fps}fps`,
          ...(preflight?.willCostCredits && preflight.cost > 0 ? { expectedCredits: preflight.cost } : {}),
        }),
      );
      setPreflightTick((n) => n + 1);
      if (targetEngine) {
        const msg = t("已导出 {format} 至 {engine}：{target}", {
          format: format.toUpperCase(),
          engine: targetEngine.toUpperCase(),
          target: res.path || res.filename || t("完成"),
        });
        setLastResult(msg);
        onNotice(msg);
      } else if (res.downloadUrl) {
        const bytes = await apiBytes(res.downloadUrl);
        const blob = new Blob([bytes], { type: "application/octet-stream" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = res.filename || `${baseName}.${format}`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        const file = `${res.filename || baseName}.${format}`;
        const msg = res.size
          ? t("导出成功：{file}（{size}）", {
              file,
              size: formatNumber(Math.max(1, Math.round(res.size / 1024)), { style: "unit", unit: "kilobyte" }),
            })
          : t("导出成功：{file}", { file });
        setLastResult(msg);
        onNotice(msg);
      }
    } catch (err) {
      const msg = messageOf(err);
      setLastResult(t("导出失败：{message}", { message: msg }));
      setLastFailed(true);
      onError(msg);
    } finally {
      setBusyAction("");
    }
  }

  const ENGINE_LABELS: Record<PublishTarget, string> = {
    unreal: "Unreal",
    unity: "Unity",
    godot: "Godot",
    blender: "Blender",
  };

  const formats = [
    { value: "fbx" as const, label: "FBX", note: "Unreal · Unity · Maya" },
    { value: "glb" as const, label: "GLB", note: "Godot · Web · Blender" },
    { value: "bvh" as const, label: "BVH", note: t("纯骨骼动捕数据") },
  ];

  return (
    <div className="modal-layer">
      <div className="scrim" onClick={onClose} />
      <div className="dialog mo-export" role="dialog" aria-modal="true" aria-label={t("导出动作")} onKeyDown={(e) => { if (e.key === "Escape") onClose(); }}>
        <div className="d-head">
          <div className="fill">
            <div className="d-title">{t("导出动作")}</div>
            <div className="d-sub">{selectedMotion ? cleanTitle(selectedMotion.name) : t("选择格式、骨架标准与目标引擎")}</div>
          </div>
          <button type="button" className="ibtn" onClick={onClose} aria-label={t("关闭")} title={t("关闭")}>
            <X className="i" />
          </button>
        </div>

        <div className="d-body">
          <Prop label={t("格式")}>
            <Seg label={t("格式")} value={format} onChange={setFormat} options={formats.map((f) => ({ value: f.value, label: f.label }))} />
            <span className="mo-format-note">{formats.find((f) => f.value === format)?.note}</span>
          </Prop>
          <Prop label={t("骨架标准")}>
            <Select
              className="fill"
              label={t("骨架标准")}
              value={skeletonStandard}
              onChange={(v) => setSkeletonStandard(v as typeof skeletonStandard)}
              options={[
                { value: "ue5", label: "UE5 Manny / Quinn" },
                { value: "unity", label: "Unity Humanoid" },
                { value: "mixamo", label: "Mixamo" },
                { value: "source", label: t("保留原始命名") },
              ]}
            />
          </Prop>
          <Prop label={t("帧率")}>
            <Seg label={t("帧率")} value={fps} onChange={setFps} options={[{ value: 30, label: "30 FPS" }, { value: 60, label: "60 FPS" }]} />
          </Prop>
          <Prop label={t("根运动")}>
            <Seg
              label={t("根运动")}
              value={rootMotionMode}
              onChange={setRootMotionMode}
              options={[{ value: "in_place", label: t("原地") }, { value: "root_motion", label: t("真实位移") }]}
            />
          </Prop>
          {format !== "bvh" && (
            <Prop label={t("角色网格")} top>
              <div className="fill">
                <Select
                  className="fill"
                  label={t("角色网格")}
                  value={onlyAnimation ? "" : modelId}
                  disabled={onlyAnimation}
                  onChange={setModelId}
                  options={[{ value: "", label: t("不包含网格（仅骨架动画）") }, ...riggedModels.map((m) => ({ value: m.id, label: cleanTitle(m.name) }))]}
                />
                <CheckRow checked={onlyAnimation} onChange={setOnlyAnimation}>{t("只导出动画")}</CheckRow>
              </div>
            </Prop>
          )}
          {format !== "bvh" && motions.length > 1 && (
            <Prop label={t("一并打包")} top>
              <div className="pills">
                {motions.map((m) => {
                  const isPrimary = m.id === selectedMotionId;
                  const checked = isPrimary || extraMotionIds.includes(m.id);
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={"pill" + (checked ? " is-on" : "")}
                      aria-pressed={checked}
                      disabled={isPrimary}
                      onClick={() => toggleExtraMotion(m.id)}
                    >
                      <Check className="i" />
                      <span>{cleanTitle(m.name)}</span>
                    </button>
                  );
                })}
                <span className="mo-pack-count">{t("{n} 段", { n: activeMotionIds.length })}</span>
              </div>
            </Prop>
          )}
          {lastResult && (
            <div className={"banner " + (lastFailed ? "error" : "success")} role="status">
              {lastFailed ? <AlertTriangle className="i" /> : <Check className="i" />}
              <span>{lastResult}</span>
            </div>
          )}
          <PaidExportNotice
            target={`motion_${format}`}
            assetIds={[...activeMotionIds, ...(!onlyAnimation && format !== "bvh" && modelId ? [modelId] : [])]}
            refreshKey={preflightTick}
            onPreflight={setPreflight}
          />
          <LicenceNoticeLine />
        </div>

        <div className="d-foot">
          <div className="mo-engines">
            <span className="mo-engines-label">
              <Send className="i sm" />{t("发送到")}
            </span>
            {(["unreal", "unity", "godot", "blender"] as const).map((eng) => (
              <span key={eng} className="mo-engine">
                <button
                  type="button"
                  className="btn btn-secondary"
                  disabled={activeMotionIds.length === 0 || !!busyAction}
                  onClick={() => void runExport(eng)}
                  title={projectPaths[eng] ? t("导出到 {target}", { target: projectPaths[eng] }) : t("导出到 {engine} 默认工程", { engine: ENGINE_LABELS[eng] })}
                >
                  {busyAction === eng ? t("导出中…") : ENGINE_LABELS[eng]}
                </button>
                <button
                  type="button"
                  className={"ibtn" + (projectPaths[eng] ? " is-on" : "")}
                  title={projectPaths[eng] ? t("已绑定：{path}", { path: projectPaths[eng] }) : t("选择本地 {engine} 工程目录", { engine: ENGINE_LABELS[eng] })}
                  aria-label={t("选择 {engine} 工程目录", { engine: ENGINE_LABELS[eng] })}
                  onClick={() => void pickProject(eng)}
                >
                  <FolderOpen className="i sm" />
                </button>
              </span>
            ))}
          </div>

          <button
            type="button"
            className="btn btn-primary has-icon"
            disabled={activeMotionIds.length === 0 || !!busyAction}
            onClick={() => void runExport(null)}
          >
            <Download className="i" />
            {busyAction === "download"
              ? t("正在导出…")
              : preflight?.willCostCredits && preflight.cost > 0
                ? t("下载 .{format}（{cost} 点）", { format: format.toUpperCase(), cost: preflight.cost })
                : t("下载 .{format}", { format: format.toUpperCase() })}
          </button>
        </div>
      </div>
    </div>
  );
}
