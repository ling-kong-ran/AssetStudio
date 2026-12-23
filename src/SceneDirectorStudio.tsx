import { useState, type CSSProperties } from "react";
import { ArrowLeft, Columns2, Maximize2, X } from "lucide-react";
import { tcName, useT } from "./i18n";
import { StatusSlot } from "./shell/StatusLine";
import { useWorkshopAgent, WorkshopComposer } from "./WorkshopAgent";
import DirectorRail from "./director/DirectorRail";
import DirectorOutline from "./director/DirectorOutline";
import DirectorAssets from "./director/DirectorAssets";
import { DirectorCameraDrawer, DirectorEnvironmentDrawer } from "./director/DirectorPresetDrawers";
import DirectorStage from "./director/DirectorStage";
import DirectorInspector from "./director/DirectorInspector";
import DirectorTimeline from "./director/DirectorTimeline";
import DirectorDocDialogs from "./director/DirectorDocDialogs";
import {
  DirectorContext,
  useDirector,
  useDirectorContext,
  type DirectorInput,
  type IncomingSfxPayload,
  type SceneDirectorControlHandle,
} from "./director/useDirector";
import WorkflowLayer from "./workflow/WorkflowLayer";
import "./sceneDirector.css";

export type { StageEnvironmentId, VfxBindingMode } from "./director/model";
export type { IncomingSfxPayload, SceneDirectorControlHandle };

export interface SceneDirectorStudioProps extends Omit<DirectorInput, "compactSplit"> {
  /** Compact right-side live stage inside Split View */
  compactSplit?: boolean;
  onExpandFullscreen?: () => void;
  onCloseSplit?: () => void;
  /** Leave the director for the workshop it was opened from. Falls back to onCloseSplit. */
  onBack?: () => void;
  /** Label of the back button, e.g. "返回3D 模型". */
  backLabel?: string;
  /** Switch between full screen and split view. Falls back to the app's Ctrl+\ shortcut. */
  onToggleSplit?: () => void;
  /** Render the quiet window row (back, split / full screen). Set false once the global top bar carries them. */
  showWindowSlot?: boolean;
}

/** The quiet row above the regions: what still belongs to the director window itself (back, split / full screen).
    When the global top bar carries these, the host stops passing them and this row disappears. */
function WindowSlot({
  compactSplit,
  onBack,
  backLabel,
  onToggleSplit,
  onExpandFullscreen,
  onCloseSplit,
}: Pick<SceneDirectorStudioProps, "compactSplit" | "onBack" | "backLabel" | "onToggleSplit" | "onExpandFullscreen" | "onCloseSplit">) {
  const t = useT();
  const back = onBack ?? onCloseSplit;
  const toggleSplit =
    onToggleSplit ??
    (() => window.dispatchEvent(new KeyboardEvent("keydown", { key: "\\", ctrlKey: true, bubbles: true })));
  if (compactSplit) {
    if (!onExpandFullscreen && !onCloseSplit) return null;
    return (
      <div className="dir-slot">
        {onExpandFullscreen && (
          <button type="button" className="btn btn-quiet has-icon" onClick={onExpandFullscreen} title={t("展开为全屏沉浸式场景导演室")}>
            <Maximize2 className="i" aria-hidden />
            {t("全屏")}
          </button>
        )}
        <span className="spacer" />
        {onCloseSplit && (
          <button type="button" className="ibtn" onClick={onCloseSplit} title={t("关闭右侧实时舞台分屏")} aria-label={t("关闭右侧实时舞台分屏")}>
            <X className="i" aria-hidden />
          </button>
        )}
      </div>
    );
  }
  if (!back) return null;
  return (
    <div className="dir-slot">
      <button type="button" className="btn btn-quiet has-icon" onClick={back}>
        <ArrowLeft className="i" aria-hidden />
        {backLabel ?? t("返回工坊")}
      </button>
      <button
        type="button"
        className="btn btn-quiet has-icon"
        onClick={toggleSplit}
        title={t("切换为「左工坊 + 右实时 3D 舞台」分屏装台模式 ({shortcut})", { shortcut: "Ctrl+\\" })}
      >
        <Columns2 className="i" aria-hidden />
        {t("分屏装台")}
      </button>
    </div>
  );
}

function DirectorWorkspace() {
  const t = useT();
  const d = useDirectorContext();
  const [scenePrompt, setScenePrompt] = useState("");
  const sceneAgent = useWorkshopAgent({
    scope: "scene",
    onCompleted: (turn) => {
      const firstLine = (turn.reply || "").replace(/[#*`]/g, "").split(/\r?\n/).find((l) => l.trim())?.trim() || "";
      d.onNotice?.(firstLine ? firstLine.slice(0, 72) : t("场景已更新"));
    },
    onError: (msg) => d.onError?.(msg),
  });
  // Full screen owns the status line; in split view the workshop on the left does.
  const selectedName = d.selectedActor?.name ?? d.selectedItem?.name ?? d.selectedAudio?.name;
  const drawer =
    d.drawer === "outline" ? (
      <DirectorOutline />
    ) : d.drawer === "assets" ? (
      <DirectorAssets />
    ) : d.drawer === "environment" ? (
      <DirectorEnvironmentDrawer />
    ) : d.drawer === "camera" ? (
      <DirectorCameraDrawer />
    ) : null;
  const style = {
    "--tl-h": `${d.timelineCollapsed ? 36 : d.timelineHeight}px`,
  } as CSSProperties;
  const showComposer = !d.compactSplit;
  return (
    <main
      className={[
        "work",
        "director",
        drawer ? "has-drawer" : "",
        d.inspectorOpen ? "has-insp" : "",
        d.railCollapsed ? "rail-collapsed" : "",
        showComposer ? "has-composer" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      style={style}
    >
      <DirectorRail />
      {drawer}
      <DirectorStage />
      {showComposer && (
        <WorkshopComposer
          className="dir-composer"
          workshop="scene"
          ariaLabel={t("场景导演 AI 指令栏")}
          placeholder={t("告诉 Agent 编排镜头、灯光、角色站位、特效时机或自动配音…")}
          prompt={scenePrompt}
          onPrompt={setScenePrompt}
          agent={sceneAgent}
          tags={[
            { key: "frame", label: `F${String(d.frame).padStart(3, "0")}`, mono: true },
            ...(selectedName ? [{ key: "sel", label: tcName(selectedName), title: tcName(selectedName) }] : []),
          ]}
          menuGroups={[
            {
              label: t("常用导演指令"),
              items: [
                { label: t("添加环绕推进镜头"), text: t("为当前场景编排一段带缓入缓出的环绕推进运镜镜头") },
                { label: t("为动作自动配齐拟音"), text: t("分析当前场景中的角色动作与特效卡点，自动生成并铺好拟音音轨") },
                { label: t("强化戏剧氛围布光"), text: t("调整当前场景的环境与主辅光色温对比，突出主体轮廓与戏剧张力") },
              ],
            },
          ]}
          onSubmit={() => {
            const text = scenePrompt.trim();
            if ((!text && sceneAgent.attachments.length === 0) || sceneAgent.busy) return;
            setScenePrompt("");
            void sceneAgent.start(text, {
              frame: d.frame,
              selectedActorId: d.selectedActor?.id,
              selectedItemId: d.selectedItem?.id,
              selectedAudioId: d.selectedAudio?.id,
              selectedName: selectedName ? tcName(selectedName) : undefined,
            });
          }}
        />
      )}
      {d.inspectorOpen && <DirectorInspector />}
      <DirectorTimeline />
      {!d.compactSplit && selectedName && (
        <StatusSlot slot="selection">
          <span>{t("已选 {name}", { name: tcName(selectedName) })}</span>
        </StatusSlot>
      )}
    </main>
  );
}

/* ============================================================================
   Scene director: rail · drawer · stage · inspector · timeline desk (docs/design/darkroom/SPEC.md §3).
   State and actions live in director/useDirector.tsx; each region is its own component under director/.
   ============================================================================ */
export default function SceneDirectorStudio({
  compactSplit = false,
  onExpandFullscreen,
  onCloseSplit,
  onBack,
  backLabel,
  onToggleSplit,
  showWindowSlot = true,
  ...input
}: SceneDirectorStudioProps) {
  const director = useDirector({ ...input, compactSplit });
  return (
    <DirectorContext.Provider value={director}>
      <div className={`dr sd${compactSplit ? " is-compact" : ""}`}>
        {showWindowSlot && (
        <WindowSlot
          compactSplit={compactSplit}
          onBack={onBack}
          backLabel={backLabel}
          onToggleSplit={onToggleSplit}
          onExpandFullscreen={onExpandFullscreen}
          onCloseSplit={onCloseSplit}
        />
        )}
        {compactSplit ? <DirectorWorkspace /> : (
          <WorkflowLayer domain="scene"><DirectorWorkspace /></WorkflowLayer>
        )}
        <DirectorDocDialogs />
      </div>
    </DirectorContext.Provider>
  );
}
