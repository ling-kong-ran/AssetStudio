import { useEffect, useState } from "react";
import { WorkflowSlot } from "../workflow/WorkflowLayer";
import {
  Check,
  ChevronDown,
  Crosshair,
  FolderOpen,
  Grid2X2,
  Link2,
  Loader2,
  Music,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  Proportions,
  Redo2,
  RotateCcw,
  Save,
  Sparkles,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import Viewport from "../Viewport";
import { openContextMenu } from "../ContextMenu";
import type { ActorPatch, ItemPatch } from "../commandBus";
import { formatPercent, tRich, useT } from "../i18n";
import { FPS } from "../sceneLimits";
import { CAMERA_PRESETS, ENVIRONMENT_PRESETS, fNum } from "./model";
import { useDirectorContext } from "./useDirector";

/** Stage header (SPEC §3): the scene title and counts, the scene list, undo/redo and the one primary, 保存. */
function StageHeader() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const meta = [
    t("{n} 角色", { n: studio.actors.length }),
    t("{n} 特效", { n: studio.items.length }),
    t("{n} 音效", { n: studio.audioClips.length }),
  ].join(" · ");
  const inspectorLabel = d.inspectorOpen ? t("折叠右侧属性检视器") : t("展开右侧属性检视器");
  return (
    <div className="stage-head">
      <span className="title" title={studio.sceneTitle}>{studio.sceneTitle}</span>
      <span className="meta">{meta}</span>
      <button
        type="button"
        className="btn btn-quiet has-icon"
        title={t("打开组合")}
        aria-haspopup="dialog"
        onClick={() => d.setDocDialog("library")}
      >
        <FolderOpen className="i" aria-hidden />
        {t("场景")}
        <ChevronDown className="i sm" aria-hidden />
      </button>
      <span className="spacer" />
      <button
        type="button"
        className="ibtn"
        title={t("撤销 {shortcut}", { shortcut: "Ctrl+Z" })}
        aria-label={t("撤销")}
        disabled={!studio.canUndo}
        onClick={studio.undo}
      >
        <Undo2 className="i" aria-hidden />
      </button>
      <button
        type="button"
        className="ibtn"
        title={t("重做 {shortcut}", { shortcut: "Ctrl+Shift+Z" })}
        aria-label={t("重做")}
        disabled={!studio.canRedo}
        onClick={studio.redo}
      >
        <Redo2 className="i" aria-hidden />
      </button>
      {(d.compactSplit || !d.inspectorOpen) && (
        <button
          type="button"
          className={`ibtn${d.inspectorOpen ? " is-on" : ""}`}
          title={inspectorLabel}
          aria-label={inspectorLabel}
          aria-pressed={d.inspectorOpen}
          onClick={() => d.setInspectorOpen((v) => !v)}
        >
          {d.inspectorOpen ? <PanelRightClose className="i" aria-hidden /> : <PanelRightOpen className="i" aria-hidden />}
        </button>
      )}
      <span className="sep-v" />
      <button type="button" className="btn btn-primary has-icon" onClick={() => d.setDocDialog("save")}>
        <Save className="i" aria-hidden />
        {t("保存")}
      </button>
    </div>
  );
}

/** Second header row: environment presets, camera presets, the frame-guide aspect and view tools. */
function StageSubHeader() {
  const t = useT();
  const d = useDirectorContext();
  const aspectLabel = d.cinemaMask ? "2.39:1" : t("无取景框");
  return (
    <div className="stage-head sub">
      <div className="seg shrink envs" role="radiogroup" aria-label={t("3D 物理舞台环境切换")}>
        {ENVIRONMENT_PRESETS.map((env) => (
          <button
            key={env.id}
            type="button"
            role="radio"
            aria-checked={d.environment === env.id}
            className={d.environment === env.id ? "is-active" : ""}
            title={`${env.label} · ${env.desc}`}
            aria-label={env.label}
            data-env={env.id}
            onClick={() => d.setEnvironment(env.id)}
          >
            <img className="env-thumb" src={env.thumb} alt="" aria-hidden="true" />
            <span className="lbl">{env.label}</span>
          </button>
        ))}
      </div>
      <span className="spacer" />
      <div className="seg cams" role="radiogroup" aria-label={t("导演机位预设")}>
        {CAMERA_PRESETS.map((cam) => (
          <button
            key={cam.id}
            type="button"
            role="radio"
            aria-checked={d.cameraPreset === cam.id}
            className={d.cameraPreset === cam.id ? "is-active" : ""}
            title={cam.title}
            onClick={() => d.switchCameraPreset(cam.id)}
          >
            {cam.label}
          </button>
        ))}
      </div>
      <button
        type="button"
        className="input select aspect"
        title={t("切换 {ratio} 宽银幕导演遮幅与取景器 HUD", { ratio: "2.39:1" })}
        aria-haspopup="menu"
        onClick={(e) =>
          openContextMenu(e, [
            { type: "header", label: t("取景框") },
            { label: "2.39:1", icon: d.cinemaMask ? <Check size={13} /> : <span />, onClick: () => d.setCinemaMask(true) },
            { label: t("无取景框"), icon: !d.cinemaMask ? <Check size={13} /> : <span />, onClick: () => d.setCinemaMask(false) },
          ])
        }
      >
        <Proportions className="i sm" aria-hidden />
        <span className="num">{aspectLabel}</span>
        <ChevronDown className="i chev" aria-hidden />
      </button>
    </div>
  );
}

/** Stage buttons on the picture's top-right corner (SPEC §8): frame all, reset view, ground grid. */
function StageButtons() {
  const t = useT();
  const d = useDirectorContext();
  return (
    <div className="corner at-tr stage-buttons">
      <button
        type="button"
        className="stage-btn"
        title={t("框选全部场景对象")}
        aria-label={t("框选全部场景对象")}
        onClick={() => d.setFrameAllKey((k) => k + 1)}
      >
        <Crosshair className="i sm" aria-hidden />
      </button>
      <button type="button" className="stage-btn" title={t("重置导演机位")} aria-label={t("重置导演机位")} onClick={d.resetCamera}>
        <RotateCcw className="i sm" aria-hidden />
      </button>
      <button
        type="button"
        className={`stage-btn${d.grid ? " is-on" : ""}`}
        title={t("显示/隐藏地面参考网格")}
        aria-label={t("显示或隐藏地面参考网格")}
        aria-pressed={d.grid}
        onClick={() => d.setGrid((v) => !v)}
      >
        <Grid2X2 className="i sm" aria-hidden />
      </button>
    </div>
  );
}

/** Readouts around the 2.39:1 frame guide (SPEC §8), or a single camera chip when the guide is off. */
function FrameGuide() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const camLine = `${d.activeCamInfo.readout} · F${fNum(d.frame)} · ${FPS} FPS`;
  const demo = studio.actors.some((actor) => d.actorMeta[actor.id]?.demoMannequin);
  if (!d.cinemaMask) {
    return (
      <div className="corner at-tl">
        <span className="stage-chip num">
          <span className={`dot${d.playing ? " tally" : ""}`} />
          {camLine}
        </span>
      </div>
    );
  }
  return (
    <div className="frame-guide" aria-hidden="true">
      <i className="crop c1" />
      <i className="crop c2" />
      <i className="crop c3" />
      <i className="crop c4" />
      <div className="lab top">
        <span className="readout">
          <span className={`dot${d.playing ? " tally" : " idle"}`} />
          {camLine}
        </span>
      </div>
      <div className="lab top-r">
        <span className="readout">{`${d.activeCamInfo.label} · 2.39:1`}</span>
      </div>
      <div className="lab bot">
        <span className="readout">{d.activeEnvInfo.label}</span>
        {demo && <span className="readout dim">{t("纯动作使用演示人偶")}</span>}
      </div>
      <div className="lab bot-r">
        <span className="readout">{t("安全框 {pct}", { pct: formatPercent(90) })}</span>
      </div>
    </div>
  );
}

function NearbyAttachToast() {
  const t = useT();
  const d = useDirectorContext();
  const n = d.nearbyAttach;
  const loadedBones = n ? d.actorMeta[n.actorId]?.bones ?? [] : [];
  const [selectedBone, setSelectedBone] = useState("");
  useEffect(() => {
    setSelectedBone((prev) => (prev && loadedBones.includes(prev) ? prev : (loadedBones[0] ?? "")));
  }, [n?.actorId, n?.itemId, loadedBones.join("|")]);
  if (!n) return null;
  return (
    <div className="toast info stage-toast" role="status">
      <Link2 className="i" aria-hidden />
      <div className="toast-main">
        <div className="b">
          {tRich("将「{item}」挂载到已选角色「<strong>{actor}</strong>」？", {
            actor: n.actorName,
            item: n.itemName,
            strong: (text) => <strong>{text}</strong>,
          })}
        </div>
        <div className="btn-row act">
          <select
            aria-label={t("绑定骨骼名称")}
            value={selectedBone}
            onChange={(e) => setSelectedBone(e.target.value)}
          >
            {!loadedBones.length && <option value="">{t("角色骨骼未加载")}</option>}
            {loadedBones.map((b) => (
              <option key={b} value={b}>{b}</option>
            ))}
          </select>
          <button type="button" className="btn btn-secondary" disabled={!selectedBone} onClick={() => d.applyVfxBinding(n.itemId, n.actorId, selectedBone, "follow")}>
            {t("骨骼跟随")}
          </button>
          <button type="button" className="btn btn-quiet" disabled={!selectedBone} onClick={() => d.applyVfxBinding(n.itemId, n.actorId, selectedBone, "detach_at_start")}>
            {t("触发帧脱离")}
          </button>
          <button type="button" className="btn btn-quiet" disabled={!selectedBone} onClick={() => d.applyVfxBinding(n.itemId, n.actorId, selectedBone, "align_motion_dir")}>
            {t("对齐挥动")}
          </button>
        </div>
      </div>
      <button type="button" className="ibtn" onClick={() => d.setNearbyAttach(null)} aria-label={t("关闭")} title={t("关闭")}>
        <X className="i" aria-hidden />
      </button>
    </div>
  );
}

/** Floating panels on the stage: AI edit at a frame, and AI foley at the playhead. */
function StagePopovers() {
  const t = useT();
  const d = useDirectorContext();
  const p = d.frameEditPopover;
  return (
    <>
      {p && (
        <div className="dialog stage-pop" role="dialog" aria-label={t("按帧 AI 定点修改")}>
          <div className="d-head">
            <Sparkles className="i" aria-hidden />
            <div className="d-title">{t("按帧 AI 定点修改")}</div>
            <span className="tag num">F{fNum(p.frame)}</span>
            <span className="spacer" />
            <button type="button" className="ibtn" onClick={() => d.setFrameEditPopover(null)} aria-label={t("关闭")} title={t("关闭")}>
              <X className="i" aria-hidden />
            </button>
          </div>
          <div className="d-body">
            {d.frameNotes.filter((n) => n.frame === p.frame).length > 0 && (
              <div className="list notes">
                {d.frameNotes
                  .filter((n) => n.frame === p.frame)
                  .map((n) => (
                    <div key={n.id} className="row note-row">
                      <span className="name wrap">{n.comment}</span>
                      <span className="trail">
                        <button
                          type="button"
                          className="ibtn cmp"
                          onClick={() => d.onRemoveFrameNote(n.id)}
                          title={t("删除此帧批注")}
                          aria-label={t("删除此帧批注")}
                        >
                          <Trash2 className="i sm" aria-hidden />
                        </button>
                      </span>
                    </div>
                  ))}
              </div>
            )}
            <textarea
              className="input textarea"
              autoFocus
              rows={3}
              placeholder={t("输入本帧修改指令，如：第18帧加一声重剑破风音效，把剑气特效调亮一倍并提前2帧")}
              value={p.instruction}
              onChange={(e) => d.setFrameEditPopover((prev) => (prev ? { ...prev, instruction: e.target.value } : null))}
            />
            {p.summary && <div className="banner success">{p.summary}</div>}
          </div>
          <div className="d-foot">
            <button
              type="button"
              className="btn btn-quiet"
              disabled={!p.instruction.trim() || p.busy}
              onClick={async () => {
                d.setFrameEditPopover((prev) => (prev ? { ...prev, busy: true } : null));
                const saved = await d.onAddFrameNote(p.frame, p.instruction.trim(), p.screenshotDataUrl);
                d.setFrameEditPopover((prev) => (prev ? { ...prev, busy: false } : null));
                if (!saved) return;
                d.onNotice?.(t("已记录 F{frame} 帧批注", { frame: fNum(p.frame) }));
                d.setFrameEditPopover(null);
              }}
            >
              {t("仅保存帧批注")}
            </button>
            <button
              type="button"
              className="btn btn-secondary has-icon"
              disabled={!p.instruction.trim() || p.busy}
              onClick={async () => {
                d.setFrameEditPopover((prev) => (prev ? { ...prev, busy: true } : null));
                try {
                  const summary = await d.executeAiFrameEdit(p.frame, p.instruction, true, p.screenshotDataUrl);
                  d.setFrameEditPopover((prev) =>
                    prev ? { ...prev, busy: false, instruction: "", summary: summary ?? t("AI 修改已完成") } : null,
                  );
                } catch (err) {
                  d.setFrameEditPopover((prev) => (prev ? { ...prev, busy: false } : null));
                  d.onError?.(err instanceof Error ? err.message : t("按帧 AI 修改执行失败"));
                }
              }}
            >
              {p.busy ? <Loader2 className="i spin" aria-hidden /> : <Sparkles className="i" aria-hidden />}
              {t("AI 立即定点执行")}
            </button>
          </div>
        </div>
      )}

      {d.inlineFoleyOpen && (
        <div className="dialog stage-pop" role="dialog" aria-label={t("在当前帧 AI 配音")}>
          <div className="d-head">
            <Music className="i" aria-hidden />
            <div className="d-title">{t("在当前帧 AI 合成配音")}</div>
            <span className="tag num">F{fNum(d.frame)}</span>
            <span className="spacer" />
            <button type="button" className="ibtn" onClick={() => d.setInlineFoleyOpen(false)} aria-label={t("关闭")} title={t("关闭")}>
              <X className="i" aria-hidden />
            </button>
          </div>
          <div className="d-body">
            <label className="input">
              <input
                autoFocus
                type="text"
                placeholder={t("描述此刻触发的音效，例如：重剑挥砍破风声、火焰砸地轰鸣…")}
                value={d.inlineFoleyPrompt}
                onChange={(e) => d.setInlineFoleyPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && d.inlineFoleyPrompt.trim() && !d.quickSfxBusy) {
                    void d
                      .generateSingleSfx(d.inlineFoleyPrompt.trim(), d.inlineFoleyPrompt.trim().slice(0, 18), d.frame)
                      .then(() => {
                        d.setInlineFoleyPrompt("");
                        d.setInlineFoleyOpen(false);
                      });
                  }
                }}
              />
            </label>
            <div className="d-sub">{t("生成后自动插入音效波形轨 F{frame}", { frame: fNum(d.frame) })}</div>
          </div>
          <div className="d-foot">
            <button
              type="button"
              className="btn btn-secondary has-icon"
              disabled={d.quickSfxBusy || !d.inlineFoleyPrompt.trim()}
              onClick={async () => {
                await d.generateSingleSfx(d.inlineFoleyPrompt.trim(), d.inlineFoleyPrompt.trim().slice(0, 18), d.frame);
                d.setInlineFoleyPrompt("");
                d.setInlineFoleyOpen(false);
              }}
            >
              {d.quickSfxBusy ? <Loader2 className="i spin" aria-hidden /> : <Sparkles className="i" aria-hidden />}
              {t("立即生成并卡点")}
            </button>
          </div>
        </div>
      )}
    </>
  );
}

/** Stage plate: header rows, then the 3D picture with the frame guide, selection and overlays. */
export default function DirectorStage() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const empty = studio.actors.length === 0 && studio.items.length === 0 && studio.audioClips.length === 0;
  return (
    <section className="plate stage-plate" aria-label={t("3D 导演监视器")}>
      <StageHeader />
      <StageSubHeader />
      <WorkflowSlot name="stepper" />
      <div
        className={`stage dir-stage${d.stageDragActive ? " is-drop-active" : ""}`}
        data-env={d.environment}
        onDragOver={d.handleStageDragOver}
        onDragLeave={d.handleStageDragLeave}
        onDrop={d.handleStageFallbackDrop}
      >
        <Viewport
          items={studio.items}
          actors={studio.actors}
          selectedId={studio.selectedId}
          selectedActorId={d.selectedActorId}
          focusedLayerId={d.focusedLayer && d.focusedLayer.itemId === studio.selectedId ? d.focusedLayer.layerId : null}
          frame={d.frame}
          grid={d.grid}
          anchorEnabled={false}
          view={d.cameraPreset === "top" ? "top" : "perspective"}
          resetKey={d.resetKey}
          frameAllKey={d.frameAllKey}
          replay={null}
          stageEnvironment={d.environment}
          stageQuality={d.stageQuality}
          stageCinematic={d.stageCinematic}
          cameraPreset={d.cameraPreset}
          cameraPresetSeq={d.cameraPresetSeq}
          playing={d.playing}
          captureRef={d.captureRef}
          socketMarkers
          bloom
          onSelect={d.selectVfx}
          onSelectActor={d.selectActor}
          onActorMeta={d.handleActorMeta}
          onDropAsset={d.handleViewportDropAsset}
          onBeginMove={(id) => studio.beginEdit(id)}
          onPreviewMove={(id, patch) => studio.updatePreview(id, patch as ItemPatch | ActorPatch)}
          onCommitMove={() => studio.commitEdit()}
        />
        <FrameGuide />
        <StageButtons />
        {d.stageDragActive && (
          <div className="drop-hint">
            <span className="stage-chip">
              <Plus className="i sm" aria-hidden />
              {t("松手即可放置到 3D 关卡舞台（自动对齐地面坐标）")}
            </span>
          </div>
        )}
        {!d.stageDragActive && !d.nearbyAttach && empty && (
          <div className="stage-empty">
            <div className="empty">
              <span className="glyph">
                <FolderOpen className="i" aria-hidden />
              </span>
              <span className="t">{t("场景里还没有资产")}</span>
              <span className="b">
                {d.compactSplit ? t("从左侧工坊拖入资产，或打开内容浏览器") : t("从内容浏览器添加模型、动作、特效或音效")}
              </span>
              <button type="button" className="btn btn-secondary has-icon" onClick={() => d.openAssets()}>
                <Plus className="i" aria-hidden />
                {t("添加资产")}
              </button>
            </div>
          </div>
        )}
        <NearbyAttachToast />
        <StagePopovers />
        <WorkflowSlot name="overlay" />
      </div>
    </section>
  );
}
