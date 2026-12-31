import { useEffect, useMemo, useState } from "react";
import { WorkflowSlot } from "../workflow/WorkflowLayer";
import {
  Camera,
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
  Save,
  Sparkles,
  SunMedium,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import Viewport, { type ViewportScene } from "../Viewport";
import { openContextMenu } from "../ContextMenu";
import type { ActorPatch, ItemPatch } from "../commandBus";
import { tRich, useT } from "../i18n";
import { mmOf } from "../scene/lens";
import { shotAt } from "../scene/shots";
import { fNum, type StageView } from "./model";
import { DirectorControls } from "./DirectorControls";
import { useDirectorContext } from "./useDirector";
import { BoneChoice } from "./BoneBinding";

/** Stage header (SPEC §3): the scene title and counts, the scene list, undo/redo and the one primary, 保存. */
function StageHeader({ scene }: { scene: ViewportScene }) {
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
      {studio.unsaved && <span className="unsaved" role="status" title={t("有没保存的修改")} aria-label={t("有没保存的修改")} />}
      <span className="meta">{meta}</span>
      <DirectorControls scene={scene} />
      <button
        type="button"
        className="btn btn-quiet has-icon"
        title={t("打开场景")}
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
      {studio.stored && (
        <button type="button" className="btn btn-quiet" onClick={() => d.setDocDialog("saveAs")}>
          {t("另存为")}
        </button>
      )}
      <button type="button" className="btn btn-primary has-icon" onClick={() => void d.save()}>
        <Save className="i" aria-hidden />
        {t("保存")}
      </button>
    </div>
  );
}

/** Pictures that are often asked for. Any other size stands in the fields of the scene. */
const PICTURES: { ratio: string; width: number; height: number }[] = [
  { ratio: "16:9", width: 1920, height: 1080 },
  { ratio: "9:16", width: 1080, height: 1920 },
  { ratio: "1:1", width: 1080, height: 1080 },
  { ratio: "4:3", width: 1440, height: 1080 },
  { ratio: "2.39:1", width: 2048, height: 858 },
];

/** Second header row: what the stage looks through, and the shape of the picture. */
function StageSubHeader() {
  const t = useT();
  const d = useDirectorContext();
  const { width, height } = d.studio.frame;
  const views: { id: StageView; label: string; title: string }[] = [
    { id: "shots", label: t("镜头视图"), title: t("透过场景的镜头看，和导出的画面一样") },
    { id: "free", label: t("自由视图"), title: t("随意转动和拉近，不影响镜头和导出") },
    { id: "top", label: t("俯视图"), title: t("从正上方看站位，不影响镜头和导出") },
  ];
  return (
    <div className="stage-head sub">
      <div className="seg views" role="radiogroup" aria-label={t("舞台视图")}>
        {views.map((view) => (
          <button
            key={view.id}
            type="button"
            role="radio"
            aria-checked={d.stageView === view.id}
            className={d.stageView === view.id ? "is-active" : ""}
            title={view.title}
            onClick={() => d.setStageView(view.id)}
          >
            {view.label}
          </button>
        ))}
      </div>
      {d.stageView !== "shots" && (
        <button type="button" className="btn btn-secondary has-icon" title={t("让播放头所在的镜头站到现在这个位置")} onClick={d.takeView}>
          <Camera className="i" aria-hidden />
          {t("用作镜头")}
        </button>
      )}
      <span className="spacer" />
      <button
        type="button"
        className="input select aspect"
        title={t("画面尺寸")}
        aria-label={t("画面尺寸")}
        aria-haspopup="menu"
        onClick={(e) =>
          openContextMenu(e, [
            { type: "header", label: t("画面尺寸") },
            ...PICTURES.map((one) => ({
              label: `${one.ratio} · ${one.width} × ${one.height}`,
              icon: one.width === width && one.height === height ? <Check size={13} /> : <span />,
              onClick: () => d.changeScene({ frame: { width: one.width, height: one.height } }),
            })),
          ])
        }
      >
        <Proportions className="i sm" aria-hidden />
        <span className="num">{`${width} × ${height}`}</span>
        <ChevronDown className="i chev" aria-hidden />
      </button>
    </div>
  );
}

/** Stage buttons on the picture's top-right corner (SPEC §8): show everything, ground grid. */
function StageButtons() {
  const t = useT();
  const d = useDirectorContext();
  return (
    <div className="corner at-tr stage-buttons">
      <button
        type="button"
        className="stage-btn"
        title={t("在自由视图里看到全部对象")}
        aria-label={t("在自由视图里看到全部对象")}
        onClick={() => {
          if (d.stageView === "shots") d.setStageView("free");
          d.setFrameAllKey((k) => k + 1);
        }}
      >
        <Crosshair className="i sm" aria-hidden />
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
      <button
        type="button"
        className={`stage-btn${d.quality === "fine" ? " is-on" : ""}`}
        title={t("柔和的阴影和角落里的暗部。播放时画面跟不上就关掉；截图和导出的画面总是最好的")}
        aria-label={t("精细光影")}
        aria-pressed={d.quality === "fine"}
        onClick={() => d.changeQuality(d.quality === "fine" ? "fast" : "fine")}
      >
        <SunMedium className="i sm" aria-hidden />
      </button>
    </div>
  );
}

/** What stands in the picture, and why it may not be what the shots ask for. */
function StageReadout() {
  const t = useT();
  const d = useDirectorContext();
  const { studio, time } = d;
  const shot = studio.shots[shotAt(studio.shots, d.frame)];
  const demo = studio.actors.some((actor) => d.actorMeta[actor.id]?.demoMannequin);
  const lens = d.track && d.stageView === "shots" ? `${Number(mmOf(d.track.fov[Math.min(d.track.frames - 1, d.frame)], shot.lens.sensor).toFixed(1))} mm` : t("自由视图");
  return (
    <>
      <div className="corner at-tl">
        <span className="stage-chip num" data-testid="stage-readout">
          <span className={`dot${d.playing ? " tally" : ""}`} />
          {`${shot.name} · ${lens} · F${fNum(d.frame)} · ${time.fps} FPS`}
        </span>
        {demo && <span className="stage-chip">{t("纯动作使用演示人偶")}</span>}
        {d.setPending && (
          <span className="stage-chip" role="status">
            <Loader2 className="i sm spin" aria-hidden />
            {t("正在搭布景")}
          </span>
        )}
      </div>
      {d.setProblem && (
        <div className="banner error stage-problem" role="alert">
          <span>{d.builtSet ? t("布景搭不出来，画面还是上一次的：{reason}", { reason: d.setProblem }) : t("布景搭不出来：{reason}", { reason: d.setProblem })}</span>
          <button type="button" className="btn btn-quiet" onClick={d.retrySet}>{t("重试")}</button>
        </div>
      )}
      {!d.setProblem && !d.trackProblem && d.interfaceProblems.length > 0 && (
        <div className="banner error stage-problem" role="alert">
          <span>{t("有的界面没有显示：{reason}", { reason: d.interfaceProblems.join(" ") })}</span>
        </div>
      )}
      {!d.setProblem && d.trackProblem && (
        <div className="banner error stage-problem" role="alert">
          <span>{t("镜头算不出来，画面还是上一次的：{reason}", { reason: d.trackProblem })}</span>
          <button type="button" className="btn btn-quiet" onClick={d.retryTrack}>{t("重试")}</button>
        </div>
      )}
    </>
  );
}

function NearbyAttachToast() {
  const t = useT();
  const d = useDirectorContext();
  const n = d.nearbyAttach;
  const actor = n && d.studio.actors.find((a) => a.id === n.actorId);
  const item = n && d.studio.items.find((it) => it.id === n.itemId);
  const meta = actor && d.actorMeta[actor.id];
  const [choice, setChoice] = useState<{ request: typeof n; meta: NonNullable<typeof meta>; bone: string }>();
  useEffect(() => {
    if (n && (!actor || !item || item.socketBinding)) d.setNearbyAttach(null);
  }, [n, actor, item, d.setNearbyAttach]);
  if (!n || !actor || !item || item.socketBinding) return null;
  const selectedBone = choice?.request === n && choice.meta === meta && meta?.assetId === actor.assetId &&
    meta.bones.includes(choice.bone) ? choice.bone : "";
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
          <BoneChoice actorId={actor.id} label={t("绑定骨骼名称")} value={selectedBone}
            choose={(bone) => { if (meta) setChoice({ request: n, meta, bone }); }} />
          <button type="button" className="btn btn-secondary" disabled={!selectedBone} onClick={() => d.applyVfxBinding(n.itemId, n.actorId, selectedBone, "follow")}>
            {t("骨骼跟随")}
          </button>
          <button type="button" className="btn btn-quiet" disabled={!selectedBone} onClick={() => d.applyVfxBinding(n.itemId, n.actorId, selectedBone, "detach_at_start")}>
            {t("开始后留在原地")}
          </button>
        </div>
      </div>
      <button type="button" className="ibtn" onClick={() => d.setNearbyAttach(null)} aria-label={t("关闭")} title={t("关闭")}>
        <X className="i" aria-hidden />
      </button>
    </div>
  );
}

/** Asks for a sound at the playhead in words. */
function SoundBox() {
  const t = useT();
  const d = useDirectorContext();
  const [words, setWords] = useState("");
  const close = () => d.setSoundBoxOpen(false);
  const ask = (make: boolean) => {
    if (!words.trim()) return;
    close();
    void d.askSound(words, d.frame, make);
  };
  return (
    <div className="dialog stage-pop" role="dialog" aria-label={t("在这一帧加一个声音")}>
      <div className="d-head">
        <Music className="i" aria-hidden />
        <div className="d-title">{t("在这一帧加一个声音")}</div>
        <span className="tag num">F{fNum(d.frame)}</span>
        <span className="spacer" />
        <button type="button" className="ibtn" onClick={close} aria-label={t("关闭")} title={t("关闭")}>
          <X className="i" aria-hidden />
        </button>
      </div>
      <div className="d-body">
        <textarea className="input textarea" autoFocus rows={2} value={words} aria-label={t("想听到什么")} placeholder={t("想听到什么？例如：铁门在身后重重关上")}
          onChange={(e) => setWords(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              ask(true);
            } else if (e.key === "Escape") close();
          }} />
        <div className="d-sub">{t("做好后去试听，留下的那条会自己放到这一帧。")}</div>
      </div>
      <div className="d-foot">
        <button type="button" className="btn btn-quiet" onClick={() => { close(); d.openAssets("sfx"); }}>{t("从音效库选")}</button>
        <button type="button" className="btn btn-quiet" disabled={!words.trim()} onClick={() => ask(false)}>{t("先占个位置")}</button>
        <button type="button" className="btn btn-secondary has-icon" disabled={!words.trim()} onClick={() => ask(true)}>
          <Sparkles className="i" aria-hidden />
          {t("做这个声音")}
        </button>
      </div>
    </div>
  );
}

/** Floating panels on the stage: AI edit at a frame, and a new sound at the playhead. */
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

      {d.soundBoxOpen && <SoundBox />}
    </>
  );
}

/** Stage plate: header rows, then the 3D picture with selection and overlays. */
export default function DirectorStage() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const { track, trackPending, trackProblem, builtSet, setPending, setProblem, interfaces, interfacesPending, interfaceProblems, quality, stageView } = d;
  const { frame: picture, shots, ui } = studio;
  const scene = useMemo((): ViewportScene => ({
    track, shots, picture, through: stageView === "shots", set: builtSet, quality, ui, interfaces,
    pending: trackPending || setPending || interfacesPending,
    problems: [...(trackProblem ? [t("镜头算不出来，画面还是上一次的：{reason}", { reason: trackProblem })] : []), ...(setProblem ? [t("布景搭不出来：{reason}", { reason: setProblem })] : []), ...interfaceProblems],
  }), [t, track, trackPending, trackProblem, builtSet, setPending, setProblem, interfaces, interfacesPending, interfaceProblems, quality, stageView, picture, shots, ui]);
  const empty = studio.actors.length === 0 && studio.items.length === 0 && studio.audioClips.length === 0;
  return (
    <section className="plate stage-plate" aria-label={t("3D 导演监视器")}>
      <StageHeader scene={scene} />
      <StageSubHeader />
      <WorkflowSlot name="stepper" />
      <div
        className={`stage dir-stage${d.stageDragActive ? " is-drop-active" : ""}`}
        onDragOver={d.handleStageDragOver}
        onDragLeave={d.handleStageDragLeave}
        onDrop={d.handleStageFallbackDrop}
      >
        <Viewport
          items={studio.items}
          actors={studio.actors}
          selectedId={studio.selectedId}
          selectedActorId={d.selectedActorId}
          soloLayerId={d.soloLayer && d.soloLayer.itemId === studio.selectedId ? d.soloLayer.layerId : null}
          frame={d.frame}
          fps={studio.fps}
          scene={scene}
          controlsRef={d.viewControls}
          grid={d.grid}
          anchorEnabled={false}
          view={d.stageView === "top" ? "top" : "perspective"}
          resetKey={0}
          frameAllKey={d.frameAllKey}
          replay={null}
          playing={d.playing}
          captureRef={d.captureRef}
          socketMarkers
          onSelect={d.selectVfx}
          onSelectActor={d.selectActor}
          onActorMeta={d.handleActorMeta}
          onDropAsset={d.handleViewportDropAsset}
          onBeginMove={(id) => studio.beginEdit(id)}
          onPreviewMove={(id, patch) => studio.updatePreview(id, patch as ItemPatch | ActorPatch)}
          onCommitMove={() => studio.commitEdit()}
        />
        <StageReadout />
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
