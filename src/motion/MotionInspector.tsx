import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ArrowDown,
  ArrowUp,
  Bone,
  Check,
  Copy,
  FlipHorizontal2,
  Link2,
  PersonStanding,
  SlidersHorizontal,
  Trash2,
  Users,
} from "lucide-react";
import { formatFixed, formatNumber, formatPercent, tc, useT } from "../i18n";
import NumField from "../shell/NumField";
import { CheckRow, Prop, Section, Select, useSections } from "../shell/Plate";
import { apiJson, type AssetRevision } from "../coreApi";
import { messageOf, type ProductionAsset } from "../useProduction";
import { jointLabel } from "../jointSlots";
import { RangeRow, Seg } from "./controls";
import { frameLabel, handPoseOptions, handPosePresets, motionTitle, type BoneReference, type RigMapInfo, type SequenceEntry } from "./model";
import { sequencePlan, type ClipDirectory, type ClipInfo, type Piece } from "./sequence";

export type InspectorTab = "style" | "bind" | "sequence" | "set";
type RootMode = "in_place" | "root_motion";
type BlendMask = "upper_body" | "right_arm" | "left_arm" | "full";

export interface StyleState {
  speed: number;
  amplitude: number;
  armSpace: number;
  posture: number;
  rootMode: RootMode;
  setSpeed: (v: number) => void;
  setAmplitude: (v: number) => void;
  setArmSpace: (v: number) => void;
  setPosture: (v: number) => void;
  setRootMode: (v: RootMode) => void;
  changed: boolean;
  /** Why the sliders do nothing now. */
  blocked: string | null;
  onApply: (replaceSource: boolean) => void;
  onMirror: () => void;
}

export interface PoseState {
  /** Slot of the chosen joint. */
  joint: string | null;
  joints: string[];
  setJoint: (slot: string | null) => void;
  /** Turn of the joint against the motion, in degrees; null while it cannot be changed. */
  angles: [number, number, number] | null;
  setAngle: (axis: 0 | 1 | 2, degrees: number) => void;
  onAngleDone: () => void;
  frame: number;
  lastFrame: number;
  /** The joint has a key at this frame. */
  keyed: boolean;
  onKey: () => void;
  onRemoveKey: () => void;
  range: [number, number] | null;
  setRange: (range: [number, number] | null) => void;
  notes: string[];
}

export interface HandState {
  left: string;
  right: string;
  setLeft: (v: string) => void;
  setRight: (v: string) => void;
  antiClip: boolean;
  setAntiClip: (v: boolean) => void;
}

export interface BlendState {
  overlayId: string;
  setOverlayId: (v: string) => void;
  mask: BlendMask;
  setMask: (v: BlendMask) => void;
  weight: number;
  setWeight: (v: number) => void;
  candidates: ProductionAsset[];
  onRun: () => void;
}

export interface BindState {
  targetId: string;
  scene: { open: boolean; cancel: () => void } | null;
  onTarget: (id: string) => void;
  models: ProductionAsset[];
  alignRestPose: boolean;
  setAlignRestPose: (v: boolean) => void;
  groundFeet: boolean;
  setGroundFeet: (v: boolean) => void;
  onRetarget: () => void;
  rigMap: RigMapInfo | null;
  /** The map being edited is the selected clip's own, because it has none yet. */
  rigMapIsClip: boolean;
  draftMap: Record<string, BoneReference>;
  draftStandard: string;
  setDraftStandard: (std: string) => void;
  setDraftBone: (slot: string, bone: BoneReference) => void;
  expanded: boolean;
  setExpanded: (v: boolean) => void;
  busy: boolean;
  onSaveMap: () => void;
  onApplySpatialProposal: () => void;
}

export interface SequenceState {
  items: SequenceEntry[];
  name: string;
  setName: (v: string) => void;
  loop: boolean;
  setLoop: (v: boolean) => void;
  loopFrames: number;
  setLoopFrames: (v: number) => void;
  motions: ProductionAsset[];
  onAdd: (asset: ProductionAsset) => void;
  onMove: (idx: number, delta: -1 | 1) => void;
  onPatch: (uid: string, patch: Partial<SequenceEntry>) => void;
  onRemove: (uid: string) => void;
  onItemMenu: (e: React.MouseEvent, idx: number) => void;
  onRun: (clips: Piece[]) => void;
}

/** One directory request per file, independent of clip choice, row order, speed and repeated uses. */
function useSequenceSources(items: SequenceEntry[]) {
  const t = useT();
  const wanted = JSON.stringify([...new Set(items.map((it) => it.assetId))].sort());
  const pending = useRef(new Map<string, Promise<ClipInfo>>());
  const [sources, setSources] = useState(new Map<string, ClipInfo>());
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const keys = new Set<string>(JSON.parse(wanted));
    let active = true;
    const requests = pending.current;
    for (const key of requests.keys()) if (!keys.has(key)) requests.delete(key);
    const read = async (asset: string): Promise<ClipInfo> => {
      try {
        const { fps, clips } = await apiJson<ClipDirectory>("/production/motion/clips/" + encodeURIComponent(asset));
        if (!Number.isFinite(fps) || fps <= 0 || !clips?.length || !clips.every((clip) =>
          clip.name && ("error" in clip ? clip.error : Number.isFinite(clip.duration) && clip.duration >= 0))) {
          throw new Error(t("无法读取片段名称或时长"));
        }
        return { fps, clips };
      } catch (err) {
        return { error: messageOf(err) };
      }
    };
    // React may apply this updater after the requests below have started. A retry
    // must clear the stale error immediately, even if a new request is pending.
    const retained = new Set(requests.keys());
    setSources((old) => new Map([...old].filter(([asset]) => retained.has(asset))));
    for (const asset of keys) {
      const request = requests.get(asset) ?? read(asset);
      requests.set(asset, request);
      void request.then((result) => {
        if (active) setSources((old) => old.get(asset) === result ? old : new Map(old).set(asset, result));
      });
    }
    return () => { active = false; };
  }, [wanted, attempt, t]);
  return { ...sequencePlan(items, sources), retry: (item: SequenceEntry) => {
    pending.current.delete(item.assetId);
    retry((value) => value + 1);
  } };
}

/**
 * Docked inspector of the motion workshop (SPEC §3, §7): a tab strip (调校 · 角色映射 · 拼接), collapsible sections
 * per tab and a footer with that tab's actions. With `strip` it shrinks to a 44 px column of tab icons.
 */
export default function MotionInspector({
  tab,
  onTab,
  strip,
  onExpand,
  hasMotion,
  busy,
  style,
  pose,
  hands,
  blend,
  revisions,
  selected,
  onSelectRevision,
  onRestoreRevision,
  bind,
  sequence,
  characterSet,
}: {
  tab: InspectorTab;
  onTab: (tab: InspectorTab) => void;
  strip: boolean;
  onExpand: (tab: InspectorTab) => void;
  hasMotion: boolean;
  busy: boolean;
  style: StyleState;
  pose: PoseState;
  hands: HandState;
  blend: BlendState;
  revisions: AssetRevision[];
  selected: string | null;
  onSelectRevision: (assetId: string) => void;
  /** Puts a version that was replaced back in the place of the selected one. */
  onRestoreRevision: (assetId: string) => void;
  bind: BindState;
  sequence: SequenceState;
  characterSet: ReactNode;
}) {
  const t = useT();
  const sections = useSections("motion", { blend: true, history: true });
  const joined = useSequenceSources(tab === "sequence" ? sequence.items : []);
  const badCount = sequence.loop && (!Number.isSafeInteger(sequence.loopFrames) || sequence.loopFrames < 1);
  const invalidLoop = badCount || (sequence.loop && joined.frames !== null && sequence.loopFrames >= joined.frames);
  const sec = (id: string) => ({ collapsed: sections.collapsed(id), onToggle: () => sections.toggle(id) });
  // "unknown" is the daemon's word for a rig nobody has described: the counter alone says that.
  const rigLabel = (bind.rigMap?.skeletonStandard || (bind.rigMap?.rigType === "unknown" ? "" : bind.rigMap?.rigType) || "").toUpperCase();
  const rigSlots = bind.rigMap ? [
    ...bind.rigMap.slots.map(({ canonical, label }) => ({ canonical, label: tc(label) })),
    ...Object.keys(bind.rigMap.mappingIssues).filter(key => !bind.rigMap!.slots.some(slot => slot.canonical === key))
      .map(canonical => ({ canonical, label: jointLabel(canonical) })),
  ] : [];
  const tabs: Array<{ id: InspectorTab; label: string; icon: ReactNode; count?: number }> = [
    { id: "style", label: t("调校"), icon: <SlidersHorizontal className="i" /> },
    { id: "bind", label: t("角色映射"), icon: <PersonStanding className="i" /> },
    { id: "sequence", label: t("拼接"), icon: <Link2 className="i" />, count: sequence.items.length || undefined },
    { id: "set", label: t("动作集"), icon: <Users className="i" /> },
  ];

  if (strip) {
    return (
      <aside className="plate insp is-strip mo-insp" aria-label={t("动作编辑工具")}>
        {tabs.map((x) => (
          <button key={x.id} type="button" className="rail-item" aria-label={x.label} onClick={() => onExpand(x.id)}>
            {x.icon}
            <span className="tooltip" aria-hidden="true">{x.label}</span>
          </button>
        ))}
      </aside>
    );
  }

  const rootLabel = style.rootMode === "in_place" ? t("原地") : t("真实位移");
  const handOptions = handPoseOptions();

  return (
    <aside className="plate insp mo-insp" aria-label={t("动作编辑工具")}>
      <div className="tabs" role="tablist" aria-label={t("动作编辑工具")}>
        {tabs.map((x) => (
          <button key={x.id} type="button" role="tab" aria-selected={tab === x.id} className={"tab" + (tab === x.id ? " is-active" : "")} onClick={() => onTab(x.id)}>
            {x.icon}{x.label}{x.count !== undefined && <span className="count">{formatNumber(x.count)}</span>}
          </button>
        ))}
      </div>

      {tab === "style" && (
        <>
          <div className="scroll insp-scroll" role="tabpanel">
            <Section
              id="live"
              title={t("实时调校")}
              summary={`${formatFixed(style.speed, 2)}× · ${formatPercent(Math.round(style.amplitude * 100))} · ${rootLabel}`}
              {...sec("live")}
            >
              <p className="section-note">{style.blocked ?? t("拖动滑块即时预览，满意后再应用")}</p>
              <RangeRow disabled={style.blocked !== null} label={t("速度")} value={style.speed} min={0.5} max={2} step={0.05} neutral={1} changed={Math.abs(style.speed - 1) > 0.01}
                valueText={`${formatFixed(style.speed, 2)}×`} onChange={style.setSpeed} onReset={() => style.setSpeed(1)} />
              <RangeRow disabled={style.blocked !== null} label={t("幅度")} value={style.amplitude} min={0.4} max={1.6} step={0.05} neutral={1} changed={Math.abs(style.amplitude - 1) > 0.01}
                valueText={formatPercent(Math.round(style.amplitude * 100))} onChange={style.setAmplitude} onReset={() => style.setAmplitude(1)} />
              <RangeRow disabled={style.blocked !== null} label={t("手臂外展")} value={style.armSpace} min={-0.3} max={1} step={0.05} neutral={0} changed={Math.abs(style.armSpace) > 0.01}
                valueText={formatPercent(Math.round(style.armSpace * 100))} onChange={style.setArmSpace} onReset={() => style.setArmSpace(0)} />
              <RangeRow disabled={style.blocked !== null} label={t("体态")} value={style.posture} min={-0.5} max={0.5} step={0.05} neutral={0} changed={Math.abs(style.posture) > 0.01}
                valueText={formatNumber(Math.round(style.posture * 100), { signDisplay: "exceptZero" })} sub={[t("挺拔"), t("潜行")]}
                onChange={style.setPosture} onReset={() => style.setPosture(0)} />
              <Prop label={t("根运动")}>
                <Seg
                  className="shrink"
                  label={t("根运动模式")}
                  disabled={style.blocked !== null}
                  value={style.rootMode}
                  onChange={style.setRootMode}
                  options={[
                    { value: "in_place", label: t("原地"), title: t("角色原地循环播放（In-Place）") },
                    { value: "root_motion", label: t("真实位移"), title: t("保留真实位移（Root Motion）") },
                  ]}
                />
              </Prop>
              <Prop label="">
                <button type="button" className="btn btn-quiet has-icon mo-inline-btn" disabled={!hasMotion || busy} onClick={style.onMirror}>
                  <FlipHorizontal2 className="i" />{t("左右镜像")}
                </button>
              </Prop>
            </Section>

            <Section id="pose" title={t("姿态")} summary={pose.joint ? `${jointLabel(pose.joint)} · ${frameLabel(pose.frame)}` : undefined} {...sec("pose")}>
              {pose.notes.map((note) => <p key={note} className="section-note">{note}</p>)}
              <Prop label={t("关节")}>
                <Select className="fill" label={t("关节")} value={pose.joint ?? ""} onChange={(slot) => pose.setJoint(slot || null)}
                  options={[{ value: "", label: t("在画面上点选关节") }, ...pose.joints.map((slot) => ({ value: slot, label: jointLabel(slot) }))]} />
              </Prop>
              <Prop label={<span title={t("相对原动作转过的角度")}>{t("旋转")}</span>}>
                <div className="vec fill">
                  {(["x", "y", "z"] as const).map((axis, i) => (
                    <NumField key={axis} axis={axis} unit="°" digits={1} trim label={`${axis.toUpperCase()}°`} value={pose.angles?.[i] ?? 0} disabled={!pose.angles}
                      onChange={(v) => pose.setAngle(i as 0 | 1 | 2, v)} onDone={pose.onAngleDone} />
                  ))}
                </div>
              </Prop>
              <Prop label={t("关键帧")}>
                <div className="mo-frame-row">
                  <span className="tag"><span className="num">{frameLabel(pose.frame)}</span></span>
                  <button type="button" className="btn btn-secondary mo-inline-btn" disabled={!pose.angles || busy} onClick={pose.keyed ? pose.onRemoveKey : pose.onKey}>
                    {pose.keyed ? t("删除关键帧") : t("打关键帧")}
                  </button>
                </div>
              </Prop>
              <Prop label={<span title={t("选中一段时间，用来说明要改哪一段；也可以按住 Shift 在时间轴上拖动")}>{t("时间段")}</span>}>
                <div className="mo-frame-row">
                  {pose.range ? (
                    <>
                      <NumField compact label={t("从第几帧")} value={pose.range[0]} min={0} max={pose.range[1] - 1} onChange={(v) => pose.setRange([Math.min(Math.max(0, v), pose.range![1] - 1), pose.range![1]])} />
                      <NumField compact label={t("到第几帧")} value={pose.range[1]} min={pose.range[0] + 1} max={pose.lastFrame}
                        onChange={(v) => pose.setRange([pose.range![0], Math.max(pose.range![0] + 1, Math.min(v, pose.lastFrame))])} />
                      <button type="button" className="btn btn-quiet mo-inline-btn" onClick={() => pose.setRange(null)}>{t("取消")}</button>
                    </>
                  ) : (
                    <button type="button" className="btn btn-quiet mo-inline-btn" disabled={pose.lastFrame < 1} onClick={() => pose.setRange([0, pose.lastFrame])}>{t("选取一段")}</button>
                  )}
                </div>
              </Prop>
            </Section>

            <Section id="hands" title={t("手部与防穿模")} summary={hands.antiClip ? t("防穿模") : undefined} {...sec("hands")}>
              <p className="section-note">{t("显式选择左右手手势；留空时保持原动画手指不变")}</p>
              <div className="chips mo-hand-presets">
                {handPosePresets().map((p) => (
                  <button key={p.label} type="button" className={"chip outline" + (hands.left === p.left && hands.right === p.right ? " is-active" : "")}
                    onClick={() => { hands.setLeft(p.left); hands.setRight(p.right); }}>
                    {p.label}
                  </button>
                ))}
              </div>
              <Prop label={t("左手")}>
                <Select className="fill" label={t("左手手势")} value={hands.left} onChange={hands.setLeft} options={handOptions} />
              </Prop>
              <Prop label={t("右手")}>
                <Select className="fill" label={t("右手手势")} value={hands.right} onChange={hands.setRight} options={handOptions} />
              </Prop>
              <Prop label="">
                <CheckRow checked={hands.antiClip} onChange={hands.setAntiClip}>{t("躯干胶囊体防穿模保护（防止手臂穿胸）")}</CheckRow>
              </Prop>
            </Section>

            <Section id="blend" title={t("分层融合")} summary={blend.overlayId ? motionTitle(blend.candidates.find((a) => a.id === blend.overlayId)?.name ?? "") : undefined} {...sec("blend")}>
              <Prop label={t("叠加动作")}>
                <Select className="fill" label={t("叠加到上身的动作")} value={blend.overlayId} onChange={blend.setOverlayId}
                  options={[{ value: "", label: t("选择动作…") }, ...blend.candidates.map((a) => ({ value: a.id, label: motionTitle(a.name) }))]} />
              </Prop>
              <Prop label={t("部位")}>
                <Select className="fill" label={t("部位")} value={blend.mask} onChange={(v) => blend.setMask(v as BlendMask)}
                  options={[
                    { value: "upper_body", label: t("上半身") },
                    { value: "right_arm", label: t("仅右臂") },
                    { value: "left_arm", label: t("仅左臂") },
                    { value: "full", label: t("全身") },
                  ]} />
              </Prop>
              <Prop label={t("权重")}>
                <NumField label={t("权重")} value={blend.weight} min={0.1} max={1} step={0.1} digits={1} onChange={blend.setWeight} />
                <button type="button" className="btn btn-secondary mo-inline-btn" disabled={!hasMotion || !blend.overlayId || busy} onClick={blend.onRun}>
                  {t("生成融合动作")}
                </button>
              </Prop>
            </Section>

            {revisions.length > 0 && (
              <Section id="history" title={t("修订历史")} count={formatNumber(revisions.length)} {...sec("history")}>
                <div className="mo-revs">
                  {revisions.map((rev, i) => {
                    const op = typeof rev.operation === "object" && rev.operation ? rev.operation : null;
                    const desc = op ? String(op.kind || op.type || "import") : String(rev.operation);
                    const current = rev.asset === selected;
                    if (rev.replaced) return (
                      <div key={rev.id} className="ver">
                        <span className="id">{i + 1}</span>
                        <span className="d" title={motionTitle(rev.name)}>{motionTitle(rev.name)}</span>
                        <button type="button" className="btn btn-quiet mo-inline-btn" disabled={busy} title={t("用这个版本换下当前版本，当前版本留在这里")} onClick={() => onRestoreRevision(rev.asset)}>
                          {t("换回")}
                        </button>
                      </div>
                    );
                    return (
                      <button key={rev.id} type="button" className={"ver" + (current ? " cur" : "")} aria-current={current || undefined} onClick={() => onSelectRevision(rev.asset)}>
                        <span className="id">{i + 1}</span>
                        <span className="d" title={motionTitle(rev.name)}>{motionTitle(rev.name)}</span>
                        <span className="t">{desc}</span>
                      </button>
                    );
                  })}
                </div>
              </Section>
            )}
          </div>
          <div className="plate-foot mo-insp-foot">
            <button type="button" className="btn btn-quiet has-icon" disabled={!hasMotion || !style.changed || busy} title={t("保留原动作，另存为新版本")} onClick={() => style.onApply(false)}>
              <Copy className="i" />{t("另存为副本")}
            </button>
            <button type="button" className="btn btn-secondary has-icon" disabled={!hasMotion || !style.changed || busy} onClick={() => style.onApply(true)}>
              <Check className="i" />{t("应用调校")}
            </button>
          </div>
        </>
      )}

      {tab === "bind" && (
        <>
          <div className="scroll insp-scroll" role="tabpanel">
            {bind.scene && (
              <p className="section-note" role="status">
                {bind.models.length
                  ? t("此动作没有角色网格。选择角色后，成品会保存到 3D 模型库并加入场景。")
                  : t("此动作没有角色网格。请先在 3D 模型库添加带骨骼的角色。")}
              </p>
            )}
            <Section id="bind" title={t("绑定到角色")} {...sec("bind")}>
              <p className="section-note">{t("把当前动作应用到模型库中带骨骼的角色")}</p>
              <Prop label={t("目标角色")}>
                <Select className="fill" label={t("选择目标角色模型")} value={bind.targetId} onChange={bind.onTarget}
                  options={[
                    { value: "", label: t("选择角色…") },
                    ...bind.models.map((a) => ({
                      value: a.id,
                      label: a.category === "rigged_char" ? t("底模 · {name}", { name: motionTitle(a.name) }) : t("角色 · {name}", { name: motionTitle(a.name) }),
                    })),
                  ]} />
              </Prop>
              <Prop label="" top>
                <div className="mo-checks">
                  <CheckRow checked={bind.alignRestPose} onChange={bind.setAlignRestPose}>{t("自动对齐初始姿势（T / A-pose）")}</CheckRow>
                  <CheckRow checked={bind.groundFeet} onChange={bind.setGroundFeet}>{t("双脚自动贴地")}</CheckRow>
                </div>
              </Prop>
            </Section>

            {bind.rigMap && (
              <Section
                id="rigmap"
                title={t("骨骼映射")}
                summary={[`${bind.rigMap.coverage.matched}/${bind.rigMap.coverage.total}`, rigLabel].filter(Boolean).join(" · ")}
                actions={
                  <span className={"tag " + (bind.rigMap.coverage.matched >= 15 ? "ok" : "warn")}>
                    <span className="num">{bind.rigMap.coverage.matched}/{bind.rigMap.coverage.total}</span>{rigLabel && ` · ${rigLabel}`}
                  </span>
                }
                {...sec("rigmap")}
              >
                {bind.rigMapIsClip && (
                  <p className="section-note" role="status">
                    {t("这段动作还没有骨骼映射，所以不能套到角色上，也看不到重心、轨迹和落脚。请先为动作本身选择骨架标准，或手动指定骨骼。")}
                  </p>
                )}
                <p className="section-note">
                  {bind.rigMap.spatialSlots.length > 0
                    ? t("共 {joints} 根关节。请选择明确骨架标准或手动指定槽位（含 {spatial} 项空间建议，确认保存后生效）。", { joints: String(bind.rigMap.jointCount), spatial: String(bind.rigMap.spatialSlots.length) })
                    : t("共 {joints} 根关节。请选择明确骨架标准或手动指定骨骼槽位后保存。", { joints: String(bind.rigMap.jointCount) })}
                </p>
                <Prop label={t("骨架标准")}>
                  <Select
                    className="fill"
                    label={t("骨架标准")}
                    disabled={bind.busy}
                    value={bind.draftStandard}
                    onChange={bind.setDraftStandard}
                    options={[
                      { value: "", label: t("未指定（仅用手动映射 / VRM）") },
                      ...(bind.rigMap.availableStandards || []).map((std) => ({ value: std, label: std })),
                    ]}
                  />
                </Prop>
                <div className="mo-btn-row">
                  <button type="button" className="btn btn-secondary has-icon" disabled={bind.busy} onClick={bind.onSaveMap}>
                    <Bone className="i" />{bind.busy ? t("保存中…") : t("保存映射")}
                  </button>
                  {bind.rigMap.spatialSlots.length > 0 && (
                    <button type="button" className="btn btn-quiet" disabled={bind.busy} onClick={bind.onApplySpatialProposal}>
                      {t("填入空间建议")}
                    </button>
                  )}
                  <button type="button" className="btn btn-quiet" aria-expanded={bind.expanded} onClick={() => bind.setExpanded(!bind.expanded)}>
                    {bind.expanded ? t("收起") : t("手动调整")}
                  </button>
                </div>
                {bind.expanded && (
                  <div className="mo-rig-list">
                    {rigSlots.map(({ canonical, label }) => {
                      const entries = bind.rigMap!.hierarchy;
                      const draft = bind.draftMap[canonical];
                      const issue = bind.rigMap!.mappingIssues[canonical];
                      // A file's VRM mapping can disambiguate a legacy saved name.
                      const ref = draft === undefined || (!issue && draft && draft === bind.rigMap!.savedMap[canonical])
                        ? bind.rigMap!.effectiveMap[canonical] : draft;
                      const selected = entries.find(row => typeof ref === "string" ? row.reference === ref
                        : ref && ref.assetId === bind.rigMap!.modelId && row.node === ref.node);
                      return <div key={canonical}>
                        <Prop label={label}>
                          <Select className="fill" label={label} disabled={bind.busy} value={selected ? String(selected.node) : ref ? "invalid" : ""}
                            onChange={(v) => {
                              if (!v) bind.setDraftBone(canonical, "");
                              else {
                                const row = entries.find(option => String(option.node) === v);
                                if (row) bind.setDraftBone(canonical, row.reference);
                              }
                            }}
                            options={[{ value: "", label: t("未映射") },
                              ...(ref && !selected ? [{ value: "invalid", label: t("旧映射失效") }] : []),
                              ...entries.map(row => ({ value: String(row.node), label: typeof row.reference === "string" ? row.name : `${row.name} (#${row.node})` }))]} />
                        </Prop>
                        {issue && <p className="section-note" role="alert">{issue}</p>}
                      </div>;
                    })}
                    <div className="mo-btn-row end">
                      <button type="button" className="btn btn-secondary" disabled={bind.busy} onClick={bind.onSaveMap}>
                        {t("保存映射并刷新预览")}
                      </button>
                    </div>
                  </div>
                )}
              </Section>
            )}
          </div>
          <div className="plate-foot mo-insp-foot">
            {bind.scene && (
              <button type="button" className="btn btn-quiet" disabled={busy} onClick={bind.scene.cancel}>{t("取消")}</button>
            )}
            <button type="button" className="btn btn-secondary has-icon" disabled={!hasMotion || !bind.targetId || busy || bind.busy} onClick={bind.onRetarget}>
              <Link2 className="i" />
              {bind.scene ? (bind.scene.open ? t("绑定并打开场景") : t("绑定并加入场景")) : t("保存到 3D 模型库")}
            </button>
          </div>
        </>
      )}

      {tab === "sequence" && (
        <>
          <div className="scroll insp-scroll mo-seq-panel" role="tabpanel">
            <Section id="sequence" title={t("动作拼接")} count={sequence.items.length ? formatNumber(sequence.items.length) : undefined} {...sec("sequence")}>
              <p className="section-note">{t("过渡帧是两段变速后重叠的帧数，同时混合姿势和水平速度。填 0 可直接切换。")}</p>
              <Prop label={t("输出名称")}>
                <label className="input fill">
                  <input type="text" aria-label={t("输出名称")} placeholder={t("组合动作名称")} value={sequence.name} onChange={(e) => sequence.setName(e.target.value)} />
                </label>
              </Prop>
              <Prop label={t("添加")}>
                <Select className="fill" label={t("添加动作到拼接序列")} value="" display={t("＋ 添加动作…")}
                  onChange={(id) => { const found = sequence.motions.find((a) => a.id === id); if (found) sequence.onAdd(found); }}
                  options={[{ value: "", label: t("＋ 添加动作…") }, ...sequence.motions.map((a) => ({ value: a.id, label: motionTitle(a.name) }))]} />
              </Prop>
              <div className="mo-seq">
                {joined.rows.map(({ item: it, source, names, selected, count, tooLong, overlap, missing, invalidSpeed, invalidBlend, overflow, error }, idx) => (
                  <div key={it.uid} className="mo-seq-item" onContextMenu={(e) => sequence.onItemMenu(e, idx)}>
                    <div className="row">
                      <span className="mo-seq-idx num">{idx + 1}</span>
                      <span className="name" title={motionTitle(it.name)}>{motionTitle(it.name)}</span>
                      <span className="trail">
                        <button type="button" className="ibtn cmp" aria-label={t("上移")} title={t("上移")} disabled={idx === 0} onClick={() => sequence.onMove(idx, -1)}>
                          <ArrowUp className="i sm" />
                        </button>
                        <button type="button" className="ibtn cmp" aria-label={t("下移")} title={t("下移")} disabled={idx === sequence.items.length - 1} onClick={() => sequence.onMove(idx, 1)}>
                          <ArrowDown className="i sm" />
                        </button>
                        <button type="button" className="ibtn cmp" aria-label={t("移除")} title={t("移除")} onClick={() => sequence.onRemove(it.uid)}>
                          <Trash2 className="i sm" />
                        </button>
                      </span>
                    </div>
                    <div className="mo-seq-fields">
                      {names && (names.length > 1 || missing) && (
                        <Select className="fill" label={t("第 {n} 段的片段", { n: idx + 1 })} value={selected === undefined || missing ? "" : String(selected)}
                          onChange={(value) => sequence.onPatch(it.uid, { clipIndex: value === "" ? undefined : Number(value) })}
                          options={[{ value: "", label: t("选择片段") }, ...names.map((name, i) => ({ value: String(i), label: `${i + 1} · ${name}` }))]} />
                      )}
                      <span className="mo-seq-field">
                        <span className="k">{t("速度")}</span>
                        <NumField compact label={t("速度")} value={it.speed} min={0} invalid={invalidSpeed || overflow} step={0.1} digits={6} trim unit="×"
                          onChange={(speed) => sequence.onPatch(it.uid, { speed })} />
                      </span>
                      {(idx > 0 || invalidBlend) && (
                        <span className="mo-seq-field">
                          <span className="k">{t("过渡帧")}</span>
                          <NumField compact label={t("过渡帧")} value={it.blendFrames} min={0} invalid={invalidBlend || tooLong}
                            onChange={(blendFrames) => sequence.onPatch(it.uid, { blendFrames })} />
                        </span>
                      )}
                      {!source && <span className="section-note">{t("正在读取片段…")}</span>}
                      {source && "error" in source && <span role="alert">{source.error} <button type="button" className="btn btn-quiet"
                        onClick={() => joined.retry(it)}>{t("重试")}</button></span>}
                      {error && <span role="alert">{error}</span>}
                      {missing && <span role="alert">{t("源动作里没有此片段，请重新选择")}</span>}
                      {invalidSpeed && <span role="alert">{t("速度须大于 0")}</span>}
                      {invalidBlend && <span role="alert">{t("过渡帧数须为非负整数")}</span>}
                      {overflow ? <span role="alert">{t("变速后的帧数超出可计算的范围，请提高速度")}</span>
                        : tooLong && overlap !== null ? <span role="alert">{t("变速后最多重叠 {n} 帧", { n: overlap })}</span>
                        : count !== undefined && <span className="section-note">{t("变速后 {n} 帧", { n: count })}</span>}
                    </div>
                  </div>
                ))}
                {sequence.items.length === 0 && (
                  <p className="mo-lib-empty">{t("点击动作卡片上的「＋」或使用上方菜单。添加一段可提取片段或变速，添加多段可连续拼接。")}</p>
                )}
              </div>
              <CheckRow checked={sequence.loop} onChange={sequence.setLoop}>{t("首尾无缝循环")}</CheckRow>
              {sequence.loop && <Prop label={t("循环过渡")}>
                <NumField compact label={t("循环过渡帧")} value={sequence.loopFrames} min={1} invalid={invalidLoop} onChange={sequence.setLoopFrames} />
              </Prop>}
              {joined.frames !== null && joined.frames > 0 && joined.fps !== undefined && (
                badCount ? <p role="alert">{t("循环过渡帧数须为正整数")}</p>
                  : invalidLoop ? <p role="alert">{t("首帧后只有 {n} 帧可用于循环过渡", { n: joined.frames - 1 })}</p>
                  : <p className="section-note">{t("合计 {n} 帧，时长 {seconds} 秒", { n: joined.frames, seconds: formatFixed((joined.frames - 1) / joined.fps, 2) })}</p>
              )}
            </Section>
          </div>
          <div className="plate-foot mo-insp-foot">
            <button type="button" className="btn btn-secondary has-icon" disabled={!sequence.items.length || !joined.clips || invalidLoop || busy}
              onClick={() => { if (joined.clips) sequence.onRun(joined.clips); }}>
              <Link2 className="i" />
              {sequence.items.length > 0 ? t("拼接生成（{n} 段）", { n: sequence.items.length }) : t("拼接生成")}
            </button>
          </div>
        </>
      )}

      {tab === "set" && characterSet}
    </aside>
  );
}
