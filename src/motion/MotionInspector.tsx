import type { ReactNode } from "react";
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
import type { AssetRevision } from "../coreApi";
import type { ProductionAsset } from "../useProduction";
import { jointLabel } from "../jointSlots";
import { RangeRow, Seg } from "./controls";
import { frameLabel, handPoseOptions, handPosePresets, motionTitle, type RigMapInfo, type SequenceEntry } from "./model";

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
  draftMap: Record<string, string>;
  draftStandard: string;
  setDraftStandard: (std: string) => void;
  setDraftBone: (slot: string, bone: string) => void;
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
  motions: ProductionAsset[];
  onAdd: (asset: ProductionAsset) => void;
  onMove: (idx: number, delta: -1 | 1) => void;
  onPatch: (uid: string, patch: Partial<SequenceEntry>) => void;
  onRemove: (uid: string) => void;
  onItemMenu: (e: React.MouseEvent, idx: number) => void;
  onRun: () => void;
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
  const sec = (id: string) => ({ collapsed: sections.collapsed(id), onToggle: () => sections.toggle(id) });
  // "unknown" is the daemon's word for a rig nobody has described: the counter alone says that.
  const rigLabel = (bind.rigMap?.skeletonStandard || (bind.rigMap?.rigType === "unknown" ? "" : bind.rigMap?.rigType) || "").toUpperCase();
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
                    {bind.rigMap.slots.map((slot) => (
                      <Prop key={slot.canonical} label={tc(slot.label)}>
                        <Select className="fill" label={tc(slot.label)} value={bind.draftMap[slot.canonical] ?? ""} onChange={(v) => bind.setDraftBone(slot.canonical, v)}
                          options={[{ value: "", label: t("未映射") }, ...bind.rigMap!.targetBones.map((bn) => ({ value: bn, label: bn }))]} />
                      </Prop>
                    ))}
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
            <button type="button" className="btn btn-secondary has-icon" disabled={!hasMotion || !bind.targetId || busy} onClick={bind.onRetarget}>
              <Link2 className="i" />{t("保存到 3D 模型库")}
            </button>
          </div>
        </>
      )}

      {tab === "sequence" && (
        <>
          <div className="scroll insp-scroll" role="tabpanel">
            <Section id="sequence" title={t("动作拼接")} count={sequence.items.length ? formatNumber(sequence.items.length) : undefined} {...sec("sequence")}>
              <p className="section-note">{t("按顺序串联多段动作，衔接处自动平滑过渡")}</p>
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
                {sequence.items.map((it, idx) => (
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
                      <span className="mo-seq-field">
                        <span className="k">{t("速度")}</span>
                        <NumField compact label={t("速度")} value={it.speed} min={0.4} max={2.5} step={0.1} digits={1} unit="×"
                          onChange={(speed) => sequence.onPatch(it.uid, { speed })} />
                      </span>
                      {idx > 0 && (
                        <span className="mo-seq-field">
                          <span className="k">{t("过渡帧")}</span>
                          <NumField compact label={t("过渡帧")} value={it.blendFrames} min={0} max={24}
                            onChange={(blendFrames) => sequence.onPatch(it.uid, { blendFrames })} />
                        </span>
                      )}
                    </div>
                  </div>
                ))}
                {sequence.items.length === 0 && (
                  <p className="mo-lib-empty">{t("在动作卡片上点击「＋」，或使用上方菜单，添加至少 2 段动作即可拼接。")}</p>
                )}
              </div>
              <CheckRow checked={sequence.loop} onChange={sequence.setLoop}>{t("首尾无缝循环")}</CheckRow>
            </Section>
          </div>
          <div className="plate-foot mo-insp-foot">
            <button type="button" className="btn btn-secondary has-icon" disabled={sequence.items.length < 2 || busy} onClick={sequence.onRun}>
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
