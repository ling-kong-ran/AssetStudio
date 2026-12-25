import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  AudioWaveform,
  Box,
  Check,
  Copy,
  Link2,
  Loader2,
  Music,
  Package,
  PackageCheck,
  Play,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { formatFixed, formatNumber, formatPercent, t, tcName, useT } from "../i18n";
import { localizeVfxCategory } from "../i18nTerms";
import type { PublishTarget } from "../coreApi";
import { useSceneFormat, type SceneField, type SceneParts } from "../scene/format";
import { previewLength } from "../vfx";
import { ENGINE_EXPORT_TARGETS, HOLD_MODES, aiDirectorSuggestions, fNum } from "./model";
import { SceneInspector, ShotInspector } from "./ShotInspector";
import { NumField, Prop, RangeField, Section, Switch } from "./controls";
import { ClipOwner, CueInspector, RowSounds } from "./SoundFields";
import { useDirectorContext } from "./useDirector";
import type { ActorRole, PointBinding, SceneActor, SceneAudioClip, SceneItem } from "../types";
import WorkflowPicker from "../workflow/WorkflowPicker";
import { PaidExportNotice, type PaidExportPreflight } from "../PaidExportNotice";

function ObjHead({ icon, tone, title, sub }: { icon: ReactNode; tone: "motion" | "vfx" | "sfx"; title: string; sub: string }) {
  return (
    <div className="insp-obj">
      <span className={`glyph g-${tone}`}>{icon}</span>
      <span className="insp-obj-text">
        <span className="t" title={title}>{title}</span>
        <span className="s">{sub}</span>
      </span>
    </div>
  );
}

function times(v: number): string {
  return `${formatFixed(v, 2)}×`;
}

/** The limits the format has for a number of a row. None before it has arrived: the workspace then takes any. */
function useLimits(part: SceneParts) {
  const { format } = useSceneFormat();
  return (field: string): { min?: number; max?: number } => {
    const spec = (format?.scene[part] as (SceneField & { type: "rows" }) | undefined)?.fields[field];
    return spec && "min" in spec ? { min: spec.min, max: spec.max } : {};
  };
}

const ROLES: Record<ActorRole, () => string> = { character: () => t("角色"), prop: () => t("道具"), environment: () => t("布景") };

/** How large the model is made and where its pivot sits. Its true size comes from its file. */
function SizeFields({ actor, ready }: { actor: SceneActor; ready: boolean }) {
  const t = useT();
  const d = useDirectorContext();
  const limits = useLimits("actors");
  const { viewControls, studio } = d;
  const [tall, setTall] = useState<number | null>(null);
  useEffect(() => {
    const room = ready ? viewControls.current?.extent(actor.id, actor.startFrame) : null;
    setTall(room ? room.max[1] - room.min[1] : null);
  }, [ready, viewControls, actor.id, actor.assetId, actor.clipIndex, actor.startFrame]);
  const { min = 0, max = Infinity } = limits("scale");
  return (
    <>
      <Prop label={t("缩放")}>
        <NumField label={t("缩放")} value={actor.scale} late digits={3} step={0.05} min={min} max={max} unit="×"
          onChange={(scale) => studio.updateActor(actor.id, { scale })} />
      </Prop>
      {tall !== null && tall > 0 && (
        <Prop label={t("高度")}>
          <NumField label={t("高度（米）")} value={tall * actor.scale} late digits={2} step={0.05} min={tall * min} max={tall * max} unit="m"
            onChange={(metres) => studio.updateActor(actor.id, { scale: Number((metres / tall).toPrecision(6)) })} />
        </Prop>
      )}
      <Prop label={t("轴心")}>
        <div className="vec fill">
          {(["x", "y", "z"] as const).map((axis, i) => (
            <NumField key={axis} axis={axis} label={t("轴心 {axis}", { axis: axis.toUpperCase() })} value={actor.pivot[i]} {...limits("pivot")}
              onChange={(v) => studio.updateActor(actor.id, { pivot: actor.pivot.map((o, k) => (k === i ? v : o)) as SceneActor["pivot"] })} />
          ))}
        </div>
      </Prop>
      <div className="btn-row">
        <button type="button" className="btn btn-secondary" disabled={!ready} title={t("让这一帧的最低点落在地面上")} onClick={() => d.standOnGround(actor)}>
          {t("站到地面")}
        </button>
        <button type="button" className="btn btn-secondary" disabled={!ready} title={t("把轴心移到底部中间，位置看上去不变")} onClick={() => d.centrePivot(actor)}>
          {t("轴心居中")}
        </button>
      </div>
    </>
  );
}

function ActorInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const actor = d.selectedActor!;
  const meta = d.actorMeta[actor.id];
  const clips = meta?.clips?.length ? meta.clips : [t("默认动作 1")];
  const clipName = clips[actor.clipIndex] ?? clips[0];
  const attached = studio.items.filter((it) => it.socketBinding?.actorId === actor.id);
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  return (
    <>
      <ObjHead icon={<Box className="i" aria-hidden />} tone="motion" title={tcName(actor.name)} sub={ROLES[actor.role]()} />
      <Section id="actor.transform" title={t("变换")} collapsed={sec("actor.transform")} onToggle={d.toggleSection}
        summary={`${formatFixed(actor.x, 2)}, ${formatFixed(actor.y, 2)}, ${formatFixed(actor.z, 2)}`}>
        <Prop label={t("位置")}>
          <div className="vec fill">
            <NumField axis="x" label={t("位置 X")} value={actor.x} onChange={(x) => studio.updateActor(actor.id, { x })} />
            <NumField axis="y" label={t("位置 Y")} value={actor.y} onChange={(y) => studio.updateActor(actor.id, { y })} />
            <NumField axis="z" label={t("位置 Z")} value={actor.z} onChange={(z) => studio.updateActor(actor.id, { z })} />
          </div>
        </Prop>
        <Prop label={t("旋转")}>
          <div className="vec fill one">
            <NumField axis="y" label={t("朝向 Y ({deg}°)", { deg: Math.round(actor.rotation) })} value={actor.rotation} digits={1} step={5} unit="°"
              onChange={(rotation) => studio.updateActor(actor.id, { rotation })} />
          </div>
        </Prop>
        <SizeFields actor={actor} ready={!!meta} />
        <Prop label={t("身份")}>
          <select className="fill" value={actor.role} aria-label={t("身份")} title={t("没有指定主体的镜头会拍角色和道具，不拍布景")}
            onChange={(e) => studio.updateActor(actor.id, { role: e.target.value as ActorRole })}>
            {(Object.keys(ROLES) as ActorRole[]).map((role) => <option key={role} value={role}>{ROLES[role]()}</option>)}
          </select>
        </Prop>
      </Section>
      <Section id="actor.anim" title={t("动画")} collapsed={sec("actor.anim")} onToggle={d.toggleSection}
        summary={`${clipName} · ${times(actor.speed)}`}>
        {meta?.demoMannequin && (
          <p className="note">{t("这段动作不含角色网格，已用演示人偶预览和导出。可在动作工坊绑定自己的角色。")}</p>
        )}
        <Prop label={t("片段")}>
          <select
            className="fill"
            value={actor.clipIndex}
            aria-label={t("动作片段")}
            onChange={(e) => studio.updateActor(actor.id, { clipIndex: Number(e.target.value) || 0 })}
          >
            {clips.map((name, idx) => (
              <option key={`${name}-${idx}`} value={idx}>{name}</option>
            ))}
          </select>
        </Prop>
        <Prop label={t("起始帧")}>
          <NumField label={t("起始帧")} value={actor.startFrame} digits={0} step={1} min={0} max={d.time.last}
            onChange={(v) => d.adjust(actor.id, { startFrame: d.time.clamp(v) })} />
        </Prop>
        <Prop label={t("倍速")}>
          <RangeField label={t("播放倍速 ({speed}x)", { speed: formatFixed(actor.speed, 2) })} value={actor.speed} min={0.1} max={3} step={0.05}
            readout={times(actor.speed)} onChange={(speed) => d.adjust(actor.id, { speed })} />
        </Prop>
        <Prop label={t("循环")} end>
          <Switch on={actor.loop} label={t("循环模式")} onChange={(loop) => studio.updateActor(actor.id, { loop })} />
        </Prop>
      </Section>
      <RowSounds key={actor.id} id="actor.sound" row={actor} moments={(actor.events ?? []).map((one) => one.name)} contacts={meta?.clips?.length !== 0}
        hint={t("它还没有声音。加一个，再选它在动作的哪一刻响，例如每次脚落地。")} />
      <Section id="actor.sockets" title={t("挂点")} count={attached.length} collapsed={sec("actor.sockets")} onToggle={d.toggleSection}>
        {attached.length === 0 ? (
          <p className="note">{t("把特效拖到角色附近，或在特效的「挂载」里选择这个角色。")}</p>
        ) : (
          <div className="list">
            {attached.map((item) => (
              <div key={item.id} className="row" role="button" tabIndex={0} onClick={() => d.selectVfx(item.id)}
                onKeyDown={(e) => { if (e.key === "Enter") d.selectVfx(item.id); }}>
                <Link2 className="i g-vfx" aria-hidden />
                <span className="name" title={tcName(item.name)}>{tcName(item.name)}</span>
                <span className="trail"><span className="tag">{item.socketBinding?.boneName}</span></span>
              </div>
            ))}
          </div>
        )}
      </Section>
    </>
  );
}

/** Which bone of which actor moves each outside point of the effect. */
function PointsSection({ item }: { item: SceneItem }) {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const rows = item.pointBindings ?? [];
  const names = Object.keys(item.vfx?.design.points ?? {});
  // A binding of a point the design no longer has stays in sight until the user removes it.
  const all = [...names, ...rows.map((r) => r.point).filter((p) => !names.includes(p))];
  if (!all.length) return null;
  const put = (point: string, next: PointBinding | null) =>
    studio.update(item.id, { pointBindings: next && !rows.some((r) => r.point === point) ? [...rows, next] : rows.flatMap((r) => (r.point !== point ? [r] : next ? [next] : [])) });
  return (
    <Section id="vfx.points" title={t("外部点")} collapsed={Boolean(d.collapsedSections["vfx.points"])} onToggle={d.toggleSection}
      summary={t("已绑定 {n} / {total}", { n: names.filter((p) => rows.some((r) => r.point === p)).length, total: names.length })}>
      {all.map((point) => {
        const row = rows.find((r) => r.point === point);
        const known = names.includes(point);
        const bones = (row && d.actorMeta[row.actorId]?.bones) || [];
        const offset = row?.offset ?? [0, 0, 0];
        return (
          <div key={point} className="point-binding" role="group" aria-label={t("外部点 {point}", { point })}>
            <Prop label={point}>
              <select className="fill" aria-label={t("带动外部点 {point} 的角色", { point })} value={row?.actorId ?? ""}
                onChange={(e) => put(point, e.target.value ? { point, actorId: e.target.value, boneName: "Root" } : null)}>
                <option value="">{known ? t("按预览运动") : t("移除绑定")}</option>
                {known && studio.actors.map((a) => <option key={a.id} value={a.id}>{tcName(a.name)}</option>)}
                {row && (!known || studio.actors.every((a) => a.id !== row.actorId)) && <option value={row.actorId}>{row.actorId}</option>}
              </select>
            </Prop>
            {!known && <p className="section-note" role="alert">{t("设计里已经没有这个外部点，请移除绑定")}</p>}
            {row && known && (
              <>
                <Prop label={t("骨骼")}>
                  <select className="fill" aria-label={t("带动外部点 {point} 的骨骼", { point })} value={bones.includes(row.boneName) ? row.boneName : ""}
                    onChange={(e) => e.target.value && put(point, { ...row, boneName: e.target.value })}>
                    {!bones.length && <option value="">{t("角色骨骼未加载")}</option>}
                    {bones.length > 0 && !bones.includes(row.boneName) && <option value="">{t("请选择已加载骨骼…")}</option>}
                    {bones.map((b) => <option key={b} value={b}>{b}</option>)}
                  </select>
                </Prop>
                {bones.length > 0 && !bones.includes(row.boneName) && (
                  <p className="section-note" role="alert">{t("当前角色不含骨骼「{bone}」，请重新选择已加载骨骼", { bone: row.boneName })}</p>
                )}
                <Prop label={t("偏移")}>
                  <div className="vec fill">
                    {(["x", "y", "z"] as const).map((axis, i) => (
                      <NumField key={axis} axis={axis} step={0.05} value={offset[i]}
                        label={t("外部点 {point} 沿骨骼 {axis} 轴的偏移（米）", { point, axis: axis.toUpperCase() })}
                        onChange={(v) => put(point, { ...row, offset: offset.map((o, k) => (k === i ? v : o)) as [number, number, number] })} />
                    ))}
                  </div>
                </Prop>
              </>
            )}
          </div>
        );
      })}
      <p className="section-note">{t("外部点是特效以外、由骨骼带动的位置。偏移沿骨骼自身的轴，用于骨骼之外的位置，例如手持物的一端。")}</p>
    </Section>
  );
}

function VfxInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const item = d.selectedItem!;
  const limits = useLimits("items");
  const asset = d.allVfxAssets.find((a) => a.id === item.assetId);
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  const bound = item.socketBinding?.actorId ? studio.actors.find((a) => a.id === item.socketBinding?.actorId) : null;
  return (
    <>
      <ObjHead
        icon={<Sparkles className="i" aria-hidden />}
        tone="vfx"
        title={tcName(item.name)}
        sub={[asset ? localizeVfxCategory(asset.category) : t("特效"), `F${fNum(item.startFrame)}`].join(" · ")}
      />
      <Section id="vfx.transform" title={t("变换")} collapsed={sec("vfx.transform")} onToggle={d.toggleSection}
        summary={times(item.scale)}>
        <Prop label={t("位置")}>
          <div className="vec fill">
            <NumField axis="x" label={t("X 偏移")} value={item.x} onChange={(x) => studio.update(item.id, { x })} />
            <NumField axis="y" label={t("Y 高度")} value={item.y} onChange={(y) => studio.update(item.id, { y })} />
            <NumField axis="z" label={t("Z 偏移")} value={item.z} onChange={(z) => studio.update(item.id, { z })} />
          </div>
        </Prop>
        <Prop label={t("缩放")}>
          <RangeField label={t("整体缩放 ({scale}x)", { scale: formatFixed(item.scale, 2) })} value={item.scale} min={0.15} max={4} step={0.05}
            readout={times(item.scale)} onChange={(scale) => studio.update(item.id, { scale })} />
        </Prop>
      </Section>
      <Section id="vfx.attach" title={t("挂载")} collapsed={sec("vfx.attach")} onToggle={d.toggleSection}
        summary={bound ? `${tcName(bound.name)} · ${item.socketBinding?.boneName}` : t("独立放置（不绑定）")}>
        <Prop label={t("目标角色")}>
          <select
            className="fill"
            value={item.socketBinding?.actorId ?? ""}
            aria-label={t("目标角色")}
            onChange={(e) => {
              const nextActorId = e.target.value || null;
              if (!nextActorId) {
                d.applyVfxBinding(item.id, null, "", d.selectedItemHold);
                return;
              }
              const loaded = d.actorMeta[nextActorId]?.bones ?? [];
              const existing = item.socketBinding?.boneName ?? "";
              const nextBone = loaded.includes(existing) ? existing : (loaded[0] ?? "");
              d.applyVfxBinding(item.id, nextActorId, nextBone, d.selectedItemHold);
            }}
          >
            <option value="">{t("独立放置（不绑定）")}</option>
            {studio.actors.map((ac) => (
              <option key={ac.id} value={ac.id}>{tcName(ac.name)}</option>
            ))}
          </select>
        </Prop>
        {item.socketBinding?.actorId && (
          <>
            <Prop label={t("挂点")}>
              <select
                className="fill"
                value={d.selectedItemBoneOptions.includes(item.socketBinding.boneName) ? item.socketBinding.boneName : ""}
                aria-label={t("绑定骨骼插槽")}
                onChange={(e) => {
                  if (!e.target.value) return;
                  d.applyVfxBinding(item.id, item.socketBinding!.actorId, e.target.value, d.selectedItemHold);
                }}
              >
                {!d.selectedItemBoneOptions.length && <option value="">{t("角色骨骼未加载")}</option>}
                {d.selectedItemBoneOptions.length > 0 && !d.selectedItemBoneOptions.includes(item.socketBinding.boneName) && (
                  <option value="">{t("请选择已加载骨骼…")}</option>
                )}
                {d.selectedItemBoneOptions.map((b) => (
                  <option key={b} value={b}>{b}</option>
                ))}
              </select>
            </Prop>
            {d.selectedItemBoneOptions.length > 0 && !d.selectedItemBoneOptions.includes(item.socketBinding.boneName) && (
              <p className="section-note" role="alert">
                {t("当前角色不含骨骼「{bone}」，请重新选择已加载骨骼", { bone: item.socketBinding.boneName })}
              </p>
            )}
            <Prop label={t("模式")} top>
              <div className="list modes" role="radiogroup" aria-label={t("怎样跟随骨骼")}>
                {HOLD_MODES.map((opt) => {
                  const on = d.selectedItemHold === opt.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="radio"
                      aria-checked={on}
                      className={`mode-opt${on ? " is-on" : ""}`}
                      title={opt.desc}
                      onClick={() => d.applyVfxBinding(item.id, item.socketBinding!.actorId, item.socketBinding!.boneName, opt.id)}
                    >
                      <span className={`rb${on ? " is-on" : ""}`} aria-hidden="true" />
                      <span className="mode-text">
                        <span className="mode-title">{opt.title}</span>
                        <span className="mode-desc">{opt.desc}</span>
                      </span>
                    </button>
                  );
                })}
              </div>
            </Prop>
          </>
        )}
      </Section>
      <PointsSection item={item} />
      <Section id="vfx.render" title={t("渲染")} collapsed={sec("vfx.render")} onToggle={d.toggleSection}
        summary={formatPercent(item.intensity * 100)}>
        {item.color !== undefined && (
          <Prop label={t("主题色")}>
            <label className="input color-field">
              <input type="color" value={item.color} aria-label={t("特效主题色相")} onChange={(e) => studio.update(item.id, { color: e.target.value })} />
              <span className="num">{item.color.toUpperCase()}</span>
            </label>
          </Prop>
        )}
        <Prop label={t("亮度")}>
          <RangeField label={t("能量亮度 ({percent})", { percent: formatPercent(item.intensity * 100) })} value={item.intensity} min={0} max={limits("intensity").max ?? item.intensity} step={0.05}
            readout={formatPercent(item.intensity * 100)} onChange={(intensity) => studio.update(item.id, { intensity })} />
        </Prop>
      </Section>
      <Section id="vfx.time" title={t("时间")} collapsed={sec("vfx.time")} onToggle={d.toggleSection}
        summary={`F${fNum(item.startFrame)}`}>
        <Prop label={t("起始帧")}>
          <NumField label={t("起始帧 (0–{max})", { max: String(d.time.last) })} value={item.startFrame} digits={0} step={1} min={0} max={d.time.last}
            onChange={(v) => d.adjust(item.id, { startFrame: d.time.clamp(v) })} />
        </Prop>
        <Prop label={t("时长")}>
          <span className="val">{item.vfx ? t("{n} 帧", { n: Math.ceil((previewLength(item.vfx.design) * d.time.fps) / 30) }) : "—"}</span>
        </Prop>
      </Section>
      <RowSounds key={item.id} id="vfx.sound" row={item} moments={Object.keys(item.vfx?.design.markers ?? {})}
        hint={t("它还没有声音。加一个，再选它在特效的哪一刻响。")} />
    </>
  );
}

/** The volume of a clip. A pull at it is one step to undo: it is kept when the handle rests, or when the clip is left. */
function ClipVolume({ clip }: { clip: SceneAudioClip }) {
  const t = useT();
  const { studio } = useDirectorContext();
  const [held, setHeld] = useState<number | null>(null);
  const keep = useRef(() => {});
  keep.current = () => { if (held !== null) studio.updateAudio(clip.id, { volume: held }); };
  useEffect(() => {
    if (held === null) return;
    const timer = setTimeout(() => { keep.current(); setHeld(null); }, 300);
    return () => clearTimeout(timer);
  }, [held]);
  useEffect(() => () => keep.current(), []);
  const volume = held ?? clip.volume;
  return <RangeField label={t("音量 ({percent})", { percent: formatPercent(volume * 100) })} value={volume} min={0} max={1.5} step={0.05} readout={formatPercent(volume * 100)} onChange={setHeld} />;
}

function AudioInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const clip = d.selectedAudio!;
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  return (
    <>
      <ObjHead
        icon={<AudioWaveform className="i" aria-hidden />}
        tone="sfx"
        title={tcName(clip.name)}
        sub={formatNumber(clip.durationSec, { style: "unit", unit: "second", unitDisplay: "narrow", maximumFractionDigits: 1 })}
      />
      <Section id="sfx.time" title={t("时间")} collapsed={sec("sfx.time")} onToggle={d.toggleSection} summary={`F${fNum(clip.startFrame)}`}>
        <Prop label={t("起始帧")}>
          <NumField label={t("起始帧")} value={clip.startFrame} digits={0} step={1} min={0} max={d.time.last}
            onChange={(v) => studio.updateAudio(clip.id, { startFrame: d.time.clamp(v) })} />
          <button type="button" className="btn btn-quiet" title={t("对齐播放头")} onClick={() => studio.updateAudio(clip.id, { startFrame: d.frame })}>
            {t("对齐 F{frame}", { frame: fNum(d.frame) })}
          </button>
        </Prop>
      </Section>
      <Section id="sfx.sound" title={t("声音")} collapsed={sec("sfx.sound")} onToggle={d.toggleSection}
        summary={clip.muted ? t("已静音") : formatPercent(clip.volume * 100)}>
        <Prop label={t("音量")}>
          <ClipVolume key={clip.id} clip={clip} />
        </Prop>
        <Prop label={t("静音")} end>
          <Switch on={clip.muted} label={t("静音")} onChange={(muted) => studio.updateAudio(clip.id, { muted })} />
        </Prop>
        <button type="button" className="btn btn-secondary has-icon block" onClick={() => d.audition(clip.url, clip.volume)}>
          <Play className="i" aria-hidden />
          {t("试听音效")}
        </button>
      </Section>
      <Section id="sfx.link" title={t("跟随")} collapsed={sec("sfx.link")} onToggle={d.toggleSection}>
        <ClipOwner />
      </Section>
    </>
  );
}

function AiTab() {
  const t = useT();
  const d = useDirectorContext();
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  return (
    <>
      <Section id="ai.console" title={t("AI 定点帧编导")} collapsed={sec("ai.console")} onToggle={d.toggleSection}
        actions={<span className="tag num">F{fNum(d.frame)}</span>}>
        <textarea
          className="input textarea"
          rows={4}
          placeholder={t("例如：第 18 帧加一声重剑破风音效，把剑气特效调亮一倍并提前 2 帧...")}
          value={d.aiConsoleText}
          onChange={(e) => d.setAiConsoleText(e.target.value)}
        />
        <div className="suggest">
          {aiDirectorSuggestions().map((s) => (
            <button key={s} type="button" className="btn btn-quiet wrap" onClick={() => d.setAiConsoleText(s)}>
              {s}
            </button>
          ))}
        </div>
        <button
          type="button"
          className="btn btn-secondary has-icon block wrap"
          disabled={d.aiConsoleBusy || !d.aiConsoleText.trim()}
          onClick={() => void d.runAiConsole()}
        >
          {d.aiConsoleBusy ? <Loader2 className="i spin" aria-hidden /> : <Sparkles className="i" aria-hidden />}
          {t("在 F{frame} 执行并记入帧批注", { frame: fNum(d.frame) })}
        </button>
        {d.aiConsoleSummary && <div className="banner success">{d.aiConsoleSummary}</div>}
      </Section>
      <Section id="ai.notes" title={t("帧批注")} count={d.frameNotes.length} collapsed={sec("ai.notes")} onToggle={d.toggleSection}>
        {d.frameNotes.length === 0 ? (
          <p className="note">{t("尚无帧批注。拖动时间轴到关键帧并点击「帧批注」即可定点修改。")}</p>
        ) : (
          <div className="list notes">
            {d.frameNotes.map((n) => (
              <div key={n.id} className="row note-row">
                <button type="button" className="note-jump" onClick={() => d.openFrameEditAt(n.frame, n.comment)}>
                  <span className="tag num">F{fNum(n.frame)}</span>
                  <span className="name wrap">{n.comment}</span>
                </button>
                <span className="trail">
                  <button type="button" className="ibtn cmp" onClick={() => d.onRemoveFrameNote(n.id)} title={t("删除批注")} aria-label={t("删除批注")}>
                    <Trash2 className="i sm" aria-hidden />
                  </button>
                </span>
              </div>
            ))}
          </div>
        )}
      </Section>
    </>
  );
}

function ExportTab() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  const nothing = !(studio.actors.length || studio.audioClips.length || studio.items.length);
  const r = d.exportResult;
  const [preflight, setPreflight] = useState<PaidExportPreflight | null>(null);
  const [preflightTick, setPreflightTick] = useState(0);
  const [target, setTarget] = useState<PublishTarget>("godot");
  const cost = preflight?.willCostCredits && preflight.cost > 0 ? preflight.cost : undefined;
  const actorAssetIds = studio.actors.map((a) => a.assetId).filter((id): id is string => Boolean(id));
  return (
    <>
      <Section id="export.scene" title={t("导出可运行场景或交换包")} collapsed={sec("export.scene")} onToggle={d.toggleSection}
        actions={<span className="tag num">{`${d.time.fps} FPS`}</span>}>
        <Prop label={t("名称")}>
          <label className="input fill">
            <input
              type="text"
              value={d.exportSceneName}
              onChange={(e) => d.setExportSceneName(e.target.value)}
              placeholder={t("例如：山谷小径")}
              aria-label={t("场景包名称")}
            />
          </label>
        </Prop>
        <Prop label={t("3D 角色")}><span className="val">{studio.actors.length}</span></Prop>
        <Prop label={t("VFX 特效")}><span className="val">{studio.items.length}</span></Prop>
        <Prop label={t("SFX 音轨")}><span className="val">{studio.audioClips.length}</span></Prop>
        <Prop label={t("分镜")}><span className="val">{studio.shots.length}</span></Prop>
        <Prop label={t("画面")}><span className="val">{`${studio.frame.width} × ${studio.frame.height}`}</span></Prop>
        <p className="note">{t("引擎里的相机按时间轴上的镜头走，和镜头视图里看到的一样。")}</p>
      </Section>
      <Section id="export.targets" title={t("目标引擎")} count={ENGINE_EXPORT_TARGETS.length} collapsed={sec("export.targets")} onToggle={d.toggleSection}>
        <div className="list engines" role="radiogroup" aria-label={t("目标引擎")}>
          {ENGINE_EXPORT_TARGETS.map((eng) => (
            <button key={eng.id} type="button" role="radio" aria-checked={target === eng.id} className={`mode-opt${target === eng.id ? " is-on" : ""}`} onClick={() => setTarget(eng.id)}>
              <span className={`rb${target === eng.id ? " is-on" : ""}`} aria-hidden="true" />
              <span className="mode-text">
                <span className="mode-title">{eng.label}</span>
                <span className="mode-desc">{eng.sub}</span>
              </span>
            </button>
          ))}
        </div>
        <div className="btn-row">
          <button type="button" className="btn btn-secondary has-icon" disabled={Boolean(d.exportBusy) || nothing}
            onClick={() => void d.handleExportBundle(target, cost).finally(() => setPreflightTick((n) => n + 1))}>
            {d.exportBusy ? <Loader2 className="i spin" aria-hidden /> : <Package className="i" aria-hidden />}
            {cost ? t("导出（{cost} 点）", { cost }) : t("导出")}
          </button>
          <button type="button" className="btn btn-quiet" disabled={Boolean(d.exportBusy) || nothing}
            title={t("先抽几帧给你看，可以逐帧写意见让 AI 改，确认后再导出")} onClick={() => void d.handleReviewThenExport(target, cost)}>
            {t("先审阅再导出")}
          </button>
        </div>
        <WorkflowPicker domain="scene" starts="action" disabled={Boolean(d.exportBusy) || nothing} />
        <PaidExportNotice
          target={`scene_${target}`}
          assetIds={actorAssetIds}
          items={studio.items}
          refreshKey={preflightTick}
          onPreflight={setPreflight}
        />
        {r && (
          <div className="banner success export-result">
            <PackageCheck className="i" aria-hidden />
            <div className="export-text">
              <div className="export-head">
                <strong>{r.projectPath ? t("Godot 工程已生成") : t("已导出")}</strong>
                {d.exportPathText && (
                  <button type="button" className="btn btn-quiet has-icon" onClick={() => void d.copyExportPath()}>
                    {d.copiedPath ? <Check className="i sm" aria-hidden /> : <Copy className="i sm" aria-hidden />}
                    {d.copiedPath ? t("已复制") : t("复制路径")}
                  </button>
                )}
              </div>
              {d.exportPathText && <div className="mono path">{d.exportPathText}</div>}
              {r.counts && (
                <div>{t("模型 {models} · 特效 {vfx} · 音频 {audio}", { models: r.counts.models, vfx: r.counts.vfx, audio: r.counts.audio })}</div>
              )}
              {r.warnings?.map((note) => <div key={note}>{note}</div>)}
              {r.summary && <div>{r.summary}</div>}
              {Array.isArray(r.files) && r.files.length > 0 && (
                <div className="dim">
                  {t("清单文件（{n} 项）：", { n: r.files.length })}
                  {r.files.slice(0, 5).join(" · ")}
                </div>
              )}
            </div>
          </div>
        )}
      </Section>
    </>
  );
}

/** Inspector (SPEC §3, §7): tabs 属性 / AI 编导 / 导出, collapsible sections, actions pinned to the foot. */
export default function DirectorInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const tabs = [
    { id: "inspector" as const, label: t("属性"), Icon: SlidersHorizontal },
    { id: "ai" as const, label: t("AI 编导"), Icon: Wand2 },
    { id: "export" as const, label: t("导出"), Icon: Package },
  ];
  const item = d.selectedItem;
  const actor = !item ? d.selectedActor : null;
  const audio = !item && !actor ? d.selectedAudio : null;
  const cue = !item && !actor && !audio ? d.selectedCue : null;
  const shot = !item && !actor && !audio && !cue ? d.selectedShot : null;
  return (
    <aside className="plate insp" aria-label={t("属性检视器与导出面板")}>
      <div className="tabs" role="tablist">
        {tabs.map(({ id, label, Icon }) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={d.inspectorTab === id}
            className={`tab${d.inspectorTab === id ? " is-active" : ""}`}
            onClick={() => d.setInspectorTab(id)}
          >
            <Icon className="i" aria-hidden />
            {label}
          </button>
        ))}
      </div>
      <div className="scroll">
        {d.inspectorTab === "inspector" && (
          <>
            {item && <VfxInspector />}
            {actor && <ActorInspector />}
            {audio && <AudioInspector />}
            {cue && <CueInspector key={cue.id} head={(sub) => <ObjHead icon={<Music className="i" aria-hidden />} tone="sfx" title={cue.name} sub={sub} />} />}
            {shot && <ShotInspector key={shot.id} shot={shot} />}
            {!item && !actor && !audio && !cue && !shot && <SceneInspector />}
          </>
        )}
        {d.inspectorTab === "ai" && <AiTab />}
        {d.inspectorTab === "export" && <ExportTab />}
      </div>
      {d.inspectorTab === "inspector" && (item || actor || audio || cue || shot) && (
        <div className="plate-foot">
          {item && (
            <>
              <button type="button" className="btn btn-danger has-icon" onClick={() => d.remove("item", item.id)}>
                <Trash2 className="i" aria-hidden />
                {t("删除")}
              </button>
              <span className="spacer" />
              <button type="button" className="btn btn-secondary has-icon" onClick={() => studio.duplicate(item.id)}>
                <Copy className="i" aria-hidden />
                {t("复制")}
              </button>
            </>
          )}
          {actor && (
            <button
              type="button"
              className="btn btn-danger has-icon"
              onClick={() => {
                d.remove("actor", actor.id);
                d.setSelectedActorId(null);
              }}
            >
              <Trash2 className="i" aria-hidden />
              {t("移除")}
            </button>
          )}
          {shot && (
            <button type="button" className="btn btn-danger has-icon" disabled={studio.shots.length < 2} onClick={() => d.dropShot(shot.id)}>
              <Trash2 className="i" aria-hidden />
              {t("删除")}
            </button>
          )}
          {(audio || cue) && (
            <button type="button" className="btn btn-danger has-icon" onClick={() => (audio ? d.removeClip(audio) : void studio.removeAudioCue(cue!.id))}>
              <Trash2 className="i" aria-hidden />
              {t("删除")}
            </button>
          )}
        </div>
      )}
    </aside>
  );
}

