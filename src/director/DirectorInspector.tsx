import { useState, type ReactNode } from "react";
import {
  AudioWaveform,
  Box,
  Check,
  Copy,
  Link2,
  Loader2,
  Package,
  PackageCheck,
  Play,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  Wand2,
} from "lucide-react";
import { sceneAudioEngine } from "../audioEngine";
import { formatFixed, formatNumber, formatPercent, tcName, tRich, useT } from "../i18n";
import { localizeVfxCategory } from "../i18nTerms";
import { LAST_FRAME, MAX_INTENSITY } from "../sceneLimits";
import { previewLength } from "../vfx";
import { BINDING_MODE_OPTIONS, ENGINE_EXPORT_TARGETS, aiDirectorSuggestions, clampFrame, fNum } from "./model";
import { NumField, Prop, RangeField, Section, Switch } from "./controls";
import { FootstepFields, SoundFields } from "./SoundFields";
import { useDirectorContext } from "./useDirector";
import { classLabel, materialLabel } from "../sfx/model";
import type { PointBinding, SceneItem } from "../types";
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
  const roleLabel = actor.role === "environment" ? t("场景道具") : actor.role === "prop" ? t("道具") : t("角色与模型");
  return (
    <>
      <ObjHead icon={<Box className="i" aria-hidden />} tone="motion" title={tcName(actor.name)} sub={roleLabel} />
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
        <Prop label={t("缩放")}>
          <NumField label={t("缩放")} value={actor.scale} digits={2} step={0.05} min={0.05} max={10} unit="×"
            onChange={(scale) => studio.updateActor(actor.id, { scale: Math.max(0.05, scale || 1) })} />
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
          <NumField label={t("起始帧")} value={actor.startFrame} digits={0} step={1} min={0} max={LAST_FRAME}
            onChange={(v) => studio.updateActor(actor.id, { startFrame: clampFrame(v) })} />
        </Prop>
        <Prop label={t("倍速")}>
          <RangeField label={t("播放倍速 ({speed}x)", { speed: formatFixed(actor.speed, 2) })} value={actor.speed} min={0.1} max={3} step={0.05}
            readout={times(actor.speed)} onChange={(speed) => studio.updateActor(actor.id, { speed })} />
        </Prop>
        <Prop label={t("循环")} end>
          <Switch on={actor.loop} label={t("循环模式")} onChange={(loop) => studio.updateActor(actor.id, { loop })} />
        </Prop>
      </Section>
      <Section id="actor.sound" title={t("配音")} collapsed={sec("actor.sound")} onToggle={d.toggleSection}
        summary={[actor.surface && materialLabel(actor.surface), actor.sound && classLabel(actor.sound.soundClass)].filter(Boolean).join(" · ")}>
        {d.sfxClasses.length === 0 ? (
          <p className="section-note">{t("还没有可用的声音来源，暂时不能配音。")}</p>
        ) : (
          <>
            {meta?.clips?.length !== 0 && (
              <FootstepFields actor={actor} classes={d.sfxClasses} onChange={(patch) => studio.updateActor(actor.id, patch)} />
            )}
            <SoundFields key={actor.id} value={actor.sound} classes={d.sfxClasses} withDelay
              onChange={(sound) => studio.updateActor(actor.id, { sound })} />
          </>
        )}
        <button type="button" className="btn btn-secondary has-icon block" disabled={d.autoFoleyBusy} onClick={() => void d.runAutoFoley(actor)}>
          {d.autoFoleyBusy ? <Loader2 className="i spin" aria-hidden /> : <Sparkles className="i" aria-hidden />}
          {t("AI 为此角色自动卡点配音")}
        </button>
      </Section>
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
                      <NumField key={axis} axis={axis} min={-100} max={100} step={0.05} value={offset[i]}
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
                d.applyVfxBinding(item.id, null, "", d.selectedItemBindingMode);
                return;
              }
              const loaded = d.actorMeta[nextActorId]?.bones ?? [];
              const existing = item.socketBinding?.boneName ?? "";
              const nextBone = loaded.includes(existing) ? existing : (loaded[0] ?? "");
              d.applyVfxBinding(item.id, nextActorId, nextBone, d.selectedItemBindingMode);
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
                  d.applyVfxBinding(item.id, item.socketBinding!.actorId, e.target.value, d.selectedItemBindingMode);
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
              <div className="list modes" role="radiogroup" aria-label={t("绑定模式（3 种游戏实战模式）")}>
                {BINDING_MODE_OPTIONS.map((opt) => {
                  const on = d.selectedItemBindingMode === opt.id;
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
        <Prop label={t("主题色")}>
          <label className="input color-field">
            <input type="color" value={item.color} aria-label={t("特效主题色相")} onChange={(e) => studio.update(item.id, { color: e.target.value })} />
            <span className="num">{item.color.toUpperCase()}</span>
          </label>
        </Prop>
        <Prop label={t("亮度")}>
          <RangeField label={t("能量亮度 ({percent})", { percent: formatPercent(item.intensity * 100) })} value={item.intensity} min={0} max={MAX_INTENSITY} step={0.05}
            readout={formatPercent(item.intensity * 100)} onChange={(intensity) => studio.update(item.id, { intensity })} />
        </Prop>
      </Section>
      <Section id="vfx.time" title={t("时间")} collapsed={sec("vfx.time")} onToggle={d.toggleSection}
        summary={`F${fNum(item.startFrame)}`}>
        <Prop label={t("起始帧")}>
          <NumField label={t("起始帧 (0–{max})", { max: String(LAST_FRAME) })} value={item.startFrame} digits={0} step={1} min={0} max={LAST_FRAME}
            onChange={(v) => studio.update(item.id, { startFrame: clampFrame(v) })} />
        </Prop>
        <Prop label={t("时长")}>
          <span className="val">{item.vfx ? t("{n} 帧", { n: previewLength(item.vfx.design) }) : "—"}</span>
        </Prop>
      </Section>
      <Section id="vfx.sound" title={t("配音")} collapsed={sec("vfx.sound")} onToggle={d.toggleSection}
        summary={item.sound && classLabel(item.sound.soundClass)}>
        {d.sfxClasses.length === 0 ? (
          <p className="section-note">{t("还没有可用的声音来源，暂时不能配音。")}</p>
        ) : (
          <SoundFields key={item.id} value={item.sound} classes={d.sfxClasses} moments={Object.keys(item.vfx?.design.markers ?? {})}
            onChange={(sound) => studio.update(item.id, { sound })} />
        )}
      </Section>
    </>
  );
}

function AudioInspector() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d;
  const clip = d.selectedAudio!;
  const sec = (id: string) => Boolean(d.collapsedSections[id]);
  const link = d.audioLinks[clip.id];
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
          <NumField label={t("起始帧")} value={clip.startFrame} digits={0} step={1} min={0} max={LAST_FRAME}
            onChange={(v) => studio.updateAudio(clip.id, { startFrame: clampFrame(v) })} />
          <button type="button" className="btn btn-quiet" title={t("对齐播放头")} onClick={() => studio.updateAudio(clip.id, { startFrame: d.frame })}>
            {t("对齐 F{frame}", { frame: fNum(d.frame) })}
          </button>
        </Prop>
      </Section>
      <Section id="sfx.sound" title={t("声音")} collapsed={sec("sfx.sound")} onToggle={d.toggleSection}
        summary={clip.muted ? t("已静音") : formatPercent(clip.volume * 100)}>
        <Prop label={t("音量")}>
          <RangeField label={t("音量 ({percent})", { percent: formatPercent(clip.volume * 100) })} value={clip.volume} min={0} max={1.5} step={0.05}
            readout={formatPercent(clip.volume * 100)} onChange={(volume) => studio.updateAudio(clip.id, { volume })} />
        </Prop>
        <Prop label={t("静音")} end>
          <Switch on={clip.muted} label={t("静音")} onChange={(muted) => studio.updateAudio(clip.id, { muted })} />
        </Prop>
        <button type="button" className="btn btn-secondary has-icon block" onClick={() => void sceneAudioEngine.audition(clip.url, clip.volume).catch((err) => d.onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")))}>
          <Play className="i" aria-hidden />
          {t("试听音效")}
        </button>
      </Section>
      <Section id="sfx.link" title={t("关联")} collapsed={sec("sfx.link")} onToggle={d.toggleSection}>
        <Prop label={t("事件")}>
          <select
            className="fill"
            aria-label={t("关联至角色 / 特效事件")}
            value={link ? `${link.targetKind}:${link.targetId}` : ""}
            onChange={(e) => {
              const v = e.target.value;
              if (!v) {
                d.setAudioLinks((prev) => {
                  const next = { ...prev };
                  delete next[clip.id];
                  return next;
                });
                return;
              }
              const [kind, targetId] = v.split(":") as ["actor" | "vfx", string];
              d.setAudioLinks((prev) => ({ ...prev, [clip.id]: { targetKind: kind, targetId } }));
              const linkedFrame =
                kind === "actor"
                  ? studio.actors.find((a) => a.id === targetId)?.startFrame
                  : studio.items.find((i) => i.id === targetId)?.startFrame;
              if (typeof linkedFrame === "number") studio.updateAudio(clip.id, { startFrame: linkedFrame });
            }}
          >
            <option value="">{t("独立时间轴音效")}</option>
            {studio.actors.map((a) => (
              <option key={`actor:${a.id}`} value={`actor:${a.id}`}>
                {t("角色 · {name} (F{frame})", { name: a.name, frame: String(a.startFrame) })}
              </option>
            ))}
            {studio.items.map((it) => (
              <option key={`vfx:${it.id}`} value={`vfx:${it.id}`}>
                {t("特效 · {name} (F{frame})", { name: it.name, frame: String(it.startFrame) })}
              </option>
            ))}
          </select>
        </Prop>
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
  const actorAssetIds = studio.actors.map((a) => a.assetId).filter((id): id is string => Boolean(id));
  return (
    <>
      <Section id="export.scene" title={t("导出可运行场景或交换包")} collapsed={sec("export.scene")} onToggle={d.toggleSection}
        actions={<span className="tag num">30 FPS</span>}>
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
        <p className="note">
          {tRich("当前 3D 舞台：<strong>{stage}</strong>（自动写入骨骼绑定与多轨时间轴清单）", {
            stage: d.activeEnvInfo.label,
            strong: (text) => <strong>{text}</strong>,
          })}
        </p>
      </Section>
      <Section id="export.targets" title={t("目标引擎")} count={ENGINE_EXPORT_TARGETS.length} collapsed={sec("export.targets")} onToggle={d.toggleSection}>
        <div className="list engines">
          {ENGINE_EXPORT_TARGETS.map((eng) => (
            <div key={eng.id} className="engine-row">
              <span className="engine-text">
                <span className="engine-name">{eng.label}</span>
                <span className="engine-sub">{eng.sub}</span>
              </span>
              <button
                type="button"
                className="btn btn-secondary has-icon"
                disabled={Boolean(d.exportBusy) || nothing}
                onClick={() =>
                  void d
                    .handleExportBundle(eng.id, preflight?.willCostCredits && preflight.cost > 0 ? preflight.cost : undefined)
                    .finally(() => setPreflightTick((n) => n + 1))
                }
              >
                {d.exportBusy === eng.id ? <Loader2 className="i spin" aria-hidden /> : <Package className="i" aria-hidden />}
                {preflight?.willCostCredits && preflight.cost > 0
                  ? t("导出（{cost} 点）", { cost: preflight.cost })
                  : t("导出")}
              </button>
              <button
                type="button"
                className="btn btn-quiet"
                disabled={Boolean(d.exportBusy) || nothing}
                title={t("先抽几帧给你看，可以逐帧写意见让 AI 改，确认后再导出")}
                onClick={() =>
                  void d.handleReviewThenExport(eng.id, preflight?.willCostCredits && preflight.cost > 0 ? preflight.cost : undefined)
                }
              >
                {t("先审阅再导出")}
              </button>
            </div>
          ))}
        </div>
        <WorkflowPicker domain="scene" starts="action" disabled={Boolean(d.exportBusy) || nothing} />
        <PaidExportNotice
          target="scene_unity"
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
            {!item && !actor && !audio && (
              <div className="empty">
                <span className="glyph">
                  <SlidersHorizontal className="i" aria-hidden />
                </span>
                <span className="t">{t("未选中对象")}</span>
                <span className="b">
                  {t("在左侧世界大纲树、底部 Sequencer 或 3D 监视器中点选任意角色、特效或音轨，即可精调变换参数与骨骼绑定。")}
                </span>
              </div>
            )}
          </>
        )}
        {d.inspectorTab === "ai" && <AiTab />}
        {d.inspectorTab === "export" && <ExportTab />}
      </div>
      {d.inspectorTab === "inspector" && (item || actor || audio) && (
        <div className="plate-foot">
          {item && (
            <>
              <button type="button" className="btn btn-danger has-icon" onClick={() => studio.remove(item.id)}>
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
                studio.removeActor(actor.id);
                d.setSelectedActorId(null);
              }}
            >
              <Trash2 className="i" aria-hidden />
              {t("移除")}
            </button>
          )}
          {audio && (
            <button
              type="button"
              className="btn btn-danger has-icon"
              onClick={() => {
                studio.removeAudio(audio.id);
                d.setSelectedAudioId(null);
              }}
            >
              <Trash2 className="i" aria-hidden />
              {t("删除")}
            </button>
          )}
        </div>
      )}
    </aside>
  );
}

