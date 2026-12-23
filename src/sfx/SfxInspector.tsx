import type { MouseEvent as ReactMouseEvent, DragEvent as ReactDragEvent, ReactNode } from "react";
import {
  AlertTriangle, AudioWaveform, CheckCircle2, Dices, FileArchive, FileText, Gauge, Layers, Loader2, Play, RotateCcw, Send,
  SlidersHorizontal, Settings2, X,
} from "lucide-react";
import { formatFixed, formatNumber, tc, tcName, useT } from "../i18n";
import { CheckRow, Prop, Section, Select } from "../shell/Plate";
import NumField from "../shell/NumField";
import WorkflowPicker from "../workflow/WorkflowPicker";
import Knob from "./Knob";
import { LayerGlyph } from "./LayerGlyph";
import {
  WEIGHTS, classLabel, gateFailureLabel, layerTone, materialAvailable, materialChoiceLabel, materialLabel, roleLabel, sampleBipolarMiniPath, weightLabel,
  type EngineStatus, type GateResult, type LayerInfo, type LayerOverride, type LayerOverrides, type Mastering,
  type SfxParams, type SfxRecord, type SoundClass,
} from "./model";

type Sections = { collapsed: (id: string) => boolean; set: (id: string, collapsed: boolean) => void; toggle: (id: string) => void };

/** Pass / fail of the technical gate and why, one line per failure. */
export function GateReadout({ gate }: { gate: GateResult | null | undefined }) {
  const t = useT();
  if (!gate) return <p className="section-note">{t("还没有做技术检查。")}</p>;
  if (gate.pass) {
    return (
      <div className="banner success" role="status">
        <CheckCircle2 className="i" />
        <span>{t("技术检查通过：峰值、结尾、开头、单声道、事件数、长度和响度都在范围内。")}</span>
      </div>
    );
  }
  return (
    <div className="banner warning" role="status">
      <AlertTriangle className="i" />
      <span>{gate.failures.map((f) => gateFailureLabel(f.code)).join(" · ")}</span>
    </div>
  );
}

function MasterTable({ mastering }: { mastering: Mastering }) {
  const t = useT();
  const db = (v: number | undefined, unit: string) => (typeof v === "number" ? `${formatFixed(v, 1)} ${unit}` : "—");
  const rows: Array<[string, keyof Mastering["after"], string]> = [
    [t("响度（最大瞬时）"), "lufsMMax", "LUFS"],
    [t("真峰值"), "truePeakDb", "dBTP"],
    [t("结尾电平"), "tailDb", "dB"],
  ];
  return (
    <>
      {rows.map(([label, key, unit]) => (
        <Prop key={key} label={label}>
          <span className="sfx-val num">{db(mastering.before[key], unit)} → {db(mastering.after[key], unit)}</span>
        </Prop>
      ))}
    </>
  );
}

/**
 * Docked inspector of the SFX workshop (SPEC §3, §7): the request (class, material, weight), the recipe knobs,
 * the layer levels, output settings, variations, mastering with the technical gate, and where the sound came
 * from. The footer holds 重置 and the screen's one primary action, 生成音效. With `strip` it is a 44 px column.
 */
export default function SfxInspector({
  sections,
  strip,
  forced,
  onExpand,
  onCollapse,
  classes,
  soundClass,
  material,
  weight,
  onClass,
  onMaterial,
  onWeight,
  params,
  onParam,
  durationSec,
  onDuration,
  layers,
  overrides,
  onLayer,
  loopEnabled,
  onLoop,
  seed,
  onSeed,
  onRandomSeed,
  targetFrame,
  onTargetFrame,
  engineStatus,
  busy,
  canGenerate,
  editable,
  dirty,
  clip,
  variations,
  onPickTake,
  onTakeMenu,
  onTakeDrag,
  onSendTake,
  onVariations,
  onExportSet,
  masterClass,
  onMasterClass,
  onMaster,
  mastering,
  sourceName,
  sourceDetail,
  warning,
  onReusePrompt,
  onReset,
  onGenerate,
}: {
  sections: Sections;
  strip: boolean;
  forced: boolean;
  onExpand: (section: string) => void;
  onCollapse: () => void;
  classes: SoundClass[];
  soundClass: string;
  material: string;
  weight: string;
  onClass: (id: string) => void;
  onMaterial: (id: string) => void;
  onWeight: (id: string) => void;
  params: SfxParams;
  onParam: (key: keyof SfxParams, value: number) => void;
  durationSec: number;
  onDuration: (value: number) => void;
  layers: LayerInfo[];
  overrides: LayerOverrides;
  onLayer: (role: string, patch: Partial<LayerOverride>) => void;
  loopEnabled: boolean;
  onLoop: (value: boolean) => void;
  seed: number;
  onSeed: (value: number) => void;
  onRandomSeed: () => void;
  targetFrame: number;
  onTargetFrame: (value: number) => void;
  engineStatus: EngineStatus | null;
  busy: boolean;
  canGenerate: boolean;
  editable: boolean;
  dirty: boolean;
  clip: SfxRecord | null;
  variations: SfxRecord[];
  onPickTake: (take: SfxRecord) => void;
  onTakeMenu: (e: ReactMouseEvent, take: SfxRecord, index: number) => void;
  onTakeDrag: (e: ReactDragEvent, take: SfxRecord) => void;
  onSendTake: (take: SfxRecord) => void;
  onVariations: () => void;
  onExportSet: () => void;
  masterClass: string;
  onMasterClass: (id: string) => void;
  onMaster: () => void;
  mastering: Mastering | null;
  sourceName: string;
  sourceDetail?: string;
  warning: ReactNode;
  onReusePrompt?: () => void;
  onReset: () => void;
  onGenerate: () => void;
}) {
  const t = useT();
  const pct = (v: number) => `${Math.round(v)}%`;
  const sectionIcons = [
    { id: "sound", icon: <SlidersHorizontal className="i" />, label: t("声音参数") },
    { id: "layers", icon: <Layers className="i" />, label: t("分层电平") },
    { id: "output", icon: <Settings2 className="i" />, label: t("输出设置") },
    { id: "takes", icon: <Dices className="i" />, label: t("变体") },
    { id: "master", icon: <Gauge className="i" />, label: t("母带与检查") },
    { id: "source", icon: <FileText className="i" />, label: t("来源") },
  ];

  if (strip) {
    return (
      <aside className="plate insp is-strip sfx-insp" aria-label={t("检查器")}>
        {sectionIcons.map((s) => (
          <button key={s.id} type="button" className="rail-item" aria-label={s.label} onClick={() => onExpand(s.id)}>
            {s.icon}
            <span className="tooltip" aria-hidden="true">{s.label}</span>
          </button>
        ))}
      </aside>
    );
  }

  const signed = (v: number) => formatNumber(v, { signDisplay: "exceptZero", maximumFractionDigits: 0 });
  const current = classes.find((c) => c.id === soundClass) ?? null;
  const soundSummary = [classLabel(soundClass), material ? materialLabel(material) : null, weightLabel(weight)].filter(Boolean).join(" · ");
  const activeLayers = layers.filter((l) => overrides[l.role]?.enabled !== false).length;
  const sourcesLine = !engineStatus ? t("检测音源…") : engineStatus.sources.length
    ? engineStatus.sources.map((s) => (s === "layered" ? t("采样分层") : t("内置配方"))).join(" · ") : t("没有可用音源");

  return (
    <aside className="plate insp sfx-insp" aria-label={t("检查器")}>
      <div className="scroll insp-scroll">
        {forced && (
          <div className="plate-head sfx-insp-head">
            <span className="plate-title">{t("属性")}</span>
            <span className="spacer" />
            <button type="button" className="ibtn" aria-label={t("关闭属性面板")} title={t("关闭属性面板")} onClick={onCollapse}>
              <X className="i" />
            </button>
          </div>
        )}
        <Section
          id="sound"
          first={!forced}
          title={t("声音参数")}
          summary={soundSummary}
          collapsed={sections.collapsed("sound")}
          onToggle={() => sections.toggle("sound")}
        >
          <Prop label={t("类别")}>
            <Select className="fill" label={t("声音类别")} value={soundClass} disabled={busy || !canGenerate} onChange={onClass}
              display={classLabel(soundClass)}>
              {classes.map((c) => <option key={c.id} value={c.id}>{classLabel(c.id)}</option>)}
            </Select>
          </Prop>
          {current && current.materials.length > 0 && (
            <Prop label={t("材质")}>
              <Select className="fill" label={t("材质")} value={material} disabled={busy || !canGenerate} onChange={onMaterial}
                display={materialLabel(material)}>
                {current.materials.map((m) => (
                  <option key={m} value={m} disabled={!materialAvailable(current, m)}>{materialChoiceLabel(current, m)}</option>
                ))}
              </Select>
            </Prop>
          )}
          {current && !current.loop && (
            <Prop label={t("轻重")}>
              <Select className="fill" label={t("轻重")} value={weight} disabled={busy || !canGenerate} onChange={onWeight}
                display={weightLabel(weight)}>
                {WEIGHTS.map((w) => <option key={w} value={w}>{weightLabel(w)}</option>)}
              </Select>
            </Prop>
          )}
          <div className="sfx-knobs">
            <Knob label={t("分量")} value={params.weight} min={0} max={100} step={1} defaultValue={50}
              format={pct} onChange={(v) => onParam("weight", v)} />
            <Knob label={t("亮度")} value={params.brightness} min={-100} max={100} step={1} defaultValue={0} bipolar
              format={signed} onChange={(v) => onParam("brightness", v)} />
            <Knob label={t("紧凑")} value={params.tightness} min={0} max={100} step={1} defaultValue={50}
              format={pct} onChange={(v) => onParam("tightness", v)} />
            <Knob label={t("距离")} value={params.distance} min={0} max={100} step={1} defaultValue={0}
              format={pct} onChange={(v) => onParam("distance", v)} />
            {loopEnabled && (
              <Knob label={t("时长")} value={durationSec} min={2} max={30} step={0.1} defaultValue={6}
                format={(v) => `${formatFixed(v, 1)} s`} onChange={onDuration} />
            )}
          </div>
          <p className="section-note">{t("分量降低音高并加重低频层；亮度是以 1 kHz 为中心的倾斜均衡；紧凑缩短尾音并强调起音；距离削弱高频和瞬态。")}</p>
        </Section>

        <Section
          id="layers"
          title={t("分层电平")}
          count={layers.length ? `${activeLayers}/${layers.length}` : undefined}
          collapsed={sections.collapsed("layers")}
          onToggle={() => sections.toggle("layers")}
        >
          {layers.length === 0 ? (
            <p className="section-note">{t("生成后，这里列出声音的每一层。")}</p>
          ) : layers.map((l, i) => {
            const o = overrides[l.role] ?? { gainDb: 0, offsetMs: 0, enabled: true };
            return (
              <div key={l.role} className={"prop sfx-layer-prop" + (o.enabled ? "" : " is-off")}>
                <span className="k"><LayerGlyph tone={layerTone(i)} />{roleLabel(l.role)}</span>
                <div className="v">
                  <input
                    type="range"
                    min={-24}
                    max={6}
                    step={0.5}
                    value={o.gainDb}
                    aria-label={t("{layer}电平（dB）", { layer: roleLabel(l.role) })}
                    style={{ ["--fill" as string]: `${((o.gainDb + 24) / 30) * 100}%` }}
                    onChange={(e) => onLayer(l.role, { gainDb: Number(e.target.value) })}
                  />
                  <span className="readval num">{formatNumber(o.gainDb, { signDisplay: "exceptZero", maximumFractionDigits: 1 })} dB</span>
                </div>
              </div>
            );
          })}
          {layers.length > 0 && <p className="section-note">{t("相对生成时的电平；起点在下方分层轨道上拖动。")}</p>}
        </Section>

        <Section
          id="output"
          title={t("输出设置")}
          summary={[loopEnabled ? t("无缝循环") : null, `#${seed}`, `F${targetFrame}`].filter(Boolean).join(" · ")}
          collapsed={sections.collapsed("output")}
          onToggle={() => sections.toggle("output")}
        >
          <Prop label={t("循环")}>
            <CheckRow checked={loopEnabled} onChange={onLoop}>{t("循环试听")}</CheckRow>
          </Prop>
          <Prop label={t("随机种子")}>
            <NumField value={seed} min={0} label={t("随机种子")} onChange={(v) => onSeed(Math.max(0, Math.round(v)))} />
            <button type="button" className="ibtn" title={t("生成新随机种子")} aria-label={t("生成新随机种子")} onClick={onRandomSeed}>
              <Dices className="i" />
            </button>
          </Prop>
          <Prop label={t("入场帧")}>
            <NumField value={targetFrame} min={0} max={3600} label={t("发送到场景时间轴的目标入场帧")} onChange={(v) => onTargetFrame(Math.max(0, Math.round(v) || 0))} />
          </Prop>
          <p className="section-note">{t("音源：{sources}", { sources: sourcesLine })} · {t("48 kHz 24-bit WAV")}</p>
        </Section>

        <Section
          id="takes"
          title={t("变体")}
          count={variations.length > 0 ? variations.length : undefined}
          collapsed={sections.collapsed("takes")}
          onToggle={() => sections.toggle("takes")}
          actions={
            <>
              <WorkflowPicker domain="sfx" starts="action" disabled={busy || !editable} />
              <button type="button" className="btn btn-quiet has-icon" disabled={busy || !editable} onClick={onVariations}
                title={t("同一请求换不同取材、音高、时间和电平，生成 4 个轮换变体")}>
                <Dices className="i sm" />{t("生成 4 变体")}
              </button>
            </>
          }
        >
          {variations.length === 0 ? (
            <p className="section-note">{t("生成变体后，这里列出每一版，点击试听，拖入场景。")}</p>
          ) : (
            <>
              <div className="list sfx-takes">
                {variations.map((v, idx) => {
                  const active = clip?.id === v.id;
                  return (
                    <div
                      key={v.id}
                      className={"row sfx-take" + (active ? " is-selected" : "")}
                      draggable
                      onDragStart={(e) => onTakeDrag(e, v)}
                      onContextMenu={(e) => onTakeMenu(e, v, idx)}
                      title={t("Take #{index} · 拖拽入场 · 右键更多操作", { index: String(idx + 1) })}
                    >
                      <button type="button" className="row-main" aria-pressed={active} onClick={() => onPickTake(v)}>
                        <Play className="i" />
                        <span className="name">{t("变体 {index}", { index: String(idx + 1) })}</span>
                        <svg className="sfx-take-wave" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                          <path d={sampleBipolarMiniPath(v.waveform)} />
                        </svg>
                        <span className="meta">{v.gate?.pass === false ? <AlertTriangle className="i sm" /> : `#${v.seed ?? 0}`}</span>
                      </button>
                      <span className="trail">
                        <button type="button" className="ibtn cmp" title={t("送入场景")} aria-label={t("送入场景")} onClick={() => onSendTake(v)}>
                          <Send className="i sm" />
                        </button>
                      </span>
                    </div>
                  );
                })}
              </div>
              <div className="sfx-row-actions">
                <button type="button" className="btn btn-quiet has-icon" disabled={busy} onClick={onExportSet}
                  title={t("按引擎轮换命名（名称_01、名称_02…）打包下载")}>
                  <FileArchive className="i sm" />{t("导出变体组")}
                </button>
              </div>
            </>
          )}
        </Section>

        <Section
          id="master"
          title={t("母带与检查")}
          summary={clip?.gate ? (clip.gate.pass ? t("通过") : t("未通过")) : undefined}
          collapsed={sections.collapsed("master")}
          onToggle={() => sections.toggle("master")}
        >
          <GateReadout gate={clip?.gate} />
          <Prop label={t("按类别")}>
            <Select className="fill" label={t("母带处理的目标类别")} value={masterClass} disabled={busy || !clip} onChange={onMasterClass}
              display={classLabel(masterClass)}>
              {classes.map((c) => <option key={c.id} value={c.id}>{classLabel(c.id)}</option>)}
            </Select>
          </Prop>
          <div className="sfx-row-actions">
            <button type="button" className="btn btn-secondary has-icon" disabled={busy || !clip} onClick={onMaster}
              title={t("去直流、修剪开头静音和结尾、按类别目标统一响度、真峰值限制到 −1 dBTP，存为新的一条")}>
              <Gauge className="i sm" />{t("母带处理")}
            </button>
          </div>
          {mastering && <MasterTable mastering={mastering} />}
        </Section>

        <Section
          id="source"
          title={t("来源")}
          summary={sourceName}
          collapsed={sections.collapsed("source")}
          onToggle={() => sections.toggle("source")}
          actions={warning && sections.collapsed("source") ? (
            <span className="tag warn" title={t("有提示，展开查看")}><AlertTriangle className="i" />{t("提示")}</span>
          ) : undefined}
        >
          <Prop label={t("引擎")}>
            <span className="sfx-val">{sourceName}</span>
          </Prop>
          <Prop label={t("描述")} top>
            <span className="sfx-val sfx-prompt" title={tc(sourceDetail)}>{tc(sourceDetail) || t("没有文字描述")}</span>
          </Prop>
          {layers.some((l) => l.source) && (
            <Prop label={t("取材")} top>
              <span className="sfx-val sfx-prompt">{layers.filter((l) => l.source).map((l) => `${roleLabel(l.role)}: ${l.source}`).join(" · ")}</span>
            </Prop>
          )}
          {clip && (
            <Prop label={t("文件")}>
              <span className="sfx-val trunc" title={tcName(clip.name)}>
                <span className="num">{formatFixed((clip.sampleRate || 48000) / 1000, 1)} kHz</span> · <span className="num">{formatNumber(clip.size / 1024, { maximumFractionDigits: 0 })} KB</span>
              </span>
            </Prop>
          )}
          {onReusePrompt && (
            <div className="sfx-row-actions">
              <button type="button" className="btn btn-quiet has-icon" disabled={busy} onClick={onReusePrompt}>
                <FileText className="i sm" />{t("复用描述")}
              </button>
            </div>
          )}
          {warning}
        </Section>
      </div>
      <div className="plate-foot sfx-insp-foot">
        {dirty && <span className="tag warn sfx-dirty">{t("参数已调整")}</span>}
        <button type="button" className="btn btn-quiet has-icon" disabled={busy} onClick={onReset}>
          <RotateCcw className="i" />{t("重置默认")}
        </button>
        <button type="button" className="btn btn-primary has-icon" disabled={busy || !canGenerate} onClick={onGenerate}
          title={canGenerate ? t("按当前类别和参数生成并试听") : t("音效库正在重建，将由服务器下发；现在可以导入 WAV 文件。")}>
          {busy ? <Loader2 className="i spin" /> : <AudioWaveform className="i" />}{t("生成音效")}
        </button>
      </div>
    </aside>
  );
}
