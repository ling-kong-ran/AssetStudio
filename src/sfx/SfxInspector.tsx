import { AlertTriangle, CheckCircle2, Dices, FileText, Gauge, ListMusic, Play, RotateCcw, Save, SlidersHorizontal, Square, X } from "lucide-react";
import { formatFixed, formatNumber, tc, tcName, useT } from "../i18n";
import { CheckRow, Prop, Section, type useSections } from "../shell/Plate";
import { LayerGlyph } from "./LayerDesk";
import { LayerForm, SoundForm, type Recording } from "./LayerForm";
import { categoryLabel, type SfxRecord, type SoundDesign, type SoundFormat, type SoundIssue, type SoundLayer } from "./model";
import type { SoundDesk } from "./useSound";

/** What was said about places of the design, seen from the part that starts with `path`. */
export const saidBelow = (places: Record<string, string>, path: string) =>
  Object.fromEntries(Object.entries(places).flatMap(([place, words]) => (place.startsWith(path) ? [[place.slice(path.length).replace(/^\./, ""), words]] : [])));

const FEW = 4;

export default function SfxInspector({
  sections, strip, forced, onExpand, onCollapse, desk, format, entry, selected, recordings, chosen, playing, picky, onLayer, onDesign, onChoose, onListen, onPickRun, onIssue, onReusePrompt, onSave, onRevert,
}: {
  sections: ReturnType<typeof useSections>;
  strip: boolean;
  forced: boolean;
  onExpand: (id: string) => void;
  onCollapse: () => void;
  desk: SoundDesk;
  format: SoundFormat | null;
  /** The entry of the library that is open. */
  entry: SfxRecord | null;
  selected: number;
  recordings: Recording[];
  /** Takes that are saved. */
  chosen: number[];
  playing: boolean;
  /** Why the workflow cannot make takes of this sound, "" when it can. */
  picky: string;
  onLayer: (index: number, layer: SoundLayer) => void;
  onDesign: (design: SoundDesign) => void;
  onChoose: (takes: number[]) => void;
  onListen: (take: number) => void;
  onPickRun: () => void;
  onIssue: (issue: SoundIssue) => void;
  onReusePrompt: () => void;
  onSave: () => void;
  onRevert: () => void;
}) {
  const t = useT();
  const { sound, made, whole, stale, changed, refused } = desk;
  const layer = sound?.design.layers[selected];
  const icons = [
    { id: "layer", icon: <SlidersHorizontal className="i" />, label: t("选中的图层") },
    { id: "sound", icon: <ListMusic className="i" />, label: t("整个声音") },
    { id: "takes", icon: <Dices className="i" />, label: t("变体") },
    { id: "check", icon: <Gauge className="i" />, label: t("检查") },
    { id: "source", icon: <FileText className="i" />, label: t("来源") },
  ];
  if (strip) {
    return (
      <aside className="plate insp is-strip sfx-insp" aria-label={t("检查器")}>
        {icons.map((one) => (
          <button key={one.id} type="button" className="rail-item" aria-label={one.label} onClick={() => onExpand(one.id)}>{one.icon}<span className="tooltip" aria-hidden="true">{one.label}</span></button>
        ))}
      </aside>
    );
  }
  const section = (id: string) => ({ id, collapsed: sections.collapsed(id), onToggle: () => sections.toggle(id) });
  const places = refused?.places ?? {};
  // A judgement about the whole sound says nothing while layers are left out.
  const issues = whole ? (made?.issues ?? []) : [];
  const most = format?.maxTakes ?? 0, longest = format?.fields.seconds.max ?? Infinity;
  const rows = Math.min(most, Math.max(FEW, ...chosen.map((n) => n + 1), (sound?.take ?? 0) + 1, sections.collapsed("moreTakes") ? FEW : most));
  const heard = made?.heard;
  const kept = !!entry && !changed && chosen.length === 1 && chosen[0] === sound?.take;
  return (
    <aside className="plate insp sfx-insp" aria-label={t("检查器")}>
      <div className="scroll insp-scroll">
        {forced && (
          <div className="plate-head sfx-insp-head">
            <span className="plate-title">{t("属性")}</span>
            <span className="spacer" />
            <button type="button" className="ibtn" aria-label={t("关闭属性面板")} title={t("关闭属性面板")} onClick={onCollapse}><X className="i" /></button>
          </div>
        )}
        {!sound || !format ? <p className="section-note sfx-insp-none">{t("打开一个声音后，在这里看它由哪些图层组成并修改。")}</p> : (
          <>
            <Section {...section("layer")} first={!forced} title={layer ? <span className="sfx-layer-title"><LayerGlyph source={layer.source.type} /><span className="trunc">{layer.name}</span></span> : t("选中的图层")}>
              {entry && !entry.designed && entry.durationSec > longest && <p className="sfx-said is-warn" role="note">{t("这段录音长 {whole} 秒，改动后存下的声音最长 {most} 秒，用的是它的开头。原来的录音不会变。", { whole: formatNumber(entry.durationSec, { maximumFractionDigits: 1 }), most: formatNumber(longest) })}</p>}
              {layer && <LayerForm key={selected} format={format} layer={layer} recordings={recordings} said={saidBelow(places, `design.layers[${selected}]`)} onChange={(next) => onLayer(selected, next)} />}
            </Section>
            <Section {...section("sound")} title={t("整个声音")} summary={`${formatFixed(sound.design.seconds, 2)} s · ${formatNumber(sound.design.loudness)} LUFS`}>
              <SoundForm format={format} design={sound.design} said={Object.fromEntries(Object.entries(saidBelow(places, "design")).filter(([place]) => !place.startsWith("layers[")))} onChange={onDesign} />
            </Section>
            <Section {...section("takes")} title={t("变体")} summary={t("第 {n} 条", { n: sound.take + 1 })}
              actions={<button type="button" className="ibtn cmp" title={t("换一批随机结果")} aria-label={t("换一批随机结果")} onClick={() => desk.reseed((sound.seed + 1) % 2 ** 31)}><Dices className="i sm" /></button>}>
              <p className="section-note">{sound.design.vary ? t("反复播放的声音用几条轮换，听起来不会每次都一样。") : t("现在几条之间只有噪声和散布不同。想差得更多，在“整个声音”里加上“每条变体的差异”。")}</p>
              <div className="list sfx-takes">
                {Array.from({ length: rows }, (_, n) => {
                  const on = sound.take === n, name = t("变体 {index}", { index: String(n + 1) });
                  return (
                    <div key={n} className={"row" + (on ? " is-selected" : "")}>
                      <button type="button" className="row-main" aria-pressed={on} aria-label={t("听{name}", { name })} onClick={() => onListen(n)}>{on && playing ? <Square className="i" /> : <Play className="i" />}<span className="name">{name}</span></button>
                      <span className="sfx-take-keep"><CheckRow checked={chosen.includes(n)} onChange={(keep) => onChoose(keep ? [...chosen, n].sort((a, b) => a - b) : chosen.filter((one) => one !== n))}>{t("存")}</CheckRow></span>
                    </div>
                  );
                })}
              </div>
              <div className="sfx-row-actions">
                {rows < most && <button type="button" className="btn btn-quiet" onClick={() => sections.set("moreTakes", false)}>{t("更多")}</button>}
                <button type="button" className="btn btn-quiet has-icon" disabled={!!picky} title={picky || t("一次做出 {n} 条，逐条检查，听完选出要留的", { n: FEW })} onClick={onPickRun}><Dices className="i sm" />{t("做 {n} 条来挑", { n: FEW })}</button>
              </div>
            </Section>
            <Section {...section("check")} title={t("检查")} actions={issues.length > 0 ? <span className="tag warn"><AlertTriangle className="i" />{issues.length}</span> : undefined}
              summary={!whole || !made ? undefined : issues.length ? undefined : t("没有问题")}>
              {!whole && <p className="section-note">{t("有图层没在响，全部打开后才检查。")}</p>}
              {whole && made && !issues.length && <p className="sfx-fine"><CheckCircle2 className="i sm" />{t("没有问题")}</p>}
              {issues.length > 0 && (
                <ul className="sfx-issues">
                  {issues.map((issue, i) => (
                    <li key={i}>
                      <button type="button" className={issue.fails ? "is-bad" : ""} onClick={() => onIssue(issue)}>
                        <AlertTriangle className="i sm" /><span>{issue.what}</span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
              {heard && (
                <dl className={"sfx-facts" + (stale ? " is-stale" : "")}>
                  <div><dt>{t("响度")}</dt><dd className="num">{formatNumber(heard.loudness, { maximumFractionDigits: 1 })} LUFS</dd></div>
                  <div><dt>{t("峰值")}</dt><dd className="num">{formatNumber(heard.peak, { maximumFractionDigits: 1 })} dB</dd></div>
                  <div><dt>{t("最响在")}</dt><dd className="num">{formatFixed(heard.loudestAt, 2)} s</dd></div>
                  <div><dt>{t("实际时长")}</dt><dd className="num">{formatFixed(heard.seconds, 2)} s</dd></div>
                </dl>
              )}
            </Section>
            <Section {...section("source")} title={t("来源")} summary={entry ? tcName(entry.name) : undefined}>
              <Prop label={t("种类")}><span className="sfx-val">{categoryLabel(sound.category)}</span></Prop>
              <Prop label={t("描述")} top><span className="sfx-val sfx-prompt" title={tc(sound.prompt)}>{tc(sound.prompt) || t("没有文字描述")}</span></Prop>
              {entry && <Prop label={t("文件")}><span className="sfx-val num">{formatNumber(entry.sampleRate / 1000, { maximumFractionDigits: 1 })} kHz · {formatNumber(entry.size / 1024, { maximumFractionDigits: 0 })} KB</span></Prop>}
              {entry?.warnings.map((words) => <p key={words} className="sfx-said is-warn">{words}</p>)}
              {sound.prompt && <div className="sfx-row-actions"><button type="button" className="btn btn-quiet has-icon" onClick={onReusePrompt}><FileText className="i sm" />{t("复用描述")}</button></div>}
            </Section>
          </>
        )}
      </div>
      {sound && (
        <div className="plate-foot sfx-insp-foot">
          <button type="button" className="btn btn-quiet has-icon" disabled={!changed} onClick={onRevert}><RotateCcw className="i" />{t("放弃修改")}</button>
          <button type="button" className="btn btn-primary has-icon" disabled={!format || !!refused || !chosen.length || kept} title={kept ? t("已经存好了") : refused ? t("先改好标红的地方") : !chosen.length ? t("先在“变体”里勾选要存的") : undefined} onClick={onSave}>
            <Save className="i" />{chosen.length > 1 ? t("存下 {n} 条", { n: chosen.length }) : t("存为我的音效")}
          </button>
        </div>
      )}
    </aside>
  );
}
