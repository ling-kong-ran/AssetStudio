import { useState } from "react";
import { Play, Square, SquareCheckBig, TriangleAlert, ZoomIn } from "lucide-react";
import { formatFixed, formatNumber, useT } from "../i18n";
import { usePlayback, useSfxPlayer, type PlaybackStore } from "../sfx/useSfxPlayer";
import { DaemonImage, runFileUrl } from "./ui";
import type { InterruptItem, InterruptRequest } from "./types";
import "./audioReview.css";

interface Source { audioPath: string; seconds: number; loudness?: number; sha256?: string }
interface Take extends Source {
  durationSec: number; number: number; issues?: string[]; blind?: string; review?: string;
  dry?: Source; frames?: number; channels?: number; rate?: number;
  heard?: { peak: number; samplePeak: number; onsets: number[]; falls: Record<string, number>; energy90?: number[] };
}
interface AudioData {
  marks?: { t: number; name: string }[]; notes?: string[]; requested?: number;
  previous?: Take[]; before?: Take | null;
}
interface Row { key: string; label: string; take: Take; item?: InterruptItem }
interface Listening { start: number; end: number; note: string; reject: boolean; sha256: string }
interface Comparison { a: string; b: string; choice: string; note: string }

function Progress({ store }: { store: PlaybackStore }) {
  const { progress } = usePlayback(store);
  return <i style={{ width: `${progress * 100}%` }} />;
}

function Levels({ take }: { take: Take }) {
  const t = useT(), { heard, frames, channels, rate } = take;
  if (!heard) return null;
  const seconds = (v: number | undefined) => v === undefined ? "—" : formatFixed(v, 3) + " s";
  return (
    <details className="wf-listen-details">
      <summary>{t("峰值")} {formatFixed(heard.samplePeak, 1)} dBFS · {formatFixed(heard.peak, 1)} dBTP</summary>
      <p>{t("首次起音")} {seconds(heard.onsets[0])} · {t("尾音")} (−40 dB) {seconds(heard.falls["by 40 dB"])}</p>
      {heard.energy90 && <p>5–95% · {heard.energy90.map(seconds).join(" – ")}</p>}
      <p>{rate} Hz · {channels} ch · {frames} {t("帧")}</p>
      <code>SHA-256 · {take.sha256}</code>
      {take.blind && <p>{t("盲听")} · {take.blind}</p>}
    </details>
  );
}

/** The comparison labels never carry over to the decision. Votes refer to immutable files. */
export default function AudioReview({ request, values, onValues, kept, onKeep, onZoom }: {
  request: InterruptRequest;
  values: Record<string, unknown>;
  onValues: (values: Record<string, unknown>) => void;
  kept: (item: InterruptItem) => boolean;
  onKeep: (item: InterruptItem, keep: boolean) => void;
  onZoom: (item: InterruptItem) => void;
}) {
  const t = useT();
  const [error, setError] = useState("");
  const player = useSfxPlayer({ loop: false, onError: setError });
  const [matched, setMatched] = useState(false), [dry, setDry] = useState(false), [distance, setDistance] = useState("");
  const [pair, setPair] = useState<string[]>([]), [blind, setBlind] = useState<string[]>([]);
  const [interval, setIntervalSec] = useState("");
  const { marks = [], notes = [], before, previous, requested } = (request.data ?? {}) as AudioData;
  const earlier = previous ?? (before ? [before] : []);
  const rows: Row[] = [
    ...earlier.map((take) => ({ key: take.audioPath, label: t("修改前") + (earlier.length > 1 ? ` #${take.number + 1}` : ""), take })),
    ...request.items.map((item) => {
      const take = item.meta as unknown as Take;
      return { key: take.audioPath, label: item.label, take, item };
    }),
  ];
  const comparing = blind.length === 2;
  const visible = comparing ? blind.map((key, i) => ({ ...rows.find((row) => row.key === key)!, label: i ? "B" : "A" })) : rows;
  const listening = values.listening as Record<string, Listening> | undefined;
  const vote = values.comparison as Comparison | undefined;
  const change = (key: string, value?: unknown) => {
    const updated = { ...values };
    if (value === undefined) delete updated[key];
    else updated[key] = value;
    onValues(updated);
  };
  const annotate = (item: InterruptItem, patch: Partial<Listening>) => {
    const meta = item.meta as unknown as Take;
    const all = { ...listening };
    const row = { ...(all[item.id] ?? { start: 0, end: meta.durationSec, note: "", reject: false, sha256: meta.sha256! }), ...patch };
    if (row.reject || row.note || row.start !== 0 || row.end !== meta.durationSec) all[item.id] = row;
    else delete all[item.id];
    change("listening", Object.keys(all).length ? all : undefined);
    if (row.reject && kept(item)) onKeep(item, false);
  };
  const source = (take: Take) => dry && take.dry ? take.dry : take;
  const target = Math.min(...visible.map(({ take }) => source(take).loudness ?? Number.NaN));
  const canMatch = Number.isFinite(target);
  const play = (list: Row[], from = 0) => {
    setError("");
    void player.audition(list.map(({ take, key }) => {
      const sound = source(take);
      const gain = (matched || comparing) && canMatch ? 10 ** ((target - sound.loudness!) / 20) : 1;
      return { key, route: runFileUrl(request.runId, sound.audioPath), gain, sha256: sound.sha256, distance: distance ? Number(distance) : undefined };
    }), interval === "" || comparing ? null : Number(interval), from);
  };
  const stop = () => { player.stop(); setError(""); };
  const enter = () => {
    stop();
    change("comparison");
    setDry(false);
    setDistance("");
    setBlind(crypto.getRandomValues(new Uint8Array(1))[0] % 2 ? [...pair].reverse() : pair);
  };
  const choose = (choice: string, note = vote?.note ?? "") => {
    if (choice === "neither") for (const { item } of visible) if (item) onKeep(item, false);
    change("comparison", { a: visible[0].take.sha256, b: visible[1].take.sha256, choice, note });
  };
  return (
    <>
      {!comparing && marks.length > 0 && <p className="wf-marks">{t("时间点")}{marks.map((mark) => <span key={mark.name} className="tag"><span className="num">{formatFixed(mark.t, 2)} s</span> {mark.name}</span>)}</p>}
      {!comparing && notes.map((note) => <p key={note} className="wf-audit">{note}</p>)}
      {requested !== undefined && (
        <div className="wf-audition">
          <button className="btn btn-secondary" type="button" onClick={() => player.playing ? stop() : play(visible)}>{player.playing ? t("停止") : t("连续试听")}</button>
          {comparing ? <>
            <span>{t("等响盲听")}</span>
            {["A", "B", t("无法区分"), t("都退回")].map((label, i) => {
              const choice = ["a", "b", "same", "neither"][i];
              return <button key={choice} className="btn btn-secondary" type="button" aria-pressed={vote?.choice === choice} onClick={() => choose(choice)}>{label}</button>;
            })}
            {vote && <input className="input" value={vote.note} placeholder={t("改善和退步")} aria-label={t("改善和退步")} onChange={(e) => choose(vote.choice, e.target.value)} />}
            <button className="btn btn-secondary" type="button" onClick={() => { stop(); setBlind([]); }}>{t("显示版本")}</button>
          </> : <>
            <label><input type="checkbox" checked={matched} disabled={!canMatch} onChange={() => { stop(); setMatched(!matched); }} />{t("匹配响度")}</label>
            {rows.some(({ take }) => take.dry) && <label><input type="checkbox" checked={dry} onChange={() => { stop(); setDry(!dry); }} />{t("干声")}</label>}
            <label>{t("距离")} <select value={distance} onChange={(e) => { stop(); setDistance(e.target.value); }}>
              <option value="">{t("原声")}</option>
              {[1, 4, 12].map((v) => <option key={v} value={v}>{v} m</option>)}
            </select></label>
            <label>{t("触发间隔")} <input type="number" min={0} step="any" value={interval} placeholder="—" onChange={(e) => { stop(); setIntervalSec(e.target.value === "" ? "" : String(Math.max(0, e.target.valueAsNumber))); }} /> s</label>
            <button className="btn btn-secondary" type="button" disabled={pair.length !== 2 || !canMatch} onClick={enter}>{t("等响盲听")} ({pair.length}/2)</button>
            <label><input type="checkbox" checked={!!values.redesign} onChange={(e) => change("redesign", e.target.checked || undefined)} />{t("独立重设计")}</label>
            <span>{request.items.length} / {requested}</span>
          </>}
        </div>
      )}
      {error && <p className="wf-audit bad" role="alert">{error}</p>}
      <div className="wf-cards is-sound">
        {visible.map(({ item, take, label, key }) => {
          const keep = item && kept(item), on = player.playing === key, note = item && listening?.[item.id];
          const seconds = source(take).seconds ?? take.durationSec;
          return (
            <article key={key} className={"wf-card" + (!comparing && keep ? " is-kept" : "") + (!item && !comparing && !previous ? " is-before" : "")} data-item={comparing ? undefined : item?.id}>
              <div className="wf-card-head">
                <span className="wf-card-name">{label}</span>
                {!comparing && typeof take.loudness === "number" && <span className="wf-size num" title={t("响度")}>{formatNumber(take.loudness, { maximumFractionDigits: 1 })} LUFS</span>}
                {!comparing && take.sha256 && <label><input type="checkbox" checked={pair.includes(key)} disabled={!pair.includes(key) && pair.length === 2}
                  onChange={(e) => setPair(e.target.checked ? [...pair, key] : pair.filter((one) => one !== key))} />A/B</label>}
                {!comparing && item && <button type="button" className={"btn has-icon wf-keep " + (keep ? "is-on" : "btn-secondary")} aria-pressed={keep} disabled={note?.reject} onClick={() => onKeep(item, !keep)}>
                  {keep ? <SquareCheckBig className="i" /> : <Square className="i" />}{t("留下这条")}
                </button>}
              </div>
              <div className="wf-sound-bar">
                <button type="button" className={"btn has-icon " + (on ? "btn-primary" : "btn-secondary")} aria-pressed={on} aria-label={on ? t("停止「{name}」", { name: label }) : t("播放「{name}」", { name: label })} onClick={() => on ? stop() : play([{ item, take, key, label }])}>
                  {on ? <Square className="i" /> : <Play className="i" />}{on ? t("停止") : t("播放")}
                </button>
                <span className="wf-sound-line" aria-hidden="true" onClick={(e) => {
                  const area = e.currentTarget.getBoundingClientRect();
                  play([{ item, take, key, label }], ((e.clientX - area.left) / area.width) * seconds);
                }}><span>{on && <Progress store={player.playback} />}</span></span>
                <span className="num">{formatFixed(seconds, 2)} s</span>
              </div>
              {!comparing && <>
                <Levels take={take} />
                {vote && [vote.a, vote.b].includes(take.sha256!) && <p className="wf-audit">
                  {take.sha256 === vote.a ? "A" : "B"} · {vote.choice === "same" ? t("无法区分") : vote.choice === "neither" ? t("都退回") : "✓ " + vote.choice.toUpperCase()} {vote.note}
                </p>}
                {take.issues?.map((issue) => <p key={issue} className="wf-audit warn"><TriangleAlert className="i" /><span>{issue}</span></p>)}
                {take.review && <p className="wf-audit">{take.review}</p>}
                {item && take.sha256 && <details className="wf-listen-details">
                  <summary>{t("听感批注")}</summary>
                  <label><input type="checkbox" checked={!!note?.reject} onChange={(e) => annotate(item, { reject: e.target.checked })} />{t("听感未通过")}</label>
                  <div className="wf-audition">
                    {(["start", "end"] as const).map((part) => <label key={part}>{part === "start" ? t("开始") : t("结束")}
                      <input type="number" step="any" min={0} max={take.durationSec} value={note?.[part] ?? (part === "start" ? 0 : take.durationSec)} onChange={(e) => annotate(item, { [part]: Number(e.target.value) })} /> s</label>)}
                  </div>
                  <textarea className="input textarea" aria-label={t("{name} 的修改意见", { name: label })} placeholder={t("说明哪里要改")} value={note?.note ?? ""} onChange={(e) => annotate(item, { note: e.target.value })} />
                </details>}
                {item && <button type="button" className="wf-sheet" aria-label={t("放大 {name}", { name: label })} onClick={() => onZoom(item)}>
                  <DaemonImage src={item.imageUrl} alt={t("「{name}」的响度、声谱和每一层", { name: label })} /><span className="wf-zoom"><ZoomIn className="i sm" /></span>
                </button>}
              </>}
            </article>
          );
        })}
      </div>
    </>
  );
}
