import { useEffect, useRef, useState } from "react";
import { Play, Square, SquareCheckBig, TriangleAlert, ZoomIn } from "lucide-react";
import { formatFixed, formatNumber, useT } from "../i18n";
import { DaemonImage, runFileUrl, useDaemonImageState } from "./ui";
import type { InterruptItem, InterruptRequest } from "./types";

interface Mark { t: number; name: string }
/** What an audio review says beside its takes. */
interface AudioData { marks?: Mark[]; notes?: string[]; before?: { audioPath: string; seconds: number } | null }
/** What is known about a take. */
interface TakeMeta { audioPath: string; durationSec: number; loudness?: number | null; issues?: string[] }

/** Plays one sound. Only one of a review plays at a time: `on` says whether it is this one. */
function Sound({ path, seconds, label, on, onToggle }: { path: string; seconds: number; label: string; on: boolean; onToggle: (on: boolean) => void }) {
  const t = useT();
  const { url, failed } = useDaemonImageState(path);
  const audio = useRef<HTMLAudioElement>(null), line = useRef<HTMLElement>(null);
  const [broken, setBroken] = useState(false);
  useEffect(() => {
    const player = audio.current;
    if (!player || !on) return;
    let frame = 0;
    const follow = () => {
      if (line.current) line.current.style.width = `${Math.min(1, player.currentTime / Math.max(0.01, seconds)) * 100}%`;
      frame = requestAnimationFrame(follow);
    };
    player.play().then(follow, () => { setBroken(true); onToggle(false); });
    return () => {
      cancelAnimationFrame(frame);
      if (line.current) line.current.style.width = "0";
      player.pause();
      player.currentTime = 0;
    };
    // Starts and ends with `on`.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [on]);
  return (
    <>
      <div className="wf-sound-bar">
        <button type="button" className={"btn has-icon " + (on ? "btn-primary" : "btn-secondary")} disabled={!url} aria-pressed={on} aria-label={on ? t("停止「{name}」", { name: label }) : t("播放「{name}」", { name: label })} onClick={() => onToggle(!on)}>
          {on ? <Square className="i" /> : <Play className="i" />}{on ? t("停止") : t("播放")}
        </button>
        <span className="wf-sound-line" aria-hidden="true" onClick={(e) => {
          const area = e.currentTarget.getBoundingClientRect();
          if (on && audio.current) audio.current.currentTime = ((e.clientX - area.left) / area.width) * seconds;
        }}><span><i ref={line} /></span></span>
        <span className="num">{formatFixed(seconds, 2)} s</span>
        {url && <audio ref={audio} src={url} onEnded={() => onToggle(false)} />}
      </div>
      {(failed || broken) && <p className="wf-audit bad" role="alert">{t("这条声音读不出来，不能试听。")}</p>}
    </>
  );
}

/** The takes of a sound: every one can be heard and looked at, and any number of them is kept. The version before a change is
 * there to compare with. */
export default function AudioReview({ request, kept, onKeep, onZoom }: { request: InterruptRequest; values: Record<string, unknown>; onValues: (values: Record<string, unknown>) => void; kept: (item: InterruptItem) => boolean; onKeep: (item: InterruptItem, keep: boolean) => void; onZoom: (item: InterruptItem) => void }) {
  const t = useT();
  const [playing, setPlaying] = useState<string | null>(null);
  const { marks = [], notes = [], before } = (request.data ?? {}) as AudioData;
  const file = (path: string) => runFileUrl(request.runId, path)!;
  const toggle = (id: string) => (on: boolean) => setPlaying((now) => (on ? id : now === id ? null : now));
  return (
    <>
      {marks.length > 0 && <p className="wf-marks">{t("时间点")}{marks.map((mark) => <span key={mark.name} className="tag"><span className="num">{formatFixed(mark.t, 2)} s</span> {mark.name}</span>)}</p>}
      {notes.map((note) => <p key={note} className="wf-audit">{note}</p>)}
      <div className="wf-cards is-sound">
        {before && (
          <article className="wf-card is-before">
            <span className="wf-card-name">{t("修改前")}</span>
            <Sound path={file(before.audioPath)} seconds={before.seconds} label={t("修改前")} on={playing === "before"} onToggle={toggle("before")} />
          </article>
        )}
        {request.items.map((item) => {
          const { audioPath, durationSec, loudness, issues = [] } = item.meta as unknown as TakeMeta, keep = kept(item);
          return (
            <article key={item.id} className={"wf-card" + (keep ? " is-kept" : "")} data-item={item.id}>
              <div className="wf-card-head">
                <span className="wf-card-name" title={item.label}>{item.label}</span>
                {typeof loudness === "number" && <span className="wf-size num" title={t("响度")}>{formatNumber(loudness, { maximumFractionDigits: 1 })} LUFS</span>}
                <button type="button" className={"btn has-icon wf-keep " + (keep ? "is-on" : "btn-secondary")} aria-pressed={keep} onClick={() => onKeep(item, !keep)}>
                  {keep ? <SquareCheckBig className="i" /> : <Square className="i" />}{t("留下这条")}
                </button>
              </div>
              <Sound path={file(audioPath)} seconds={durationSec} label={item.label} on={playing === item.id} onToggle={toggle(item.id)} />
              {issues.map((issue) => <p key={issue} className="wf-audit warn"><TriangleAlert className="i" /><span>{issue}</span></p>)}
              <button type="button" className="wf-sheet" aria-label={t("放大 {name}", { name: item.label })} onClick={() => onZoom(item)}>
                <DaemonImage src={item.imageUrl} alt={t("「{name}」的响度、声谱和每一层", { name: item.label })} /><span className="wf-zoom"><ZoomIn className="i sm" /></span>
              </button>
            </article>
          );
        })}
      </div>
    </>
  );
}
