import { useEffect, useLayoutEffect, useRef, useState, type RefObject, type ReactNode } from "react";
import { ChevronLeft, ChevronRight, MessageSquarePlus, Pause, Play, Trash2 } from "lucide-react";
import { useT } from "../i18n";
import { Select } from "../shell/Plate";
import ImageCompare from "../shell/ImageCompare";
import { loadTrial, ReviewStage } from "../vfx/ReviewStage";
import { messageOf } from "../useProduction";
import { useRunFile } from "./Shown";
import { DaemonImage, Modal, runFileUrl } from "./ui";
import type { InterruptRequest, ReviewClip as Clip, Screening } from "./types";
import type { FrameNote } from "./review";

function Film({ runId, clip, video, ended, onReady, onError }: {
  runId: string; clip: Clip; video: RefObject<HTMLVideoElement | null>; ended: boolean;
  onReady: () => void; onError: (error: string) => void;
}) {
  const t = useT();
  const { bytes, error } = useRunFile(runId, clip.src);
  const [url, setUrl] = useState("");
  useEffect(() => {
    if (!bytes) return;
    const src = URL.createObjectURL(new Blob([bytes], { type: "video/webm" }));
    setUrl(src);
    return () => URL.revokeObjectURL(src);
  }, [bytes]);
  const label = t("第 {n} 版", { n: clip.version });
  return (
    <div className="wf-film">
      <span className="wf-film-version">{label}</span>
      {error ? <span role="alert">{error}</span> : !url ? <span>{t("读取中…")}</span> :
        <video muted playsInline preload="auto" src={url} ref={video} aria-label={label} style={{ visibility: ended ? "hidden" : "visible" }}
          onLoadedData={onReady} onError={() => onError(t("无法播放第 {n} 版的审片视频", { n: clip.version }))} />}
      {ended && <span className="wf-film-ended">{t("本版已结束")}</span>}
    </div>
  );
}

/** Full-rate, zero-based frames. On a seek both players pause on the centre of the same time slot.
 * During playback the longer clip drives the clock. Never hold the shorter clip's last image as a match. */
export default function VideoReview({ request, component, canTrial, start, focus, onClose, editor, history }: {
  component?: string; canTrial?: boolean;
  request: Pick<InterruptRequest, "runId" | "items" | "data">; start: {frame: number; item?: string};
  focus?: string | null; onClose: (frame: number) => void;
} & ({
  editor: {notes: FrameNote[]; setNotes: (notes: FrameNote[]) => void; busy: boolean; error: string;
    onRevise: () => void; canRevise: boolean; note: string};
  history?: never;
} | {
  editor?: never;
  history: { controls: ReactNode; film: Screening; position: (frame: number) => void };
})) {
  const t = useT();
  const { notes = [], busy, note, error } = editor ?? {};
  const assessment = history?.film.assessment ?? request.data?.assessment as Screening["assessment"] | undefined;
  const clip = request.data!.clip as Clip;
  const previous = request.data!.previousClip as Clip | null;
  const earlier = request.data!.frameNotes as FrameNote[];
  const targets = request.data!.frameTargets as { id: string; label: string }[] | undefined;
  const optional = request.data!.frameTargetOptional === true;
  const concepts = request.items.filter(it => it.referenceUrl && it.imageUrl && typeof it.meta?.frame === "number");
  const [still, setStill] = useState(start.item);
  const match = concepts.find(it => it.id === still);
  const keyStrip = useRef<HTMLDivElement>(null);
  const keys = request.data!.frames as number[];
  const current = useRef<HTMLVideoElement>(null), before = useRef<HTMLVideoElement>(null);
  const [compare, setCompare] = useState(!!previous);
  const [ready, setReady] = useState(false), [otherReady, setOtherReady] = useState(false);
  const [frame, setFrame] = useState(Math.min(start.frame, clip.count - 1));
  useEffect(() => { history?.position(frame); }, [history, frame]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [problem, setProblem] = useState("");
  const [otherProblem, setOtherProblem] = useState("");
  const local = component !== undefined;
  const [composite, showComposite] = useState(!!start.item && !!canTrial);
  const [trial, setTrial] = useState<Awaited<ReturnType<typeof loadTrial>>>();
  const [trialError, failTrial] = useState("");
  const useTrial = composite && canTrial;
  useEffect(() => {
    if (!useTrial || trial || !component) return;
    const controller = new AbortController();
    failTrial("");
    loadTrial(request.runId, component, clip, controller.signal).then(result => {
      if (!controller.signal.aborted) setTrial(result);
    }).catch(error => { if (!controller.signal.aborted) failTrial(messageOf(error)); });
    return () => controller.abort();
  }, [useTrial, trial, component, request.runId, clip.src, clip.version]);
  useLayoutEffect(() => {
    if (useTrial && trial) trial.player.pauseAt(frame);
  }, [trial, useTrial, frame]);
  const both = !useTrial && compare && previous;
  const last = Math.max(clip.count, both ? previous.count : 0) - 1;
  const usable = (!useTrial || !!trial) && ready && (!both || (otherReady && !otherProblem)) && !problem;
  const time = (f: number) => (f / clip.fps).toFixed(3);
  const [picked, pick] = useState<{ frame: number; slot: number; id: string } | null>(null);
  const here = notes.filter(row => row.frame === frame);
  const focused = focus && targets?.some(t => t.id === focus) ? focus : "";
  const choice = picked?.frame === frame ? picked : null;
  const slot = choice?.slot ?? (focused ? here.findIndex(row => row.target === focused) : 0);
  const entry = here[slot];
  const text = entry?.note ?? "";
  const target = entry ? (entry.target ?? "") : (choice?.id ?? focused);
  const targetName = (id?: string) => id && (targets?.find(row => row.id === id)?.label ?? id);
  const readOnly = busy || !usable || frame >= clip.count;
  const players = () => [current.current, before.current].filter((v): v is HTMLVideoElement => !!v);
  const pause = () => {
    setPlaying(false);
    for (const player of players()) player.pause();
  };
  const seek = (f: number, show?: string) => {
    pause();
    const at = Math.min(last, Math.max(0, f));
    setFrame(at);
    setStill(show);
    for (const player of players()) player.currentTime = (at + 0.5) / clip.fps;
  };
  useEffect(() => {
    const strip = keyStrip.current;
    const button = strip?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!strip || !button) return;
    const bounds = strip.getBoundingClientRect(), item = button.getBoundingClientRect();
    if (item.left < bounds.left || item.right > bounds.right)
      strip.scrollLeft += item.left - bounds.left - (bounds.width - item.width) / 2;
  }, [frame]);
  const play = async () => {
    if (playing) { seek(frame); return; }
    const start = frame === last ? 0 : frame;
    seek(start);
    try {
      await Promise.all(players().map(player => {
        player.playbackRate = speed;
        if (start / clip.fps < player.duration) return player.play();
      }));
      setPlaying(true);
    } catch (e) {
      pause();
      if (!(e instanceof DOMException && e.name === "AbortError")) setProblem(messageOf(e));
    }
  };
  useEffect(() => {
    if (!playing) return;
    const clock = both && previous.count > clip.count ? before.current! : current.current!;
    const follow = clock === current.current ? before.current : current.current;
    let id: number;
    const tick = () => {
      const seconds = clock.currentTime;
      setFrame(Math.min(last, Math.floor(seconds * clip.fps)));
      if (clock.ended) { seek(last); return; }
      if (follow && seconds < follow.duration && Math.abs(follow.currentTime - seconds) > 1 / clip.fps) follow.currentTime = seconds;
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, both, last, clip.fps]);
  const change = (value: string) => {
    if (!editor) return;
    const { setNotes } = editor;
    if (!value) {
      pick({frame, slot: here.length - (entry ? 1 : 0), id: target});
      setNotes(notes.filter(row => row !== entry));
      return;
    }
    const next = { frame, note: value, ...(target && { target }) };
    if (entry) setNotes(notes.map(row => row === entry ? next : row));
    else {
      pick({frame, slot: here.length, id: target});
      setNotes([...notes, next].sort((a, b) => a.frame - b.frame));
    }
  };
  const showProblem = (message: string) => { pause(); setProblem(message); };
  const earlierNotes = <>
    {earlier.length > 0 && <label>{t("上次批注")}</label>}
    {earlier.map((row, i) => <div key={i}><button type="button" disabled={!usable || row.frame > last}
      onClick={() => seek(row.frame)}><b>F{row.frame} · {time(row.frame)} s{row.target && " · " + targetName(row.target)}</b>{row.note}</button></div>)}
  </>;
  const decision = assessment?.decision;
  const finding = <section className="wf-film-verdict">
    {assessment?.note && <header>
      {local && <strong>{t("仅复核此组件")}</strong>}
      {decision && <span data-verdict={decision}>{decision === "accept" ? t("通过") : decision === "revise" ? t("未通过") : t("没有视频复核记录")}</span>}
    </header>}
    {assessment?.start != null && assessment.end != null && <button type="button" disabled={!usable}
      onClick={() => seek(Math.min(clip.count - 1, Math.round(assessment.start! * clip.fps)))}>
      <Play className="i xs" />{t("跳到复核片段")} · {assessment.start}–{assessment.end} s</button>}
    {assessment?.correction && <p>{assessment.correction}</p>}
    {assessment?.note ? <details><summary>{t("查看详情")}</summary><p>{assessment.note}</p></details>
      : history && <p>{t("没有视频复核记录")}</p>}
  </section>;
  const stage = trial && <ReviewStage key={trial.trial.clip} player={trial.player} gap={false} plain={!!match} />;
  const version = t("第 {n} 版", { n: clip.version });
  const whole = t("试合成") + " · " + t("整片待复核");
  return (
    <Modal label={editor ? t("审片与修改") : t("回看审片记录")} onClose={() => onClose(Math.min(frame, clip.count - 1))} wide>
      <div className="wf-film-review">
        <main>
          {local && <div className="wf-film-scope">
            <strong>{t("特效组件")} · {component}</strong>
            {canTrial && <button type="button" className="btn btn-secondary" aria-pressed={!useTrial}
              onClick={() => { pause(); showComposite(false); }}>{t("仅看组件")}</button>}
            {canTrial && <button type="button" className="btn btn-secondary" aria-pressed={!!useTrial}
              onClick={() => { pause(); setFrame(Math.min(clip.count - 1, frame)); showComposite(true); }}>{t("试合成")}</button>}
            {editor && <small>{t("批注与确认只作用于当前组件")}</small>}
          </div>}
          {useTrial && (trial ? <div className="wf-film-scope wf-assembly-status">
            <b title={trial.trial.components.join(" · ")}>{whole} · {trial.trial.components.length} {t("组件")}</b>
            {trial.trial.previous.length > 0 && <span>{t("沿用上版")} · {trial.trial.previous.join(" · ")}</span>}
            {trial.trial.lastDecision === "revise" && <span className="bad">{t("上次整片复核未通过")}</span>}
          </div> : trialError ? <p role="alert" className="bad">{trialError}</p> : <p role="status">{t("读取中…")}</p>)}
          {match && (!useTrial || stage) && <ImageCompare alignable key={match.id} left={runFileUrl(request.runId, match.referenceUrl)!}
            right={useTrial ? stage! : runFileUrl(request.runId, match.imageUrl)!}
            a={match.label} b={useTrial ? whole : local ? t("仅看组件") + " · " + version : version} />}
          {useTrial && !match && stage && <div className="wf-trial-stage">{stage}</div>}
          <div className={"wf-films" + (both ? " both" : "")} hidden={!!match || !!useTrial}>
            {both && <Film runId={request.runId} clip={previous} video={before} ended={frame >= previous.count}
              onReady={() => { setOtherReady(true); before.current!.currentTime = (frame + 0.5) / clip.fps; }}
              onError={message => { pause(); setOtherProblem(message); }} />}
            <Film runId={request.runId} clip={clip} video={current} ended={frame >= clip.count}
              onReady={() => { setReady(true); current.current!.currentTime = (frame + 0.5) / clip.fps; }} onError={showProblem} />
          </div>
          <div className="wf-film-track">
            <input aria-label={t("审片进度")} type="range" min={0} max={last} step={1} value={frame} disabled={!usable}
              onChange={e => seek(e.currentTarget.valueAsNumber)} />
            {[...new Set([...earlier, ...notes].map(row => row.frame))].filter(f => f <= last).map(f => <i key={f} style={{ left: (100 * f / Math.max(1, last)) + "%" }} />)}
          </div>
          <div className="wf-film-controls">
            <button type="button" className="ibtn" aria-label={t("上一帧")} disabled={!usable || !frame} onClick={() => seek(frame - 1)}><ChevronLeft className="i" /></button>
            <button type="button" className="ibtn" aria-label={playing ? t("暂停") : t("播放")} disabled={!usable} onClick={play}>{playing ? <Pause className="i" /> : <Play className="i" />}</button>
            <button type="button" className="ibtn" aria-label={t("下一帧")} disabled={!usable || frame === last} onClick={() => seek(frame + 1)}><ChevronRight className="i" /></button>
            <output>{time(frame)} s · F{frame}/{last}</output>
            <span className="spacer" />
            {[0.25, 0.5, 1].map(rate => <button type="button" key={rate} className="btn btn-quiet" aria-pressed={speed === rate} onClick={() => {
              setSpeed(rate);
              for (const player of players()) player.playbackRate = rate;
            }}>{rate}×</button>)}
            {previous && !useTrial && <button type="button" className="btn btn-secondary" aria-pressed={compare} onClick={() => {
              seek(Math.min(frame, clip.count - 1)); setCompare(!compare); setOtherReady(false); setOtherProblem("");
            }}>{t("对照上一版")}</button>}
          </div>
          {concepts.length > 0 && <div className="wf-film-references" aria-label={t("效果图对照")}>
            {concepts.map(it => <button key={it.id} type="button" aria-pressed={it.id === still}
              title={it.label} onClick={() => {
                if (canTrial && still !== it.id) showComposite(true);
                seek(it.meta!.frame as number, still === it.id ? undefined : it.id);
              }}>
              <DaemonImage src={runFileUrl(request.runId, it.referenceUrl)} alt="" />
              <span>{it.label}</span>
            </button>)}
            {match && <button type="button" className="btn btn-quiet" onClick={() => setStill(undefined)}>{t("返回视频")}</button>}
          </div>}
          <div ref={keyStrip} className="wf-film-keys" aria-label={t("关键时刻")}>
            {keys.map(f => <button key={f} type="button" className="btn btn-quiet" aria-pressed={f === frame} disabled={!usable} onClick={() => seek(f)}>F{f}</button>)}
          </div>
          {problem && <div role="alert" className="bad">{problem}</div>}
          {both && otherProblem && <div role="alert" className="bad">{otherProblem}</div>}
        </main>
        <aside>
          {history && <>
            {history.controls}
            <div className="wf-film-remarks">
              {finding}
              {history.film.comparison && <details className="wf-compare-note"><summary>{t("对照上一版")}</summary><p>{history.film.comparison}</p></details>}
              {earlierNotes}
            </div>
          </>}
          {editor && <>
          <label><MessageSquarePlus className="i" />{t("第 {n} 版", { n: clip.version })} · F{frame}</label>
          {targets && targets.length > 0 && <div className="wf-film-target" onFocusCapture={pause}>
            <Select label={t("批注对象")} value={target} disabled={readOnly}
              display={targetName(target) || (optional ? local ? t("当前组件") : t("整个画面") : t("选择批注对象"))} onChange={id => {
                pick({ frame, slot: entry ? slot : here.length, id });
                if (entry) editor.setNotes(notes.map(row => row === entry ? { frame, note: entry.note, ...(id && { target: id }) } : row));
              }}>
              <option value="" disabled={!optional}>{optional ? local ? t("当前组件") : t("整个画面") : t("选择批注对象")}</option>
              {targets.map(row => <option value={row.id} key={row.id}>{row.label}</option>)}
            </Select>
          </div>}
          <textarea aria-label={t("这一帧的修改意见")} placeholder={t("写下这一刻要改什么，切到别的帧可继续批注")} value={text}
            disabled={readOnly || (!!targets && !optional && !target)} onFocus={pause} onChange={e => change(e.target.value)} />
          {entry && <button className="btn btn-quiet has-icon" type="button" disabled={readOnly}
            onClick={() => { pause(); pick({frame, slot: here.length, id: ""}); }}>
            <MessageSquarePlus className="i"/>{t("在这一帧另记一条")}
          </button>}
          <div className="wf-film-remarks">
            {notes.map((row, index) => <div key={index}>
              <button type="button" aria-pressed={entry === row} disabled={!usable} onClick={() => {
                seek(row.frame);
                pick({frame: row.frame, slot: notes.filter(n => n.frame === row.frame).indexOf(row), id: row.target ?? ""});
              }}>
                <b>F{row.frame} · {time(row.frame)} s{row.target && " · " + targetName(row.target)}</b>{row.note}
              </button>
              <button type="button" className="ibtn" aria-label={t("删除第 {n} 帧的批注", { n: row.frame })} disabled={busy}
                onClick={() => {
                  if (picked?.frame === row.frame) {
                    const index = notes.filter(n => n.frame === row.frame).indexOf(row);
                    if (picked.slot === index) pick(null);
                    else if (picked.slot > index) pick({...picked, slot: picked.slot - 1});
                  }
                  editor.setNotes(notes.filter(one => one !== row));
                }}><Trash2 className="i" /></button>
            </div>)}
            {note && <p>{t("整体修改意见")} · {note}</p>}
            {earlierNotes}
            {finding}
          </div>
          {error && <div role="alert" className="bad">{error}</div>}
          <button type="button" className="btn btn-primary" disabled={busy || !editor.canRevise} onClick={editor.onRevise}>{t("按意见修改")}</button>
          </>}
        </aside>
      </div>
    </Modal>
  );
}
