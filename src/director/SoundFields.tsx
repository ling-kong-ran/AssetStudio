import { useEffect, useRef, useState, type ReactNode } from "react";
import { AlertTriangle, ChevronDown, Headphones, Link2, Loader2, Music, Play, Plus, RotateCcw, Search, Shuffle, Sparkles, Trash2, X } from "lucide-react";
import { jointLabel } from "../jointSlots";
import { markerFrame } from "../vfx";
import { generateId } from "../commandBus";
import { contentIncludes, formatNumber, formatPercent, tcName, useT } from "../i18n";
import type { LibrarySound } from "../scene/sounds";
import type { Goal } from "../scene/useSceneSounds";
import type { RowSound, SceneActor, SceneItem } from "../types";
import NumField from "../shell/NumField";
import { Prop, RangeField, Section } from "./controls";
import { fNum } from "./model";
import { useDirectorContext } from "./useDirector";

const SPREAD = 24; // as in core_daemon/scene_design/schema.py
/** The model has to say where its feet are: the motion workshop does that. */
const NEEDS_FEET = ["RIG_MAP_REQUIRED", "FEET_MISSING"];
const newSeed = () => Math.floor(Math.random() * 1e6);

/** Searches the library and hands on what is chosen. */
function LibraryPicker({ taken, onPick }: { taken: string[]; onPick: (sound: LibrarySound) => void }) {
  const t = useT();
  const { sfxLibrary, audition } = useDirectorContext();
  const [query, setQuery] = useState("");
  const words = query.trim();
  const free = sfxLibrary.filter((one) => !taken.includes(one.id) && (!words || contentIncludes(tcName(one.name), words) || contentIncludes(one.name, words) || contentIncludes(one.prompt ?? "", words)));
  if (!sfxLibrary.length) return <p className="section-note">{t("音效库还是空的。写下想听到的，让它做一个。")}</p>;
  return (
    <div className="snd-pick">
      <label className="input search-field">
        <Search className="i sm" aria-hidden />
        <input type="search" autoFocus value={query} placeholder={t("搜索 SFX 音效…")} aria-label={t("搜索 SFX 音效…")} onChange={(e) => setQuery(e.target.value)} />
      </label>
      <div className="list" role="listbox" aria-label={t("音效库")}>
        {free.map((one) => (
          <div key={one.id} className="row">
            <button type="button" className="ibtn cmp" title={t("试听")} aria-label={t("播放「{name}」", { name: tcName(one.name) })} onClick={() => audition(one.url)}><Play className="i sm" aria-hidden /></button>
            <button type="button" role="option" aria-selected={false} className="row-main" onClick={() => onPick(one)}>
              <span className="name" title={tcName(one.name)}>{tcName(one.name)}</span>
              <span className="meta">{formatNumber(one.durationSec, { style: "unit", unit: "second", unitDisplay: "narrow", maximumFractionDigits: 1 })}</span>
            </button>
          </div>
        ))}
        {!free.length && <div className="grp-empty">{t("没有找到这样的声音。")}</div>}
      </div>
    </div>
  );
}

/** How far a sound is that is being made for a place, and the way to its takes. */
export function MakingState({ goal }: { goal: Goal }) {
  const t = useT();
  const { sounds, onOpenSoundRun } = useDirectorContext();
  const making = sounds.makingOf(goal);
  if (!making) return null;
  if (making.state === "failed") {
    return (
      <div className="banner error" role="alert">
        <AlertTriangle className="i" aria-hidden />
        <span className="snd-said">{making.error ? t("没有做成：{reason}", { reason: making.error }) : t("没有做成")}</span>
        <button type="button" className="btn btn-quiet" onClick={() => onOpenSoundRun(making.run)}>{t("看看")}</button>
        <button type="button" className="ibtn cmp" aria-label={t("关闭")} title={t("关闭")} onClick={() => sounds.forget(making.run)}><X className="i sm" aria-hidden /></button>
      </div>
    );
  }
  const waits = making.state === "waiting";
  return (
    <div className={`banner ${waits ? "warning" : "info"}`} role="status">
      {waits ? <Headphones className="i" aria-hidden /> : <Loader2 className="i spin" aria-hidden />}
      <span className="snd-said">{waits ? t("做好了，去听听，留下的会自己放到这里。") : t("正在做，做好的声音会自己放到这里。")}</span>
      <button type="button" className={`btn ${waits ? "btn-secondary" : "btn-quiet"}`} onClick={() => onOpenSoundRun(making.run)}>{waits ? t("去试听") : t("看进度")}</button>
    </div>
  );
}

/** The sound that is wanted in words, and the ways to get it. */
function Wanted({ goal, words, taken, again, onWords, onPick, before }: {
  goal: Goal;
  words: string;
  taken: string[];
  /** There are sounds already, this makes more. */
  again?: boolean;
  onWords: (words: string) => void;
  onPick: (sound: LibrarySound) => void;
  /** Kept before the sound is made, so that it has a place to go to. */
  before?: () => void;
}) {
  const t = useT();
  const { sounds } = useDirectorContext();
  const [picking, setPicking] = useState(false), [starting, setStarting] = useState(false);
  const making = sounds.makingOf(goal), busy = starting || (making && making.state !== "failed");
  return (
    <>
      <textarea className="input textarea" rows={2} value={words} aria-label={t("想听到什么")} placeholder={t("想听到什么？例如：靴子踩在湿石板上，一步一声")} onChange={(e) => onWords(e.target.value)} />
      {!busy && (
        <div className="btn-row">
          <button type="button" className={`btn has-icon ${again ? "btn-quiet" : "btn-secondary"}`} disabled={!words.trim()} onClick={() => {
            before?.();
            setStarting(true);
            void sounds.make(goal, words).finally(() => setStarting(false));
          }}><Sparkles className="i" aria-hidden />{again ? t("再做几条") : t("做这个声音")}</button>
          <button type="button" className="btn btn-quiet has-icon" aria-expanded={picking} onClick={() => setPicking((v) => !v)}><Plus className="i" aria-hidden />{t("从音效库选")}</button>
        </div>
      )}
      <MakingState goal={goal} />
      {picking && !busy && <LibraryPicker taken={taken} onPick={(sound) => { onPick(sound); setPicking(false); }} />}
    </>
  );
}

const ready = (sound: RowSound) => sound.audioIds.length > 0 || !!sound.request?.trim();

/** Scene events use scene frames. Only measured motion contacts stretch with the clip's speed.
 *  A named marker is always scoped to its owning row. Never infer a link from coincident frames. */
function EventPreview({ row, sound }: { row: SceneActor | SceneItem; sound: RowSound }) {
  const t = useT(), d = useDirectorContext();
  const events = d.sounds.eventsOf({ row: row.id, sound: sound.id });
  const when = sound.when;
  const source = "events" in row && when.type === "marker" ? row.events?.find((one) => one.name === when.name) : undefined;
  const effects = source ? d.studio.items.filter((item) => item.triggerEvent?.actorId === row.id && item.triggerEvent.eventName === source.name) : [];
  if (!events.length || d.sounds.dealing) return null;
  return (
    <details>
      <summary>{t("事件预演")} · {events.length}</summary>
      {events.map((event) => {
        const clip = d.studio.audioClips.find((one) => one.id === event.clip && one.by?.row === row.id && one.by.sound === sound.id);
        if (!clip || clip.startFrame !== event.frame) return null;
        return (
          <div key={event.clip} className="snd-body">
            <div className="btn-row">
              <button className="btn btn-quiet" type="button" disabled={event.eventFrame < 0 || event.eventFrame > d.time.last} onClick={() => d.seek(event.eventFrame)}>
                {event.slot && jointLabel(event.slot)} {when.type === "marker" && when.name} {source?.socket} F{fNum(event.eventFrame)}
              </button>
              <button type="button" className="btn btn-secondary" onClick={() => d.seek(event.frame)}>→ F{fNum(event.frame)} · {tcName(clip.name)}</button>
              <button type="button" className="ibtn" title={t("试听")} aria-label={t("试听")} onClick={() => d.audition(clip.url, clip.volume)}><Play className="i sm" /></button>
            </div>
            {event.motionSeconds !== null && <small>{formatNumber(event.motionSeconds, { maximumFractionDigits: 3 })} s</small>}
            {effects.map((effect) => {
              const { marker, frameOffset } = effect.triggerEvent!;
              if (marker !== undefined && !effect.vfx?.design.markers[marker]) return <p key={effect.id} role="alert">{tcName(effect.name)} · {t("{name}（方案里已经没有）", { name: marker })}</p>;
              const frames = marker === undefined ? 0 : markerFrame(effect.vfx!.design, marker) * d.studio.fps / 30;
              // Round ties to even, like scene_compose and the sound dealer.
              const lead = frames % 1 === .5 && Math.floor(frames) % 2 === 0 ? Math.floor(frames) : Math.round(frames);
              const startFrame = event.eventFrame + (frameOffset ?? 0) - lead;
              return (
                <div className="btn-row" key={effect.id}>
                  <button type="button" className="btn btn-quiet" disabled={effect.startFrame + lead > d.time.last} onClick={() => d.seek(effect.startFrame + lead)}>
                    {tcName(effect.name)} · {marker} F{fNum(effect.startFrame + lead)}
                  </button>
                  {startFrame !== effect.startFrame && <button type="button" className="btn btn-secondary" disabled={startFrame < 0 || startFrame > d.time.last} onClick={() => {
                    const result = d.studio.update(effect.id, { startFrame });
                    if (!result.ok) d.onError?.(result.error!);
                  }}>{t("重新对齐")} → F{fNum(startFrame)}</button>}
                </div>
              );
            })}
          </div>
        );
      })}
    </details>
  );
}

/** One sound of a row: what is heard, at which moments, and how alike it is every time. */
function SoundCard({ row, sound, moments, contacts, open, onOpen, onChange, onRemove }: {
  row: SceneActor | SceneItem;
  sound: RowSound;
  moments: string[];
  contacts: boolean;
  open: boolean;
  onOpen: () => void;
  onChange: (sound: RowSound) => void;
  onRemove: () => void;
}) {
  const t = useT();
  const d = useDirectorContext();
  const [over, setOver] = useState(false);
  const goal = { row: row.id, sound: sound.id }, making = d.sounds.makingOf(goal), notes = d.sounds.notesOf(goal);
  const known = sound.audioIds.map((id) => ({ id, entry: d.sfxLibrary.find((one) => one.id === id) }));
  const title = sound.name ?? (known.map(({ entry }) => entry && tcName(entry.name)).find(Boolean) || sound.request || t("新的声音"));
  const when = sound.when.type === "marker" ? `marker ${sound.when.name}` : sound.when.type;
  const add = (one: LibrarySound) => {
    if (!sound.audioIds.includes(one.id)) onChange({ ...sound, audioIds: [...sound.audioIds, one.id] });
    d.audition(one.url, sound.volume);
  };
  const state: [string, string] | null = making ? (making.state === "failed" ? ["bad", t("没有做成")] : making.state === "waiting" ? ["warn", t("等你试听")] : ["", t("正在做")])
    : !sound.audioIds.length ? ["warn", t("缺声音")] : notes.length ? ["warn", t("要看一下")] : null;
  return (
    <div className={`snd-card${open ? " is-open" : ""}${over ? " is-drop" : ""}`} data-sound={sound.id}
      onDragOver={(e) => { if (d.carriesSound(e)) { e.preventDefault(); e.dataTransfer.dropEffect = "copy"; setOver(true); } }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { setOver(false); const one = d.readDroppedSfx(e); if (one) { e.preventDefault(); add(one); } }}>
      <div className="snd-head">
        <button type="button" className="snd-title" aria-expanded={open} onClick={onOpen}>
          <ChevronDown className={`i disc${open ? "" : " is-closed"}`} aria-hidden />
          <span className="name" title={title}>{title}</span>
          {state && <span className={`tag ${state[0]}`}>{state[1]}</span>}
        </button>
        <button type="button" className="ibtn cmp" aria-label={t("去掉声音「{name}」", { name: title })} title={t("去掉声音「{name}」", { name: title })} onClick={onRemove}><Trash2 className="i sm" aria-hidden /></button>
      </div>
      {open && (
        <div className="snd-body">
          {known.length > 0 && (
            <div className="snd-chips" role="group" aria-label={t("轮流播放的声音")}>
              {known.map(({ id, entry }) => (
                <span key={id} className={`snd-chip${d.soundGone(id) ? " is-gone" : ""}`}>
                  <button type="button" disabled={!entry} title={entry ? t("试听") : d.soundGone(id) ? t("不在音效库里") : undefined} onClick={() => entry && d.audition(entry.url, sound.volume)}>
                    {d.soundGone(id) ? <AlertTriangle className="i xs" aria-hidden /> : <Play className="i xs" aria-hidden />}
                    <span>{entry ? tcName(entry.name) : d.soundGone(id) ? t("不在音效库里") : "…"}</span>
                  </button>
                  <button type="button" aria-label={t("不用「{name}」", { name: entry ? tcName(entry.name) : id })} disabled={known.length === 1 && !sound.request} onClick={() => onChange({ ...sound, audioIds: sound.audioIds.filter((one) => one !== id) })}><X className="i xs" aria-hidden /></button>
                </span>
              ))}
            </div>
          )}
          <Wanted goal={goal} words={sound.request ?? ""} taken={sound.audioIds} again={known.length > 0} onPick={add}
            onWords={(words) => { const { request: _request, ...rest } = sound; onChange(words.trim() ? { ...rest, request: words } : rest); }} />
          {ready(sound) && (
            <>
              <Prop label={t("什么时候")}>
                <select className="fill" aria-label={t("什么时候")} value={when} onChange={(e) => {
                  const [type, ...name] = e.target.value.split(" ");
                  onChange({ ...sound, when: type === "marker" ? { type, name: name.join(" ") } : { type: type as "start" | "contacts" } });
                }}>
                  <option value="start">{t("一开始")}</option>
                  {(contacts || sound.when.type === "contacts") && <option value="contacts">{t("每次脚落地")}</option>}
                  {moments.map((name) => <option key={name} value={`marker ${name}`}>{t("到「{name}」时", { name })}</option>)}
                  {sound.when.type === "marker" && !moments.includes(sound.when.name) && <option value={when}>{t("{name}（方案里已经没有）", { name: sound.when.name })}</option>}
                </select>
              </Prop>
              <Prop label={t("延后")}>
                <NumField label={t("延后")} value={sound.delay ?? 0} digits={0} step={1} min={-d.time.last} max={d.time.last} unit={t("帧")} onChange={(v) => {
                  const { delay: _delay, ...rest } = sound, delay = Math.round(v);
                  onChange(delay ? { ...rest, delay } : rest);
                }} />
              </Prop>
              <Prop label={t("音量")}>
                <RangeField label={t("音量 ({percent})", { percent: formatPercent(sound.volume * 100) })} value={sound.volume} min={0} max={1.5} step={0.05} readout={formatPercent(sound.volume * 100)} onChange={(volume) => onChange({ ...sound, volume })} />
              </Prop>
              {(sound.when.type === "contacts" || sound.spread > 0) && (
                <Prop label={t("起伏")}>
                  <RangeField label={t("起伏 ({db} dB)", { db: formatNumber(sound.spread) })} value={sound.spread} min={0} max={SPREAD} step={1} readout={`${formatNumber(sound.spread)} dB`} onChange={(spread) => onChange({ ...sound, spread })} />
                </Prop>
              )}
              {(known.length > 1 || sound.spread > 0) && (
                <button type="button" className="btn btn-quiet has-icon" title={t("同样的声音换一个先后和轻重")} onClick={() => onChange({ ...sound, seed: newSeed() })}><Shuffle className="i" aria-hidden />{t("换一种排法")}</button>
              )}
            </>
          )}
          {ready(sound) && <EventPreview row={row} sound={sound} />}
          {notes.map((note, i) => (
            <div key={i} className="banner warning" role="alert">
              <AlertTriangle className="i" aria-hidden />
              <span className="snd-said">{note.text}</span>
              {NEEDS_FEET.includes(note.code) && d.onOpenTab && <button type="button" className="btn btn-quiet" onClick={() => d.onOpenTab!("motion", note.assetId)}>{t("去补骨架")}</button>}
              <button type="button" className="ibtn cmp" aria-label={t("重试")} title={t("重试")} onClick={() => d.sounds.dealAgain(row.id)}><RotateCcw className="i sm" aria-hidden /></button>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** What is heard because of an actor or an effect. A sound counts once it has words or a sound of the library. */
export function RowSounds({ id, row, moments, contacts = false, hint }: { id: string; row: SceneActor | SceneItem; moments: string[]; contacts?: boolean; hint: string }) {
  const t = useT();
  const d = useDirectorContext();
  const { soundAsked, setSoundAsked } = d;
  const kept = row.sounds ?? [];
  const [drafts, setDrafts] = useState<Record<string, RowSound>>({});
  const [open, setOpen] = useState<string | null>(kept.length === 1 ? kept[0].id : null);
  const list = useRef<HTMLDivElement | null>(null);
  const all = [...kept.map((one) => drafts[one.id] ?? one), ...Object.values(drafts).filter((one) => !kept.some((other) => other.id === one.id))];
  const put = (next: RowSound) => {
    const whole = ready(next);
    setDrafts((old) => (whole ? Object.fromEntries(Object.entries(old).filter(([key]) => key !== next.id)) : { ...old, [next.id]: next }));
    if (whole) d.putSounds(row.id, kept.some((one) => one.id === next.id) ? kept.map((one) => (one.id === next.id ? next : one)) : [...kept, next]);
  };
  const begin = () => {
    const sound: RowSound = { id: `sound-${generateId().slice(0, 10)}`, audioIds: [], when: { type: "start" }, volume: 1, spread: 0, seed: newSeed() };
    setDrafts((old) => ({ ...old, [sound.id]: sound }));
    setOpen(sound.id);
  };
  const answered = useRef<typeof soundAsked>(null), reveal = useRef(false);
  useEffect(() => {
    if (soundAsked?.row !== row.id || answered.current === soundAsked) return;
    answered.current = soundAsked;
    reveal.current = true;
    setSoundAsked(null);
    if (soundAsked.sound === null) begin();
    else setOpen(soundAsked.sound);
  }, [soundAsked, row.id]);
  useEffect(() => {
    const card = reveal.current && list.current?.querySelector(".snd-card.is-open");
    if (!card) return;
    reveal.current = false;
    card.scrollIntoView({ block: "nearest" });
  });
  return (
    <Section id={id} title={t("声音")} count={kept.length || undefined} collapsed={Boolean(d.collapsedSections[id])} onToggle={d.toggleSection}
      actions={<button type="button" className="ibtn cmp" aria-label={t("加一个声音")} title={t("加一个声音")}
        onClick={() => { if (d.collapsedSections[id]) d.toggleSection(id); begin(); }}><Plus className="i" aria-hidden /></button>}>
      <div className="snd-list" ref={list}>
        {!all.length && <p className="note">{hint}</p>}
        {all.map((one) => (
          <SoundCard key={one.id} row={row} sound={one} moments={moments} contacts={contacts} open={open === one.id} onOpen={() => setOpen((cur) => (cur === one.id ? null : one.id))} onChange={put}
            onRemove={() => {
              setDrafts((old) => Object.fromEntries(Object.entries(old).filter(([key]) => key !== one.id)));
              if (kept.some((other) => other.id === one.id)) d.putSounds(row.id, kept.filter((other) => other.id !== one.id));
            }} />
        ))}
        {!all.length && <button type="button" className="btn btn-secondary has-icon block" onClick={begin}><Music className="i" aria-hidden />{t("加一个声音")}</button>}
      </div>
    </Section>
  );
}

/** An open place of the time line: what is wanted there, and what fills it. */
export function CueInspector({ head }: { head: (sub: string) => ReactNode }) {
  const t = useT();
  const d = useDirectorContext();
  const cue = d.selectedCue!, goal = { cue: cue.id };
  const [words, setWords] = useState(cue.request);
  useEffect(() => setWords(cue.request), [cue.id, cue.request]);
  const keep = () => {
    const request = words.trim();
    if (request && request !== cue.request) d.wantAt(cue, request);
  };
  return (
    <>
      {head(t("还缺声音 · F{frame}", { frame: fNum(cue.startFrame) }))}
      <Section id="cue.sound" title={t("想听到什么")} collapsed={Boolean(d.collapsedSections["cue.sound"])} onToggle={d.toggleSection}>
        <div className="snd-body" onBlur={keep}>
          <Wanted goal={goal} words={words} taken={[]} onWords={setWords} before={keep} onPick={(sound) => d.giveSound(goal, sound)} />
        </div>
      </Section>
      <Section id="sfx.time" title={t("时间")} collapsed={Boolean(d.collapsedSections["sfx.time"])} onToggle={d.toggleSection} summary={`F${fNum(cue.startFrame)}`}>
        <Prop label={t("起始帧")}>
          <NumField label={t("起始帧")} value={cue.startFrame} digits={0} step={1} min={0} max={d.time.last} onChange={(v) => d.studio.updateAudioCue(cue.id, { startFrame: d.time.clamp(v) })} />
          <button type="button" className="btn btn-quiet" title={t("对齐播放头")} onClick={() => d.studio.updateAudioCue(cue.id, { startFrame: d.frame })}>{t("对齐 F{frame}", { frame: fNum(d.frame) })}</button>
        </Prop>
      </Section>
    </>
  );
}

/** Which actor or effect a clip belongs to: it then plays at a moment of it and moves along. */
export function ClipOwner() {
  const t = useT();
  const d = useDirectorContext();
  const { studio } = d, clip = d.selectedAudio!;
  const row = clip.by && d.rowOf(clip.by.row);
  if (row) {
    return (
      <>
        <p className="section-note">{t("它来自「{name}」的声音，会跟着它走。单独移动或调节这一条，它就留在你放的地方。", { name: tcName(row.name) })}</p>
        <button type="button" className="btn btn-secondary has-icon block" onClick={() => d.showSound(clip.by!.row, clip.by!.sound)}><Link2 className="i" aria-hidden />{t("看这个声音")}</button>
      </>
    );
  }
  // A sound that is gone from the library could not be dealt any more.
  const known = d.sfxLibrary.some((one) => one.id === clip.audioId), rows = [...studio.actors, ...studio.items];
  if (!rows.length) return <p className="section-note">{t("放在时间轴上，不跟着谁走。")}</p>;
  return (
    <Prop label={t("跟着谁")}>
      <select className="fill" aria-label={t("跟着谁")} value="" disabled={!known} title={d.soundGone(clip.audioId) ? t("不在音效库里") : t("之后移动它的开始时间，声音也一起走")} onChange={(e) => {
        const done = studio.attachAudio(clip.id, e.target.value);
        if (done.ok) d.showSound(e.target.value, (done.data as { sound: string }).sound);
        else d.onError?.(done.error!);
      }}>
        <option value="">{t("自己待在时间轴上")}</option>
        {rows.map((one) => <option key={one.id} value={one.id}>{tcName(one.name)}</option>)}
      </select>
    </Prop>
  );
}
