import { Fragment, useRef, useState, type DragEvent as ReactDragEvent, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { AlertTriangle, AudioWaveform, Bird, ChevronDown, CloudRain, Edit3, FileAudio, Plus, Repeat, Search, Send, Trash2, Upload, X } from "lucide-react";
import { contentIncludes, formatFixed, formatNumber, tcName, useT } from "../i18n";
import { PresetMeter, PresetPrice, presetBlockLabel, presetDescription, presetName, presetStateHint, presetTagLabels } from "../presets";
import { ALL_PROJECTS_ID, projectNameById, useProjects } from "../projects";
import { PlateHead, Prop, Select } from "../shell/Plate";
import { CATEGORIES, categoryLabel, ENTRY_NAME, grouped, shorten, type SfxRecord, type SoundCategory, type SoundPreset, type UnreadableSfx } from "./model";

const GLYPHS = { sfx: AudioWaveform, ambient: CloudRain, voice: Bird };
function Glyph({ category }: { category: SoundCategory }) {
  const Icon = GLYPHS[category];
  return <Icon className="i" aria-hidden="true" />;
}
/** What the names of several takes begin with: they are numbered when they are saved. */
export function common(names: string[]): string {
  let end = 0;
  while (end < names[0].length && names.every((name) => name[end] === names[0][end])) end += 1;
  return names[0].slice(0, end).replace(/[\s#]+$/, "") || names[0];
}
const Length = ({ seconds, loop }: { seconds: number; loop: boolean }) => <span className="meta num">{loop && <Repeat className="i sm" aria-hidden="true" />}{formatFixed(seconds, seconds < 10 ? 2 : 1)} s</span>;

/** Words and a category to look for; what of `items` is shown. */
function useFilter<T extends { category: SoundCategory }>(items: T[], matches: (item: T, words: string) => boolean) {
  const t = useT();
  const [words, setWords] = useState("");
  const [category, setCategory] = useState<SoundCategory | null>(null);
  const found = items.filter((item) => !words.trim() || matches(item, words.trim()));
  const tools = (
    <div className="drawer-tools">
      <label className="input">
        <Search className="i sm" aria-hidden="true" />
        <input type="text" placeholder={t("搜索声音")} aria-label={t("搜索声音")} value={words} onChange={(e) => setWords(e.target.value)} />
        {words && <button type="button" className="ibtn cmp" aria-label={t("清空搜索")} title={t("清空搜索")} onClick={() => setWords("")}><X className="i sm" /></button>}
      </label>
      <div className="chips" role="radiogroup" aria-label={t("声音的种类")}>
        {[null, ...CATEGORIES].map((one) => (
          <button key={one ?? "all"} type="button" role="radio" aria-checked={category === one} className={"chip" + (category === one ? " is-active" : "")} onClick={() => setCategory(one)}>
            {one ? categoryLabel(one) : t("全部")} <span className="n">{formatNumber(one ? found.filter((item) => item.category === one).length : found.length)}</span>
          </button>
        ))}
      </div>
    </div>
  );
  return { tools, shown: category ? found.filter((item) => item.category === category) : found };
}

/** Finished sounds: a click opens one and plays it, + lays it into the sound on the desk as a layer. */
export function PresetsDrawer({ presets, error, skipped, current, fetching, canAdd, onOpen, onAdd, onClose }: {
  presets: SoundPreset[];
  error: string | null;
  /** Says that some of them cannot be read, or null. */
  skipped: string | null;
  current: string | null;
  fetching: { id: string; fraction: number } | null;
  canAdd: boolean;
  onOpen: (preset: SoundPreset) => void;
  onAdd: (preset: SoundPreset) => void;
  onClose: () => void;
}) {
  const t = useT();
  const { tools, shown } = useFilter(presets, (preset, words) => contentIncludes(presetName(preset), words) || presetTagLabels(preset).some((tag) => contentIncludes(tag, words)));
  const groups: [string, SoundPreset[]][] = [[t("内置"), shown.filter((one) => one.bundled)], [t("云端"), shown.filter((one) => !one.bundled)]];
  return (
    <>
      <PlateHead title={t("现成声音")} count={formatNumber(presets.length)} onClose={onClose} closeLabel={t("收起左侧面板")} />
      {tools}
      <div className="drawer-body">
        <div className="list">
          {groups.map(([label, list]) => list.length > 0 && (
            <Fragment key={label}>
              {groups.every(([, one]) => one.length > 0) && <div className="sfx-group-head">{label} <span className="num">{formatNumber(list.length)}</span></div>}
              {list.map((preset) => (
                <div key={preset.id} className={"row sfx-lib-row" + (current === preset.id ? " is-selected" : "")} title={[presetDescription(preset), presetStateHint(preset)].filter(Boolean).join("\n")}>
                  <button type="button" className="row-main" aria-current={current === preset.id || undefined} onClick={() => onOpen(preset)}>
                    <Glyph category={preset.category} />
                    <span className="name">{presetName(preset)}</span>
                    {fetching?.id === preset.id ? <PresetMeter fraction={fetching.fraction} />
                      : preset.state === "locked" && preset.access === "credits" ? <span className="meta"><PresetPrice price={preset.price} /></span>
                        : presetBlockLabel(preset) ? <span className="meta">{presetBlockLabel(preset)}</span> : <Length seconds={preset.seconds} loop={preset.loop} />}
                  </button>
                  {canAdd && preset.bundled && (
                    <span className="trail">
                      <button type="button" className="ibtn cmp" title={t("加进当前声音，作为一层")} aria-label={t("把「{name}」加进当前声音", { name: presetName(preset) })} onClick={() => onAdd(preset)}><Plus className="i sm" /></button>
                    </span>
                  )}
                </div>
              ))}
            </Fragment>
          ))}
          {shown.length === 0 && !error && <p className="drawer-note sfx-none">{t("没有找到这样的声音。可以在下面写出来，让 AI 来做。")}</p>}
        </div>
        {error && <p className="drawer-note is-bad" role="alert">{t("云端的声音没有读出来：{reason}", { reason: error })}</p>}
        {skipped && <p className="drawer-note" role="status">{skipped}</p>}
      </div>
    </>
  );
}

/** The person's own sounds. Takes of one sound are one row that opens. */
export function LibraryDrawer({ items, unreadable, error, current, canAdd, onOpen, onAdd, onRename, onSend, onDelete, onMenu, onDrag, onDragEnd, onImport, onClose }: {
  items: SfxRecord[];
  unreadable: UnreadableSfx[];
  /** Why the library could not be read. */
  error: string;
  current: string | null;
  canAdd: boolean;
  onOpen: (item: SfxRecord) => void;
  onAdd: (item: SfxRecord) => void;
  onRename: (item: SfxRecord) => void;
  onSend: (item: SfxRecord) => void;
  onDelete: (items: { id: string; name: string }[]) => void;
  onMenu: (e: ReactMouseEvent, item: SfxRecord, takes: SfxRecord[]) => void;
  onDrag: (e: ReactDragEvent, item: SfxRecord) => void;
  onDragEnd: () => void;
  onImport: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const showProject = useProjects().selectedProjectId === ALL_PROJECTS_ID;
  /** Groups a person has opened or closed; the one with the open sound is open by itself. */
  const [opened, setOpened] = useState<Record<string, boolean>>({});
  const { tools, shown } = useFilter(items, (item, words) => contentIncludes(item.name, words) || contentIncludes(tcName(item.name), words) || contentIncludes(item.prompt, words));
  const row = (item: SfxRecord, takes: SfxRecord[], inner = false) => (
    <div key={item.id} className={"row sfx-lib-row" + (current === item.id ? " is-selected" : "") + (inner ? " is-take" : "")} draggable onDragStart={(e) => onDrag(e, item)} onDragEnd={onDragEnd} onContextMenu={(e) => onMenu(e, item, takes)}
      title={t("{name} · 拖到场景里使用", { name: tcName(item.name) })}>
      <button type="button" className="row-main" aria-current={current === item.id || undefined} onClick={() => onOpen(item)}>
        <Glyph category={item.category} />
        <span className="name">{tcName(item.name)}</span>
        {showProject && item.projectId && !inner && <span className="proj-row-badge" title={projectNameById(item.projectId)}>{projectNameById(item.projectId)}</span>}
        <Length seconds={item.durationSec} loop={item.loop} />
      </button>
      <span className="trail">
        {canAdd && <button type="button" className="ibtn cmp" title={t("加进当前声音，作为一层")} aria-label={t("把「{name}」加进当前声音", { name: tcName(item.name) })} onClick={() => onAdd(item)}><Plus className="i sm" /></button>}
        <button type="button" className="ibtn cmp" title={t("重命名")} aria-label={t("重命名「{name}」", { name: tcName(item.name) })} onClick={() => onRename(item)}><Edit3 className="i sm" /></button>
        <button type="button" className="ibtn cmp" title={t("发送到场景")} aria-label={t("把「{name}」发送到场景", { name: tcName(item.name) })} onClick={() => onSend(item)}><Send className="i sm" /></button>
        <button type="button" className="ibtn cmp is-danger" title={t("删除")} aria-label={t("删除「{name}」", { name: tcName(item.name) })} onClick={() => onDelete([item])}><Trash2 className="i sm" /></button>
      </span>
    </div>
  );
  return (
    <>
      <PlateHead title={t("我的音效")} count={formatNumber(items.length)} onClose={onClose} closeLabel={t("收起左侧面板")} />
      {items.length > 0 && tools}
      <div className="drawer-body">
        {error && <p className="drawer-note is-bad" role="alert">{t("我的音效没有读出来：{reason}", { reason: error })}</p>}
        {items.length === 0 && !error ? (
          <div className="empty sfx-drawer-empty">
            <div className="glyph"><FileAudio className="i" /></div>
            <div className="b">{t("还没有自己的声音。存下的、导入的和 AI 做的都会放在这里。")}</div>
            <button type="button" className="btn btn-secondary" onClick={onImport}>{t("导入录音")}</button>
          </div>
        ) : (
          <div className="list">
            {grouped(shown).map((takes) => {
              if (takes.length === 1) return row(takes[0], takes);
              const key = takes[0].group, isOpen = opened[key] ?? takes.some((item) => item.id === current);
              return (
                <div key={key} className="sfx-takes-row">
                  <button type="button" className="row sfx-takes-head" aria-expanded={isOpen} onClick={() => setOpened({ ...opened, [key]: !isOpen })} onContextMenu={(e) => onMenu(e, takes[0], takes)}>
                    <ChevronDown className={"i disc" + (isOpen ? "" : " is-closed")} aria-hidden="true" />
                    <span className="name">{common(takes.map((item) => tcName(item.name)))}</span>
                    <span className="meta">{t("{n} 条变体", { n: takes.length })}</span>
                  </button>
                  {isOpen && takes.map((item) => row(item, takes, true))}
                </div>
              );
            })}
            {shown.length === 0 && items.length > 0 && <p className="drawer-note sfx-none">{t("没有找到这样的声音。")}</p>}
          </div>
        )}
      </div>
      {unreadable.length > 0 && (
        <div className="sfx-unreadable" role="status">
          <p className="drawer-note">{t("以下声音的记录读不出来，没有列在上面：")}</p>
          {unreadable.map((item) => (
            <div key={item.id} className="drawer-row" title={item.detail}>
              <AlertTriangle className="i sm" />
              <span className="name">{item.name}</span>
              <button type="button" className="ibtn cmp is-danger" title={t("删除")} aria-label={t("删除「{name}」", { name: item.name })} onClick={() => onDelete([item])}><Trash2 className="i sm" /></button>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

export function CategorySelect({ value, onChange, disabled }: { value: SoundCategory | null; onChange: (value: SoundCategory) => void; disabled?: boolean }) {
  const t = useT();
  return (
    <Select className="fill" label={t("声音的种类")} disabled={disabled} value={value ?? ""} onChange={(next) => next && onChange(next as SoundCategory)}
      options={[...(value ? [] : [{ value: "", label: t("请选择") }]), ...CATEGORIES.map((one) => ({ value: one, label: categoryLabel(one) }))]} />
  );
}

export interface Imported { file: File; name: string; category: SoundCategory }
/** Brings a recording in, of any format the daemon reads. It lands in the library and opens as a layer that plays it. */
export function ImportDrawer({ busy, status, onImport, onClose }: { busy: boolean; status: ReactNode; onImport: (what: Imported) => Promise<boolean>; onClose: () => void }) {
  const t = useT();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [category, setCategory] = useState<SoundCategory | null>(null);
  const [over, setOver] = useState(false);
  const take = (next: File) => {
    setFile(next);
    setName(shorten(next.name.replace(/\.[^.]+$/, ""), ENTRY_NAME));
  };
  return (
    <>
      <PlateHead title={t("导入录音")} onClose={onClose} closeLabel={t("收起左侧面板")} />
      <div className="drawer-body">
        <div className={"sfx-drop" + (over ? " is-over" : "")}
          onDragOver={(e) => { if (e.dataTransfer.types.includes("Files")) { e.preventDefault(); setOver(true); } }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            const dropped = e.dataTransfer.files?.[0];
            setOver(false);
            if (!dropped) return;
            e.preventDefault();
            take(dropped);
          }}>
          <div className="glyph"><Upload className="i" /></div>
          <div className="t">{file ? file.name : t("把音频文件拖到这里")}</div>
          <div className="b">{t("常见的音频格式都可以。导入后能裁剪、变调、加层和混响。")}</div>
          <button type="button" className="btn btn-secondary has-icon" disabled={busy} onClick={() => input.current?.click()}><FileAudio className="i" />{file ? t("换一个文件") : t("选择文件")}</button>
          <input ref={input} type="file" aria-label={t("音频文件")} accept="audio/*" hidden onChange={(e) => {
            const chosen = e.target.files?.[0];
            e.target.value = "";
            if (chosen) take(chosen);
          }} />
        </div>
        {file && (
          <div className="sfx-import">
            <Prop label={t("名称")}><label className="input fill"><input type="text" aria-label={t("名称")} maxLength={ENTRY_NAME} value={name} disabled={busy} onChange={(e) => setName(e.target.value)} /></label></Prop>
            <Prop label={t("种类")}><CategorySelect value={category} disabled={busy} onChange={setCategory} /></Prop>
            <button type="button" className="btn btn-primary" disabled={busy || !name.trim() || !category} title={category ? undefined : t("先选声音的种类")}
              onClick={() => void onImport({ file, name: name.trim(), category: category! }).then((done) => { if (done) { setFile(null); setCategory(null); } })}>{t("导入")}</button>
          </div>
        )}
        {status}
      </div>
    </>
  );
}
