import { useCallback, useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent } from "react";
import { AlertTriangle, Copy, Download, Edit3, FileAudio, FolderOpen, Headphones, Import, Library, Music, Play, Plus, RotateCcw, Send, Square, Trash2, Undo2, Volume2 } from "lucide-react";
import { apiBytes, apiJson, post } from "./coreApi";
import { openContextMenu, type ContextMenuEntry } from "./ContextMenu";
import { formatFixed, formatNumber, tcName, useT } from "./i18n";
import { fetchPreset, openPlansDialog, presetErrorText, presetName, promptAccountLogin, unlockPreset, usePresetList } from "./presets";
import { buildMoveToProjectEntry } from "./projectMenu";
import { projectDraftKey, reportOpenItemProject } from "./projects";
import Rail, { type RailEntry } from "./shell/Rail";
import { useSections } from "./shell/Plate";
import { StatusSlot } from "./shell/StatusLine";
import { useWorkshopLayout } from "./shell/useWorkshopLayout";
import { clearActiveStudioDrag, dispatchSendAssetToScene, startStudioDrag } from "./studioDragBridge";
import { workflowWithoutForm } from "./workflow/definitions";
import { useMark } from "./workflow/Marks";
import { startStudioRun } from "./workflow/start";
import type { WorkflowRunDetail } from "./workflow/types";
import WorkflowLayer from "./workflow/WorkflowLayer";
import { runNotice, WorkshopComposer } from "./WorkshopComposer";
import { PLAIN, plainLayer, soundField, soundOption } from "./sfx/labels";
import LayerDesk from "./sfx/LayerDesk";
import type { Recording } from "./sfx/LayerForm";
import {
  clipPayload, fileRoute, freeName, grouped, saveFile,
  type ClipSource, type Clips, type SfxRecord, type SoundCategory, type SoundDesign, type SoundFormat, type SoundIssue, type SoundLayer, type SoundPreset, type UnreadableSfx,
} from "./sfx/model";
import { DeleteDialog, DeliverDialog, RenameDialog, SaveDialog } from "./sfx/SfxDialogs";
import { ImportDrawer, LibraryDrawer, PresetsDrawer, type Imported } from "./sfx/SfxDrawers";
import SfxInspector from "./sfx/SfxInspector";
import SfxStage, { SfxEmpty, type StageMark } from "./sfx/SfxStage";
import { useSfxPlayer, type Playable } from "./sfx/useSfxPlayer";
import { saveBody, useSound } from "./sfx/useSound";
import "./sfx/sfx.css";

type DrawerId = "presets" | "library" | "import";
type Shown = { kind: "save"; why?: string; then?: (saved: SfxRecord) => void } | { kind: "rename"; item: SfxRecord } | { kind: "delete"; items: { id: string; name: string }[] } | { kind: "deliver"; id: string };
/** What the daemon gives to go on from an entry of the library. */
interface Opened { prompt: string; title: string; category: SoundCategory; design: SoundDesign; clips: Clips; seed: number; take: number }

const DRAWER_KEY = "asset-studio.sfx.drawer";
const DESK_KEY = "asset-studio.sfx.desk-collapsed";
const AUTOPLAY_KEY = "asset-studio.sfx.autoplay";
const DESK_H = 228; // px; more layers get more, up to
const DESK_MOST = 320;
const PICKS = 4; // takes the workflow makes to choose from

const readPref = (key: string) => { try { return localStorage.getItem(key); } catch { return null; } };
const writePref = (key: string, value: string) => { try { localStorage.setItem(key, value); } catch { /* private mode */ } };
const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));
const typing = (target: EventTarget | null) => target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));

/* ============================================================================
   SFX workshop · Darkroom (docs/design/darkroom/SPEC.md §3): rail and drawer for where sounds come from (finished
   ones, my own, a recording), the sound on the stage, what it is made of as lanes on the desk, its numbers in the
   inspector. Every change is rendered and heard at once; only saving stores something. Primary action: 存为我的音效.
   ============================================================================ */
export default function SfxStudio({ onNotice, onError }: { onNotice?: (message: string) => void; onError?: (message: string) => void }) {
  const t = useT();
  const desk = useSound();
  const { sound } = desk;
  const [format, setFormat] = useState<SoundFormat | null>(null);
  const [formatError, setFormatError] = useState("");
  const [library, setLibrary] = useState<SfxRecord[]>([]);
  const [unreadable, setUnreadable] = useState<UnreadableSfx[]>([]);
  const [libraryError, setLibraryError] = useState("");
  const { presets, error: presetError, skipped: presetsSkipped, reload: reloadPresets } = usePresetList<SoundPreset>("/production/presets?family=sfx", "/production/presets?family=sfx&bundledOnly=1");
  const [fetching, setFetching] = useState<{ id: string; fraction: number } | null>(null);
  const [drawer, setDrawerState] = useState<DrawerId | null>(() => {
    const saved = readPref(DRAWER_KEY);
    return saved === "none" ? null : saved === "library" || saved === "import" ? saved : "presets";
  });
  const setDrawer = useCallback((next: DrawerId | null) => {
    setDrawerState(next);
    writePref(DRAWER_KEY, next ?? "none");
  }, []);
  /** The layer the person picked. Without one the inspector shows the first. */
  const [picked, setSelected] = useState<number | null>(null);
  const [chosen, setChosen] = useState<number[]>([sound?.take ?? 0]);
  const [loop, setLoop] = useState(sound?.design.loop ?? false);
  const [autoplay, setAutoplay] = useState(() => readPref(AUTOPLAY_KEY) !== "0");
  const [dialog, setDialog] = useState<Shown | null>(null);
  const [importing, setImporting] = useState<{ busy: boolean; text: string; bad?: boolean } | null>(null);
  const [prompt, setPrompt] = useState("");
  const [comparing, setComparing] = useState(false);
  const player = useSfxPlayer({ loop, onError });
  const { play, stop, load, playing, envelopes } = player;

  /* ---------- what there is ---------- */
  const readFormat = useCallback(async () => {
    try {
      const got = await apiJson<SoundFormat>("/production/sfx/format");
      setFormat(got);
      setFormatError("");
      return got;
    } catch (e) {
      setFormatError(messageOf(e));
      return null;
    }
  }, []);
  const readLibrary = useCallback(async () => {
    try {
      const got = await apiJson<{ items: SfxRecord[]; unreadable: UnreadableSfx[] }>("/production/sfx/library");
      setLibrary(got.items);
      setUnreadable(got.unreadable);
      setLibraryError("");
      return got.items;
    } catch (e) {
      setLibraryError(messageOf(e));
      return null;
    }
  }, []);
  useEffect(() => {
    void readFormat();
    void readLibrary();
    const again = () => void readLibrary();
    // Another window may have saved or deleted something meanwhile.
    const events = ["studio-audio-changed", "studio-project-changed", "studio-project-items-changed", "focus"];
    events.forEach((name) => window.addEventListener(name, again));
    return () => events.forEach((name) => window.removeEventListener(name, again));
  }, [readFormat, readLibrary]);
  const entry = library.find((item) => item.id === sound?.entry) ?? null;
  const mark = useMark(projectDraftKey("asset-studio.mark.sfx"), entry?.id);
  useEffect(() => reportOpenItemProject(entry?.projectId ?? null), [entry?.projectId]);

  const [themeRev, setThemeRev] = useState(0);
  useEffect(() => {
    const seen = new MutationObserver(() => setThemeRev((n) => n + 1));
    seen.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => seen.disconnect();
  }, []);

  /* ---------- hearing ---------- */
  const stored: Playable | null = desk.entry && desk.whole ? { key: `file:${desk.entry}`, route: fileRoute(desk.entry) } : null;
  const audible: Playable | null = stored ?? (desk.made && desk.active.length ? { key: desk.made.key, data: desk.made.audio } : null);
  const before: Playable | null = !desk.changed ? null : sound?.entry ? { key: `file:${sound.entry}`, route: fileRoute(sound.entry) }
    : desk.before ? { key: `before:${desk.before.key}`, data: desk.before.audio } : null;
  const shown = comparing && before ? before : audible;
  const latest = useRef({ shown, playing });
  latest.current = { shown, playing };
  /** The next sound that comes back is played. */
  const playNext = useRef(false);
  const hearNext = () => { playNext.current = autoplay; };

  const shownKey = shown?.key;
  useEffect(() => {
    const what = latest.current.shown;
    if (!what) return;
    if (playNext.current && !desk.stale) {
      playNext.current = false;
      // A loop that runs goes on from where it is.
      void play(what, latest.current.playing && loop ? player.playback.get().progress * (sound?.design.seconds ?? 0) : 0);
    } else {
      load(what).catch((e) => onError?.(t("播放不了这个声音：{reason}", { reason: messageOf(e) })));
    }
    // Only another sound to hear counts.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownKey, desk.stale]);
  useEffect(() => { if (!desk.changed) setComparing(false); }, [desk.changed]);

  const toggle = useCallback(() => {
    const now = latest.current;
    if (now.playing) stop();
    else if (now.shown) void play(now.shown);
  }, [play, stop]);
  const undo = desk.undo && (() => { hearNext(); desk.undo!(); });
  const redo = desk.redo && (() => { hearNext(); desk.redo!(); });
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || dialog || typing(e.target)) return;
      if (e.code === "Space" && (e.target as HTMLElement | null)?.tagName !== "BUTTON") {
        e.preventDefault();
        toggle();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        const step = e.shiftKey ? redo : undo;
        if (!step) return;
        e.preventDefault();
        step();
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  /* ---------- opening ---------- */
  const leaves = () => !desk.changed || window.confirm(t("「{name}」的修改还没有存，打开别的声音会丢掉它们。继续吗？", { name: tcName(sound!.name) }));
  const began = (design: SoundDesign, take: number) => {
    setSelected(null);
    setChosen([take]);
    setLoop(design.loop);
    setComparing(false);
  };
  // What was asked for last is what opens, in whatever order the answers come.
  const asked = useRef(0);
  const openEntry = async (item: SfxRecord, quiet = false) => {
    if (!quiet && item.id === sound?.entry) mark.set(item.id);
    if (item.id === desk.entry) return quiet ? undefined : void play({ key: `file:${item.id}`, route: fileRoute(item.id) });
    if (!leaves()) return;
    const mine = ++asked.current;
    try {
      const got = await apiJson<Opened>(`/production/sfx/${encodeURIComponent(item.id)}/design`);
      if (mine !== asked.current) return;
      playNext.current = !quiet;
      if (!quiet) mark.set(item.id);
      began(got.design, got.take);
      desk.open({ name: got.title, category: got.category, prompt: got.prompt, design: got.design, clips: got.clips, seed: got.seed, take: got.take, entry: item.id, preset: null });
      // The file is there already: nobody waits for it to be rendered again.
      if (!quiet) {
        playNext.current = false;
        void play({ key: `file:${item.id}`, route: fileRoute(item.id) });
      }
    } catch (e) {
      onError?.(t("打不开「{name}」：{reason}", { name: tcName(item.name), reason: messageOf(e) }));
      void readLibrary();
    }
  };
  const openPreset = async (preset: SoundPreset) => {
    if (preset.id === sound?.preset && !desk.changed) return toggle();
    if (fetching || !leaves()) return;
    const mine = ++asked.current;
    try {
      if (preset.state === "login") return promptAccountLogin();
      if (preset.state === "locked") {
        if (preset.access !== "credits") return openPlansDialog();
        if (await unlockPreset(preset)) reloadPresets();
        return;
      }
      let known = format;
      if (preset.state === "download" && preset.assetId) {
        setFetching({ id: preset.id, fraction: 0 });
        await fetchPreset(preset.assetId, (fraction) => setFetching({ id: preset.id, fraction }));
        reloadPresets();
        known = await readFormat();
      }
      const made = known?.presets.find((one) => one.assetId === preset.assetId);
      if (!made) throw new Error(formatError || t("没有读到这个声音的内容"));
      if (mine !== asked.current) return;
      stop();
      playNext.current = true;
      began(made.design, 0);
      desk.open({ name: presetName(preset), category: made.category, prompt: "", design: made.design, clips: {}, seed: 0, take: 0, entry: null, preset: preset.id });
    } catch (e) {
      onError?.(t("打不开「{name}」：{reason}", { name: presetName(preset), reason: presetErrorText(e) }));
    } finally {
      setFetching(null);
    }
  };
  // The newest sound of one's own is there when nothing was open or asked for before; it is not played.
  const greeted = useRef(false);
  useEffect(() => {
    if (greeted.current || !library.length) return;
    greeted.current = true;
    if (!sound && !asked.current) void openEntry(library[0], true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [library]);

  /* ---------- changing ---------- */
  const design = sound?.design ?? null;
  // What is undone may have been the layer that was selected.
  const selected = Math.min(picked ?? 0, (design?.layers.length ?? 1) - 1);
  const pickedLayer = picked === null ? undefined : design?.layers[selected];
  const pickLayer = (index: number) => {
    setSelected(index);
    if (entry) mark.set(entry.id);
  };
  const change = (next: SoundDesign, clips?: Clips) => {
    hearNext();
    setComparing(false);
    desk.edit(next, clips);
  };
  /** A recording that a layer plays from now on becomes one of the design's. */
  const withClip = (layer: SoundLayer): Clips | undefined => {
    const name = layer.source.clip;
    if (!name || name in sound!.clips) return undefined;
    const source: ClipSource = library.some((item) => item.id === name) ? { audioId: name } : { presetId: name };
    return { ...sound!.clips, [name]: source };
  };
  const putLayer = (index: number, layer: SoundLayer) => change({ ...design!, layers: design!.layers.map((old, i) => (i === index ? layer : old)) }, withClip(layer));
  const addLayer = (layer: SoundLayer, after = design!.layers.length - 1) => {
    const named = { ...layer, name: freeName(layer.name, design!.layers.map((one) => one.name)) };
    pickLayer(after + 1);
    sections.set("layer", false);
    change({ ...design!, layers: [...design!.layers.slice(0, after + 1), named, ...design!.layers.slice(after + 1)] }, withClip(named));
  };
  const addRecording = (id: string, name: string, seconds: number) => {
    const length = Number(Math.min(seconds, design!.seconds).toFixed(3));
    addLayer({ name, seconds: length, gain: 0, width: 1, source: { type: "clip", clip: id, from: 0, to: length } });
  };
  const dropLayer = (index: number) => {
    setSelected(null);
    change({ ...design!, layers: design!.layers.filter((_, i) => i !== index) });
  };
  const canAdd = !!design;
  const clips = sound?.clips;
  const recordings = useMemo<Recording[]>(() => {
    const own = Object.entries(clips ?? {}).flatMap(([name, source]): Recording[] => {
      if ("presetId" in source) return [];
      // A copy that was kept with the sound still has the name it came in under, the id of its entry.
      const item = library.find((one) => one.id === ("audioId" in source ? source.audioId : name));
      return [{ value: name, label: item ? tcName(item.name) : t("随声音保存的录音"), seconds: item?.durationSec }];
    });
    const used = new Set(Object.entries(clips ?? {}).map(([name, source]) => ("audioId" in source ? source.audioId : name)));
    return [
      ...own,
      ...library.filter((item) => !used.has(item.id)).map((item) => ({ value: item.id, label: tcName(item.name), seconds: item.durationSec })),
      ...presets.filter((one) => one.bundled).map((one) => ({ value: one.id, label: presetName(one), seconds: one.seconds })),
    ];
  }, [clips, library, presets, t]);

  /* ---------- keeping ---------- */
  const save = async (name: string, category: SoundCategory, then?: (saved: SfxRecord) => void) => {
    const { audio, clips } = await apiJson<{ audio: SfxRecord[]; clips: Clips }>("/production/sfx/save", saveBody(sound!, name, category, chosen));
    const first = audio[0];
    desk.stored(first.id, name, category, chosen[0], clips);
    mark.set(first.id);
    setChosen([chosen[0]]);
    setDialog(null);
    await readLibrary();
    window.dispatchEvent(new Event("studio-audio-changed"));
    onNotice?.(audio.length > 1 ? t("已存下 {n} 条变体", { n: audio.length }) : t("已存为「{name}」", { name: tcName(first.name) }));
    then?.(first);
  };
  /** Does something with the open sound as an entry of the library; one that is none yet is saved first. */
  const asEntry = (why: string, then: (item: SfxRecord) => void) => {
    const item = library.find((one) => one.id === desk.entry);
    if (item) then(item);
    else if (sound) setDialog({ kind: "save", why, then });
  };
  const sendToScene = (item: SfxRecord) => dispatchSendAssetToScene(clipPayload(item), true);
  const sendCurrent = () => asEntry(t("先存下来，再放进场景。"), sendToScene);
  const deliverCurrent = () => asEntry(t("先存下来，再导出。"), (item) => setDialog({ kind: "deliver", id: item.id }));
  const rename = async (item: SfxRecord, name: string) => {
    const { audio } = await apiJson<{ audio: SfxRecord }>(`/production/sfx/${encodeURIComponent(item.id)}/rename`, post({ name }));
    if (sound?.entry === item.id) desk.named(audio.name);
    setDialog(null);
    window.dispatchEvent(new Event("studio-audio-changed"));
  };
  const remove = async (items: { id: string; name: string }[]) => {
    let left = items;
    try {
      for (const item of items) {
        await apiJson(`/production/sfx/${encodeURIComponent(item.id)}`, { method: "DELETE" }).catch((e: Error & { status?: number }) => {
          if (e.status !== 404) throw e; // 404: another window was quicker, it is gone as was asked for
        });
        left = left.slice(1);
        if (sound?.entry === item.id) {
          stop();
          desk.close();
        }
      }
    } finally {
      // Whatever stopped it, the dialog goes on with those that are still there.
      setDialog(left.length ? { kind: "delete", items: left } : null);
      window.dispatchEvent(new Event("studio-audio-changed"));
    }
    onNotice?.(items.length > 1 ? t("已删除 {n} 条声音", { n: items.length }) : t("已删除「{name}」", { name: tcName(items[0].name) }));
  };
  const download = async (item: SfxRecord) => {
    try {
      saveFile(await apiBytes(fileRoute(item.id)), "audio/wav", `${tcName(item.name)}.wav`);
    } catch (e) {
      onError?.(t("下载失败：{reason}", { reason: messageOf(e) }));
    }
  };
  const importFile = async ({ file, name, category }: Imported) => {
    setImporting({ busy: true, text: t("正在导入 {name}…", { name: file.name }) });
    try {
      const { audio } = await apiJson<{ audio: SfxRecord }>(`/production/sfx/import?${new URLSearchParams({ name, category })}`,
        { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
      window.dispatchEvent(new Event("studio-audio-changed"));
      setImporting({ busy: false, text: t("「{name}」已放进我的音效", { name: audio.name }) });
      void openEntry(audio);
      return true;
    } catch (e) {
      setImporting({ busy: false, text: messageOf(e), bad: true });
      return false;
    }
  };

  /* ---------- the workflow ---------- */
  const foreign = Object.values(desk.request()?.clips ?? {}).some((source) => !("presetId" in source));
  const pickRun = async () => {
    try {
      const workflow = await workflowWithoutForm("sfx");
      // Asked for to choose from, so it stops for that even where the approval settings let a run go on by itself.
      await startStudioRun(workflow, { prompt: sound!.prompt || sound!.name, name: sound!.name, category: sound!.category, design: sound!.design, takes: PICKS, seed: sound!.seed },
        undefined, true, { mode: "key" });
    } catch (e) {
      onError?.(messageOf(e));
    }
  };
  const finished = async (run: WorkflowRunDetail) => {
    const made = (await readLibrary())?.find((item) => item.id === run.assetId);
    // What is being worked on stays; the new sound waits in the library.
    if (made && !desk.changed) void openEntry(made);
    else if (made) setDrawer("library");
    onNotice?.(runNotice(run, t("音效已做好")));
  };

  /* ---------- menus ---------- */
  const entryMenu = (e: ReactMouseEvent, item: SfxRecord, takes: SfxRecord[]) => {
    const move = buildMoveToProjectEntry("audio", takes.map((one) => one.id), item.projectId, {
      onMoved: (project, n) => { void readLibrary(); onNotice?.(t("已将 {n} 项移动到「{project}」", { n, project })); }, onError,
    });
    openContextMenu(e, [
      { type: "header", label: tcName(item.name) },
      { label: t("打开并播放"), icon: <Play size={12} />, onClick: () => void openEntry(item) },
      { label: t("发送到场景"), icon: <Send size={12} />, onClick: () => sendToScene(item) },
      { label: t("放进场景，留在这里"), icon: <Plus size={12} />, onClick: () => dispatchSendAssetToScene(clipPayload(item), false) },
      { label: t("导出与发送"), icon: <FolderOpen size={12} />, onClick: () => setDialog({ kind: "deliver", id: item.id }) },
      { label: t("下载 WAV"), icon: <Download size={12} />, onClick: () => void download(item) },
      { label: t("重命名"), icon: <Edit3 size={12} />, onClick: () => setDialog({ kind: "rename", item }) },
      ...(move ? [{ type: "divider" as const }, move] : []),
      { type: "divider" },
      { label: t("删除"), icon: <Trash2 size={12} />, danger: true, onClick: () => setDialog({ kind: "delete", items: [item] }) },
      ...(takes.length > 1 ? [{ label: t("删除全部 {n} 条变体", { n: takes.length }), icon: <Trash2 size={12} />, danger: true, onClick: () => setDialog({ kind: "delete", items: takes }) }] : []),
    ]);
  };
  const addMenu = (e: ReactMouseEvent) => openContextMenu(e, [
    { type: "header", label: t("加一层") },
    ...PLAIN.map((source): ContextMenuEntry => ({ label: soundOption(source), icon: <Plus size={12} />, onClick: () => addLayer(plainLayer(source, format!, soundOption(source), design!.loop)) })),
    { type: "divider" },
    { label: t("从现成声音里选…"), icon: <Library size={12} />, onClick: () => setDrawer("presets") },
    { label: t("从我的音效里选…"), icon: <Music size={12} />, onClick: () => setDrawer("library") },
  ]);
  const mute = (name: string) => { hearNext(); desk.mute(name); };
  const alone = (name: string) => { hearNext(); desk.alone(name); };
  const laneMenu = (e: ReactMouseEvent, index: number) => {
    const layer = design!.layers[index];
    pickLayer(index);
    openContextMenu(e, [
      { type: "header", label: layer.name },
      { label: t("静音"), icon: <Volume2 size={12} />, checked: desk.muted.includes(layer.name), onClick: () => mute(layer.name) },
      { label: t("只听这一层"), icon: <Headphones size={12} />, checked: desk.solo.includes(layer.name), onClick: () => alone(layer.name) },
      ...(desk.whole ? [] : [{ label: t("全部打开"), icon: <Volume2 size={12} />, onClick: () => { hearNext(); desk.unmute(); } }]),
      { type: "divider" },
      { label: t("从头开始"), icon: <RotateCcw size={12} />, disabled: !layer.start, onClick: () => putLayer(index, { ...layer, start: 0 }) },
      { label: t("复制这一层"), icon: <Copy size={12} />, disabled: !canAdd, onClick: () => addLayer(structuredClone(layer), index) },
      { label: t("删除这一层"), icon: <Trash2 size={12} />, danger: true, disabled: design!.layers.length < 2, onClick: () => dropLayer(index) },
    ]);
  };
  const waveMenu = (e: ReactMouseEvent, from: number) => openContextMenu(e, [
    { type: "header", label: `${formatFixed(from, 2)} s` },
    { label: t("从这里播放"), icon: <Play size={12} />, onClick: () => shown && void play(shown, from) },
    ...(playing ? [{ label: t("停止"), icon: <Square size={12} />, onClick: stop }] : []),
    { type: "divider" },
    { label: t("发送到场景"), icon: <Send size={12} />, onClick: sendCurrent },
    { label: t("导出与发送"), icon: <FolderOpen size={12} />, onClick: deliverCurrent },
  ]);

  /* ---------- layout (SPEC §3, §7) ---------- */
  const layout = useWorkshopLayout({ drawerOpen: !!drawer, closeDrawer: () => setDrawer(null) });
  const sections = useSections("sfx", { sound: true, source: true });
  const [deskClosed, setDeskClosed] = useState(() => readPref(DESK_KEY) === "1");
  const deskH = Math.max(DESK_H, Math.min(DESK_MOST, layout.size.h - 460, 62 + 36 * (design?.layers.length ?? 0)));
  const collapsed = deskClosed || !sound || layout.size.h - DESK_H - 12 < 400;
  const columns = [`${layout.railW}px`, drawer ? "var(--drawer-w)" : null, "minmax(0, 1fr)", layout.inspStrip ? "44px" : "var(--insp-w)"].filter(Boolean);
  const areas = ["stage", "composer", "desk"].map((row) => `"rail ${drawer ? "drawer " : ""}${row} insp"`).join(" ");
  const railItem = (id: DrawerId, icon: RailEntry["icon"], label: string, tip: string, separated = false): RailEntry =>
    ({ id, icon, label, tip, separated, drawer: true, active: drawer === id, onClick: () => setDrawer(drawer === id ? null : id) });
  const rail = [
    railItem("presets", <Library className="i" />, t("现成声音"), t("点一下就能听，也能改成自己的")),
    railItem("library", <Music className="i" />, t("我的音效"), t("存下的、导入的和 AI 做的声音")),
    railItem("import", <Import className="i" />, t("导入"), t("导入自己的录音"), true),
  ];

  const seconds = (shown?.route ? entry?.durationSec : undefined) ?? desk.made?.seconds ?? design?.seconds ?? 0;
  const marks = useMemo<StageMark[]>(() => (!design ? [] : design.marks?.length ? design.marks.map((mark) => ({ t: mark.t, label: mark.name }))
    : design.layers.filter((layer) => layer.start).map((layer) => ({ t: layer.start!, label: layer.name }))), [design]);
  const title = sound ? tcName(sound.name) : t("还没有打开声音");
  /** Where in the design something was refused, in the words of the forms. */
  const placed = (path: string): string => {
    const [, index, rest] = path.match(/^design\.layers\[(\d+)\]\.?(.*)$/) ?? [], layer = design?.layers[Number(index)];
    const names = (layer ? rest : path.replace(/^design\.?/, "")).split(".").filter(Boolean).map((one) => one.replace(/\[\d+\]/g, ""));
    const last = names.at(-1), owner = names.at(-2);
    const field = last && soundField(owner === "source" ? layer!.source.type : (owner ?? (layer ? "layers" : "design")), last);
    return [layer?.name, field].filter(Boolean).join(" · ");
  };
  const refusals = Object.entries(desk.refused?.places ?? {});
  const banner = desk.refused ? (
    <div className="banner error sfx-banner" role="alert">
      <AlertTriangle className="i" />
      <div className="fill">
        <strong>{desk.made ? t("这次修改没有生效，听到的还是之前的声音") : t("这个声音没有合成出来")}</strong>
        {refusals.length ? <ul>{refusals.map(([path, words]) => <li key={path}>{placed(path) && <b>{placed(path)}</b>} {words}</li>)}</ul> : <p>{desk.refused.text}</p>}
      </div>
      {undo && <button type="button" className="btn btn-quiet has-icon" onClick={undo}><Undo2 className="i" />{t("撤销")}</button>}
      <button type="button" className="btn btn-quiet" onClick={desk.retry}>{t("重试")}</button>
    </div>
  ) : formatError ? (
    <div className="banner error sfx-banner" role="alert">
      <AlertTriangle className="i" />
      <div className="fill">{t("读不到声音的格式，不能修改：{reason}", { reason: formatError })}</div>
      <button type="button" className="btn btn-quiet" onClick={() => void readFormat()}>{t("重试")}</button>
    </div>
  ) : null;

  const samples = presets.filter((one) => one.bundled).slice(0, 4).map((one) => ({ id: one.id, name: presetName(one), onPlay: () => void openPreset(one) }));
  const hint = !design ? t("打开一个声音，看它由哪些图层组成") : desk.whole ? t("拖动改变开始时间，拖右边改变长度，点一层在右侧修改") : t("静音和只听一层只影响试听，存下的仍是全部图层");
  const deliverItem = dialog?.kind === "deliver" ? library.find((item) => item.id === dialog.id) : undefined;

  return (
    <div className="dr sfx-scope" style={{ display: "flex", flexDirection: "column" }}>
      <WorkflowLayer domain="sfx" onAsset={() => { void readLibrary(); }} onFinished={(run) => void finished(run)}>
        <div ref={layout.ref} className="work sfx-root" style={{
          flex: "1 1 0", height: "auto", gridTemplateColumns: columns.join(" "), gridTemplateRows: `minmax(0, 1fr) auto ${collapsed ? "auto" : `${deskH}px`}`, gridTemplateAreas: areas,
        }}>
          <Rail className="sfx-rail" label={t("声音来源")} items={rail} collapsed={layout.railCollapsed} forced={layout.railForced} onCollapse={layout.setRailPref} />
          {drawer && (
            <section className="plate drawer sfx-drawer" aria-label={t("左侧面板")}>
              {drawer === "presets" && (
                <PresetsDrawer presets={presets} error={presetError} skipped={presetsSkipped} current={sound?.preset ?? null} fetching={fetching} canAdd={canAdd} onOpen={(one) => void openPreset(one)}
                  onAdd={(one) => addRecording(one.id, presetName(one), one.seconds)} onClose={() => setDrawer(null)} />
              )}
              {drawer === "library" && (
                <LibraryDrawer items={library} unreadable={unreadable} error={libraryError} current={sound?.entry ?? null} canAdd={canAdd} onOpen={(item) => void openEntry(item)}
                  onAdd={(item) => addRecording(item.id, tcName(item.name), item.durationSec)} onRename={(item) => setDialog({ kind: "rename", item })} onSend={sendToScene}
                  onDelete={(items) => setDialog({ kind: "delete", items })} onMenu={entryMenu} onDrag={(e, item) => startStudioDrag(e, clipPayload(item))} onDragEnd={clearActiveStudioDrag}
                  onImport={() => setDrawer("import")} onClose={() => setDrawer(null)} />
              )}
              {drawer === "import" && (
                <ImportDrawer busy={!!importing?.busy} onImport={importFile} onClose={() => setDrawer(null)} status={importing && (
                  <div className={"banner " + (importing.bad ? "error" : importing.busy ? "" : "success")} role={importing.bad ? "alert" : "status"}>
                    {importing.busy ? <span className="spinner sm is-spinning" aria-hidden="true" /> : importing.bad ? <AlertTriangle className="i" /> : <FileAudio className="i" />}
                    <span>{importing.text}</span>
                  </div>
                )} />
              )}
            </section>
          )}

          <SfxStage
            title={title}
            meta={design && <><span className="num">{formatFixed(seconds, 2)}</span> s{design.loop && ` · ${t("循环")}`}</>}
            tags={!sound || desk.entry ? undefined : sound.preset && !desk.changed ? <span className="tag">{t("现成声音")}</span> : <span className="tag warn">{t("未保存")}</span>}
            ready={!!shown} seconds={seconds} envelope={shown ? envelopes[shown.key] : undefined} marks={marks}
            heard={desk.made?.heard ?? null} picture={desk.made?.picture ?? null} themeRev={themeRev} playback={player.playback} spectrum={player.spectrum} playing={!!playing}
            loop={loop} onLoop={() => setLoop(!loop)} autoplay={autoplay} onAutoplay={() => { setAutoplay(!autoplay); writePref(AUTOPLAY_KEY, autoplay ? "0" : "1"); }}
            onPlayToggle={toggle} onSeek={(from) => shown && void play(shown, from)} onMenu={waveMenu}
            compare={before ? { on: comparing, onToggle: () => { playNext.current = true; setComparing(!comparing); } } : null}
            onUndo={undo} onRedo={redo} busyText={desk.busy && desk.stale ? t("正在合成…") : ""} onDeliver={deliverCurrent} onSend={sendCurrent} banner={banner}
            empty={sound ? null : <SfxEmpty samples={samples} onLibrary={() => setDrawer("presets")} onImport={() => setDrawer("import")} />}
          />

          <WorkshopComposer
            className="sfx-composer" workshop="sfx" ariaLabel={t("音效 AI 指令栏")}
            placeholder={t("说说当前声音要怎么改，例如：低频再重一点，尾巴短一半")}
            placeholderNew={t("写出想听到的声音，例如：木门慢慢打开，吱呀一声后撞上石墙")}
            prompt={prompt} onPrompt={setPrompt}
            markContext={{ assetId: entry?.id, assetName: entry ? tcName(entry.name) : undefined, layer: pickedLayer?.name }}
            mark={mark}
            item={entry && { id: entry.id, label: tcName(entry.name), badge: `${formatFixed(entry.durationSec, 2)} s` }}
            things={pickedLayer ? [{ key: "layer", label: pickedLayer.name, onClear: () => setSelected(null) }] : []}
            onClearThings={() => setSelected(null)}
            notice={entry && desk.changed ? { label: t("未存的修改不会带上"), title: t("AI 从存下的版本改起。要带上现在的修改，请先存下来。") } : undefined}
            menuGroups={[
              ...(mark.on ? [{ label: t("修改当前声音"), items: [
                { label: t("更有冲击力"), text: t("开头更有冲击力，低频更重，其他不变") },
                { label: t("更短更干脆"), text: t("去掉拖长的尾音，更短更干脆") },
                { label: t("听起来更远"), text: t("像从很远的地方传来，高频更少，回声更多") },
              ] }] : []),
              { label: t("新声音示例"), items: [
                { label: t("界面提示"), text: t("获得奖励时的提示音，两个上行的清脆音，不到一秒") },
                { label: t("环境循环"), text: t("夜晚的森林，远处有虫鸣和偶尔的风，可以无缝循环") },
                { label: t("生物叫声"), text: t("小型飞龙受惊的短促尖叫，带一点沙哑") },
              ] },
            ]}
          />

          <LayerDesk design={design} seconds={Math.max(design?.seconds ?? 0, desk.made?.seconds ?? 0)} heard={desk.made?.heard ?? null} active={desk.active} muted={desk.muted} solo={desk.solo}
            selected={pickedLayer?.name ?? null} playback={player.playback} playing={!!playing} hint={hint} collapsed={collapsed}
            onCollapse={(next) => { setDeskClosed(next); writePref(DESK_KEY, next ? "1" : "0"); }}
            onSelect={(name) => { pickLayer(design!.layers.findIndex((layer) => layer.name === name)); sections.set("layer", false); }}
            onLayer={putLayer} onMute={mute} onSolo={alone} onAdd={addMenu} onLaneMenu={laneMenu} />

          <SfxInspector sections={sections} strip={layout.inspStrip} forced={layout.inspForced}
            onExpand={(id) => { sections.set(id, false); layout.expandInspector(); }} onCollapse={layout.collapseInspector}
            desk={desk} format={format} entry={entry} selected={selected} recordings={recordings} chosen={chosen} playing={!!playing}
            picky={foreign ? t("用了自己录音的声音还不能这样做，请在上面逐条试听后勾选") : ""}
            onLayer={putLayer} onDesign={(next) => { if (next.loop !== design!.loop) setLoop(next.loop); change(next); }} onChoose={setChosen}
            onListen={(take) => {
              if (take === sound!.take) return toggle();
              playNext.current = true;
              // As long as only the take that is heard was to be kept, that goes along.
              if (chosen.length === 1 && chosen[0] === sound!.take) setChosen([take]);
              desk.pick(take);
            }}
            onPickRun={() => void pickRun()}
            onIssue={(issue: SoundIssue) => {
              const index = design!.layers.findIndex((layer) => layer.name === issue.part);
              if (index >= 0) pickLayer(index);
              if (issue.at !== null && shown) void play(shown, issue.at);
            }}
            onReusePrompt={() => setPrompt(sound!.prompt)} onSave={() => setDialog({ kind: "save" })} onRevert={() => { hearNext(); desk.revert(); }} />

          <StatusSlot slot="selection">{sound && <span className="sfx-status">{t("已打开 {name}", { name: title })} · <span className="num">{formatFixed(seconds, 2)} s</span></span>}</StatusSlot>
          <StatusSlot slot="counts"><span className="sfx-status">{t("{n} 个现成声音", { n: formatNumber(presets.length) })} · {t("{n} 个自己的", { n: formatNumber(library.length) })}</span></StatusSlot>
        </div>
      </WorkflowLayer>
      {dialog?.kind === "save" && sound && <SaveDialog name={tcName(sound.name)} category={sound.category} takes={chosen} why={dialog.why} onSave={(name, category) => save(name, category, dialog.then)} onClose={() => setDialog(null)} />}
      {dialog?.kind === "rename" && <RenameDialog item={dialog.item} onRename={(name) => rename(dialog.item, name)} onClose={() => setDialog(null)} />}
      {dialog?.kind === "delete" && <DeleteDialog items={dialog.items} onDelete={() => remove(dialog.items)} onClose={() => setDialog(null)} />}
      {deliverItem && <DeliverDialog item={deliverItem} takes={grouped(library).find((takes) => takes.includes(deliverItem))!} onClose={() => setDialog(null)} />}
    </div>
  );
}
