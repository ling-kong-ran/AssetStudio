import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent as ReactDragEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  Crosshair,
  Eye,
  EyeOff,
  Film,
  FolderOpen,
  Link2,
  MessageSquarePlus,
  Music,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  UserCheck,
  Volume2,
  VolumeX,
} from "lucide-react";
import { openContextMenu } from "../ContextMenu";
import {
  STUDIO_DRAG_MIME,
  clearActiveStudioDrag,
  getActiveStudioDrag,
  readStudioDrag,
} from "../studioDragBridge";
import type { CaptureViewport, ViewportControls } from "../Viewport";
import { sceneAudioEngine } from "../audioEngine";
import { apiJson, post, stoppable, wasStopped, type PublishTarget } from "../coreApi";
import { presetAsAsset, isPresetId, type PresetAsset } from "../vfxPresets";
import { useVfxPresets } from "../useVfxPresets";
import { presetDescription, presetErrorText, presetName } from "../presets";
import type { ActorMeta } from "../sceneActors";
import { generateId, type ActorPatch, type CommandResult, type ItemPatch, type ScenePatch } from "../commandBus";
import { blank } from "../scene/format";
import { mmOf } from "../scene/lens";
import { cutAt, insertAt, reframed, removeShot, shotAt, startShot } from "../scene/shots";
import { clipOf, readSound, shortName, type LibrarySound } from "../scene/sounds";
import type { Goal, SceneSounds } from "../scene/useSceneSounds";
import { poseAt, rounded } from "../scene/track";
import type { Quality } from "../scene/picture/picture";
import { useBuiltSet } from "../scene/useBuiltSet";
import { useInterfaces } from "../scene/useInterfaces";
import { useTrack } from "../scene/useTrack";
import { startStudioRun } from "../workflow/start";
import { workflowWithoutForm } from "../workflow/definitions";
import type { WorkflowRunDetail } from "../workflow/types";
import { runNotice } from "../WorkshopComposer";
import type { RowSound, SceneActor, SceneAudioClip, SceneAudioCue, SceneItem, Shot, VfxCategory } from "../types";
import { useWorkshopLayout } from "../shell/useWorkshopLayout";
import { askWhatToLeaveOut } from "./leaveOut";
import type { UnreadableSfx } from "../sfx/model";
import type { FrameNote } from "../useFrameNotes";
import { collapseAssetLineages, type ProductionAsset } from "../useProduction";
import type { useStudio } from "../useStudio";
import { contentIncludes, formatFixed, tcName, useT } from "../i18n";
import {
  DRAG_MIME,
  HOLD_MODES,
  SECTIONS_STORAGE_KEY,
  fNum,
  isAnimatedModel,
  readStoredMap,
  timeScale,
  writeStored,
  type AiFrameEditResponse,
  type AssetsTab,
  type DragPayload,
  type DraggingTimelineClip,
  type DrawerId,
  type SceneExported,
  type SceneWay,
  type FrameEditPopover,
  type HoldMode,
  type InspectorTab,
  type NearbyAttachSuggestion,
  type StageView,
} from "./model";

export interface SceneDirectorControlHandle {
  capture: CaptureViewport;
}

export interface DirectorInput {
  studio: ReturnType<typeof useStudio>;
  frame: number;
  setFrame: (f: number | ((prev: number) => number)) => void;
  playing: boolean;
  setPlaying: (v: boolean | ((prev: boolean) => boolean)) => void;
  loop: boolean;
  setLoop: (v: boolean | ((prev: boolean) => boolean)) => void;
  frameNotes: FrameNote[];
  /** Resolves to false when the note was not stored; the error has been shown by then. */
  onAddFrameNote: (frame: number, text: string, screenshotDataUrl?: string) => Promise<boolean>;
  onRemoveFrameNote: (id: string) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  onOpenTab?: (tab: "model" | "motion" | "vfx" | "sfx", assetId?: string) => void;
  sounds: SceneSounds;
  /** Shows a run of the sound workshop, where its takes are listened to. */
  onOpenSoundRun: (runId: string) => void;
  compactSplit: boolean;
  controlRef?: React.MutableRefObject<SceneDirectorControlHandle | null>;
}

/** State and actions of the scene director. The regions read it through DirectorContext. */
/** How good the picture of the stage is on this computer; pictures that are kept are always as good as they get. */
const QUALITY_KEY = "studio-picture-quality";
function storedQuality(): Quality {
  try { return localStorage.getItem(QUALITY_KEY) === "fast" ? "fast" : "fine"; } catch { return "fine"; }
}

export function useDirector(input: DirectorInput) {
  const {
    studio,
    frame,
    setFrame,
    playing,
    setPlaying,
    frameNotes,
    onAddFrameNote,
    onRemoveFrameNote,
    onNotice,
    onError,
    onOpenTab,
    sounds,
    compactSplit,
    controlRef,
  } = input;
  const t = useT();

  /* ---------- time and cameras ---------- */
  const time = useMemo(() => timeScale(studio.fps, studio.frames), [studio.fps, studio.frames]);
  const { track, pending: trackPending, problem: trackProblem, retry: retryTrack } = useTrack({ ...studio, name: studio.sceneTitle });
  const [stageView, setStageView] = useState<StageView>("shots");
  const viewControls = useRef<ViewportControls | null>(null);
  const poseNow = useMemo(() => (track ? poseAt(track, Math.min(track.frames - 1, time.clamp(frame))) : null), [track, time, frame]);
  const seek = useCallback(
    (to: number) => {
      setPlaying(false);
      setFrame(time.clamp(to));
    },
    [setPlaying, setFrame, time],
  );
  const [grid, setGrid] = useState(false);
  const { built: builtSet, pending: setPending, problem: setProblem, retry: retrySet } = useBuiltSet(studio.set);
  const { source: interfaces, pending: interfacesPending, problems: interfaceProblems } = useInterfaces(studio.ui);
  const [quality, setQuality] = useState<Quality>(storedQuality);
  const changeQuality = useCallback((next: Quality) => {
    setQuality(next);
    try { localStorage.setItem(QUALITY_KEY, next); } catch { /* private mode */ }
  }, []);
  const [frameAllKey, setFrameAllKey] = useState(0);
  const [stageDragActive, setStageDragActive] = useState(false);
  const [audioDropActive, setAudioDropActive] = useState(false);
  const [cueDropId, setCueDropId] = useState<string | null>(null);
  const captureRef = useRef<CaptureViewport | null>(null);

  /* ---------- regions: rail, drawer, inspector, desk ---------- */
  const [drawer, setDrawer] = useState<DrawerId | null>(compactSplit ? null : "outline");
  const [inspectorOpen, setInspectorOpen] = useState(!compactSplit);
  // The widths of the columns are in sceneDirector.css. An inspector that is folded away takes none. Split view is always narrow:
  // what is open there is what a person has opened, and it stays.
  const layout = useWorkshopLayout({ drawerOpen: drawer !== null, drawerW: 248, inspW: inspectorOpen ? 300 : 0,
    stageMin: compactSplit ? -Infinity : undefined, closeDrawer: () => setDrawer(null) });
  // Inside split view the rail starts collapsed and does not touch the preference.
  const [compactRailOpen, setCompactRailOpen] = useState(false);
  const railCollapsed = compactSplit ? !compactRailOpen : layout.railCollapsed;
  const railForced = !compactSplit && layout.railForced;
  const toggleRail = () => {
    if (compactSplit) setCompactRailOpen((v) => !v);
    else layout.setRailPref(!railCollapsed);
  };
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("inspector");
  const [assetsTab, setAssetsTab] = useState<AssetsTab>("models");
  const [docDialog, setDocDialog] = useState<"save" | "saveAs" | "library" | "history" | null>(null);
  const [collapsedSections, setCollapsedSections] = useState<Record<string, boolean>>(() =>
    readStoredMap<Record<string, boolean>>(SECTIONS_STORAGE_KEY, {}),
  );

  useEffect(() => {
    if (compactSplit) {
      setDrawer(null);
      setInspectorOpen(false);
      setTimelineHeight((h) => Math.min(h, 196));
    } else {
      setDrawer((d) => d ?? "outline");
      setInspectorOpen(true);
    }
  }, [compactSplit]);

  // SPEC §7: narrow windows give the stage its width first; the inspector folds away (the header button brings it back).
  useEffect(() => {
    if (compactSplit || typeof window.matchMedia !== "function") return;
    const narrow = window.matchMedia("(max-width: 1180px)");
    const fold = () => {
      if (narrow.matches) setInspectorOpen(false);
    };
    fold();
    narrow.addEventListener("change", fold);
    return () => narrow.removeEventListener("change", fold);
  }, [compactSplit]);

  useEffect(() => writeStored(SECTIONS_STORAGE_KEY, collapsedSections), [collapsedSections]);

  const toggleDrawer = useCallback((id: DrawerId) => {
    setDrawer((cur) => (cur === id ? null : id));
  }, []);
  const openAssets = useCallback((tab?: AssetsTab) => {
    if (tab) setAssetsTab(tab);
    setDrawer("assets");
  }, []);
  const toggleSection = useCallback((key: string) => {
    setCollapsedSections((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  /* ---------- outline groups ---------- */
  const [outlinerOpen, setOutlinerOpen] = useState({ actors: true, vfx: true, audio: true });

  /* ---------- selection & actor metadata ---------- */
  const [selectedActorId, setSelectedActorId] = useState<string | null>(null);
  const [selectedAudioId, setSelectedAudioId] = useState<string | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string | null>(null);
  const [selectedCueId, setSelectedCueId] = useState<string | null>(null);
  /** The sound of a row that is to be seen in the inspector; `sound` null begins a new one. */
  const [soundAsked, setSoundAsked] = useState<{ row: string; sound: string | null } | null>(null);
  const [soloLayer, setSoloLayer] = useState<{ itemId: string; layerId: string } | null>(null);
  const [actorMeta, setActorMeta] = useState<Record<string, ActorMeta>>({});
  const [expandedVfx, setExpandedVfx] = useState<Record<string, boolean>>({});
  const [nearbyAttach, setNearbyAttach] = useState<NearbyAttachSuggestion | null>(null);
  useEffect(() => {
    // Discard retry callbacks and bones of a deleted or replaced asset, even when its row id survives.
    setActorMeta((previous) => {
      const live = new Map(studio.actors.map((actor) => [actor.id, actor.assetId]));
      const entries = Object.entries(previous).filter(([id, meta]) => live.get(id) === meta.assetId);
      return entries.length === Object.keys(previous).length ? previous : Object.fromEntries(entries);
    });
  }, [studio.actors]);

  /* ---------- asset library ---------- */
  const [models, setModels] = useState<ProductionAsset[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [sfxLibrary, setSfxLibrary] = useState<LibrarySound[]>([]);
  const [sfxLoading, setSfxLoading] = useState(false);
  const [sfxIds, setSfxIds] = useState<ReadonlySet<string> | null>(null); // null: the library could not be read
  const [searchQuery, setSearchQuery] = useState("");
  const [vfxCatFilter, setVfxCatFilter] = useState<"all" | VfxCategory>("all");

  /* ---------- async director & export ---------- */
  const [exportBusy, setExportBusy] = useState<PublishTarget | null>(null);
  const [exportStopping, setExportStopping] = useState(false);
  const [exportSceneName, setExportSceneName] = useState(studio.sceneTitle);
  const [exportResult, setExportResult] = useState<(SceneExported & { way: SceneWay }) | null>(null);
  const [copiedPath, setCopiedPath] = useState(false);

  /* ---------- timeline desk ---------- */
  const [timelineCollapsed, setTimelineCollapsed] = useState(false);
  // High enough for every track at first; on short windows it starts lower so the stage keeps its picture.
  const [timelineHeight, setTimelineHeight] = useState(() =>
    typeof window !== "undefined" && window.innerHeight < 800 ? 206 : 264,
  );
  const [timelineZoom, setTimelineZoom] = useState(1);
  const [draggingClip, setDraggingClip] = useState<DraggingTimelineClip | null>(null);
  const rulerTrackRef = useRef<HTMLDivElement | null>(null);
  const scrubbingRef = useRef(false);
  const resizingRef = useRef<{ startY: number; startH: number } | null>(null);

  /* ---------- popovers: AI frame edit, a new sound, AI console ---------- */
  const [frameEditPopover, setFrameEditPopover] = useState<FrameEditPopover | null>(null);
  const [soundBoxOpen, setSoundBoxOpen] = useState(false);
  const [aiConsoleText, setAiConsoleText] = useState("");
  const [aiConsoleBusy, setAiConsoleBusy] = useState(false);
  const [aiConsoleSummary, setAiConsoleSummary] = useState("");

  /* ---------- derived ---------- */
  const selectedItem = useMemo(
    () => studio.items.find((it) => it.id === studio.selectedId) ?? null,
    [studio.items, studio.selectedId],
  );
  const selectedActor = useMemo(
    () => studio.actors.find((a) => a.id === selectedActorId) ?? null,
    [studio.actors, selectedActorId],
  );
  const selectedAudio = useMemo(
    () => studio.audioClips.find((c) => c.id === selectedAudioId) ?? null,
    [studio.audioClips, selectedAudioId],
  );

  const selectedCue = useMemo(() => studio.audioCues.find((c) => c.id === selectedCueId) ?? null, [studio.audioCues, selectedCueId]);

  const selectedShot = useMemo(() => studio.shots.find((s) => s.id === selectedShotId) ?? null, [studio.shots, selectedShotId]);

  // The user's own effects, then the cloud catalogue of finished presets (src/vfxPresets.ts).
  const { presets: vfxPresets } = useVfxPresets();
  const allVfxAssets = useMemo<PresetAsset[]>(
    () => [...studio.customAssets, ...vfxPresets.map(presetAsAsset)],
    [studio.customAssets, vfxPresets],
  );

  const groupedFrameNotes = useMemo(() => {
    const byFrame = new Map<number, FrameNote[]>();
    for (const note of frameNotes) {
      const f = time.clamp(note.frame);
      const bucket = byFrame.get(f);
      if (bucket) bucket.push(note);
      else byFrame.set(f, [note]);
    }
    return Array.from(byFrame.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([f, notes]) => {
        const latest = notes[notes.length - 1];
        const tooltipLines =
          notes.length > 1
            ? notes.map((n, idx) => `${idx + 1}. ${n.comment}`).join("\n")
            : latest.comment;
        return { frame: f, notes, latest, tooltipLines };
      });
  }, [frameNotes, time]);

  const collapsedModels = useMemo(() => {
    const { heads } = collapseAssetLineages(models, "");
    return heads.map((h) => ({ ...h, ...(h.versionCount ? { roundCount: h.versionCount } : {}) }));
  }, [models]);

  const filteredModels = useMemo(() => {
    const base =
      assetsTab === "animated"
        ? collapsedModels.filter((m) => isAnimatedModel(m))
        : assetsTab === "models"
          ? collapsedModels.filter((m) => m.category !== "motion_clip")
          : collapsedModels;
    const q = searchQuery.trim().toLowerCase();
    if (!q) return base;
    return base.filter(
      (m) =>
        m.name.toLowerCase().includes(q) ||
        contentIncludes(tcName(m.name), q) ||
        (m.category ?? "").toLowerCase().includes(q) ||
        (m.tags ?? []).some((tag) => tag.toLowerCase().includes(q)),
    );
  }, [collapsedModels, assetsTab, searchQuery, t]);

  const filteredVfx = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return allVfxAssets.filter((a) => {
      if (vfxCatFilter !== "all" && a.category !== vfxCatFilter) return false;
      if (!q) return true;
      return (
        contentIncludes(a.name, q) ||
        contentIncludes(a.description, q) ||
        (a.preset ? contentIncludes(presetName(a.preset), q) || contentIncludes(presetDescription(a.preset), q) : false) ||
        (a.tags ?? []).some((tag) => contentIncludes(tag, q))
      );
    });
  }, [allVfxAssets, vfxCatFilter, searchQuery, t]);

  const filteredSfx = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return sfxLibrary;
    return sfxLibrary.filter(
      (s) =>
        contentIncludes(s.name, q) ||
        contentIncludes(tcName(s.name), q) ||
        contentIncludes(s.prompt, q),
    );
  }, [sfxLibrary, searchQuery, t]);

  const unboundItems = useMemo(
    () =>
      studio.items.filter(
        (it) =>
          !it.socketBinding ||
          !studio.actors.some((a) => a.id === it.socketBinding?.actorId),
      ),
    [studio.items, studio.actors],
  );

  const animatedModelsCount = useMemo(
    () => collapsedModels.filter((m) => isAnimatedModel(m)).length,
    [collapsedModels],
  );

  useEffect(() => {
    setExportSceneName(studio.sceneTitle);
  }, [studio.sceneTitle]);

  /* ---------- Escape leaves the assets drawer ---------- */
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && drawer === "assets") setDrawer("outline");
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [drawer]);

  /* ---------- load 3D models & SFX library ---------- */
  const refreshModels = useCallback(async () => {
    setModelsLoading(true);
    try {
      const res = await apiJson<{ assets?: ProductionAsset[] }>("/assets");
      setModels(Array.isArray(res.assets) ? res.assets : []);
    } catch (err) {
      setModels([]);
      onError?.(err instanceof Error ? err.message : t("加载 3D 模型库失败"));
    } finally {
      setModelsLoading(false);
    }
  }, [onError, t]);

  const refreshSfxLibrary = useCallback(async (quiet = false) => {
    setSfxLoading(true);
    try {
      const res = await apiJson<{ items: Record<string, unknown>[]; unreadable: UnreadableSfx[] }>("/production/sfx/library");
      const parsed: LibrarySound[] = [], skipped: string[] = [];
      for (const raw of res.items) {
        try {
          parsed.push(readSound(raw));
        } catch (err) {
          skipped.push(t("{name}（{reason}）", { name: String(raw.name || raw.id), reason: err instanceof Error ? err.message : String(err) }));
        }
      }
      setSfxLibrary(parsed);
      setSfxIds(new Set([...res.items, ...res.unreadable].map((one) => String(one.id))));
      if (quiet) return;
      if (res.unreadable.length) {
        onNotice?.(t("音效库里无法读取、没有列出的记录：{n}。可在音效工坊的「我的音效」中查看或删除。", { n: res.unreadable.length }));
      }
      if (skipped.length) onError?.(t("音效库有 {n} 个音效无法读取，已跳过：{rows}", { n: skipped.length, rows: skipped.join(" · ") }));
    } catch (err) {
      setSfxLibrary([]);
      setSfxIds(null);
      onError?.(err instanceof Error ? err.message : t("加载音效库失败"));
    } finally {
      setSfxLoading(false);
    }
  }, [onError, onNotice, t]);

  useEffect(() => {
    void refreshModels();
    void refreshSfxLibrary();
    const onAssetsChanged = () => {
      void refreshModels();
    };
    const onAudioChanged = () => {
      void refreshSfxLibrary();
    };
    // Another window may have saved or deleted something meanwhile.
    const onFocus = () => {
      void refreshSfxLibrary(true);
    };
    const onProjectChanged = () => {
      void refreshModels();
      void refreshSfxLibrary();
    };
    window.addEventListener("studio-assets-changed", onAssetsChanged);
    window.addEventListener("studio-audio-changed", onAudioChanged);
    window.addEventListener("focus", onFocus);
    window.addEventListener("studio-project-changed", onProjectChanged);
    window.addEventListener("studio-project-items-changed", onProjectChanged);
    return () => {
      window.removeEventListener("studio-assets-changed", onAssetsChanged);
      window.removeEventListener("studio-audio-changed", onAudioChanged);
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("studio-project-changed", onProjectChanged);
      window.removeEventListener("studio-project-items-changed", onProjectChanged);
    };
  }, [refreshModels, refreshSfxLibrary]);

  /** A sound that a scene still names and nobody can play any more. */
  const soundGone = useCallback((id: string) => !!sfxIds && !sfxIds.has(id), [sfxIds]);

  /* ---------- selection ---------- */
  const revealInspector = useCallback(() => {
    setInspectorOpen(true);
    setInspectorTab("inspector");
  }, []);

  /** The inspector shows this one thing. Without any it shows the scene itself. */
  const showOnly = useCallback(
    (one: { item?: string; actor?: string; audio?: string; shot?: string; cue?: string }) => {
      studio.select(one.item ?? null);
      setSelectedActorId(one.actor ?? null);
      setSelectedAudioId(one.audio ?? null);
      setSelectedShotId(one.shot ?? null);
      setSelectedCueId(one.cue ?? null);
      revealInspector();
    },
    [studio, revealInspector],
  );
  const selectVfx = useCallback((id: string | null) => (id ? showOnly({ item: id }) : void studio.select(null)), [studio, showOnly]);
  const selectActor = useCallback((id: string | null) => (id ? showOnly({ actor: id }) : setSelectedActorId(null)), [showOnly]);
  const selectAudio = useCallback((id: string | null) => (id ? showOnly({ audio: id }) : setSelectedAudioId(null)), [showOnly]);
  const selectCue = useCallback((id: string | null) => (id ? showOnly({ cue: id }) : setSelectedCueId(null)), [showOnly]);
  const selectNothing = useCallback(() => showOnly({}), [showOnly]);

  /* ---------- shots ---------- */
  const told = useCallback(
    (result: CommandResult) => {
      if (!result.ok) onError?.(result.error ?? t("场景没有改动。"));
      return result.ok;
    },
    [onError, t],
  );
  const changeScene = useCallback((patch: ScenePatch) => told(studio.updateScene(patch)), [studio, told]);
  const putShots = useCallback((shots: Shot[]) => told(studio.setShots(shots)), [studio, told]);
  /** Selects a shot. The playhead goes into it, so that the stage shows it. */
  const selectShot = useCallback(
    (id: string, shots: Shot[] = studio.shots) => {
      showOnly({ shot: id });
      const i = shots.findIndex((shot) => shot.id === id);
      if (i >= 0 && shotAt(shots, frame) !== i) seek(shots[i].from);
    },
    [studio, frame, seek, showOnly],
  );
  const trimShot = useCallback((id: string, from: number) => void putShots(startShot(studio.shots, studio.frames, id, from)), [studio, putShots]);
  const dropShot = useCallback(
    (id: string) => {
      if (putShots(removeShot(studio.shots, studio.frames, id))) setSelectedShotId((now) => (now === id ? null : now));
    },
    [studio, putShots],
  );
  const setNewShot = useCallback(
    (shots: Shot[] | null, id: string) => {
      if (!shots) onNotice?.(t("这一帧已经是一个镜头的开头，把播放头移开再试。"));
      else if (putShots(shots)) selectShot(id, shots);
    },
    [putShots, selectShot, onNotice, t],
  );
  /** The first number that no shot is called by yet. */
  const freeName = useCallback(() => {
    const names = new Set(studio.shots.map((shot) => shot.name));
    let n = studio.shots.length + 1;
    while (names.has(String(n))) n++;
    return String(n);
  }, [studio.shots]);
  const cutShot = useCallback(
    (at = frame) => {
      const id = `shot-${generateId()}`;
      setNewShot(cutAt(studio.shots, studio.frames, at, id, freeName()), id);
    },
    [studio, frame, freeName, setNewShot],
  );
  /** A new shot from a frame on: of everything in the scene, or like another one. */
  const addShot = useCallback(
    (at = frame, like: Shot = blank("").shots[0]) => {
      const { blend: _blend, ...shot } = structuredClone(like), id = `shot-${generateId()}`;
      setNewShot(insertAt(studio.shots, studio.frames, { ...shot, id, name: freeName(), from: at }), id);
    },
    [studio, frame, freeName, setNewShot],
  );
  /** Takes an actor or an effect out, and says which shots have lost what they were of. */
  const remove = useCallback(
    (kind: "actor" | "item", id: string) => {
      const result = kind === "actor" ? studio.removeActor(id) : studio.remove(id);
      const freed = told(result) ? (result.data as { shotsOfAll: string[] }).shotsOfAll : [];
      if (freed.length) onNotice?.(t("镜头 {names} 的主体没有了，现在拍场景里的全部", { names: freed.join("、") }));
    },
    [studio, told, onNotice, t],
  );
  const cameraNow = useCallback(() => {
    const view = viewControls.current?.camera();
    return view ? rounded(view) : null;
  }, []);
  /** The shot at the playhead looks from where the free view does. */
  const takeView = useCallback(() => {
    const view = cameraNow();
    if (!view) return;
    const at = shotAt(studio.shots, frame), shot = studio.shots[at];
    const mm = Number(mmOf(view.fov, shot.lens.sensor).toFixed(1));
    const next: Shot = { ...reframed(shot, { pose: { position: view.position, target: view.target } }), lens: { ...shot.lens, mm } };
    if (!putShots(studio.shots.map((row, i) => (i === at ? next : row)))) return;
    setStageView("shots");
    selectShot(shot.id);
    onNotice?.(t("镜头「{name}」已经用上当前视角", { name: shot.name }));
  }, [cameraNow, studio, frame, putShots, selectShot, onNotice, t]);

  /* ---------- place and size of an actor ---------- */
  /** How high the ground of the set is there, in metres. */
  const groundAt = useCallback((x: number, z: number) => Math.round((viewControls.current?.groundAt(x, z) ?? 0) * 100) / 100, []);
  /** Puts the lowest point of its pose at this frame on the ground. */
  const standOnGround = useCallback(
    (actor: SceneActor) => {
      const room = viewControls.current?.extent(actor.id, frame);
      if (room) studio.updateActor(actor.id, { pivot: [actor.pivot[0], room.min[1], actor.pivot[2]], y: groundAt(actor.x, actor.z) });
    },
    [studio, frame, groundAt],
  );
  /** Puts its pivot under its middle. It stays where it is seen. */
  const centrePivot = useCallback(
    (actor: SceneActor) => {
      const room = viewControls.current?.extent(actor.id, frame);
      if (!room) return;
      const pivot: SceneActor["pivot"] = [(room.min[0] + room.max[0]) / 2, room.min[1], (room.min[2] + room.max[2]) / 2];
      const [right, up, front] = pivot.map((v, i) => (v - actor.pivot[i]) * actor.scale), a = (actor.rotation * Math.PI) / 180;
      studio.updateActor(actor.id, {
        pivot,
        x: actor.x + right * Math.cos(a) + front * Math.sin(a),
        y: actor.y + up,
        z: actor.z - right * Math.sin(a) + front * Math.cos(a),
      });
    },
    [studio, frame],
  );

  const handleActorMeta = useCallback((actorId: string, meta: ActorMeta) => {
    setActorMeta((prev) => ({ ...prev, [actorId]: meta }));
  }, []);

  /* ---------- add assets to the stage ---------- */
  const addModelToStage = useCallback(
    async (model: ProductionAsset, x?: number, z?: number) => {
      const idx = studio.actors.length;
      const defaultX = idx === 0 ? 0 : Number((((idx % 3) - 1) * 1.8).toFixed(2));
      const defaultZ = idx === 0 ? 0 : Number((Math.floor(idx / 3) * -1.4).toFixed(2));
      const createdId = await studio.addActor({
        assetId: model.id,
        name: model.name,
        x: x ?? defaultX,
        y: groundAt(x ?? defaultX, z ?? defaultZ),
        z: z ?? defaultZ,
        rotation: 0,
        scale: 1,
        visible: true,
        clipIndex: 0,
        startFrame: 0,
        speed: 1,
      }, onError);
      if (createdId) {
        selectActor(createdId);
        onNotice?.(t("已放置 3D 模型「{name}」到关卡舞台", { name: model.name }));
      }
    },
    [studio, selectActor, groundAt, onNotice, onError, t],
  );

  const addVfxToStage = useCallback(
    async (assetId: string, x = 0, z = 0, anchor?: "preview") => {
      let createdId: string | null;
      try {
        // At the anchor of the preview its place is counted from there.
        const y = anchor ? 0 : groundAt(x, z);
        createdId = isPresetId(assetId) ? await studio.addPreset(assetId, x, z, anchor, y) : studio.add(assetId, x, z, anchor, { y });
      } catch (error) {
        onError?.(presetErrorText(error));
        return;
      }
      if (!createdId) return;
      const asset = allVfxAssets.find((a) => a.id === assetId);
      selectVfx(createdId);

      if (selectedActor) {
        setNearbyAttach({
          itemId: createdId,
          itemName: asset?.name ?? t("特效"),
          actorId: selectedActor.id,
          actorName: selectedActor.name,
        });
      }
      onNotice?.(t("已添加特效「{name}」", { name: asset?.name ?? assetId }));
    },
    [studio, allVfxAssets, frame, selectVfx, selectedActor, groundAt, onNotice, t],
  );

  /* ---------- sounds ---------- */
  const audition = useCallback(
    (url: string, volume = 1) =>
      void sceneAudioEngine.audition(url, volume).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败"))),
    [onError, t],
  );
  const addSfxToTimeline = useCallback(
    (sfx: LibrarySound, targetFrame?: number) => {
      const startFrame = time.clamp(targetFrame ?? frame);
      const createdId = studio.addAudio({ ...clipOf(sfx), startFrame });
      if (createdId) {
        selectAudio(createdId);
        audition(sfx.url);
        onNotice?.(t("已将音效「{name}」放置在 F{frame}", { name: sfx.name, frame: fNum(startFrame) }));
      }
    },
    [frame, time, studio, selectAudio, audition, onNotice, t],
  );

  const settling = useRef(0);
  /** A change that goes on while a handle is held: it is seen at once and kept as one step when it rests. */
  const adjust = useCallback(
    (id: string, patch: ItemPatch | ActorPatch) => {
      studio.updatePreview(id, patch);
      clearTimeout(settling.current);
      settling.current = window.setTimeout(() => void told(studio.commitEdit()), 300);
    },
    [studio, told],
  );
  const rowOf = useCallback((id: string) => studio.actors.find((a) => a.id === id) ?? studio.items.find((it) => it.id === id), [studio.actors, studio.items]);
  const putSounds = useCallback((row: string, list: RowSound[]) => adjust(row, { sounds: list.length ? list : null }), [adjust]);
  /** Shows a sound of a row in the inspector, or begins a new one. */
  const showSound = useCallback(
    (row: string, sound: string | null) => {
      const isActor = studio.actors.some((a) => a.id === row);
      if (isActor) selectActor(row);
      else selectVfx(row);
      setCollapsedSections((prev) => ({ ...prev, [isActor ? "actor.sound" : "vfx.sound"]: false }));
      setSoundAsked({ row, sound });
    },
    [studio.actors, selectActor, selectVfx],
  );
  /** Puts a sound of the library where one is missing, or beside those that are there already. */
  const giveSound = useCallback(
    (goal: Goal, sfx: LibrarySound) => {
      if ("cue" in goal) {
        const cue = studio.audioCues.find((one) => one.id === goal.cue);
        const createdId = cue && studio.fillAudioCue(cue.id, clipOf(sfx));
        if (!createdId) return;
        selectAudio(createdId);
        onNotice?.(t("已用「{name}」填充 F{frame} 的音效空位", { name: sfx.name, frame: fNum(cue.startFrame) }));
      } else {
        putSounds(goal.row, (rowOf(goal.row)?.sounds ?? []).map((one) => (one.id === goal.sound ? { ...one, audioIds: [...new Set([...one.audioIds, sfx.id])] } : one)));
      }
      audition(sfx.url);
    },
    [studio, selectAudio, putSounds, rowOf, audition, onNotice, t],
  );
  /** Marks a frame where a sound is wanted. With `make` it is made from its words and goes there by itself. */
  const askSound = useCallback(
    async (words: string, at: number, make: boolean) => {
      const startFrame = time.clamp(at), request = words.trim();
      const put = studio.mergeAudioCues([{ startFrame, name: shortName(words), request }]);
      if (!told(put)) return false;
      const { id } = (put.data as { cues: SceneAudioCue[] }).cues.find((one) => one.startFrame === startFrame && one.request === request)!;
      selectCue(id);
      if (make && !sounds.makingOf({ cue: id })) await sounds.make({ cue: id }, words, startFrame);
      return true;
    },
    [studio, time, told, selectCue, sounds],
  );
  /** What is wanted at an open place. It is named after its words as long as nobody has named it. */
  const wantAt = useCallback(
    (cue: SceneAudioCue, request: string) => void told(studio.updateAudioCue(cue.id, { request, ...(cue.name === shortName(cue.request) ? { name: shortName(request) } : {}) })),
    [studio, told],
  );
  const removeClip = useCallback(
    (clip: SceneAudioClip) => {
      if (!told(studio.removeAudio(clip.id))) return;
      setSelectedAudioId((now) => (now === clip.id ? null : now));
      const row = clip.by && rowOf(clip.by.row);
      if (row) onNotice?.(t("这一处以后还会回来，它来自「{name}」的声音。不想要的话，到那里去改。", { name: tcName(row.name) }));
    },
    [studio, told, rowOf, onNotice, t],
  );

  /* ---------- effects held by a bone ---------- */
  const putBinding = useCallback((id: string, patch: ItemPatch) => told(studio.update(id, patch)), [studio, told]);
  const applyVfxBinding = useCallback(
    (itemId: string, actorId: string | null, boneName: string, mode: HoldMode) => {
      if (!actorId) {
        if (!putBinding(itemId, { socketBinding: null })) return false;
        onNotice?.(t("已解除骨骼挂载，切换为场景独立放置"));
        return true;
      }
      const actor = studio.actors.find((a) => a.id === actorId);
      const meta = actorMeta[actorId];
      if (!actor || !meta || meta.assetId !== actor.assetId || !boneName || !meta.bones.includes(boneName)) {
        onError?.(
          t("角色「{actor}」不存在骨骼「{bone}」，请从该角色已加载骨骼中选择", {
            actor: actor?.name ?? actorId,
            bone: boneName || t("未选择"),
          }),
        );
        return false;
      }
      const wasBound = studio.items.find((item) => item.id === itemId)?.socketBinding;
      // An existing offset is already in the bone's coordinates. Changing mode or target preserves it.
      if (!putBinding(itemId, { socketBinding: { actorId, boneName, mode }, ...(wasBound ? {} : { x: 0, y: 0, z: 0 }) })) return false;
      setNearbyAttach(null);
      const modeLabel = HOLD_MODES.find((m) => m.id === mode)!.title;
      onNotice?.(
        t("已挂载至「{name}」· {bone}（{mode}）", { name: actor?.name ?? t("角色"), bone: boneName, mode: modeLabel }),
      );
      return true;
    },
    [studio, actorMeta, putBinding, onError, onNotice, t],
  );

  /* ---------- drag and drop (stage & timeline) ---------- */
  const startAssetDrag = (e: ReactDragEvent, payload: DragPayload) => {
    e.dataTransfer.effectAllowed = "copy";
    e.dataTransfer.setData(DRAG_MIME, JSON.stringify(payload));
    if (payload.kind === "vfx") {
      e.dataTransfer.setData("text/asset-id", payload.id);
    } else if (payload.kind === "model") {
      e.dataTransfer.setData("text/asset-id", `__sd_model__:${payload.id}`);
    } else if (payload.kind === "sfx") {
      e.dataTransfer.setData("text/asset-id", `__sd_sfx__:${payload.id}`);
    }
  };

  const dropped = useCallback(
    (payload: object, take: (sound: LibrarySound) => void) => {
      try {
        take(readSound(payload));
      } catch (err) {
        onError?.(err instanceof Error ? err.message : String(err));
      }
    },
    [onError],
  );
  const handleViewportDropAsset = useCallback(
    async (rawId: string, x: number, z: number, anchor?: "preview") => {
      setStageDragActive(false);
      const cross = getActiveStudioDrag();
      clearActiveStudioDrag();
      if (rawId.startsWith("__sd_model__:")) {
        const modelId = rawId.slice("__sd_model__:".length);
        const found = models.find((m) => m.id === modelId);
        if (found) {
          await addModelToStage(found, x, z);
        } else {
          const fallbackName =
            cross && (cross.kind === "model" || cross.kind === "motion") ? cross.name : t("3D 模型");
          const id = await studio.addActor({ assetId: modelId, name: fallbackName, x, y: groundAt(x, z), z }, onError);
          if (id) {
            selectActor(id);
            onNotice?.(t("已将「{name}」精准放置到舞台 ({x}, {z})", { name: fallbackName, x: formatFixed(x, 1), z: formatFixed(z, 1) }));
          }
        }
        return;
      }
      if (rawId.startsWith("__sd_sfx__:")) {
        const sfxId = rawId.slice("__sd_sfx__:".length);
        const found = sfxLibrary.find((s) => s.id === sfxId);
        if (found) addSfxToTimeline(found, frame);
        else if (cross?.kind === "sfx") dropped(cross, (sfx) => addSfxToTimeline(sfx, frame));
        return;
      }
      addVfxToStage(rawId, x, z, anchor);
    },
    [models, sfxLibrary, frame, studio, selectActor, groundAt, addModelToStage, addSfxToTimeline, addVfxToStage, dropped, onNotice, onError, t],
  );

  const handleStageDragOver = (e: ReactDragEvent<HTMLDivElement>) => {
    if (
      e.dataTransfer.types.includes(DRAG_MIME) ||
      e.dataTransfer.types.includes(STUDIO_DRAG_MIME) ||
      e.dataTransfer.types.includes("text/asset-id") ||
      Boolean(getActiveStudioDrag())
    ) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      if (!stageDragActive) setStageDragActive(true);
    }
  };

  const handleStageDragLeave = (e: ReactDragEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setStageDragActive(false);
  };

  const handleStageFallbackDrop = (e: ReactDragEvent<HTMLDivElement>) => {
    setStageDragActive(false);
    if (e.defaultPrevented) return;
    const cross = readStudioDrag(e);
    const raw = e.dataTransfer.getData(DRAG_MIME);
    if (!raw && !cross) return;
    e.preventDefault();
    clearActiveStudioDrag();
    try {
      const rect = e.currentTarget.getBoundingClientRect();
      const nx = ((e.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 10;
      const nz = ((e.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 8;
      const x = Math.round(nx * 100) / 100;
      const z = Math.round(nz * 100) / 100;
      if (cross) {
        if (cross.kind === "model" || cross.kind === "motion") {
          handleViewportDropAsset(`__sd_model__:${cross.id}`, x, z);
        } else if (cross.kind === "vfx") {
          addVfxToStage(cross.id, x, z);
        } else if (cross.kind === "sfx") {
          dropped(cross, (sfx) => addSfxToTimeline(sfx, frame));
        }
        return;
      }
      const payload = JSON.parse(raw) as DragPayload;
      if (payload.kind === "model") {
        const found = models.find((m) => m.id === payload.id);
        if (found) addModelToStage(found, x, z);
      } else if (payload.kind === "vfx") {
        addVfxToStage(payload.id, x, z);
      } else if (payload.kind === "sfx") {
        dropped(payload, (sfx) => addSfxToTimeline(sfx, frame));
      }
    } catch {
      onError?.(t("拖放数据格式无效，无法添加到场景"));
    }
  };

  const readDroppedSfx = (e: ReactDragEvent<HTMLElement>): LibrarySound | null => {
    const cross = readStudioDrag(e);
    let sound: LibrarySound | null = null;
    if (cross?.kind === "sfx") {
      clearActiveStudioDrag();
      dropped(cross, (sfx) => (sound = sfx));
      return sound;
    }
    const raw = e.dataTransfer.getData(DRAG_MIME);
    if (!raw) return null;
    try {
      const payload = JSON.parse(raw) as DragPayload;
      if (payload.kind === "sfx") dropped(payload, (sfx) => (sound = sfx));
      return sound;
    } catch {
      onError?.(t("拖放的音效数据格式无效"));
      return null;
    }
  };
  const carriesSound = (e: ReactDragEvent<HTMLElement>) =>
    e.dataTransfer.types.includes(DRAG_MIME) || e.dataTransfer.types.includes(STUDIO_DRAG_MIME) || getActiveStudioDrag()?.kind === "sfx";

  const handleAudioLaneDragOver = (e: ReactDragEvent<HTMLDivElement>) => {
    if (!carriesSound(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    setAudioDropActive(true);
  };

  const handleAudioLaneDrop = (e: ReactDragEvent<HTMLDivElement>) => {
    setAudioDropActive(false);
    setCueDropId(null);
    const sfx = readDroppedSfx(e);
    if (!sfx) return;
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const dropFrame = time.at((e.clientX - rect.left) / Math.max(1, rect.width));
    addSfxToTimeline(sfx, dropFrame);
  };

  const handleOpenDragOver = (e: ReactDragEvent<HTMLElement>, key: string) => {
    if (!carriesSound(e)) return;
    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = "copy";
    setCueDropId(key);
    setAudioDropActive(false);
  };
  const handleOpenDragLeave = (key: string) => setCueDropId((cur) => (cur === key ? null : cur));
  const handleOpenDrop = (e: ReactDragEvent<HTMLElement>, goal: Goal) => {
    setCueDropId(null);
    setAudioDropActive(false);
    const sfx = readDroppedSfx(e);
    if (!sfx) return;
    e.preventDefault();
    e.stopPropagation();
    giveSound(goal, sfx);
  };

  /* ---------- AI frame-targeted director edit ---------- */
  const applyAiFrameEditResult = useCallback(
    (res: AiFrameEditResponse): number => {
      let applied = 0;
      const done = (result: CommandResult) => {
        if (!result.ok) throw new Error(result.error ?? t("场景没有改动。"));
        applied++;
      };
      for (const { id, ...patch } of res.vfxPatches) done(studio.update(id, patch));
      for (const { id, ...patch } of res.actorPatches) done(studio.updateActor(id, patch));
      for (const { id, ...patch } of res.audioPatches) done(studio.updateAudio(id, patch));
      if (res.audioCues.length) done(studio.mergeAudioCues(res.audioCues));
      res.audioToAdd.forEach(({ id: _id, ...sound }, i) => {
        if (!studio.addAudio(sound)) throw new Error(t("音效「{name}」没有放上时间轴", { name: String(sound.name ?? sound.audioId) }));
        if (!i) audition(sound.url);
        applied++;
      });
      return applied;
    },
    [studio, audition, t],
  );

  const executeAiFrameEdit = useCallback(
    async (targetFrame: number, instruction: string, alsoRecordNote: boolean, screenshotDataUrl?: string) => {
      const trimmed = instruction.trim();
      if (!trimmed) return null;
      const shown = screenshotDataUrl ?? (await captureRef.current?.(640))?.imageDataUrl;
      if (!shown) throw new Error(t("没有截到场景的画面，请等画面显示出来再试。"));
      const res = await apiJson<AiFrameEditResponse>(
        "/production/scene/ai-frame-edit",
        post({
          at: targetFrame,
          instruction: trimmed,
          pictures: [{ frame: targetFrame, image: shown }],
          fps: studio.fps,
          frames: studio.frames,
          actors: studio.actors,
          items: studio.items,
          audioClips: studio.audioClips,
          selectedItemId: studio.selectedId,
          selectedActorId,
          selectedAudioId,
        }),
      );
      const count = applyAiFrameEditResult(res);
      if (!count) throw new Error(t("未找到可应用的修改，请重新选择对象。"));
      if (alsoRecordNote) await onAddFrameNote(targetFrame, trimmed, shown);
      onNotice?.(res.summary);
      return res.summary;
    },
    [
      onAddFrameNote,
      studio.fps,
      studio.frames,
      studio.actors,
      studio.items,
      studio.audioClips,
      studio.selectedId,
      selectedActorId,
      selectedAudioId,
      applyAiFrameEditResult,
      onNotice,
      t,
    ],
  );

  const openFrameEditAt = useCallback(
    (targetFrame: number, initialInstruction = "") => {
      const clamped = time.clamp(targetFrame);
      seek(clamped);
      setSoundBoxOpen(false);
      setFrameEditPopover({ frame: clamped, instruction: initialInstruction, busy: false, summary: "" });
      // The picture is taken when the effects of that frame are ready; the note can be written meanwhile.
      void captureRef.current?.(640).then((shot) => {
        if (shot) setFrameEditPopover((open) => (open?.frame === clamped ? { ...open, screenshotDataUrl: shot.imageDataUrl } : open));
      }).catch((err: unknown) => onError?.(err instanceof Error ? err.message : t("视口截帧失败")));
    },
    [onError, seek, t, time],
  );
  /** Asks what should be heard at a frame. */
  const openSoundBox = useCallback(
    (at: number) => {
      seek(at);
      setFrameEditPopover(null);
      setSoundBoxOpen(true);
    },
    [seek],
  );

  const runAiConsole = useCallback(async () => {
    setAiConsoleBusy(true);
    setAiConsoleSummary("");
    try {
      const shot = (await captureRef.current?.(640))?.imageDataUrl;
      const summary = await executeAiFrameEdit(frame, aiConsoleText, true, shot);
      if (summary) setAiConsoleSummary(summary);
      setAiConsoleText("");
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("AI 编导指令执行失败"));
    } finally {
      setAiConsoleBusy(false);
    }
  }, [executeAiFrameEdit, frame, aiConsoleText, onError, t]);

  /* ---------- export to engines ---------- */
  /** What an export or a review is given: the scene as it stands here, under the name typed for it. */
  const exported = useCallback(
    (target: PublishTarget) => ({
      scene: studio.readWorkspace().scene,
      name: exportSceneName.trim() || studio.sceneTitle,
      target,
    }),
    [studio, exportSceneName],
  );
  const stopRequest = useRef<(() => Promise<unknown>) | null>(null);
  /** `work` gets what the person agreed to go without; it answers what is to be sent where. */
  const runExport = useCallback(
    async (target: PublishTarget, way: SceneWay, work: (agreed: { leaveOut?: unknown }) => Promise<[route: string, body: unknown]>) => {
      if (exportBusy) return;
      setExportResult(null);
      setExportBusy(target);
      const { route, stop } = stoppable(generateId());
      stopRequest.current = stop;
      try {
        const made = await askWhatToLeaveOut(async (agreed) => {
          const [to, body] = await work(agreed);
          return apiJson<SceneExported>(route(to), post(body));
        });
        if (made) setExportResult({ ...made, way });
      } catch (err) {
        if (wasStopped(err)) onNotice?.(way === "send" ? t("已停止发送，工程里和发送前一样") : t("已停止导出，没有留下文件"));
        else onError?.(err instanceof Error ? err.message : t("导出失败"));
      } finally {
        stopRequest.current = null;
        setExportStopping(false);
        setExportBusy(null);
      }
    },
    [exportBusy, onError, onNotice, t],
  );
  /** Ends the export or the sending under way. It is over when that answers, which is after everything was put back. */
  const stopExport = useCallback(async () => {
    setExportStopping(true);
    try {
      await stopRequest.current?.();
    } catch (err) {
      setExportStopping(false);
      onError?.(err instanceof Error ? err.message : t("操作失败，请重试。"));
    }
  }, [onError, t]);
  const exportScene = useCallback(
    (target: PublishTarget, format: Exclude<SceneWay, "send">) => runExport(target, format, async (agreed) =>
      ["/production/scene/export", { ...exported(target), ...(studio.stored ? { sceneId: studio.stored.id } : {}), format, ...agreed }]),
    [runExport, exported, studio],
  );
  /** `replaces` is asked again right before, so that one started early does not add a second copy. */
  const sendScene = useCallback(
    (target: PublishTarget, projectPath: string, replaces: () => Promise<string | null>) => runExport(target, "send", async (agreed) => {
      const { target: _target, ...asked } = exported(target);
      return ["/production/scene/send/" + target, { ...asked, sceneId: studio.stored!.id, projectPath, replaces: await replaces(), ...agreed }];
    }),
    [runExport, exported, studio],
  );

  /* The scene workflow samples frames of the current stage for review (frame notes go to the AI frame edit) and then
     exports the same project. */
  const handleReviewThenExport = useCallback(
    async (target: PublishTarget) => {
      const asked = exported(target);
      setExportResult(null);
      try {
        const workflow = await workflowWithoutForm("scene");
        await askWhatToLeaveOut((agreed) => startStudioRun(workflow, { deliver: { ...asked, ...agreed } }, asked.name));
      } catch (err) {
        onError?.(err instanceof Error ? err.message : t("整包导出失败"));
      }
    },
    [exported, onError, t],
  );

  /** Says that a run of the scene workflow is over, and where the package lies when it exported one. */
  const runFinished = useCallback((run: WorkflowRunDetail) => {
    onNotice?.(runNotice(run, t("场景已更新")));
    if (run.digest?.path) setExportResult({ ...(run.digest as unknown as SceneExported), way: "project" });
  }, [onNotice, t]);

  const copyExportPath = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(exportResult?.open ?? exportResult?.path ?? "");
      setCopiedPath(true);
      setTimeout(() => setCopiedPath(false), 1800);
    } catch {
      onError?.(t("复制失败，请手动选择下方路径。"));
    }
  }, [exportResult, onError, t]);

  /* ---------- timeline scrubbing, clip dragging, resizing ---------- */
  const scrubFromClientX = useCallback(
    (clientX: number) => {
      const el = rulerTrackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      seek(time.at((clientX - rect.left) / rect.width));
    },
    [seek, time],
  );

  useEffect(() => {
    const onMove = (e: PointerEvent) => {
      if (scrubbingRef.current) {
        scrubFromClientX(e.clientX);
        return;
      }
      if (resizingRef.current) {
        const dy = resizingRef.current.startY - e.clientY;
        setTimelineHeight(Math.max(152, Math.min(420, resizingRef.current.startH + dy)));
        return;
      }
      if (draggingClip) {
        const dx = e.clientX - draggingClip.startX;
        const deltaFrames = Math.round((dx / Math.max(1, draggingClip.laneWidth)) * time.span);
        const nextFrame = time.clamp(draggingClip.initialStartFrame + deltaFrames);
        if (Math.abs(dx) > 3 || nextFrame !== draggingClip.previewStartFrame) {
          setDraggingClip((prev) => (prev ? { ...prev, previewStartFrame: nextFrame, moved: true } : null));
        }
      }
    };
    const onUp = () => {
      if (scrubbingRef.current) scrubbingRef.current = false;
      if (resizingRef.current) resizingRef.current = null;
      if (draggingClip) {
        if (draggingClip.moved && draggingClip.previewStartFrame !== draggingClip.initialStartFrame) {
          if (draggingClip.kind === "actor") {
            studio.updateActor(draggingClip.id, { startFrame: draggingClip.previewStartFrame });
          } else if (draggingClip.kind === "vfx") {
            studio.update(draggingClip.id, { startFrame: draggingClip.previewStartFrame });
          } else if (draggingClip.kind === "audio") {
            studio.updateAudio(draggingClip.id, { startFrame: draggingClip.previewStartFrame });
          } else {
            studio.updateAudioCue(draggingClip.id, { startFrame: draggingClip.previewStartFrame });
          }
        }
        setDraggingClip(null);
      }
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [draggingClip, scrubFromClientX, studio, time]);

  const beginClipDrag = (
    e: ReactPointerEvent<HTMLElement>,
    kind: DraggingTimelineClip["kind"],
    id: string,
    initialStartFrame: number,
  ) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    const lane = e.currentTarget.parentElement;
    const laneWidth = lane?.getBoundingClientRect().width ?? 600;
    if (kind === "actor") selectActor(id);
    else if (kind === "vfx") selectVfx(id);
    else if (kind === "audio") selectAudio(id);
    else selectCue(id);
    setDraggingClip({ kind, id, initialStartFrame, previewStartFrame: initialStartFrame, startX: e.clientX, laneWidth, moved: false });
  };

  const beginScrub = (e: ReactPointerEvent<HTMLElement>) => {
    if (e.button !== 0) return;
    scrubbingRef.current = true;
    scrubFromClientX(e.clientX);
  };

  const beginTimelineResize = (e: ReactPointerEvent<HTMLElement>) => {
    resizingRef.current = { startY: e.clientY, startH: timelineHeight };
  };

  const clipStart = (kind: DraggingTimelineClip["kind"], id: string, start: number) =>
    draggingClip?.kind === kind && draggingClip.id === id ? draggingClip.previewStartFrame : start;

  const selectedItemHold: HoldMode = selectedItem?.socketBinding?.mode ?? "follow";

  /** Writes the scene back to where it came from. One that is in no library yet is asked for its name. */
  const save = useCallback(async () => {
    if (!studio.stored) setDocDialog("save");
    else if (await studio.saveScene(studio.sceneTitle)) onNotice?.(t("场景已保存"));
    else setDocDialog("library");
  }, [studio, onNotice, t]);

  /* ---------- context menus ---------- */
  const openActorContextMenu = useCallback(
    (e: ReactMouseEvent, actor: SceneActor) => {
      selectActor(actor.id);
      openContextMenu(e, [
        { type: "header", label: t("角色 · {name}", { name: actor.name }) },
        {
          label: t("选中并检视属性"),
          icon: <SlidersHorizontal size={13} />,
          onClick: () => {
            selectActor(actor.id);
            revealInspector();
          },
        },
        {
          label: t("对齐起始帧到播放头 (F{frame})", { frame: fNum(frame) }),
          icon: <Film size={13} />,
          onClick: () => {
            studio.updateActor(actor.id, { startFrame: frame });
            onNotice?.(t("已将「{name}」起始帧对齐到 F{frame}", { name: actor.name, frame: fNum(frame) }));
          },
        },
        {
          label: t("复位坐标到舞台原点 (0, 0, 0)"),
          icon: <RotateCcw size={13} />,
          onClick: () => {
            studio.updateActor(actor.id, { x: 0, y: 0, z: 0, rotation: 0 });
            onNotice?.(t("已将「{name}」复位到舞台原点", { name: actor.name }));
          },
        },
        {
          label: t("复制角色副本"),
          icon: <Copy size={13} />,
          onClick: async () => {
            const newId = await studio.addActor({
              assetId: actor.assetId,
              name: t("{name} 副本", { name: actor.name }),
              role: actor.role,
              x: Number((actor.x + 1.1).toFixed(2)),
              y: actor.y,
              z: Number((actor.z + 0.6).toFixed(2)),
              rotation: actor.rotation,
              scale: actor.scale,
              clipIndex: actor.clipIndex,
              speed: actor.speed,
              loop: actor.loop,
              startFrame: actor.startFrame,
              visible: actor.visible,
              pivot: actor.pivot,
              events: actor.events,
              sounds: actor.sounds,
            }, onError);
            if (newId) selectActor(newId);
          },
        },
        { type: "divider" },
        {
          label: actor.visible ? t("在舞台中隐藏") : t("在舞台中显示"),
          icon: actor.visible ? <EyeOff size={13} /> : <Eye size={13} />,
          onClick: () => studio.updateActor(actor.id, { visible: !actor.visible }),
        },
        {
          label: t("给它加一个声音"),
          icon: <Music size={13} />,
          onClick: () => showSound(actor.id, null),
        },
        {
          label: t("AI 在起始帧 F{frame} 定点修改", { frame: fNum(actor.startFrame) }),
          icon: <MessageSquarePlus size={13} />,
          onClick: () => openFrameEditAt(actor.startFrame),
        },
        { type: "divider" },
        {
          label: t("移除角色"),
          icon: <Trash2 size={13} />,
          danger: true,
          onClick: () => {
            remove("actor", actor.id);
            if (selectedActorId === actor.id) setSelectedActorId(null);
          },
        },
      ]);
    },
    [selectActor, revealInspector, frame, studio, remove, onNotice, onError, showSound, openFrameEditAt, selectedActorId, t],
  );

  const openVfxContextMenu = useCallback(
    (e: ReactMouseEvent, item: SceneItem) => {
      selectVfx(item.id);
      const targetActor = selectedActor;
      const expanded = Boolean(expandedVfx[item.id]);
      openContextMenu(e, [
        { type: "header", label: t("特效 · {name}", { name: item.name }) },
        {
          label: t("选中并检视参数"),
          icon: <SlidersHorizontal size={13} />,
          onClick: () => {
            selectVfx(item.id);
            revealInspector();
          },
        },
        {
          label: t("对齐触发帧到播放头 (F{frame})", { frame: fNum(frame) }),
          icon: <Film size={13} />,
          onClick: () => {
            studio.update(item.id, { startFrame: frame });
            onNotice?.(t("已将「{name}」触发帧对齐到 F{frame}", { name: item.name, frame: fNum(frame) }));
          },
        },
        {
          label: t("展开/收起子图层"),
          icon: expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />,
          onClick: () => setExpandedVfx((prev) => ({ ...prev, [item.id]: !prev[item.id] })),
        },
        {
          label: t("复制一份特效"),
          icon: <Copy size={13} />,
          onClick: () => studio.duplicate(item.id),
        },
        ...(item.socketBinding
          ? [
              {
                label: t("解除骨骼绑定 ({bone})", { bone: item.socketBinding.boneName }),
                icon: <Link2 size={13} />,
                onClick: () => {
                  studio.update(item.id, { socketBinding: null });
                  onNotice?.(t("已解除「{name}」的骨骼绑定", { name: item.name }));
                },
              },
            ]
          : targetActor
            ? [
                {
                  label: t("挂载到选中角色「{name}」骨骼…", { name: targetActor.name }),
                  icon: <Link2 size={13} />,
                  onClick: () => {
                    setNearbyAttach({
                      itemId: item.id,
                      itemName: item.name,
                      actorId: targetActor.id,
                      actorName: targetActor.name,
                    });
                    revealInspector();
                  },
                },
              ]
            : []),
        { type: "divider" },
        {
          label: item.visible ? t("隐藏此特效") : t("显示此特效"),
          icon: item.visible ? <EyeOff size={13} /> : <Eye size={13} />,
          onClick: () => studio.update(item.id, { visible: !item.visible }),
        },
        {
          label: t("给它加一个声音"),
          icon: <Music size={13} />,
          onClick: () => showSound(item.id, null),
        },
        {
          label: t("AI 在触发帧 F{frame} 定点优化", { frame: fNum(item.startFrame) }),
          icon: <MessageSquarePlus size={13} />,
          onClick: () => openFrameEditAt(item.startFrame),
        },
        { type: "divider" },
        {
          label: t("删除特效"),
          icon: <Trash2 size={13} />,
          danger: true,
          onClick: () => remove("item", item.id),
        },
      ]);
    },
    [selectVfx, revealInspector, studio, selectedActor, remove, frame, expandedVfx, onNotice, showSound, openFrameEditAt, t],
  );

  const openAudioContextMenu = useCallback(
    (e: ReactMouseEvent, clip: SceneAudioClip) => {
      selectAudio(clip.id);
      openContextMenu(e, [
        { type: "header", label: t("音效 · {name}", { name: tcName(clip.name) }) },
        {
          label: t("立即试听"),
          icon: <Play size={13} />,
          onClick: () => audition(clip.url, clip.volume),
        },
        {
          label: t("对齐起始帧到播放头 (F{frame})", { frame: fNum(frame) }),
          icon: <Film size={13} />,
          onClick: () => {
            studio.updateAudio(clip.id, { startFrame: frame });
            onNotice?.(t("已将「{name}」对齐到 F{frame}", { name: tcName(clip.name), frame: fNum(frame) }));
          },
        },
        {
          label: t("复制音轨副本"),
          icon: <Copy size={13} />,
          onClick: () => {
            const newId = studio.addAudio({
              audioId: clip.audioId,
              name: t("{name} 副本", { name: clip.name }),
              url: clip.url,
              startFrame: time.clamp(clip.startFrame + 15),
              durationSec: clip.durationSec,
              volume: clip.volume,
              muted: clip.muted,
              category: clip.category,
              prompt: clip.prompt,
              waveform: clip.waveform,
            });
            if (newId) selectAudio(newId);
          },
        },
        ...(clip.by ? [{ label: t("看它来自哪个声音"), icon: <Link2 size={13} />, onClick: () => showSound(clip.by!.row, clip.by!.sound) }] : []),
        { type: "divider" },
        {
          label: clip.muted ? t("取消静音") : t("静音此音轨"),
          icon: clip.muted ? <Volume2 size={13} /> : <VolumeX size={13} />,
          onClick: () => studio.updateAudio(clip.id, { muted: !clip.muted }),
        },
        { type: "divider" },
        {
          label: t("删除音轨"),
          icon: <Trash2 size={13} />,
          danger: true,
          onClick: () => removeClip(clip),
        },
      ]);
    },
    [selectAudio, frame, time, studio, audition, removeClip, showSound, onNotice, t],
  );

  const openRulerContextMenu = useCallback(
    (e: ReactMouseEvent<HTMLElement>) => {
      const el = rulerTrackRef.current;
      let targetFrame = frame;
      if (el) {
        const rect = el.getBoundingClientRect();
        if (rect.width > 0) targetFrame = time.at((e.clientX - rect.left) / rect.width);
      }
      openContextMenu(e, [
        { type: "header", label: t("时间轴 · F{frame} ({clock})", { frame: fNum(targetFrame), clock: time.clock(targetFrame) }) },
        {
          label: t("跳转播放头到 F{frame}", { frame: fNum(targetFrame) }),
          icon: <Crosshair size={13} />,
          onClick: () => {
            setPlaying(false);
            setFrame(targetFrame);
          },
        },
        {
          label: t("在 F{frame} 发起 AI 定点修改 / 批注", { frame: fNum(targetFrame) }),
          icon: <MessageSquarePlus size={13} />,
          onClick: () => openFrameEditAt(targetFrame),
        },
        {
          label: t("在 F{frame} 加一个声音…", { frame: fNum(targetFrame) }),
          icon: <Music size={13} />,
          onClick: () => openSoundBox(targetFrame),
        },
        { type: "divider" },
        {
          label: drawer === "assets" ? t("收起内容浏览器") : t("打开内容浏览器添加资产"),
          icon: <FolderOpen size={13} />,
          onClick: () => setDrawer((d) => (d === "assets" ? "outline" : "assets")),
        },
        {
          label: playing ? t("暂停播放") : t("开始播放"),
          icon: playing ? <Pause size={13} /> : <Play size={13} />,
          shortcut: "Space",
          onClick: () => setPlaying((p) => !p),
        },
      ]);
    },
    [frame, time, setPlaying, setFrame, openFrameEditAt, openSoundBox, drawer, playing, t],
  );

  /** Context menu of a lane at the clicked frame (notes lane, VFX sub-layer). */
  const laneFrameAt = (e: ReactMouseEvent<HTMLElement>, lane: HTMLElement | null): number => {
    if (!lane) return frame;
    const rect = lane.getBoundingClientRect();
    if (rect.width > 0 && e.clientX >= rect.left && e.clientX <= rect.right) {
      return time.at((e.clientX - rect.left) / rect.width);
    }
    return frame;
  };

  const openTrackMenu = useCallback(
    (e: ReactMouseEvent, track: "motion" | "vfx" | "sfx" | "notes") => {
      if (track === "motion") {
        openContextMenu(e, [
          { type: "header", label: t("角色动作轨 (Motion)") },
          { label: t("从内容浏览器添加 3D 角色 / 模型"), icon: <Plus size={13} />, onClick: () => openAssets("models") },
          { label: t("浏览带骨骼动作角色"), icon: <UserCheck size={13} />, onClick: () => openAssets("animated") },
          ...(onOpenTab
            ? [{ label: t("前往动作工坊生成新动作"), icon: <Sparkles size={13} />, onClick: () => onOpenTab("motion") }]
            : []),
        ]);
      } else if (track === "vfx") {
        openContextMenu(e, [
          { type: "header", label: t("特效分层轨 (VFX)") },
          { label: t("从内容浏览器添加 VFX 特效"), icon: <Plus size={13} />, onClick: () => openAssets("vfx") },
          ...(studio.items.length > 0
            ? [
                {
                  label: t("展开全部特效子图层"),
                  icon: <ChevronDown size={13} />,
                  onClick: () => setExpandedVfx(Object.fromEntries(studio.items.map((it) => [it.id, true]))),
                },
                { label: t("折叠全部特效子图层"), icon: <ChevronRight size={13} />, onClick: () => setExpandedVfx({}) },
              ]
            : []),
          ...(onOpenTab
            ? [{ label: t("前往特效工坊精调粒子"), icon: <Sparkles size={13} />, onClick: () => onOpenTab("vfx") }]
            : []),
        ]);
      } else if (track === "sfx") {
        openContextMenu(e, [
          { type: "header", label: t("音效波形轨 (Audio/SFX)") },
          { label: t("在 F{frame} 加一个声音…", { frame: fNum(frame) }), icon: <Music size={13} />, onClick: () => openSoundBox(frame) },
          { label: t("从内容浏览器添加 SFX 音效"), icon: <Plus size={13} />, onClick: () => openAssets("sfx") },
          ...([...studio.actors, ...studio.items].some((row) => row.sounds?.length)
            ? [{ label: t("重新分配角色和特效的声音"), icon: <RotateCcw size={13} />, onClick: () => sounds.dealAgain() }]
            : []),
          ...(studio.audioClips.length > 0
            ? [
                { type: "divider" as const },
                {
                  label: t("全部音轨取消静音"),
                  icon: <Volume2 size={13} />,
                  onClick: () => studio.muteAudio(studio.audioClips, false),
                },
                {
                  label: t("全部音轨静音"),
                  icon: <VolumeX size={13} />,
                  onClick: () => studio.muteAudio(studio.audioClips, true),
                },
              ]
            : []),
          ...(studio.audioCues.length > 0
            ? [
                { type: "divider" as const },
                {
                  label: t("清除全部空位"),
                  icon: <Trash2 size={13} />,
                  danger: true,
                  onClick: () => studio.clearAudioCues(),
                },
              ]
            : []),
          ...(onOpenTab
            ? [{ label: t("前往音效工坊设计新音效"), icon: <Music size={13} />, onClick: () => onOpenTab("sfx") }]
            : []),
        ]);
      } else {
        const lane = (e.currentTarget as HTMLElement).classList.contains("tl-lane") ? (e.currentTarget as HTMLElement) : null;
        const clickedF = laneFrameAt(e as ReactMouseEvent<HTMLElement>, lane);
        openContextMenu(e, [
          { type: "header", label: t("帧批注轨 · F{frame}", { frame: fNum(clickedF) }) },
          {
            label: t("在 F{frame} 添加批注 / AI 修改", { frame: fNum(clickedF) }),
            icon: <MessageSquarePlus size={13} />,
            onClick: () => openFrameEditAt(clickedF),
          },
          {
            label: t("跳转播放头到 F{frame}", { frame: fNum(clickedF) }),
            icon: <Crosshair size={13} />,
            onClick: () => {
              setPlaying(false);
              setFrame(clickedF);
            },
          },
        ]);
      }
    },
    [openAssets, onOpenTab, studio, sounds, openSoundBox, openFrameEditAt, setPlaying, setFrame, frame, time, t],
  );

  const openNoteMenu = useCallback(
    (e: ReactMouseEvent, group: { frame: number; notes: FrameNote[]; latest: FrameNote }) => {
      const fCode = `F${fNum(group.frame)}`;
      const multi = group.notes.length > 1;
      openContextMenu(e, [
        {
          type: "header",
          label: multi ? t("帧批注 · {frame}（共 {n} 条）", { frame: fCode, n: group.notes.length }) : t("帧批注 · {frame}", { frame: fCode }),
        },
        {
          label: t("跳转到 {frame}", { frame: fCode }),
          icon: <Crosshair size={13} />,
          onClick: () => {
            setPlaying(false);
            setFrame(group.frame);
          },
        },
        {
          label: t("编辑并执行 AI 定点修改"),
          icon: <MessageSquarePlus size={13} />,
          onClick: () => openFrameEditAt(group.frame, group.latest.comment),
        },
        { type: "divider" },
        ...(multi
          ? [
              ...group.notes.map((n, idx) => ({
                label: t("删除 #{index}：{comment}", { index: String(idx + 1), comment: `${n.comment.slice(0, 18)}${n.comment.length > 18 ? "…" : ""}` }),
                icon: <Trash2 size={13} />,
                danger: true,
                onClick: () => onRemoveFrameNote(n.id),
              })),
              {
                label: t("删除 {frame} 全部 {n} 条批注", { frame: fCode, n: group.notes.length }),
                icon: <Trash2 size={13} />,
                danger: true,
                onClick: () => group.notes.forEach((n) => onRemoveFrameNote(n.id)),
              },
            ]
          : [
              {
                label: t("删除此帧批注"),
                icon: <Trash2 size={13} />,
                danger: true,
                onClick: () => onRemoveFrameNote(group.latest.id),
              },
            ]),
      ]);
    },
    [setPlaying, setFrame, openFrameEditAt, onRemoveFrameNote, t],
  );

  /* ---------- live MCP control of the director ---------- */
  useEffect(() => {
    if (!controlRef) return;
    controlRef.current = {
      capture: (maxWidth = 960) => captureRef.current?.(maxWidth) ?? Promise.resolve(null),
    };
    return () => {
      controlRef.current = null;
    };
  }, [controlRef]);

  return {
    ...input,
    t,
    // time and cameras
    time, seek, track, trackPending, trackProblem, retryTrack, stageView, setStageView, viewControls, poseNow, cameraNow, takeView,
    changeScene, remove, putShots, trimShot, dropShot, cutShot, addShot, selectedShotId, selectedShot, selectShot, setSelectedShotId,
    standOnGround, centrePivot,
    // stage
    grid, setGrid, builtSet, setPending, setProblem, retrySet, interfaces, interfacesPending, interfaceProblems, quality, changeQuality, frameAllKey, setFrameAllKey, stageDragActive, audioDropActive, setAudioDropActive, cueDropId, captureRef,
    // regions
    layoutRef: layout.ref, railCollapsed, railForced, toggleRail, drawer, setDrawer, toggleDrawer, openAssets,
    inspectorOpen, setInspectorOpen, inspectorTab, setInspectorTab, assetsTab, setAssetsTab,
    docDialog, setDocDialog, save, collapsedSections, toggleSection,
    // outline & selection
    outlinerOpen, setOutlinerOpen, selectedActorId, setSelectedActorId, selectedAudioId, setSelectedAudioId,
    soloLayer, setSoloLayer, actorMeta, handleActorMeta, expandedVfx, setExpandedVfx,
    nearbyAttach, setNearbyAttach,
    selectedItem, selectedActor, selectedAudio, selectVfx, selectActor, selectAudio, selectNothing,
    selectedItemHold, unboundItems,
    // library
    models, modelsLoading, sfxLibrary, sfxLoading, soundGone, searchQuery, setSearchQuery,
    // sounds
    audition, adjust, putSounds, showSound, soundAsked, setSoundAsked, giveSound, askSound, wantAt, removeClip, rowOf, soundBoxOpen, setSoundBoxOpen, openSoundBox,
    selectedCue, selectCue, readDroppedSfx, carriesSound,
    vfxCatFilter, setVfxCatFilter, allVfxAssets, collapsedModels, filteredModels, filteredVfx, filteredSfx,
    animatedModelsCount, refreshModels, refreshSfxLibrary,
    // actions
    addModelToStage, addVfxToStage, addSfxToTimeline, applyVfxBinding, putBinding, startAssetDrag,
    handleViewportDropAsset, handleStageDragOver, handleStageDragLeave, handleStageFallbackDrop,
    handleAudioLaneDragOver, handleAudioLaneDrop, handleOpenDragOver, handleOpenDragLeave, handleOpenDrop,
    executeAiFrameEdit, openFrameEditAt,
    // export
    exportBusy, exportSceneName, setExportSceneName, exportResult, copiedPath, copyExportPath,
    exportScene, sendScene, stopExport, exportStopping, handleReviewThenExport, runFinished,
    // AI console & popovers
    aiConsoleText, setAiConsoleText, aiConsoleBusy, aiConsoleSummary, runAiConsole,
    frameEditPopover, setFrameEditPopover,
    // timeline
    timelineCollapsed, setTimelineCollapsed, timelineHeight, timelineZoom, setTimelineZoom,
    rulerTrackRef, beginScrub, beginTimelineResize, beginClipDrag, clipStart, groupedFrameNotes,
    // menus
    openActorContextMenu, openVfxContextMenu, openAudioContextMenu, openRulerContextMenu, openTrackMenu,
    openNoteMenu, laneFrameAt,
  };
}

export type Director = ReturnType<typeof useDirector>;

export const DirectorContext = createContext<Director | null>(null);

export function useDirectorContext(): Director {
  const d = useContext(DirectorContext);
  if (!d) throw new Error("DirectorContext missing");
  return d;
}
