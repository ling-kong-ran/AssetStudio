import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type Dispatch,
  type DragEvent as ReactDragEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type SetStateAction,
} from "react";
import { projectDraftKey } from "../projects";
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
  Wand2,
} from "lucide-react";
import { openContextMenu } from "../ContextMenu";
import {
  STUDIO_DRAG_MIME,
  clearActiveStudioDrag,
  getActiveStudioDrag,
  readStudioDrag,
} from "../studioDragBridge";
import type { CaptureViewport, DirectorCameraPreset, StageQuality } from "../Viewport";
import { isShowcase } from "../stageEnvironments";
import { sceneAudioEngine } from "../audioEngine";
import { apiJson, errorCode, errorPayload, post, type PublishTarget } from "../coreApi";
import { presetAsAsset, isPresetId, type PresetAsset } from "../vfxPresets";
import { useVfxPresets } from "../useVfxPresets";
import { presetDescription, presetErrorText, presetName } from "../presets";
import type { ActorMeta } from "../sceneActors";
import { FPS, LAST_FRAME } from "../sceneLimits";
import { startStudioRun } from "../workflow/start";
import { chosenWorkflow } from "../workflow/definitions";
import { foleyActor } from "../sceneFoley";
import { cuesFrom, filledCueKeys, type FoleyCue } from "./foleyCues";
import type { Asset, AudioCategory, SceneActor, SceneAudioClip, SceneItem, VfxCategory } from "../types";
import { askWhatToLeaveOut } from "./leaveOut";
import type { SoundClass, SoundSpec, UnreadableSfx } from "../sfx/model";
import type { FrameNote } from "../useFrameNotes";
import { collapseAssetLineages, type ProductionAsset } from "../useProduction";
import type { useStudio } from "../useStudio";
import { contentIncludes, formatFixed, tcName, useT } from "../i18n";
import {
  BIND_MODE_STORAGE_KEY,
  BINDING_MODE_OPTIONS,
  CAMERA_PRESETS,
  DRAG_MIME,
  ENVIRONMENT_PRESETS,
  ENV_STORAGE_KEY,
  QUALITY_STORAGE_KEY,
  CINEMATIC_STORAGE_KEY,
  RAIL_STORAGE_KEY,
  SECTIONS_STORAGE_KEY,
  clampFrame,
  defaultWaveform,
  fNum,
  formatClock,
  framesPerLane,
  inferActorRole,
  isAnimatedModel,
  parseEnvironmentId,
  STAGE_ENVIRONMENT_IDS,
  readSfxEntry,
  ratioToFrame,
  readStoredMap,
  sanitizeActorPatch,
  sanitizeAudioPatch,
  sanitizeItemPatch,
  writeStored,
  type AiFrameEditResponse,
  type AssetsTab,
  type DragPayload,
  type DraggingTimelineClip,
  type DrawerId,
  type ExportBundleResponse,
  type FrameEditPopover,
  type InspectorTab,
  type NearbyAttachSuggestion,
  type SfxLibraryEntry,
  type StageEnvironmentId,
  type VfxBindingMode,
} from "./model";

export interface SceneDirectorControlHandle {
  capture: CaptureViewport;
  applyControl: (command: Record<string, unknown>) => Promise<{ ok: boolean; error?: string; data?: unknown }>;
}

export interface IncomingSfxPayload {
  id: string;
  name: string;
  url: string;
  durationSec: number;
  targetFrame?: number;
  seq: number;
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
  onOpenTab?: (tab: "model" | "motion" | "vfx" | "sfx") => void;
  incomingSfx?: IncomingSfxPayload | null;
  compactSplit: boolean;
  controlRef?: React.MutableRefObject<SceneDirectorControlHandle | null>;
}

/** State and actions of the scene director. The regions read it through DirectorContext. */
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
    incomingSfx,
    compactSplit,
    controlRef,
  } = input;
  const t = useT();

  /* ---------- stage: environment, camera, guides ---------- */
  const invalidStoredEnvRef = useRef<string | null>(null);
  const [environment, setEnvironment] = useState<StageEnvironmentId>(() => {
    const stored = readStoredMap<string>(projectDraftKey(ENV_STORAGE_KEY), "");
    if (!stored) return "studio";
    const parsed = parseEnvironmentId(stored);
    if (!parsed) {
      invalidStoredEnvRef.current = stored;
      return "studio";
    }
    return parsed;
  });
  useEffect(() => {
    if (!invalidStoredEnvRef.current) return;
    const bad = invalidStoredEnvRef.current;
    invalidStoredEnvRef.current = null;
    onError?.(
      t("保存的舞台环境无效：{env}（可选：{allowed}）", {
        env: bad,
        allowed: STAGE_ENVIRONMENT_IDS.join(", "),
      }),
    );
  }, [onError, t]);
  const [stageQuality, setStageQuality] = useState<StageQuality>(() =>
    readStoredMap<string>(QUALITY_STORAGE_KEY, "high") === "balanced" ? "balanced" : "high",
  );
  const [stageCinematic, setStageCinematic] = useState<boolean>(() => readStoredMap<boolean>(CINEMATIC_STORAGE_KEY, true) !== false);
  const [cameraPreset, setCameraPreset] = useState<DirectorCameraPreset>("director");
  const [cameraPresetSeq, setCameraPresetSeq] = useState(1);
  const [cinemaMask, setCinemaMask] = useState(true);
  // Studio keeps the grid on by default; the five showcase stages default to off.
  const [gridByKind, setGridByKind] = useState({ studio: true, showcase: false });
  const gridKind = isShowcase(environment) ? "showcase" : "studio";
  const grid = gridByKind[gridKind];
  const setGrid = useCallback<Dispatch<SetStateAction<boolean>>>(
    (next) =>
      setGridByKind((prev) => ({
        ...prev,
        [gridKind]: typeof next === "function" ? next(prev[gridKind]) : next,
      })),
    [gridKind],
  );
  const [resetKey, setResetKey] = useState(0);
  const [frameAllKey, setFrameAllKey] = useState(0);
  const [stageDragActive, setStageDragActive] = useState(false);
  const [audioDropActive, setAudioDropActive] = useState(false);
  const [cueDropId, setCueDropId] = useState<string | null>(null);
  const captureRef = useRef<CaptureViewport | null>(null);

  /* ---------- regions: rail, drawer, inspector, desk ---------- */
  // The rail preference persists; inside split view the rail starts collapsed and does not touch the preference.
  const [railPref, setRailPref] = useState<boolean>(() => readStoredMap<boolean>(RAIL_STORAGE_KEY, false));
  const [compactRailOpen, setCompactRailOpen] = useState(false);
  const railCollapsed = compactSplit ? !compactRailOpen : railPref;
  const toggleRail = useCallback(() => {
    if (compactSplit) setCompactRailOpen((v) => !v);
    else setRailPref((v) => !v);
  }, [compactSplit]);
  const [drawer, setDrawer] = useState<DrawerId | null>(compactSplit ? null : "outline");
  const [inspectorOpen, setInspectorOpen] = useState(!compactSplit);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("inspector");
  const [assetsTab, setAssetsTab] = useState<AssetsTab>("models");
  const [docDialog, setDocDialog] = useState<"save" | "library" | "history" | null>(null);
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

  useEffect(() => writeStored(RAIL_STORAGE_KEY, railPref), [railPref]);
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
  const [soloLayer, setSoloLayer] = useState<{ itemId: string; layerId: string } | null>(null);
  const [actorMeta, setActorMeta] = useState<Record<string, ActorMeta>>({});
  const [expandedVfx, setExpandedVfx] = useState<Record<string, boolean>>({});
  const [bindingModes, setBindingModes] = useState<Record<string, VfxBindingMode>>(() =>
    readStoredMap<Record<string, VfxBindingMode>>(projectDraftKey(BIND_MODE_STORAGE_KEY), {}),
  );
  const [audioLinks, setAudioLinks] = useState<
    Record<string, { targetKind: "actor" | "vfx"; targetId: string }>
  >({});
  const [nearbyAttach, setNearbyAttach] = useState<NearbyAttachSuggestion | null>(null);

  /* ---------- asset library ---------- */
  const [models, setModels] = useState<ProductionAsset[]>([]);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [sfxLibrary, setSfxLibrary] = useState<SfxLibraryEntry[]>([]);
  const [sfxClasses, setSfxClasses] = useState<SoundClass[]>([]);
  const foleyCues = studio.audioCues;
  const [sfxLoading, setSfxLoading] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [vfxCatFilter, setVfxCatFilter] = useState<"all" | VfxCategory>("all");

  /* ---------- async director & export ---------- */
  const [autoFoleyBusy, setAutoFoleyBusy] = useState(false);
  const [quickSfxBusy, setQuickSfxBusy] = useState(false);
  const [exportBusy, setExportBusy] = useState<PublishTarget | null>(null);
  const [exportSceneName, setExportSceneName] = useState(studio.sceneTitle || t("未命名关卡场景"));
  const [exportResult, setExportResult] = useState<ExportBundleResponse | null>(null);
  const [copiedPath, setCopiedPath] = useState(false);

  /* ---------- timeline desk ---------- */
  const [timelineCollapsed, setTimelineCollapsed] = useState(false);
  // SPEC §3: the desk is 230 high; on short windows it starts lower so the stage keeps its picture.
  const [timelineHeight, setTimelineHeight] = useState(() =>
    typeof window !== "undefined" && window.innerHeight < 800 ? 196 : 230,
  );
  const [timelineZoom, setTimelineZoom] = useState(1);
  const [draggingClip, setDraggingClip] = useState<DraggingTimelineClip | null>(null);
  const rulerTrackRef = useRef<HTMLDivElement | null>(null);
  const scrubbingRef = useRef(false);
  const resizingRef = useRef<{ startY: number; startH: number } | null>(null);

  /* ---------- popovers: AI frame edit, inline foley, AI console ---------- */
  const [frameEditPopover, setFrameEditPopover] = useState<FrameEditPopover | null>(null);
  const [inlineFoleyOpen, setInlineFoleyOpen] = useState(false);
  const [inlineFoleyPrompt, setInlineFoleyPrompt] = useState("");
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

  // The user's own effects, then the cloud catalogue of finished presets (src/vfxPresets.ts).
  const { presets: vfxPresets } = useVfxPresets();
  const allVfxAssets = useMemo<PresetAsset[]>(
    () => [...studio.customAssets, ...vfxPresets.map(presetAsAsset)],
    [studio.customAssets, vfxPresets],
  );

  const groupedFrameNotes = useMemo(() => {
    const byFrame = new Map<number, FrameNote[]>();
    for (const note of frameNotes) {
      const f = clampFrame(note.frame);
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
  }, [frameNotes]);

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

  const activeEnvInfo = ENVIRONMENT_PRESETS.find((e) => e.id === environment) ?? ENVIRONMENT_PRESETS[0];
  const activeCamInfo = CAMERA_PRESETS.find((c) => c.id === cameraPreset) ?? CAMERA_PRESETS[0];

  /* ---------- persistence ---------- */
  useEffect(() => writeStored(projectDraftKey(ENV_STORAGE_KEY), environment), [environment]);
  useEffect(() => writeStored(QUALITY_STORAGE_KEY, stageQuality), [stageQuality]);
  useEffect(() => writeStored(CINEMATIC_STORAGE_KEY, stageCinematic), [stageCinematic]);
  useEffect(() => writeStored(projectDraftKey(BIND_MODE_STORAGE_KEY), bindingModes), [bindingModes]);

  useEffect(() => {
    setExportSceneName(studio.sceneTitle || t("未命名关卡场景"));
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

  const refreshSfxLibrary = useCallback(async () => {
    setSfxLoading(true);
    try {
      const res = await apiJson<{ items: Record<string, unknown>[]; unreadable: UnreadableSfx[] }>("/production/sfx/library");
      const parsed: SfxLibraryEntry[] = [], skipped: string[] = [];
      for (const raw of res.items) {
        try {
          parsed.push(readSfxEntry(raw));
        } catch (err) {
          skipped.push(t("{name}（{reason}）", { name: String(raw.name || raw.id), reason: err instanceof Error ? err.message : String(err) }));
        }
      }
      setSfxLibrary(parsed);
      if (res.unreadable.length) {
        onNotice?.(t("音效库里无法读取、没有列出的记录：{n}。可在音效工坊的「我的音效」中查看或删除。", { n: res.unreadable.length }));
      }
      if (skipped.length) onError?.(t("音效库有 {n} 个音效无法读取，已跳过：{rows}", { n: skipped.length, rows: skipped.join(" · ") }));
    } catch (err) {
      setSfxLibrary([]);
      onError?.(err instanceof Error ? err.message : t("加载音效库失败"));
    } finally {
      setSfxLoading(false);
    }

    try {
      const [classRes, status] = await Promise.all([
        apiJson<{ classes: SoundClass[] }>("/production/sfx/classes"),
        apiJson<{ sources?: string[] }>("/production/sfx/status"),
      ]);
      setSfxClasses((status.sources ?? []).length ? classRes.classes : []);
    } catch (err) {
      setSfxClasses([]);
      onError?.(err instanceof Error ? err.message : t("加载音效分类失败"));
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
    const onProjectChanged = () => {
      void refreshModels();
      void refreshSfxLibrary();
    };
    window.addEventListener("studio-assets-changed", onAssetsChanged);
    window.addEventListener("studio-audio-changed", onAudioChanged);
    window.addEventListener("studio-project-changed", onProjectChanged);
    window.addEventListener("studio-project-items-changed", onProjectChanged);
    return () => {
      window.removeEventListener("studio-assets-changed", onAssetsChanged);
      window.removeEventListener("studio-audio-changed", onAudioChanged);
      window.removeEventListener("studio-project-changed", onProjectChanged);
      window.removeEventListener("studio-project-items-changed", onProjectChanged);
    };
  }, [refreshModels, refreshSfxLibrary]);

  /* ---------- selection ---------- */
  const revealInspector = useCallback(() => {
    setInspectorOpen(true);
    setInspectorTab("inspector");
  }, []);

  const selectVfx = useCallback(
    (id: string | null) => {
      studio.select(id);
      if (id) {
        setSelectedActorId(null);
        setSelectedAudioId(null);
        revealInspector();
      }
    },
    [studio, revealInspector],
  );

  const selectActor = useCallback(
    (id: string | null) => {
      setSelectedActorId(id);
      if (id) {
        studio.select(null);
        setSelectedAudioId(null);
        revealInspector();
      }
    },
    [studio, revealInspector],
  );

  const selectAudio = useCallback(
    (id: string | null) => {
      setSelectedAudioId(id);
      if (id) {
        studio.select(null);
        setSelectedActorId(null);
        revealInspector();
      }
    },
    [studio, revealInspector],
  );

  /* ---------- incoming SFX from the sound workshop ---------- */
  const lastIncomingSfxSeqRef = useRef<number>(-1);
  useEffect(() => {
    if (!incomingSfx || incomingSfx.seq === lastIncomingSfxSeqRef.current) return;
    lastIncomingSfxSeqRef.current = incomingSfx.seq;
    const targetFrame = clampFrame(incomingSfx.targetFrame ?? frame);
    const createdId = studio.addAudio({
      audioId: incomingSfx.id,
      name: incomingSfx.name,
      url: incomingSfx.url,
      startFrame: targetFrame,
      durationSec: Math.max(0.25, incomingSfx.durationSec || 1.6),
      volume: 0.9,
      muted: false,
      category: "sfx",
      waveform: defaultWaveform(incomingSfx.id + incomingSfx.name),
    });
    if (createdId) {
      studio.select(null);
      setSelectedActorId(null);
      setSelectedAudioId(createdId);
      revealInspector();
      void sceneAudioEngine.audition(incomingSfx.url, 0.9).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")));
      onNotice?.(t("已将音效「{name}」插入至第 F{frame} 帧", { name: incomingSfx.name, frame: fNum(targetFrame) }));
    }
  }, [incomingSfx, frame, studio, onNotice, t, revealInspector]);

  const handleActorMeta = useCallback((actorId: string, meta: ActorMeta) => {
    setActorMeta((prev) => ({ ...prev, [actorId]: meta }));
  }, []);

  const switchCameraPreset = useCallback((preset: DirectorCameraPreset) => {
    setCameraPreset(preset);
    setCameraPresetSeq((s) => s + 1);
  }, []);

  const resetCamera = useCallback(() => {
    setResetKey((k) => k + 1);
    setCameraPresetSeq((s) => s + 1);
  }, []);

  /* ---------- add assets to the stage ---------- */
  const addModelToStage = useCallback(
    (model: ProductionAsset, x?: number, z?: number) => {
      const idx = studio.actors.length;
      const defaultX = idx === 0 ? 0 : Number((((idx % 3) - 1) * 1.8).toFixed(2));
      const defaultZ = idx === 0 ? 0 : Number((Math.floor(idx / 3) * -1.4).toFixed(2));
      const createdId = studio.addActor({
        assetId: model.id,
        name: model.name,
        role: inferActorRole(model),
        x: x ?? defaultX,
        y: 0,
        z: z ?? defaultZ,
        rotation: 0,
        scale: 1,
        visible: true,
        clipIndex: 0,
        startFrame: 0,
        speed: 1,
        loop: true,
      });
      if (createdId) {
        selectActor(createdId);
        onNotice?.(t("已放置 3D 模型「{name}」到关卡舞台", { name: model.name }));
      }
    },
    [studio, selectActor, onNotice, t],
  );

  const addVfxToStage = useCallback(
    async (assetId: string, x = 0, z = 0, anchor?: "preview") => {
      let createdId: string | null;
      try {
        createdId = isPresetId(assetId) ? await studio.addPreset(assetId, x, z, anchor) : studio.add(assetId, x, z, anchor);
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
    [studio, allVfxAssets, frame, selectVfx, selectedActor, onNotice, t],
  );

  const addSfxToTimeline = useCallback(
    (sfx: SfxLibraryEntry, targetFrame?: number) => {
      const startFrame = clampFrame(targetFrame ?? frame);
      const createdId = studio.addAudio({
        audioId: sfx.id,
        name: sfx.name,
        url: sfx.url,
        startFrame,
        durationSec: sfx.durationSec,
        volume: 0.9,
        muted: false,
        category: sfx.category,
        prompt: sfx.prompt,
        waveform: sfx.waveform.length ? sfx.waveform : defaultWaveform(sfx.id + sfx.name),
      });
      if (createdId) {
        selectAudio(createdId);
        void sceneAudioEngine.audition(sfx.url, 0.9).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")));
        onNotice?.(t("已将音效「{name}」放置在 F{frame}", { name: sfx.name, frame: fNum(startFrame) }));
      }
    },
    [frame, studio, selectAudio, onNotice, t],
  );

  /* ---------- bone socket binding (3 modes) ---------- */
  const applyVfxBinding = useCallback(
    (itemId: string, actorId: string | null, boneName: string, mode: VfxBindingMode) => {
      if (!actorId) {
        studio.update(itemId, { socketBinding: null as unknown as undefined });
        setBindingModes((prev) => {
          const next = { ...prev };
          delete next[itemId];
          return next;
        });
        onNotice?.(t("已解除骨骼挂载，切换为场景独立放置"));
        return;
      }
      const actor = studio.actors.find((a) => a.id === actorId);
      const loadedBones = actorMeta[actorId]?.bones ?? [];
      if (!boneName || !loadedBones.includes(boneName)) {
        onError?.(
          t("角色「{actor}」不存在骨骼「{bone}」，请从该角色已加载骨骼中选择", {
            actor: actor?.name ?? actorId,
            bone: boneName || t("未选择"),
          }),
        );
        return;
      }
      const runtimeMode: "follow" | "detach_at_start" = mode === "follow" ? "follow" : "detach_at_start";
      const patch: Partial<SceneItem> = {
        socketBinding: { actorId, boneName, mode: runtimeMode },
        x: 0,
        y: 0,
        z: 0,
      };
      if (mode === "align_motion_dir" && actor) patch.rotation = actor.rotation;
      studio.update(itemId, patch);
      setBindingModes((prev) => ({ ...prev, [itemId]: mode }));
      setNearbyAttach(null);
      const modeLabel = BINDING_MODE_OPTIONS.find((m) => m.id === mode)?.title ?? mode;
      onNotice?.(
        t("已挂载至「{name}」· {bone}（{mode}）", { name: actor?.name ?? t("角色"), bone: boneName, mode: modeLabel }),
      );
    },
    [studio, actorMeta, onError, onNotice, t],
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

  const handleViewportDropAsset = useCallback(
    (rawId: string, x: number, z: number, anchor?: "preview") => {
      setStageDragActive(false);
      const cross = getActiveStudioDrag();
      clearActiveStudioDrag();
      if (rawId.startsWith("__sd_model__:")) {
        const modelId = rawId.slice("__sd_model__:".length);
        const found = models.find((m) => m.id === modelId);
        if (found) {
          addModelToStage(found, x, z);
        } else {
          const fallbackName =
            cross && (cross.kind === "model" || cross.kind === "motion") ? cross.name : t("3D 模型");
          const fallbackRole =
            cross && (cross.kind === "model" || cross.kind === "motion") ? cross.role : undefined;
          if (!fallbackRole) {
            onError?.(t("拖拽的 3D 模型缺少有效的角色类型（role 需为 character、prop 或 environment）"));
            return;
          }
          const id = studio.addActor({ assetId: modelId, name: fallbackName, role: fallbackRole, x, y: 0, z });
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
        if (found) {
          addSfxToTimeline(found, frame);
        } else if (cross && cross.kind === "sfx") {
          if (cross.category !== "sfx" && cross.category !== "ambient" && cross.category !== "voice") {
            onError?.(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
            return;
          }
          addSfxToTimeline(
            {
              id: cross.id,
              name: cross.name,
              url: cross.url,
              durationSec: cross.durationSec || 1.6,
              category: cross.category,
              prompt: cross.prompt,
              waveform: cross.waveform ?? defaultWaveform(cross.id + cross.name),
            },
            frame,
          );
        }
        return;
      }
      addVfxToStage(rawId, x, z, anchor);
    },
    [models, sfxLibrary, frame, studio, selectActor, addModelToStage, addSfxToTimeline, addVfxToStage, refreshSfxLibrary, onNotice, onError, t],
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
          if (cross.category !== "sfx" && cross.category !== "ambient" && cross.category !== "voice") {
            onError?.(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
            return;
          }
          addSfxToTimeline(
            {
              id: cross.id,
              name: cross.name,
              url: cross.url,
              durationSec: cross.durationSec || 1.6,
              category: cross.category,
              prompt: cross.prompt,
              waveform: cross.waveform ?? defaultWaveform(cross.id + cross.name),
            },
            frame,
          );
        }
        return;
      }
      const payload = JSON.parse(raw) as DragPayload;
      if (payload.kind === "model") {
        const found = models.find((m) => m.id === payload.id);
        if (found) addModelToStage(found, x, z);
      } else if (payload.kind === "vfx") {
        addVfxToStage(payload.id, x, z);
      } else if (payload.kind === "sfx" && payload.url) {
        if (payload.category !== "sfx" && payload.category !== "ambient" && payload.category !== "voice") {
          onError?.(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
          return;
        }
        addSfxToTimeline(
          {
            id: payload.id,
            name: payload.name,
            url: payload.url,
            durationSec: payload.durationSec ?? 1.8,
            category: payload.category,
            waveform: payload.waveform ?? defaultWaveform(payload.id + payload.name),
          },
          frame,
        );
      }
    } catch {
      onError?.(t("拖放数据格式无效，无法添加到场景"));
    }
  };

  const fillCueWithSfx = useCallback(
    (cue: FoleyCue, sfx: SfxLibraryEntry) => {
      const createdId = studio.fillAudioCue(cue.id, {
        audioId: sfx.id,
        name: sfx.name,
        url: sfx.url,
        startFrame: cue.startFrame,
        durationSec: sfx.durationSec,
        volume: 0.9,
        muted: false,
        category: sfx.category,
        prompt: sfx.prompt,
        waveform: sfx.waveform.length ? sfx.waveform : defaultWaveform(sfx.id + sfx.name),
      });
      if (createdId) {
        selectAudio(createdId);
        void sceneAudioEngine.audition(sfx.url, 0.9).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")));
        onNotice?.(t("已用「{name}」填充 F{frame} 的音效空位", { name: sfx.name, frame: fNum(cue.startFrame) }));
      }
    },
    [studio, selectAudio, onNotice, t],
  );

  const readDroppedSfx = (e: ReactDragEvent<HTMLDivElement>): SfxLibraryEntry | null => {
    const cross = readStudioDrag(e);
    if (cross && cross.kind === "sfx") {
      clearActiveStudioDrag();
      if (cross.category !== "sfx" && cross.category !== "ambient" && cross.category !== "voice") {
        onError?.(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
        return null;
      }
      return {
        id: cross.id,
        name: cross.name,
        url: cross.url,
        durationSec: cross.durationSec || 1.6,
        category: cross.category,
        prompt: cross.prompt,
        waveform: cross.waveform ?? defaultWaveform(cross.id + cross.name),
      };
    }
    const raw = e.dataTransfer.getData(DRAG_MIME);
    if (!raw) return null;
    try {
      const payload = JSON.parse(raw) as DragPayload;
      if (payload.kind !== "sfx" || !payload.url) return null;
      if (payload.category !== "sfx" && payload.category !== "ambient" && payload.category !== "voice") {
        onError?.(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
        return null;
      }
      return {
        id: payload.id,
        name: payload.name,
        url: payload.url,
        durationSec: payload.durationSec ?? 1.8,
        category: payload.category,
        waveform: payload.waveform ?? defaultWaveform(payload.id + payload.name),
      };
    } catch {
      onError?.(t("拖放的音效数据格式无效"));
      return null;
    }
  };

  const handleAudioLaneDragOver = (e: ReactDragEvent<HTMLDivElement>) => {
    const cross = getActiveStudioDrag();
    if (
      e.dataTransfer.types.includes(DRAG_MIME) ||
      e.dataTransfer.types.includes(STUDIO_DRAG_MIME) ||
      cross?.kind === "sfx"
    ) {
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      setAudioDropActive(true);
    }
  };

  const handleAudioLaneDrop = (e: ReactDragEvent<HTMLDivElement>) => {
    setAudioDropActive(false);
    setCueDropId(null);
    const sfx = readDroppedSfx(e);
    if (!sfx) return;
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const dropFrame = ratioToFrame((e.clientX - rect.left) / Math.max(1, rect.width));
    addSfxToTimeline(sfx, dropFrame);
  };

  const handleCueDragOver = (e: ReactDragEvent<HTMLDivElement>, cueId: string) => {
    const cross = getActiveStudioDrag();
    if (
      e.dataTransfer.types.includes(DRAG_MIME) ||
      e.dataTransfer.types.includes(STUDIO_DRAG_MIME) ||
      cross?.kind === "sfx"
    ) {
      e.preventDefault();
      e.stopPropagation();
      e.dataTransfer.dropEffect = "copy";
      setCueDropId(cueId);
      setAudioDropActive(false);
    }
  };

  const handleCueDragLeave = (cueId: string) => {
    setCueDropId((cur) => (cur === cueId ? null : cur));
  };

  const handleCueDrop = (e: ReactDragEvent<HTMLDivElement>, cue: FoleyCue) => {
    setCueDropId(null);
    setAudioDropActive(false);
    const sfx = readDroppedSfx(e);
    if (!sfx) return;
    e.preventDefault();
    e.stopPropagation();
    fillCueWithSfx(cue, sfx);
  };

  /* ---------- AI SFX synthesis & auto-foley ---------- */
  const generateSingleSfx = useCallback(
    async (prompt: string, name: string, targetFrame: number, category: AudioCategory = "sfx", durationSec = 1.8, sound?: SoundSpec) => {
      setQuickSfxBusy(true);
      try {
        const res = await apiJson<{ audio: Record<string, unknown> }>(
          "/production/sfx/synthesize",
          post(sound
            ? { soundClass: sound.soundClass, material: sound.material || undefined, weight: sound.weight, name, variations: 1 }
            : { prompt, name, category, durationSec: category === "ambient" ? durationSec : undefined, variations: 1 }),
        );
        const entry = readSfxEntry(res.audio);
        addSfxToTimeline(entry, targetFrame);
        void refreshSfxLibrary();
      } catch (err) {
        if (errorCode(err) === "SFX_NO_SOURCE") {
          studio.mergeAudioCues(cuesFrom([{ filled: false, startFrame: targetFrame, soundClass: sound?.soundClass ?? "", name,
            reason: prompt, unfilledReason: "no_source" }]));
          onNotice?.(t("还没有可用的音源，已在 F{frame} 标出音效空位", { frame: fNum(targetFrame) }));
        } else {
          onError?.(err instanceof Error ? err.message : t("生成音效失败"));
        }
      } finally {
        setQuickSfxBusy(false);
      }
    },
    [addSfxToTimeline, refreshSfxLibrary, studio, onError, onNotice, t],
  );

  const runAutoFoley = useCallback(
    async (focusActor?: SceneActor) => {
      if (autoFoleyBusy) return;
      setAutoFoleyBusy(true);
      try {
        const notes: string[] = [];
        // One model whose steps cannot be read must not cost the others their sounds: it goes without steps, and is named.
        const actors = await Promise.all((focusActor ? [focusActor] : studio.actors).map((actor) =>
          foleyActor(actor, actorMeta[actor.id]?.clips).catch((err) => {
            notes.push(t("「{name}」的脚步分析失败：{error}", { name: tcName(actor.name), error: err instanceof Error ? err.message : String(err) }));
            return actor;
          }),
        ));
        type Cue = Record<string, unknown>;
        const res = await apiJson<{
          clips: Cue[];
          summary: string;
          warnings: string[];
          cues?: unknown[];
        }>("/production/sfx/auto-foley", post({
          name: studio.sceneTitle,
          fps: FPS,
          durationFrames: LAST_FRAME + 1,
          actors,
          environment,
          items: focusActor ? [] : studio.items,
        }));
        const clipsToAdd: Array<Partial<SceneAudioClip> & { audioId: string; url: string }> = [];
        let firstUrl = "";
        for (const raw of res.clips) {
          const entry = readSfxEntry({ ...raw, id: raw.audioId });
          const start = typeof raw.startFrame === "number" ? raw.startFrame : focusActor?.startFrame ?? frame;
          if (start < 0 || start > LAST_FRAME) continue;
          clipsToAdd.push({
            audioId: entry.id,
            name: entry.name,
            url: entry.url,
            startFrame: clampFrame(start),
            durationSec: entry.durationSec,
            volume: typeof raw.volume === "number" ? raw.volume : 0.9,
            muted: false,
            category: entry.category,
            prompt: entry.prompt,
            waveform: entry.waveform,
          });
          if (!firstUrl) firstUrl = entry.url;
        }
        const open = cuesFrom(res.cues);
        const filled = filledCueKeys(res.cues);
        if (clipsToAdd.length || open.length || filled.length) {
          studio.applyFoleyPlan({ clips: clipsToAdd, filledKeys: filled, openCues: open });
        }
        if (firstUrl) void sceneAudioEngine.audition(firstUrl, 0.9).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")));
        if (clipsToAdd.length) void refreshSfxLibrary();
        onNotice?.([res.summary, ...notes, ...res.warnings].join(" · "));
      } catch (err) {
        onError?.(err instanceof Error ? err.message : t("自动拟音失败，请检查动作和特效。"));
      } finally {
        setAutoFoleyBusy(false);
      }
    },
    [autoFoleyBusy, studio, environment, frame, actorMeta, refreshSfxLibrary, onNotice, onError, t],
  );

  /* ---------- AI frame-targeted director edit ---------- */
  const applyAiFrameEditResult = useCallback(
    (res: AiFrameEditResponse, targetFrame: number): number => {
      let applied = 0;
      const extractPatch = (entry: Record<string, unknown>): Record<string, unknown> => {
        if (entry.patch && typeof entry.patch === "object") return entry.patch as Record<string, unknown>;
        const { id: _ignore, ...flat } = entry;
        return flat;
      };
      if (Array.isArray(res.vfxPatches)) {
        for (const rawEntry of res.vfxPatches) {
          const entry = rawEntry as unknown as Record<string, unknown>;
          const id = typeof entry?.id === "string" ? entry.id : "";
          if (!id) continue;
          const rawPatch = { ...extractPatch(entry) };
          const curItem = studio.items.find((i) => i.id === id);
          if (typeof rawPatch.intensityMul === "number" && Number.isFinite(rawPatch.intensityMul) && curItem) {
            rawPatch.intensity = Math.max(0.2, Math.min(3.5, Number((curItem.intensity * rawPatch.intensityMul).toFixed(2))));
            delete rawPatch.intensityMul;
          }
          const clean = sanitizeItemPatch(rawPatch);
          if (Object.keys(clean).length > 0 && curItem) {
            studio.update(id, clean);
            applied++;
          }
        }
      }
      if (Array.isArray(res.actorPatches)) {
        for (const rawEntry of res.actorPatches) {
          const entry = rawEntry as unknown as Record<string, unknown>;
          const id = typeof entry?.id === "string" ? entry.id : "";
          if (!id) continue;
          const clean = sanitizeActorPatch(extractPatch(entry));
          if (Object.keys(clean).length > 0 && studio.actors.some((a) => a.id === id)) {
            studio.updateActor(id, clean);
            applied++;
          }
        }
      }
      if (Array.isArray(res.audioPatches)) {
        for (const rawEntry of res.audioPatches) {
          const entry = rawEntry as unknown as Record<string, unknown>;
          const id = typeof entry?.id === "string" ? entry.id : "";
          if (!id) continue;
          const clean = sanitizeAudioPatch(extractPatch(entry));
          if (Object.keys(clean).length > 0 && studio.audioClips.some((c) => c.id === id)) {
            studio.updateAudio(id, clean);
            applied++;
          }
        }
      }
      const cues = cuesFrom((res as AiFrameEditResponse & { audioCues?: unknown[] }).audioCues);
      if (cues.length) {
        studio.mergeAudioCues(cues);
        applied += cues.length;
      }
      if (Array.isArray(res.audioToAdd)) {
        let auditioned = false;
        for (const raw of res.audioToAdd) {
          const audioId = String(raw.audioId ?? "").trim();
          const url = String(raw.url ?? (audioId ? `/__studio/api/audio/${encodeURIComponent(audioId)}/file` : ""));
          if (!audioId || !url) continue;
          const sf =
            typeof raw.startFrame === "number" && Number.isFinite(raw.startFrame) ? clampFrame(raw.startFrame) : targetFrame;
          if (raw.category !== "sfx" && raw.category !== "ambient" && raw.category !== "voice") {
            throw new Error(t("音效缺少有效的分类（category 需为 sfx、ambient 或 voice）"));
          }
          studio.addAudio({
            audioId,
            name: String(raw.name ?? t("F{frame} AI 配音", { frame: String(sf) })),
            url,
            startFrame: sf,
            durationSec:
              typeof raw.durationSec === "number" && Number.isFinite(raw.durationSec) ? Math.max(0.25, raw.durationSec) : 1.6,
            volume: typeof raw.volume === "number" ? raw.volume : 0.9,
            muted: false,
            category: raw.category,
            prompt: raw.prompt,
            waveform: Array.isArray(raw.waveform) && raw.waveform.length > 0 ? raw.waveform : defaultWaveform(audioId),
          });
          if (!auditioned) {
            auditioned = true;
            void sceneAudioEngine.audition(url, 0.9).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败")));
          }
          applied++;
        }
      }
      return applied;
    },
    [studio, t],
  );

  // An edit that a model planned and whose sound then failed: the same request again goes on with that plan. Planned
  // once more, it could turn out another edit.
  const plannedEditRef = useRef<{ request: string; patches: unknown } | null>(null);
  const executeAiFrameEdit = useCallback(
    async (targetFrame: number, instruction: string, alsoRecordNote: boolean, screenshotDataUrl?: string) => {
      const trimmed = instruction.trim();
      if (!trimmed) return null;
      const request = {
        frame: targetFrame,
        instruction: trimmed,
        environment,
        actors: studio.actors,
        items: studio.items,
        audioClips: studio.audioClips,
        selectedItemId: studio.selectedId,
        selectedActorId,
        selectedAudioId,
        durationFrames: LAST_FRAME + 1,
        bindingModes,
      };
      const same = JSON.stringify(request);
      const patches = plannedEditRef.current?.request === same ? plannedEditRef.current.patches : undefined;
      const res = await apiJson<AiFrameEditResponse>("/production/scene/ai-frame-edit", post({ ...request, patches })).catch((err) => {
        const planned = errorPayload(err)?.patches;
        if (planned) plannedEditRef.current = { request: same, patches: planned };
        throw err;
      });
      plannedEditRef.current = null;
      const count = applyAiFrameEditResult(res, targetFrame);
      if (!count) throw new Error(t("未找到可应用的修改，请重新选择对象。"));
      if (alsoRecordNote) await onAddFrameNote(targetFrame, trimmed, screenshotDataUrl);
      const summary =
        res.summary ||
        res.reply ||
        (count > 0 ? t("AI 已在 F{frame} 应用 {n} 项修改（支持撤销）", { frame: fNum(targetFrame), n: count }) : t("AI 已分析该帧指令"));
      onNotice?.(summary);
      return summary;
    },
    [
      onAddFrameNote,
      environment,
      studio.actors,
      studio.items,
      studio.audioClips,
      studio.selectedId,
      selectedActorId,
      selectedAudioId,
      bindingModes,
      applyAiFrameEditResult,
      onNotice,
      t,
    ],
  );

  const openFrameEditAt = useCallback(
    (targetFrame: number, initialInstruction = "") => {
      const clamped = clampFrame(targetFrame);
      setPlaying(false);
      setFrame(clamped);
      setInlineFoleyOpen(false);
      setFrameEditPopover({ frame: clamped, instruction: initialInstruction, busy: false, summary: "" });
      // The picture is taken when the effects of that frame are ready; the note can be written meanwhile.
      void captureRef.current?.(640).then((shot) => {
        if (shot) setFrameEditPopover((open) => (open?.frame === clamped ? { ...open, screenshotDataUrl: shot.imageDataUrl } : open));
      });
    },
    [setPlaying, setFrame],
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

  /* ---------- engine bundle export ---------- */
  const handleExportBundle = useCallback(
    async (target: PublishTarget, expectedCredits?: number) => {
      if (exportBusy) return;
      setExportResult(null);
      setExportBusy(target);
      try {
        const res = await askWhatToLeaveOut((agreed) => apiJson<ExportBundleResponse>(
          "/production/scene/export-bundle",
          post({
            name: exportSceneName.trim() || studio.sceneTitle || t("未命名关卡场景"),
            target,
            fps: FPS,
            durationFrames: LAST_FRAME + 1,
            camera: { preset: cameraPreset },
            environment,
            actors: studio.actors,
            items: studio.items,
            audioClips: studio.audioClips,
            audioCues: studio.audioCues,
            bindingModes,
            audioLinks,
            ...(typeof expectedCredits === "number" ? { expectedCredits } : {}),
            ...agreed,
          }),
        ));
        if (!res) return;
        setExportResult(res);
        onNotice?.(target === "godot" ? t("Godot 工程已生成，导入项目后按 F5 播放。") :
          target === "blender" ? t("Blender 装配脚本已生成。") :
          target === "unity" ? t("Unity 场景包已生成，装配步骤见导出结果。") : t("交换包已生成，请手动导入模型、特效和音轨。"));
      } catch (err) {
        onError?.(err instanceof Error ? err.message : t("整包导出失败"));
      } finally {
        setExportBusy(null);
      }
    },
    [exportBusy, exportSceneName, studio, cameraPreset, environment, bindingModes, audioLinks, onNotice, onError, t],
  );

  /* The scene workflow samples frames of the current stage for review (frame notes go to the AI frame edit) and then
     exports the same bundle. */
  const handleReviewThenExport = useCallback(
    async (target: PublishTarget, expectedCredits?: number) => {
      const name = exportSceneName.trim() || studio.sceneTitle || t("未命名关卡场景");
      try {
        const workflow = await chosenWorkflow("scene", "action");
        await askWhatToLeaveOut((agreed) => startStudioRun(workflow, {
          name,
          target,
          fps: FPS,
          durationFrames: LAST_FRAME + 1,
          environment,
          scene: {
            name,
            fps: FPS,
            durationFrames: LAST_FRAME + 1,
            camera: { preset: cameraPreset },
            environment,
            actors: studio.actors,
            items: studio.items,
            audioClips: studio.audioClips,
            audioCues: studio.audioCues,
            bindingModes,
            audioLinks,
          },
          ...(typeof expectedCredits === "number" ? { expectedCredits } : {}),
          ...agreed,
        }, name));
      } catch (err) {
        onError?.(err instanceof Error ? err.message : t("整包导出失败"));
      }
    },
    [exportSceneName, studio, cameraPreset, environment, bindingModes, audioLinks, onError, t],
  );

  const exportPathText =
    exportResult?.projectPath ||
    (exportResult as { bundleDir?: string } | null)?.bundleDir ||
    exportResult?.bundlePath ||
    exportResult?.path ||
    exportResult?.outputDir ||
    "";

  const copyExportPath = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(exportPathText);
      setCopiedPath(true);
      setTimeout(() => setCopiedPath(false), 1800);
    } catch {
      onError?.(t("复制失败，请手动选择下方路径。"));
    }
  }, [exportPathText, onError, t]);

  /* ---------- timeline scrubbing, clip dragging, resizing ---------- */
  const scrubFromClientX = useCallback(
    (clientX: number) => {
      const el = rulerTrackRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      if (rect.width <= 0) return;
      setPlaying(false);
      setFrame(ratioToFrame((clientX - rect.left) / rect.width));
    },
    [setFrame, setPlaying],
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
        const deltaFrames = Math.round((dx / Math.max(1, draggingClip.laneWidth)) * framesPerLane());
        const nextFrame = clampFrame(draggingClip.initialStartFrame + deltaFrames);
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
  }, [draggingClip, scrubFromClientX, studio]);

  const beginClipDrag = (
    e: ReactPointerEvent<HTMLElement>,
    kind: "actor" | "vfx" | "audio",
    id: string,
    initialStartFrame: number,
  ) => {
    if (e.button !== 0) return;
    e.stopPropagation();
    const lane = e.currentTarget.parentElement;
    const laneWidth = lane?.getBoundingClientRect().width ?? 600;
    if (kind === "actor") selectActor(id);
    else if (kind === "vfx") selectVfx(id);
    else selectAudio(id);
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

  const selectedItemBoneOptions = useMemo(() => {
    const actorId = selectedItem?.socketBinding?.actorId;
    return actorId ? actorMeta[actorId]?.bones ?? [] : [];
  }, [selectedItem, actorMeta]);

  const selectedItemBindingMode: VfxBindingMode = useMemo(() => {
    if (!selectedItem?.socketBinding) return "follow";
    return bindingModes[selectedItem.id] ?? selectedItem.socketBinding.mode;
  }, [selectedItem, bindingModes]);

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
          onClick: () => {
            const newId = studio.addActor({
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
            });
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
          label: t("AI 为此角色自动卡点配音"),
          icon: <Wand2 size={13} />,
          disabled: autoFoleyBusy,
          onClick: () => void runAutoFoley(actor),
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
            studio.removeActor(actor.id);
            if (selectedActorId === actor.id) setSelectedActorId(null);
          },
        },
      ]);
    },
    [selectActor, revealInspector, frame, studio, onNotice, autoFoleyBusy, runAutoFoley, openFrameEditAt, selectedActorId, t],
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
                  studio.update(item.id, { socketBinding: undefined });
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
          label: t("AI 在触发帧 F{frame} 定点优化", { frame: fNum(item.startFrame) }),
          icon: <MessageSquarePlus size={13} />,
          onClick: () => openFrameEditAt(item.startFrame),
        },
        { type: "divider" },
        {
          label: t("删除特效"),
          icon: <Trash2 size={13} />,
          danger: true,
          onClick: () => studio.remove(item.id),
        },
      ]);
    },
    [selectVfx, revealInspector, studio, frame, expandedVfx, onNotice, openFrameEditAt, t],
  );

  const openAudioContextMenu = useCallback(
    (e: ReactMouseEvent, clip: SceneAudioClip) => {
      selectAudio(clip.id);
      openContextMenu(e, [
        { type: "header", label: t("音效 · {name}", { name: tcName(clip.name) }) },
        {
          label: t("立即试听"),
          icon: <Play size={13} />,
          onClick: () => void sceneAudioEngine.audition(clip.url, clip.volume).catch((err) => onError?.(err instanceof Error ? err.message : t("音频解码或加载失败"))),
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
              startFrame: clampFrame(clip.startFrame + 15),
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
          onClick: () => {
            studio.removeAudio(clip.id);
            if (selectedAudioId === clip.id) setSelectedAudioId(null);
          },
        },
      ]);
    },
    [selectAudio, frame, studio, onNotice, selectedAudioId, t],
  );

  const openRulerContextMenu = useCallback(
    (e: ReactMouseEvent<HTMLElement>) => {
      const el = rulerTrackRef.current;
      let targetFrame = frame;
      if (el) {
        const rect = el.getBoundingClientRect();
        if (rect.width > 0) targetFrame = ratioToFrame((e.clientX - rect.left) / rect.width);
      }
      openContextMenu(e, [
        { type: "header", label: t("时间轴 · F{frame} ({clock})", { frame: fNum(targetFrame), clock: formatClock(targetFrame) }) },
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
          label: t("AI 自动卡点配音"),
          icon: <Wand2 size={13} />,
          disabled: autoFoleyBusy,
          onClick: () => {
            setFrame(targetFrame);
            void runAutoFoley();
          },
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
    [frame, setPlaying, setFrame, openFrameEditAt, autoFoleyBusy, runAutoFoley, drawer, playing, t],
  );

  /** Context menu of a lane at the clicked frame (notes lane, VFX sub-layer). */
  const laneFrameAt = (e: ReactMouseEvent<HTMLElement>, lane: HTMLElement | null): number => {
    if (!lane) return frame;
    const rect = lane.getBoundingClientRect();
    if (rect.width > 0 && e.clientX >= rect.left && e.clientX <= rect.right) {
      return ratioToFrame((e.clientX - rect.left) / rect.width);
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
          { label: t("从内容浏览器添加 SFX 音效"), icon: <Plus size={13} />, onClick: () => openAssets("sfx") },
          { label: t("AI 自动卡点配音"), icon: <Wand2 size={13} />, disabled: autoFoleyBusy, onClick: () => void runAutoFoley() },
          ...(studio.audioClips.length > 0
            ? [
                { type: "divider" as const },
                {
                  label: t("全部音轨取消静音"),
                  icon: <Volume2 size={13} />,
                  onClick: () => {
                    for (const c of studio.audioClips) if (c.muted) studio.updateAudio(c.id, { muted: false });
                  },
                },
                {
                  label: t("全部音轨静音"),
                  icon: <VolumeX size={13} />,
                  onClick: () => {
                    for (const c of studio.audioClips) if (!c.muted) studio.updateAudio(c.id, { muted: true });
                  },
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
    [openAssets, onOpenTab, studio, autoFoleyBusy, runAutoFoley, openFrameEditAt, setPlaying, setFrame, frame, t],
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
      applyControl: async (detail) => {
        const cmdType = String(detail.type ?? "");
        if (cmdType === "scene.environment") {
          const mapped = parseEnvironmentId(detail.environment);
          if (!mapped) {
            return {
              ok: false,
              error: `Unknown scene environment '${String(detail.environment ?? "")}'; expected one of: ${STAGE_ENVIRONMENT_IDS.join(", ")}`,
            };
          }
          setEnvironment(mapped);
          return { ok: true, data: { environment: mapped } };
        }
        if (cmdType === "scene.camera") {
          const raw = typeof detail.preset === "string" ? detail.preset : "";
          const allowedCameras = CAMERA_PRESETS.map((c) => c.id);
          if (!allowedCameras.includes(raw as DirectorCameraPreset)) {
            return {
              ok: false,
              error: `Unknown camera preset '${raw}'; expected one of: ${allowedCameras.join(", ")}`,
            };
          }
          const mapped = raw as DirectorCameraPreset;
          setCameraPreset(mapped);
          setCameraPresetSeq((n) => n + 1);
          return { ok: true, data: { preset: mapped } };
        }
        return { ok: false, error: `Unsupported director control command: ${cmdType}` }; // agent-facing text, English per docs/I18N.md
      },
    };
    return () => {
      controlRef.current = null;
    };
  }, [controlRef]);

  return {
    ...input,
    t,
    // stage
    environment, setEnvironment, stageQuality, setStageQuality, stageCinematic, setStageCinematic,
    cameraPreset, cameraPresetSeq, switchCameraPreset, resetCamera,
    cinemaMask, setCinemaMask, grid, setGrid, resetKey, frameAllKey, setFrameAllKey,
    stageDragActive, audioDropActive, setAudioDropActive, cueDropId, captureRef, activeEnvInfo, activeCamInfo,
    // regions
    railCollapsed, toggleRail, drawer, setDrawer, toggleDrawer, openAssets,
    inspectorOpen, setInspectorOpen, inspectorTab, setInspectorTab, assetsTab, setAssetsTab,
    docDialog, setDocDialog, collapsedSections, toggleSection,
    // outline & selection
    outlinerOpen, setOutlinerOpen, selectedActorId, setSelectedActorId, selectedAudioId, setSelectedAudioId,
    soloLayer, setSoloLayer, actorMeta, handleActorMeta, expandedVfx, setExpandedVfx, bindingModes,
    audioLinks, setAudioLinks, nearbyAttach, setNearbyAttach,
    selectedItem, selectedActor, selectedAudio, selectVfx, selectActor, selectAudio,
    selectedItemBoneOptions, selectedItemBindingMode, unboundItems,
    // library
    models, modelsLoading, sfxLibrary, sfxClasses, sfxLoading, searchQuery, setSearchQuery, foleyCues,
    removeAudioCue: studio.removeAudioCue, clearAudioCues: studio.clearAudioCues,
    vfxCatFilter, setVfxCatFilter, allVfxAssets, collapsedModels, filteredModels, filteredVfx, filteredSfx,
    animatedModelsCount, refreshModels, refreshSfxLibrary,
    // actions
    addModelToStage, addVfxToStage, addSfxToTimeline, applyVfxBinding, startAssetDrag,
    handleViewportDropAsset, handleStageDragOver, handleStageDragLeave, handleStageFallbackDrop,
    handleAudioLaneDragOver, handleAudioLaneDrop, handleCueDragOver, handleCueDragLeave, handleCueDrop,
    generateSingleSfx, runAutoFoley,
    autoFoleyBusy, quickSfxBusy, executeAiFrameEdit, openFrameEditAt,
    // export
    exportBusy, exportSceneName, setExportSceneName, exportResult, exportPathText, copiedPath, copyExportPath,
    handleExportBundle, handleReviewThenExport,
    // AI console & popovers
    aiConsoleText, setAiConsoleText, aiConsoleBusy, aiConsoleSummary, runAiConsole,
    frameEditPopover, setFrameEditPopover, inlineFoleyOpen, setInlineFoleyOpen, inlineFoleyPrompt, setInlineFoleyPrompt,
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
