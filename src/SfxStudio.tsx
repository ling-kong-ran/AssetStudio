import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle, AudioWaveform, Crosshair, Dices, Download, Edit3, Import, ListMusic, Music, Play, Plus, RefreshCw, Repeat, RotateCcw,
  Send, Sparkles, Square, Trash2, Volume2,
} from "lucide-react";
import { apiBytes, apiJson, post } from "./coreApi";
import WorkflowLayer from "./workflow/WorkflowLayer";
import { startStudioRun } from "./workflow/start";
import { chosenWorkflow } from "./workflow/definitions";
import { openContextMenu } from "./ContextMenu";
import { projectDraftKey, reportOpenItemProject } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import { clearActiveStudioDrag, dispatchSendAssetToScene, startStudioDrag } from "./studioDragBridge";
import { contentIncludes, formatFixed, tcName, useT } from "./i18n";
import { useWorkshopAgent, WorkshopComposer } from "./WorkshopAgent";
import Rail, { type RailEntry } from "./shell/Rail";
import { useSections } from "./shell/Plate";
import { StatusSlot } from "./shell/StatusLine";
import { useWorkshopLayout } from "./shell/useWorkshopLayout";
import {
  DEFAULT_PARAMS, classLabel, clipPayload, downloadClipFile, effectiveOverrides, engineName, layerTone, overridesFrom,
  randomSeed, roleLabel, toApiRoute, toPlayableUrl,
  type EngineStatus, type LayerOverride, type LayerOverrides, type Mastering, type SfxParams, type SfxRecord, type SfxToSceneClip, type UnreadableSfx,
  firstMaterial,
  materialAvailable,
  type SoundClass,
} from "./sfx/model";
import { useSfxPlayer } from "./sfx/useSfxPlayer";
import SfxStage, { SfxEmpty } from "./sfx/SfxStage";
import LayerDesk from "./sfx/LayerDesk";
import SfxInspector from "./sfx/SfxInspector";
import { ClassesDrawer, ImportDrawer, LibraryDrawer, SfxRenameDialog } from "./sfx/SfxDrawers";
import "./sfx/sfx.css";

export type { SfxToSceneClip } from "./sfx/model";

export interface SfxStudioProps {
  onSendToScene?: (clip: SfxToSceneClip) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
}

type DrawerId = "classes" | "library" | "import";
const DRAWER_KEY = "asset-studio.sfx.drawer";
const DESK_KEY = "asset-studio.sfx.desk-collapsed";
const DESK_H = 228;

interface Request {
  soundClass: string;
  material: string;
  weight: string;
  params: SfxParams;
  overrides: LayerOverrides;
  seed: number;
  durationSec: number;
}

/** A stable key of what a render was asked for: dirty means the controls moved since. */
function requestKey(r: Request): string {
  return JSON.stringify([r.soundClass, r.material, r.weight, r.params.weight, r.params.brightness, r.params.tightness,
    r.params.distance, Object.entries(r.overrides).sort(), r.seed, r.durationSec]);
}

/* ============================================================================
   SFX workshop · Darkroom (docs/design/darkroom/SPEC.md §3): rail and drawer for where sounds come from (sound
   classes, my sounds, describe, import), the sound on the stage (waveform, spectrum, meter, transport), the sound's
   layers as lanes on the desk, the request, knobs, mastering and gate in the docked inspector. Primary action: 生成音效.
   ============================================================================ */
export function SfxStudio({ onSendToScene, onNotice, onError }: SfxStudioProps) {
  const t = useT();
  const [classes, setClasses] = useState<SoundClass[]>([]);
  const [library, setLibrary] = useState<SfxRecord[]>([]);
  const [unreadable, setUnreadable] = useState<UnreadableSfx[]>([]);
  const [engineStatus, setEngineStatus] = useState<EngineStatus | null>(null);

  const [drawer, setDrawerState] = useState<DrawerId | null>(() => {
    try {
      const saved = localStorage.getItem(DRAWER_KEY);
      return saved === "none" ? null : saved === "library" || saved === "import" ? saved : "classes";
    } catch {
      return "classes";
    }
  });
  const setDrawer = useCallback((next: DrawerId | null) => {
    setDrawerState(next);
    try { localStorage.setItem(DRAWER_KEY, next ?? "none"); } catch { /* private mode */ }
  }, []);
  const [searchText, setSearchText] = useState("");

  const [currentClip, setCurrentClip] = useState<SfxRecord | null>(null);
  const [variations, setVariations] = useState<SfxRecord[]>([]);
  const [soundClass, setSoundClass] = useState("footstep");
  const [material, setMaterial] = useState("stone");
  const [weight, setWeight] = useState("medium");
  const [params, setParams] = useState<SfxParams>({ ...DEFAULT_PARAMS });
  const [overrides, setOverrides] = useState<LayerOverrides>({});
  const [solo, setSolo] = useState<Record<string, boolean>>({});
  const [durationSec, setDurationSec] = useState(6);
  const [loopEnabled, setLoopEnabled] = useState(false);
  const [seed, setSeed] = useState<number>(42819);
  const [targetFrame, setTargetFrame] = useState<number>(0);
  const [lastRequest, setLastRequest] = useState<string>("");
  const [masterClass, setMasterClass] = useState("impact");
  const [mastering, setMastering] = useState<Mastering | null>(null);

  const [promptInput, setPromptInput] = useState(() => sessionStorage.getItem(projectDraftKey("sfx:description")) ?? "");
  const [busy, setBusy] = useState(false);
  const [renderError, setRenderError] = useState("");
  const [busyText, setBusyText] = useState(() => t("正在生成音效…"));
  const [importState, setImportState] = useState<{ busy: boolean; message: string; error: boolean } | null>(null);
  const [renameDialog, setRenameDialog] = useState<{ id: string; name: string; error: string; busy: boolean } | null>(null);
  const renderLock = useRef(false);
  const mounted = useRef(true);

  const canGenerate = (engineStatus?.sources.length ?? 0) > 0 && classes.length > 0;
  const libraryReady = Boolean(engineStatus?.library?.configured);
  const classInfo = classes.find((c) => c.id === soundClass) ?? null;

  useEffect(() => {
    try {
      sessionStorage.setItem(projectDraftKey("sfx:description"), promptInput);
    } catch {
      // ignore storage failure
    }
  }, [promptInput]);

  useEffect(() => {
    reportOpenItemProject(currentClip?.projectId ?? null);
  }, [currentClip?.id, currentClip?.projectId]);

  const [draggingLayer, setDraggingLayer] = useState<string | null>(null);
  const [themeRev, setThemeRev] = useState(0);

  const player = useSfxPlayer({ loopEnabled, onError });
  const { isPlaying, stopPlayback, playClip, loadDecodedBuffer } = player;

  const layers = useMemo(() => currentClip?.layers ?? [], [currentClip]);
  const effective = useMemo(() => effectiveOverrides(overrides, solo), [overrides, solo]);
  const activeDurationSec = currentClip?.durationSec ?? (loopEnabled ? durationSec : 1);
  const totalDurationMs = Math.max(200, Math.round(activeDurationSec * 1000));
  const layerMarks = useMemo(
    () => layers.filter((l) => effective[l.role]?.enabled !== false)
      .map((l, i) => ({ ms: Math.max(0, (l.startMs ?? l.offsetMs ?? 0) + (overrides[l.role]?.offsetMs ?? 0)), tone: layerTone(i) })),
    [effective, layers, overrides],
  );

  // Canvases repaint when the theme changes.
  useEffect(() => {
    const obs = new MutationObserver(() => setThemeRev((v) => v + 1));
    obs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => obs.disconnect();
  }, []);

  // Decode the current clip silently so the waveform shows the real PCM envelope.
  useEffect(() => {
    if (!currentClip) return;
    if (player.pcmEnvelopeMapRef.current.has(currentClip.id)) return;
    void loadDecodedBuffer(currentClip);
  }, [currentClip, loadDecodedBuffer, player.pcmEnvelopeMapRef]);

  // Space plays / stops.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.defaultPrevented || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
      if (!currentClip || busy || renameDialog) return;
      e.preventDefault();
      if (isPlaying) stopPlayback(true);
      else void playClip(currentClip, 0);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [busy, currentClip, isPlaying, playClip, renameDialog, stopPlayback]);

  const refreshLibrary = useCallback(async () => {
    try {
      const res = await apiJson<{ items: SfxRecord[]; unreadable: UnreadableSfx[] }>("/production/sfx/library");
      setLibrary(res.items);
      setUnreadable(res.unreadable);
      return res.items;
    } catch (err) {
      setRenderError(err instanceof Error ? err.message : String(err));
      return [];
    }
  }, []);

  useEffect(() => {
    const onExternalAudio = () => void refreshLibrary();
    window.addEventListener("studio-audio-changed", onExternalAudio);
    window.addEventListener("studio-project-changed", onExternalAudio);
    window.addEventListener("studio-project-items-changed", onExternalAudio);
    return () => {
      window.removeEventListener("studio-audio-changed", onExternalAudio);
      window.removeEventListener("studio-project-changed", onExternalAudio);
      window.removeEventListener("studio-project-items-changed", onExternalAudio);
    };
  }, [refreshLibrary]);

  /** Take a clip's request into the controls, so 生成音效 re-renders it. */
  const adoptClip = useCallback((clip: SfxRecord) => {
    if (clip.soundClass) {
      setSoundClass(clip.soundClass);
      setMasterClass(clip.soundClass);
      setMaterial(clip.material ?? "");
      setWeight(clip.weight || "medium");
      setParams({ ...DEFAULT_PARAMS, ...(clip.params ?? {}) });
    }
    if (typeof clip.seed === "number") setSeed(clip.seed);
    setLoopEnabled(Boolean(clip.loop));
    if (clip.loop) setDurationSec(clip.durationSec);
    setMastering(clip.mastering ?? null);
  }, []);

  const synthesize = useCallback(
    async (opts: {
      request?: Partial<Request>;
      prompt?: string;
      name?: string;
      variationsCount?: number;
      autoPlay?: boolean;
      fresh?: boolean;
    }) => {
      if (renderLock.current) return null;
      renderLock.current = true;
      setRenderError("");
      setBusy(true);
      stopPlayback(true);
      const count = opts.variationsCount ?? 1;
      setBusyText(count > 1 ? t("正在生成 {n} 个变体…", { n: count }) : t("正在生成音效…"));
      const req: Request = { soundClass, material, weight, params, overrides, seed, durationSec, ...(opts.request ?? {}) };
      try {
        const loop = classes.find((c) => c.id === req.soundClass)?.loop ?? false;
        const body: Record<string, unknown> = {
          params: req.params,
          layers: opts.fresh ? undefined : effectiveOverrides(req.overrides, opts.fresh ? {} : solo),
          seed: req.seed,
          variations: count,
          durationSec: loop ? req.durationSec : undefined,
        };
        if (opts.prompt?.trim()) body.prompt = opts.prompt.trim();
        else Object.assign(body, { soundClass: req.soundClass, material: req.material || undefined, weight: req.weight });
        if (opts.name?.trim()) body.name = opts.name.trim();
        const res = await apiJson<{ audio: SfxRecord; variations: SfxRecord[] }>("/production/sfx/synthesize", post(body));
        if (!mounted.current) return null;
        const primary = res.audio;
        setCurrentClip(primary);
        adoptClip(primary);
        if (opts.fresh) {
          setOverrides(overridesFrom(primary.layers));
          setSolo({});
        }
        setLastRequest(requestKey({ ...req, soundClass: primary.soundClass ?? req.soundClass, material: primary.material ?? req.material,
          weight: primary.weight || req.weight, seed: primary.seed ?? req.seed,
          overrides: opts.fresh ? overridesFrom(primary.layers) : req.overrides }));
        if (res.variations.length > 1) setVariations(res.variations);
        else if (count === 1) setVariations([]);
        void refreshLibrary();
        if (opts.autoPlay !== false) void playClip(primary, 0, Boolean(primary.loop));
        return primary;
      } catch (err) {
        if (!mounted.current) return null;
        const msg = err instanceof Error ? err.message : t("音效生成失败");
        setRenderError(msg);
        onError?.(msg);
        return null;
      } finally {
        renderLock.current = false;
        if (mounted.current) setBusy(false);
      }
    },
    [adoptClip, classes, durationSec, material, onError, overrides, params, playClip, refreshLibrary, seed, solo, soundClass, stopPlayback, t, weight],
  );

  // Initial load: classes, sources and the user library.
  useEffect(() => {
    mounted.current = true;
    let alive = true;
    (async () => {
      try {
        const [classRes, status, libList] = await Promise.all([
          apiJson<{ classes?: SoundClass[] }>("/production/sfx/classes"),
          apiJson<EngineStatus>("/production/sfx/status"),
          refreshLibrary(),
        ]);
        if (!alive) return;
        setClasses(classRes.classes ?? []);
        setEngineStatus(status);
        if (libList.length > 0) {
          const first = libList[0];
          setCurrentClip(first);
          adoptClip(first);
          setOverrides(overridesFrom(first.layers));
        }
      } catch (err) {
        if (!alive) return;
        onError?.(err instanceof Error ? err.message : t("加载音效工坊失败"));
      }
    })();
    return () => {
      alive = false;
      mounted.current = false;
      stopPlayback(true);
      player.cancelDecay();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const filteredLibrary = useMemo(() => {
    const q = searchText.trim().toLowerCase();
    if (!q) return library;
    return library.filter(
      (item) =>
        contentIncludes(item.name, q) ||
        contentIncludes(tcName(item.name), q) ||
        contentIncludes(item.prompt, q) ||
        classLabel(item.soundClass).toLowerCase().includes(q),
    );
  }, [library, searchText]);

  const pickClass = (cls: SoundClass, count = 1, mat?: string) => {
    if (busy || !canGenerate) return;
    const nextMaterial = mat ?? (cls.id === soundClass && cls.materials.includes(material) && materialAvailable(cls, material) ? material : firstMaterial(cls));
    setSoundClass(cls.id);
    setMaterial(nextMaterial);
    void synthesize({
      request: { soundClass: cls.id, material: nextMaterial, overrides: {}, seed: randomSeed() },
      variationsCount: count,
      fresh: true,
    });
  };

  const handleSelectLibraryItem = (item: SfxRecord, keepTakes = false) => {
    if (busy) return;
    setRenderError("");
    setCurrentClip(item);
    if (!keepTakes) setVariations([]);
    adoptClip(item);
    setOverrides(overridesFrom(item.layers));
    setSolo({});
    setLastRequest("");
    void playClip(item, 0, Boolean(item.loop));
  };

  const forget = (item: SfxRecord) => {
    player.bufferMapRef.current.delete(item.id);
    player.pcmEnvelopeMapRef.current.delete(item.id);
    setLibrary((prev) => prev.filter((x) => x.id !== item.id));
    if (currentClip?.id === item.id) {
      stopPlayback(true);
      setCurrentClip(null);
      setVariations([]);
    }
  };

  const handleDeleteLibraryItem = async (item: SfxRecord, e?: React.MouseEvent) => {
    e?.stopPropagation();
    try {
      await apiJson(`/production/sfx/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      forget(item);
      if (renameDialog?.id === item.id) setRenameDialog(null);
      window.dispatchEvent(new Event("studio-audio-changed"));
      onNotice?.(t("已删除音效：{name}", { name: item.name }));
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("删除音效失败"));
    }
  };

  const handleDeleteUnreadable = async (item: UnreadableSfx) => {
    try {
      await apiJson(`/production/sfx/${encodeURIComponent(item.id)}`, { method: "DELETE" });
      window.dispatchEvent(new Event("studio-audio-changed"));
      onNotice?.(t("已删除音效：{name}", { name: item.name }));
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("删除音效失败"));
    }
  };

  const openRenameDialog = (item: SfxRecord) => {
    setRenameDialog({ id: item.id, name: item.name, error: "", busy: false });
  };

  const handleCommitRename = async () => {
    if (!renameDialog || renameDialog.busy) return;
    const { id, name } = renameDialog;
    setRenameDialog((cur) => (cur && cur.id === id ? { ...cur, busy: true, error: "" } : cur));
    try {
      const res = await apiJson<{ ok?: boolean; audio?: SfxRecord }>(
        `/production/sfx/${encodeURIComponent(id)}/rename`,
        post({ name }),
      );
      if (!mounted.current) return;
      const updated = res.audio;
      if (updated) {
        setLibrary((prev) => prev.map((x) => (x.id === updated.id ? { ...x, ...updated } : x)));
        setCurrentClip((prev) => (prev && prev.id === updated.id ? { ...prev, ...updated, mastering: updated.mastering ?? prev.mastering } : prev));
        setVariations((prev) => prev.map((v) => (v.id === updated.id ? { ...v, ...updated } : v)));
        onNotice?.(t("已重命名为「{name}」", { name: updated.name }));
      } else {
        void refreshLibrary();
      }
      setRenameDialog(null);
      window.dispatchEvent(new Event("studio-audio-changed"));
    } catch (err) {
      if (!mounted.current) return;
      const msg = err instanceof Error ? err.message : t("重命名失败");
      setRenameDialog((cur) => (cur && cur.id === id ? { ...cur, busy: false, error: msg } : cur));
    }
  };

  const handleReset = () => {
    setSolo({});
    setParams({ ...DEFAULT_PARAMS });
    setOverrides(overridesFrom(currentClip?.layers));
    setDurationSec(6);
  };

  const handleGenerate4Variations = () => {
    if (busy || !canGenerate) return;
    // Four variants to pick from is what the audition stop is for: that goes through the workflow.
    const loop = classes.find((c) => c.id === soundClass)?.loop ?? false;
    chosenWorkflow("sfx", "action")
      .then((workflow) => startStudioRun(workflow, { soundClass, material: material || undefined, weight: weight || undefined, variations: 4, durationSec: loop ? durationSec : undefined }))
      .catch((err) => onError?.(err instanceof Error ? err.message : t("音效生成失败")));
  };

  /** The primary action: render the current request again with every parameter as it is set now. */
  const handleGenerate = () => {
    if (!canGenerate) return;
    void synthesize({ name: currentClip?.soundClass === soundClass ? currentClip?.name : undefined });
  };

  const sfxAgent = useWorkshopAgent({
    scope: "sfx",
    onCompleted: async (turn) => {
      const list = await refreshLibrary();
      const created = turn.assetId ? list.find((it) => it.id === turn.assetId) : list[0];
      if (created) {
        handleSelectLibraryItem(created);
      }
      const firstLine = (turn.reply || "").replace(/[#*`]/g, "").split(/\r?\n/).find((l) => l.trim())?.trim() || "";
      onNotice?.(firstLine ? firstLine.slice(0, 72) : t("音效已生成"));
    },
    onError: (msg) => onError?.(msg),
  });

  const handlePromptSynthesize = (detached: boolean) => {
    const text = promptInput.trim();
    if ((!text && sfxAgent.attachments.length === 0) || busy || sfxAgent.busy) return;
    setPromptInput("");
    void sfxAgent.start(
      text,
      detached
        ? { createNew: true }
        : {
            assetId: currentClip?.id || undefined,
            assetName: currentClip?.name ? tcName(currentClip.name) : undefined,
            soundClass: soundClass || undefined,
            material: material || undefined,
            weight: weight || undefined,
          },
    );
  };

  const handleMaster = async () => {
    if (!currentClip || busy) return;
    setBusy(true);
    setBusyText(t("正在做母带处理…"));
    stopPlayback(true);
    try {
      const res = await apiJson<{ audio: SfxRecord; mastering: Mastering }>(
        `/production/sfx/${encodeURIComponent(currentClip.id)}/master`, post({ soundClass: masterClass }),
      );
      if (!mounted.current) return;
      setCurrentClip(res.audio);
      setMastering(res.mastering);
      setVariations([]);
      void refreshLibrary();
      onNotice?.(t("母带处理完成，已存为「{name}」", { name: res.audio.name }));
      void playClip(res.audio, 0);
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("母带处理失败"));
    } finally {
      if (mounted.current) setBusy(false);
    }
  };

  const saveBlob = (bytes: ArrayBuffer, type: string, fileName: string) => {
    const blobUrl = URL.createObjectURL(new Blob([bytes], { type }));
    const a = document.createElement("a");
    a.href = blobUrl;
    a.download = fileName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 2500);
  };

  const safeName = (clip: SfxRecord) => (clip.name || clip.id).replace(/[\\/:*?"<>|]/g, "_");

  const handleDownload = async (format: "wav" | "ogg" = "wav") => {
    if (!currentClip) return;
    try {
      const route = `${toApiRoute(currentClip.url, currentClip.id)}${format === "ogg" ? "?format=ogg" : ""}`;
      saveBlob(await apiBytes(route), format === "ogg" ? "audio/ogg" : "audio/wav", `${safeName(currentClip)}.${format}`);
      onNotice?.(t("已下载：{file}", { file: `${safeName(currentClip)}.${format}` }));
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("下载失败"));
    }
  };

  const handleExportSet = async () => {
    if (variations.length === 0) return;
    const base = `${soundClass}${material ? `_${material}` : ""}`;
    try {
      const bytes = await apiBytes("/production/sfx/export-set", post({ ids: variations.map((v) => v.id), name: base, format: "wav" }));
      saveBlob(bytes, "application/zip", `${base}.zip`);
      onNotice?.(t("已导出变体组：{file}", { file: `${base}.zip` }));
    } catch (err) {
      onError?.(err instanceof Error ? err.message : t("导出变体组失败"));
    }
  };

  const handleSendClip = (clip: SfxRecord | null) => {
    if (!clip) return;
    const frameVal = Math.max(0, Math.round(Number.isFinite(targetFrame) ? targetFrame : 0));
    onSendToScene?.({
      id: clip.id,
      name: clip.name,
      url: toPlayableUrl(clip.url, clip.id),
      durationSec: clip.durationSec,
      waveform: clip.waveform,
      targetFrame: frameVal,
    });
    onNotice?.(t("已将「{name}」发送到场景第 F{frame} 帧", { name: clip.name, frame: String(frameVal) }));
  };

  /** 导入: a WAV from disk goes into 我的音效 through the daemon's audio import, then loads on the stage. */
  const handleImport = async (file: File) => {
    if (busy || importState?.busy) return;
    setImportState({ busy: true, message: t("正在导入 {name}…", { name: file.name }), error: false });
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result ?? ""));
        reader.onerror = () => reject(reader.error ?? new Error(t("读取文件失败")));
        reader.readAsDataURL(file);
      });
      const res = await apiJson<{ ok?: boolean; audio?: SfxRecord }>(
        "/audio/import",
        post({ wavBase64: dataUrl.slice(dataUrl.indexOf(",") + 1), name: file.name.replace(/\.[^.]+$/, "") }),
      );
      const list = await refreshLibrary();
      const item = list.find((x) => x.id === res.audio?.id) ?? res.audio;
      if (!mounted.current) return;
      setImportState({ busy: false, message: t("已导入「{name}」，已放入我的音效", { name: file.name }), error: false });
      if (item) handleSelectLibraryItem(item);
    } catch (err) {
      if (!mounted.current) return;
      setImportState({ busy: false, message: err instanceof Error ? err.message : t("导入失败"), error: true });
    }
  };

  const updateLayer = (role: string, patch: Partial<LayerOverride>) => {
    setOverrides((prev) => {
      const base: LayerOverride = prev[role] ?? { gainDb: 0, offsetMs: 0, enabled: true };
      return { ...prev, [role]: { ...base, ...patch } };
    });
  };
  const toggleMuteLayer = (role: string) => {
    const next = overrides[role]?.enabled === false;
    updateLayer(role, { enabled: next });
    if (!next) setSolo((s) => ({ ...s, [role]: false }));
  };
  const toggleSoloLayer = (role: string) => {
    setSolo((prev) => ({ ...prev, [role]: !prev[role] }));
    if (overrides[role]?.enabled === false) updateLayer(role, { enabled: true });
  };

  // Drag a layer clip to shift its start.
  const startClipDrag = (role: string, e: React.PointerEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const clipEl = e.currentTarget;
    const laneEl = clipEl.parentElement;
    if (!laneEl) return;
    clipEl.focus({ preventScroll: true });
    const laneW = Math.max(80, laneEl.getBoundingClientRect().width);
    const startX = e.clientX;
    const startOffset = overrides[role]?.offsetMs ?? 0;
    clipEl.setPointerCapture(e.pointerId);
    setDraggingLayer(role);
    const onMove = (ev: PointerEvent) => {
      const deltaMs = ((ev.clientX - startX) / laneW) * totalDurationMs;
      const step = ev.shiftKey ? 1 : 5;
      updateLayer(role, { offsetMs: Math.max(-200, Math.min(400, Math.round((startOffset + deltaMs) / step) * step)) });
    };
    const onUp = () => {
      try { clipEl.releasePointerCapture(e.pointerId); } catch { /* released */ }
      setDraggingLayer(null);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  };

  /* ---------- context menus ---------- */
  const openClassMenu = (e: React.MouseEvent, cls: SoundClass) => {
    openContextMenu(e, [
      { type: "header", label: classLabel(cls.id) },
      { label: t("生成并试听"), icon: <Play size={12} />, disabled: !canGenerate, onClick: () => pickClass(cls) },
      { label: t("生成 4 组轮换变体"), icon: <Dices size={12} />, disabled: !canGenerate, onClick: () => pickClass(cls, 4) },
    ]);
  };

  const openLibraryMenu = (e: React.MouseEvent, item: SfxRecord) => {
    const moveEntry = buildMoveToProjectEntry("audio", [item.id], item.projectId, {
      onMoved: (projName, count) => {
        void refreshLibrary();
        onNotice?.(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
      },
      onError,
    });
    openContextMenu(e, [
      { type: "header", label: tcName(item.name) },
      { label: t("载入并试听"), icon: <Play size={12} />, onClick: () => handleSelectLibraryItem(item) },
      {
        label: t("发送到场景合成（F{frame}）", { frame: String(targetFrame).padStart(3, "0") }),
        icon: <Send size={12} />,
        onClick: () => handleSendClip(item),
      },
      { label: t("加入场景合成（留在本页）"), icon: <Plus size={12} />, onClick: () => dispatchSendAssetToScene(clipPayload(item), false) },
      { label: t("下载 WAV 音频"), icon: <Download size={12} />, onClick: () => downloadClipFile(item) },
      { label: t("重命名音效"), icon: <Edit3 size={12} />, onClick: () => openRenameDialog(item) },
      ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
      { type: "divider" },
      { label: t("删除该音效"), icon: <Trash2 size={12} />, danger: true, onClick: () => void handleDeleteLibraryItem(item) },
    ]);
  };

  const openTakeMenu = (e: React.MouseEvent, v: SfxRecord, idx: number) => {
    openContextMenu(e, [
      { type: "header", label: `Take #${idx + 1} · ${tcName(v.name)}` },
      { label: t("试听此变体"), icon: <Play size={12} />, onClick: () => handleSelectLibraryItem(v, true) },
      {
        label: t("发送到场景合成（F{frame}）", { frame: String(targetFrame).padStart(3, "0") }),
        icon: <Send size={12} />,
        onClick: () => handleSendClip(v),
      },
      { label: t("加入场景合成（留在本页）"), icon: <Plus size={12} />, onClick: () => dispatchSendAssetToScene(clipPayload(v), false) },
      { label: t("下载 WAV 文件"), icon: <Download size={12} />, onClick: () => downloadClipFile(v) },
    ]);
  };

  const openWaveMenu = (e: React.MouseEvent, ratio: number) => {
    const dur = currentClip?.durationSec || activeDurationSec;
    const clickedSec = ratio * dur;
    openContextMenu(e, [
      { type: "header", label: t("波形时间轴 · {pos} / {total}", { pos: `${formatFixed(clickedSec, 2)}s`, total: `${formatFixed(dur, 2)}s` }) },
      {
        label: t("从 {time} 开始试听", { time: `${formatFixed(clickedSec, 2)}s` }),
        icon: <Play size={12} />,
        disabled: !currentClip || busy,
        onClick: () => { if (currentClip) void playClip(currentClip, clickedSec); },
      },
      ...(isPlaying ? [{ label: t("停止播放"), icon: <Square size={12} />, onClick: () => stopPlayback(true) }] : []),
      {
        label: loopEnabled ? t("关闭循环播放 ({mode})", { mode: "LOOP" }) : t("开启循环播放 ({mode})", { mode: "LOOP" }),
        icon: <Repeat size={12} />,
        onClick: () => setLoopEnabled((v) => !v),
      },
      { type: "divider" },
      { label: t("生成 4 组轮换变体"), icon: <Dices size={12} />, disabled: busy || !canGenerate, onClick: handleGenerate4Variations },
      ...(currentClip
        ? [
            { label: t("发送到场景合成（F{frame}）", { frame: String(targetFrame).padStart(3, "0") }), icon: <Send size={12} />, onClick: () => handleSendClip(currentClip) },
            { label: t("加入场景合成（留在本页）"), icon: <Plus size={12} />, onClick: () => dispatchSendAssetToScene(clipPayload(currentClip), false) },
            { label: t("下载 WAV 音频"), icon: <Download size={12} />, onClick: () => void handleDownload("wav") },
            ...(engineStatus?.oggEncoder ? [{ label: t("下载 OGG 音频"), icon: <Download size={12} />, onClick: () => void handleDownload("ogg") }] : []),
          ]
        : []),
    ]);
  };

  const openRulerMenu = (e: React.MouseEvent, clickedMs: number) => {
    openContextMenu(e, [
      { type: "header", label: t("分层时间标尺 · {ms}ms", { ms: String(clickedMs) }) },
      {
        label: t("从 {ms}ms 位置试听", { ms: String(clickedMs) }),
        icon: <Play size={12} />,
        disabled: !currentClip || busy,
        onClick: () => { if (currentClip) void playClip(currentClip, clickedMs / 1000); },
      },
      { type: "divider" },
      {
        label: t("全部分层取消静音与独奏"),
        icon: <Volume2 size={12} />,
        onClick: () => {
          setSolo({});
          setOverrides((prev) => Object.fromEntries(Object.entries(prev).map(([k, o]) => [k, { ...o, enabled: true }])));
        },
      },
      {
        label: t("全部分层偏移归零"),
        icon: <RotateCcw size={12} />,
        onClick: () => setOverrides((prev) => Object.fromEntries(Object.entries(prev).map(([k, o]) => [k, { ...o, offsetMs: 0 }]))),
      },
      { label: t("立即重新生成试听"), icon: <RefreshCw size={12} />, disabled: busy || !canGenerate, onClick: handleGenerate },
    ]);
  };

  const openLaneMenu = (e: React.MouseEvent, role: string, lane: HTMLElement | null) => {
    const o = overrides[role] ?? { gainDb: 0, offsetMs: 0, enabled: true };
    const label = roleLabel(role);
    let clickedMs: number | null = null;
    if (lane) {
      const rect = lane.getBoundingClientRect();
      if (e.clientX >= rect.left && e.clientX <= rect.right && rect.width > 0) {
        clickedMs = Math.max(-200, Math.min(400, Math.round((((e.clientX - rect.left) / rect.width) * totalDurationMs) / 5) * 5));
      }
    }
    openContextMenu(e, [
      { type: "header", label: `${label} · ${o.offsetMs} ms · ${o.gainDb} dB` },
      { label: o.enabled ? t("静音{layer}", { layer: label }) : t("取消静音{layer}", { layer: label }), icon: <Volume2 size={12} />, onClick: () => toggleMuteLayer(role) },
      { label: solo[role] ? t("取消独奏{layer}", { layer: label }) : t("独奏{layer}", { layer: label }), icon: <Sparkles size={12} />, onClick: () => toggleSoloLayer(role) },
      { type: "divider" },
      ...(clickedMs !== null
        ? [{ label: t("偏移到点击处 ({offset})", { offset: `${clickedMs} ms` }), icon: <Crosshair size={12} />, onClick: () => updateLayer(role, { offsetMs: clickedMs ?? 0 }) }]
        : []),
      { label: t("偏移归零"), icon: <RotateCcw size={12} />, disabled: o.offsetMs === 0, onClick: () => updateLayer(role, { offsetMs: 0 }) },
      { label: t("电平复位"), icon: <Volume2 size={12} />, disabled: o.gainDb === 0, onClick: () => updateLayer(role, { gainDb: 0 }) },
      { type: "divider" },
      { label: t("立即重新生成试听"), icon: <Play size={12} />, disabled: busy || !canGenerate, onClick: handleGenerate },
    ]);
  };

  /* ---------- derived ---------- */
  const clipSource = currentClip ? engineName(currentClip.engine) : t("未生成");
  const editable = Boolean(currentClip && canGenerate && (currentClip.engine === "recipe" || currentClip.engine === "layered"));
  const dirty = Boolean(lastRequest) && lastRequest !== requestKey({ soundClass, material, weight, params, overrides, seed, durationSec });
  const warning = renderError || currentClip?.warnings?.filter((w) => !w.startsWith("missing_layer")).join(" ") || "";
  const sourceDetail = currentClip?.prompt || (currentClip?.soundClass ? classLabel(currentClip.soundClass) : "");
  const deskHint = !currentClip ? t("生成后可查看每层的波形")
    : layers.length === 0 ? t("导入和母带处理的音频支持试听、下载和发送到场景")
    : dirty ? t("参数已调整，重新生成后可试听和导出新版本")
    : t("拖动音轨调整起点，静音或独奏某一层");

  /* ---------- layout (SPEC §3, §7) ---------- */
  const layout = useWorkshopLayout({ drawerOpen: !!drawer, closeDrawer: () => setDrawer(null) });
  const sections = useSections("sfx", { source: true });
  const [deskPref, setDeskPref] = useState(() => {
    try { return localStorage.getItem(DESK_KEY) === "1"; } catch { return false; }
  });
  const setDeskCollapsed = (next: boolean) => {
    setDeskPref(next);
    try { localStorage.setItem(DESK_KEY, next ? "1" : "0"); } catch { /* private mode */ }
  };
  const deskCollapsed = deskPref || layout.size.h - DESK_H - 12 < 400;
  const columns = [`${layout.railW}px`, drawer ? "var(--drawer-w)" : null, "minmax(0, 1fr)", layout.inspStrip ? "44px" : "var(--insp-w)"].filter(Boolean);
  const areas = ["stage", "composer", "desk"].map((row) => `"rail ${drawer ? "drawer " : ""}${row} insp"`).join(" ");

  const toggleDrawer = (id: DrawerId) => setDrawer(drawer === id ? null : id);
  const railItems: RailEntry[] = [
    { id: "classes", icon: <ListMusic className="i" />, label: t("类别"), tip: t("按声音类别生成"), active: drawer === "classes", drawer: true, onClick: () => toggleDrawer("classes") },
    {
      id: "library", icon: <Music className="i" />, label: t("我的音效"), tip: t("已生成、母带处理和导入的声音"), active: drawer === "library", drawer: true,
      onClick: () => { toggleDrawer("library"); void refreshLibrary(); },
    },
    { id: "import", icon: <Import className="i" />, label: t("导入"), tip: t("导入本地 WAV 文件"), active: drawer === "import", separated: true, drawer: true, onClick: () => toggleDrawer("import") },
  ];

  const samples = ["footstep", "swing", "ui_click"]
    .map((id) => classes.find((c) => c.id === id))
    .filter((c): c is SoundClass => !!c)
    .map((c) => ({ id: c.id, name: classLabel(c.id), onPlay: () => pickClass(c) }));

  const stageMeta = currentClip ? (
    <>
      {clipSource}
      {" · "}<span className="num">{formatFixed((currentClip.sampleRate || 48000) / 1000, 1)}</span> kHz
      {" · "}<span className="num">{formatFixed(currentClip.durationSec, 2)}</span> s
    </>
  ) : t("未生成");

  const warningBanner = warning ? (
    <div className={"banner " + (renderError ? "error" : "warning")} role={renderError ? "alert" : "status"}>
      <AlertTriangle className="i" />
      <span>{warning}</span>
    </div>
  ) : null;

  return (
    <div className="dr sfx-scope" style={{ display: "flex", flexDirection: "column" }}>
      <WorkflowLayer domain="sfx" onAsset={() => { void refreshLibrary(); }}>
      <div
        ref={layout.ref}
        className="work sfx-root"
        style={{
          flex: "1 1 0",
          height: "auto",
          gridTemplateColumns: columns.join(" "),
          gridTemplateRows: `minmax(0, 1fr) auto ${deskCollapsed ? "auto" : `${DESK_H}px`}`,
          gridTemplateAreas: areas,
        }}
      >
        <Rail
          className="sfx-rail"
          label={t("声音来源")}
          items={railItems}
          collapsed={layout.railCollapsed}
          forced={layout.railForced}
          onCollapse={layout.setRailPref}
        />

        {drawer && (
          <section className="plate drawer sfx-drawer" aria-label={t("左侧面板")}>
            {drawer === "classes" && (
              <ClassesDrawer
                classes={classes}
                selected={currentClip?.soundClass ?? soundClass}
                material={material}
                weight={weight}
                onMaterial={setMaterial}
                onWeight={setWeight}
                canGenerate={canGenerate}
                libraryReady={libraryReady}
                busy={busy}
                onPick={(c) => pickClass(c, 1, c.id === soundClass ? material : undefined)}
                onMenu={openClassMenu}
                onImport={() => setDrawer("import")}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "library" && (
              <LibraryDrawer
                items={filteredLibrary}
                total={library.length}
                unreadable={unreadable}
                onDeleteUnreadable={(item) => void handleDeleteUnreadable(item)}
                search={searchText}
                onSearch={setSearchText}
                currentId={currentClip?.id}
                onPick={(item) => handleSelectLibraryItem(item)}
                onRename={openRenameDialog}
                onSend={handleSendClip}
                onDelete={(item, e) => void handleDeleteLibraryItem(item, e)}
                onMenu={openLibraryMenu}
                onDrag={(e, item) => startStudioDrag(e, clipPayload(item))}
                onDragEnd={clearActiveStudioDrag}
                onClose={() => setDrawer(null)}
              />
            )}
            {drawer === "import" && (
              <ImportDrawer
                busy={busy || !!importState?.busy}
                onFile={(file) => void handleImport(file)}
                onClose={() => setDrawer(null)}
                status={importState && (
                  <div className={"banner " + (importState.error ? "error" : importState.busy ? "" : "success")} role="status">
                    {importState.busy ? <span className="spinner sm is-spinning" aria-hidden="true" /> : importState.error ? <AlertTriangle className="i" /> : <AudioWaveform className="i" />}
                    <span>{importState.message}</span>
                  </div>
                )}
              />
            )}
          </section>
        )}

        <SfxStage
          clip={currentClip}
          title={tcName(currentClip?.name) || t("新建音效")}
          meta={stageMeta}
          loopEnabled={loopEnabled}
          onToggleLoop={() => setLoopEnabled((v) => !v)}
          busy={busy}
          busyText={busyText}
          isPlaying={isPlaying}
          playback={player.playback}
          onPlayToggle={() => {
            if (isPlaying) stopPlayback(true);
            else if (currentClip) void playClip(currentClip, 0);
          }}
          durationSec={activeDurationSec}
          layerMarks={layerMarks}
          totalDurationMs={totalDurationMs}
          pcm={currentClip ? player.pcmEnvelopeMapRef.current.get(currentClip.id) : undefined}
          pcmRev={player.pcmRev}
          themeRev={themeRev}
          liveFftRef={player.liveFftRef}
          onSeek={(ratio) => { if (currentClip) void playClip(currentClip, ratio * (currentClip.durationSec || activeDurationSec)); }}
          onWaveMenu={openWaveMenu}
          onExportWav={() => void handleDownload("wav")}
          onSendToScene={() => handleSendClip(currentClip)}
          empty={<SfxEmpty samples={samples} canGenerate={canGenerate} onImport={() => setDrawer("import")} />}
        />

        <WorkshopComposer
          className="sfx-composer"
          workshop="sfx"
          ariaLabel={t("音效 AI 指令栏")}
          placeholder={t("描述新建音效，或说明要修改当前音效哪里（如增强低频、做母带、生成变体）…")}
          placeholderNew={t("描述要全新合成的声音（如骑士石板重脚步、重剑挥砍），不影响当前音效…")}
          prompt={promptInput}
          onPrompt={setPromptInput}
          disabled={busy}
          agent={sfxAgent}
          activeTarget={
            currentClip
              ? { key: currentClip.id, label: tcName(currentClip.name), title: tcName(currentClip.name) }
              : null
          }
          menuGroups={[
            ...(currentClip
              ? [{
                  label: t("快捷修改当前音效"),
                  items: [
                    { label: t("增强低频与冲击感"), text: t("对当前音效做重冲击方向精修并母带增强，提升低频瞬态厚度和打击感") },
                    { label: t("更清脆干练"), text: t("收紧当前音效的尾音并提升中高频清脆度，适合游戏高频触发") },
                    { label: t("生成 4 个变体"), text: t("围绕当前音效风格生成 4 个不重复的随机变体供筛选") },
                  ],
                }]
              : []),
            {
              label: t("新建音效示例"),
              items: [
                { label: t("重剑破空挥砍"), text: t("厚重双手大剑高速破空挥砍，带金属颤鸣与气流呼啸") },
                { label: t("石板沉重脚步"), text: t("身穿重甲的骑士踩在潮湿石板上的沉重脚步声") },
                { label: t("科幻能量充能"), text: t("科幻脉冲炮从低频蓄能爬升到高频满载的充能音效") },
              ],
            },
          ]}
          onSubmit={handlePromptSynthesize}
        />

        <LayerDesk
          layers={layers}
          overrides={overrides}
          solo={solo}
          effective={effective}
          totalDurationMs={totalDurationMs}
          playback={player.playback}
          isPlaying={isPlaying}
          draggingLayer={draggingLayer}
          hint={deskHint}
          collapsed={deskCollapsed}
          onCollapse={setDeskCollapsed}
          onClipPointerDown={startClipDrag}
          onOffset={(role, ms) => updateLayer(role, { offsetMs: ms })}
          onToggleMute={toggleMuteLayer}
          onToggleSolo={toggleSoloLayer}
          onRulerMenu={openRulerMenu}
          onLaneMenu={openLaneMenu}
        />

        <SfxInspector
          sections={sections}
          strip={layout.inspStrip}
          forced={layout.inspForced}
          onExpand={(id) => {
            sections.set(id, false);
            layout.expandInspector();
          }}
          onCollapse={layout.collapseInspector}
          classes={classes}
          soundClass={soundClass}
          material={material}
          weight={weight}
          onClass={(id) => {
            setSoundClass(id);
            const cls = classes.find((c) => c.id === id);
            setMaterial(cls ? firstMaterial(cls) : "");
            setLoopEnabled(Boolean(cls?.loop));
            setOverrides({});
          }}
          onMaterial={setMaterial}
          onWeight={setWeight}
          params={params}
          onParam={(key, val) => setParams((prev) => ({ ...prev, [key]: val }))}
          durationSec={durationSec}
          onDuration={setDurationSec}
          layers={layers}
          overrides={overrides}
          onLayer={updateLayer}
          loopEnabled={loopEnabled || Boolean(classInfo?.loop)}
          onLoop={setLoopEnabled}
          seed={seed}
          onSeed={setSeed}
          onRandomSeed={() => setSeed(randomSeed())}
          targetFrame={targetFrame}
          onTargetFrame={setTargetFrame}
          engineStatus={engineStatus}
          busy={busy}
          canGenerate={canGenerate}
          editable={editable}
          dirty={dirty}
          clip={currentClip}
          variations={variations}
          onPickTake={(v) => handleSelectLibraryItem(v, true)}
          onTakeMenu={openTakeMenu}
          onTakeDrag={(e, v) => startStudioDrag(e, clipPayload(v))}
          onSendTake={handleSendClip}
          onVariations={handleGenerate4Variations}
          onExportSet={() => void handleExportSet()}
          masterClass={masterClass}
          onMasterClass={setMasterClass}
          onMaster={() => void handleMaster()}
          mastering={mastering}
          sourceName={clipSource}
          sourceDetail={sourceDetail}
          warning={warningBanner}
          onReusePrompt={currentClip?.prompt ? () => setPromptInput(currentClip.prompt) : undefined}
          onReset={handleReset}
          onGenerate={handleGenerate}
        />

        <StatusSlot slot="selection">
          {currentClip && (
            <span className="sfx-status">
              {t("已选 {name}", { name: tcName(currentClip.name) })} · <span className="num">{formatFixed(currentClip.durationSec, 2)} s</span> · <span className="num">#{currentClip.seed ?? 0}</span>
            </span>
          )}
        </StatusSlot>
        <StatusSlot slot="counts">
          <span className="sfx-status">
            <ListMusic className="i" />
            {t("{n} 类", { n: classes.length })} · {t("{n} 已保存", { n: library.length })} · {!engineStatus ? t("检测音源…")
              : libraryReady ? t("音效库已连接") : t("音效库未下发")}
          </span>
        </StatusSlot>
      </div>
      </WorkflowLayer>
      {renameDialog && (
        <SfxRenameDialog
          name={renameDialog.name}
          error={renameDialog.error}
          busy={renameDialog.busy}
          onChange={(next) => setRenameDialog((cur) => (cur ? { ...cur, name: next, error: "" } : cur))}
          onCancel={() => { if (!renameDialog.busy) setRenameDialog(null); }}
          onCommit={() => void handleCommitRename()}
        />
      )}
    </div>
  );
}

export default SfxStudio;
