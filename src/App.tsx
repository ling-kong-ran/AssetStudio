import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Box,
  Check,
  ChevronDown,
  Columns2,
  Columns3,
  Crosshair,
  Grid2X2,
  Layers2,
  Layers3,
  MousePointer2,
  Orbit,
  PanelLeft,
  PanelRight,
  PenTool,
  Route,
  Send,
  SlidersHorizontal,
  Sparkles,
  Volume2,
  X,
} from "lucide-react";
import { downloadVfxPackage, saveVfxSource } from "./VfxComposer";
import { rememberAtlas } from "./draftAtlas";
import AssetLibrary, { type GeneratedVfxSpec } from "./AssetLibrary";
import HistoryDrawer from "./HistoryDrawer";
import Inspector from "./Inspector";
import McpReviewModal, { type McpPendingReview } from "./McpReviewModal";
import SceneDialog from "./SceneDialog";
import {
  type IncomingSfxPayload,
  type SceneDirectorControlHandle,
} from "./SceneDirectorStudio";
import type { UiVectorControlHandle } from "./UiVectorStudio";
import StudioAgentDrawer from "./StudioAgentDrawer";
import { useWorkshopAgent, WorkshopComposer } from "./WorkshopAgent";
import Timeline from "./Timeline";
import SettingsWindow, {
  readLastSettingsPane,
  saveLastSettingsPane,
  type SettingsPaneId,
} from "./settings/SettingsWindow";
import { BlenderMissingBanner } from "./settings/BlenderMissingBanner";
import { isCommercialStatus, type CommercialStatus } from "./settings/commercialTypes";
import { LicenceContext } from "./LicenceNoticeLine";
import { isPresetId, withPresetDesigns } from "./vfxPresets";
import WorkflowLayer, { WorkflowSlot } from "./workflow/WorkflowLayer";
import { toAttachmentPayloads } from "./agentAttachments";
import { startStudioRun } from "./workflow/start";
import { useVfxPresets } from "./useVfxPresets";
import { openPlansDialog, presetErrorText, promptAccountLogin } from "./presets";
import { previewAnchorAt } from "./anchor";
import { sceneAudioEngine } from "./audioEngine";
import type { ActorMeta } from "./sceneActors";
import type { ActorRole, Asset, SceneItem } from "./types";
import { apiBytes, apiJson, downloadGlb, errorCode, post, publishAsset, type PublishTarget } from "./coreApi";
import { ProviderDock } from "./ProviderDock";
import { setMcpLiveBar, useMcpLiveBar } from "./mcpLiveBar";
import { FPS, LAST_FRAME } from "./sceneLimits";
import { useCommandReceiver, type LiveAiStatusEvent } from "./useCommandReceiver";
import { useFrameNotes, type FrameNote } from "./useFrameNotes";
import { skippedRowsText } from "./commandBus";
import { useStudio } from "./useStudio";
import { onVolumeNotice } from "./vfxVolume";
import { bakeItem, emptyGraph, normalizeGraph, type VfxGraph } from "./vfx";
import Viewport, { type ViewportCaptureResult } from "./Viewport";
import FrameNotesDrawer from "./FrameNotesDrawer";
import { fetchAssetHistory, fetchProductionStatus, type ProductionStatus } from "./coreApi";
import { formatList, formatPercent, tc, useLocale, useT } from "./i18n";
import { closeContextMenu, GlobalContextMenu } from "./ContextMenu";
import { projectDraftKey, refreshProjects, useProjects } from "./projects";
import AppBar from "./shell/AppBar";
import DocRow from "./shell/DocRow";
import { StatusLine, StatusSlotContext, type StatusSlots } from "./shell/StatusLine";
import "./shell/shell.css";
import { nativeWorkflowOpen, requestWorkflowOpen, type WorkflowOpenDetail } from "./workflow/open";
import {
  STUDIO_DRAG_MIME,
  clearActiveStudioDrag,
  dragKindLabel,
  readStudioDrag,
  subscribeSendAssetToScene,
  useActiveStudioDrag,
  type CrossStudioDragPayload,
} from "./studioDragBridge";

type AssetTab = "model" | "motion" | "vfx" | "sfx" | "ui";
type DirectorMode = "closed" | "split" | "fullscreen";

const ModelStudio = lazy(()=>import("./ModelStudio"));
const MotionStudio = lazy(()=>import("./MotionStudio"));
const SceneDirectorStudio = lazy(()=>import("./SceneDirectorStudio"));
const SfxStudio = lazy(()=>import("./SfxStudio"));
const UiVectorStudio = lazy(()=>import("./UiVectorStudio"));
function LoadingStudio() {
  const t = useT();
  return <div className="studio-opening" role="status">{t("正在打开工作区…")}</div>;
}
const loadingStudio = <LoadingStudio />;

export default function App() {
  // Completely decoupled stores:
  // 1) `studio` (vfx-lab-draft) powers pure VFX Studio (single/layered VFX shader & particle lab)
  // 2) `sceneStudio` (scene-director-draft) powers Scene Director Studio (independent 3D stage)
  const t = useT();
  const studio = useStudio({
    draftKey: "asset-studio.v1.vfx-lab-draft",
    syncBackendActors: false,
  });
  const sceneStudio = useStudio({
    draftKey: "asset-studio.v1.scene-director-draft",
    initialDraft: {
      name: t("未命名舞台"),
      defaultName: "stage",
      items: [],
      actors: [],
      audioClips: [],
      selectedId: null,
      customAssets: [],
    },
    syncBackendActors: true,
  });
  const [locale, setLocale] = useLocale();
  const projectsSnap = useProjects();
  const [workshopKey, setWorkshopKey] = useState<string>("default");

  useEffect(() => {
    void refreshProjects();
    const onProjectChanged = (e: Event) => {
      const detail = (e as CustomEvent<{ prevId?: string; nextId?: string; keepMounted?: boolean }>).detail;
      closeContextMenu();
      clearActiveStudioDrag();
      if (detail && !detail.keepMounted) {
        setWorkshopKey(detail.nextId || String(Date.now()));
      }
    };
    window.addEventListener("studio-project-changed", onProjectChanged);
    return () => window.removeEventListener("studio-project-changed", onProjectChanged);
  }, []);

  const selected =
    studio.items.find((item) => item.id === studio.selectedId) ?? null;
  const [soloDesign, setSoloDesign] = useState<string | null>(null);
  const solo = selected?.vfx?.design && selected.id === soloDesign ? selected.id : null;
  const shownVfx = useMemo(()=>solo ? studio.items.filter(it=>it.id===solo) : studio.items,[studio.items,solo]);
  const [assetTab, setAssetTab] = useState<AssetTab>(() => {
    try {
      const id = sessionStorage.getItem("asset-studio.activeWorkshop");
      if (id === "vfx" || id === "motion" || id === "sfx" || id === "ui") return id;
    } catch { /* storage is optional */ }
    return "model";
  });
  useEffect(() => {
    try { sessionStorage.setItem("asset-studio.activeWorkshop", assetTab); } catch { /* private mode */ }
  }, [assetTab]);
  const [directorMode, setDirectorMode] = useState<DirectorMode>("closed");
  const [splitStagePct, setSplitStagePct] = useState<number>(46);
  const splitShellRef = useRef<HTMLDivElement | null>(null);
  const splitResizingRef = useRef(false);
  const isDirectorVisible = directorMode !== "closed";
  const isDirectorFull = directorMode === "fullscreen";
  const tab = isDirectorFull ? "scene" : assetTab;
  const activeStudio = isDirectorVisible ? sceneStudio : studio;
  const sceneAssetTotal =
    sceneStudio.actors.length + sceneStudio.items.length + sceneStudio.audioClips.length;
  const sceneCounts = [
    t("{n} 角色", { n: sceneStudio.actors.length }),
    t("{n} 特效", { n: sceneStudio.items.length }),
    t("{n} 音效", { n: sceneStudio.audioClips.length }),
  ].join(" · ");

  const openAssetTab = useCallback((next: AssetTab) => {
    setAssetTab(next);
    setDirectorMode((cur) => (cur === "fullscreen" ? "closed" : cur));
  }, []);

  // A clicked system notification or a run picked in the task list: show its workshop, which then loads the run.
  const openWorkflowRun = useCallback((detail: WorkflowOpenDetail) => {
    if (detail.domain === "scene") setDirectorMode("fullscreen");
    else if (detail.domain !== "ui") openAssetTab(detail.domain === "model_3d" ? "model" : detail.domain);
    requestWorkflowOpen(detail);
  }, [openAssetTab]);
  useEffect(() => nativeWorkflowOpen()?.(openWorkflowRun), [openWorkflowRun]);

  const revealSceneStage = useCallback(() => {
    setDirectorMode((cur) => (cur === "split" ? "split" : "fullscreen"));
  }, []);

  const setTab = useCallback((next: AssetTab | "scene") => {
    if (next === "scene") {
      setDirectorMode("fullscreen");
    } else {
      setAssetTab(next);
      setDirectorMode((cur) => (cur === "fullscreen" ? "closed" : cur));
    }
  }, []);

  const assetTabLabel = (id: AssetTab) => {
    if (id === "model") return t("3D 模型");
    if (id === "motion") return t("动作工坊");
    if (id === "vfx") return t("特效工坊");
    if (id === "ui") return t("UI 矢量");
    return t("音效工坊");
  };
  const uiVectorControlRef = useRef<UiVectorControlHandle | null>(null);
  const activeDrag = useActiveStudioDrag();
  const [sceneDropHover, setSceneDropHover] = useState<"none" | "tab" | "quick" | "stage">("none");
  const springSwitchTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [incomingSfx, setIncomingSfx] = useState<IncomingSfxPayload | null>(null);
  const incomingSfxSeq = useRef(0);
  const [themeMode, setThemeMode] = useState<"dark" | "light">(() => {
    if (typeof document !== "undefined") {
      return document.documentElement.dataset.theme === "light" ? "light" : "dark";
    }
    return "dark";
  });

  function applyThemeMode(next: "dark" | "light") {
    setThemeMode(next);
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("asset-studio.theme", next);
    } catch {
      // ignore storage failure
    }
  }

  function toggleThemeMode() {
    applyThemeMode(themeMode === "dark" ? "light" : "dark");
  }
  const [frame, setFrame] = useState(24);
  const frameRef = useRef(24);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [grid, setGrid] = useState(true);
  const [anchorEnabled, setAnchorEnabled] = useState(false);
  const [view, setView] = useState<"perspective" | "top">("perspective");
  const [resetKey, setResetKey] = useState(0);
  const [frameAllKey, setFrameAllKey] = useState(0);
  const [notesOpen, setNotesOpen] = useState(false);
  const [selectedActorId, setSelectedActorId] = useState<string | null>(null);
  const [selectedAudioId, setSelectedAudioId] = useState<string | null>(null);
  const [actorMeta, setActorMeta] = useState<Record<string, ActorMeta>>({});
  const selectedActor =
    activeStudio.actors.find((a) => a.id === selectedActorId) ?? null;
  const selectedAudio =
    activeStudio.audioClips.find((c) => c.id === selectedAudioId) ?? null;
  const [liveAi, setLiveAi] = useState<LiveAiStatusEvent | null>(null);
  const liveAiTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const captureRef = useRef<((maxWidth?: number) => ViewportCaptureResult | null) | null>(null);
  const directorControlRef = useRef<SceneDirectorControlHandle | null>(null);
  const [focusedLayer, setFocusedLayer] = useState<{
    itemId: string;
    layerId: string;
  } | null>(null);
  const [replay, setReplay] = useState<{ id: string; frame: number; seq: number } | null>(
    null,
  );
  const activeFocusedLayerId =
    focusedLayer && focusedLayer.itemId === studio.selectedId
      ? focusedLayer.layerId
      : null;
  const activeFocusedLayerMeta = (() => {
    if (!selected || !activeFocusedLayerId) return null;
    const layer = selected.vfx?.layers.find((l) => l.id === activeFocusedLayerId);
    return layer ? { name: layer.name } : null;
  })();
  const seq = useRef(0);
  const [dialog, setDialog] = useState<"save" | "library" | "history" | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [settingsPane, setSettingsPane] = useState<SettingsPaneId>(() => readLastSettingsPane());
  // Panels elsewhere (e.g. 4-view -> 3D needing a Tripo key) ask for the AI channel settings this way;
  // detail.providerId opens the dialog on that channel
  const [keysFocus, setKeysFocus] = useState<string | null>(null);
  const openSettingsPane = useCallback((pane?: SettingsPaneId) => {
    const target = pane ?? readLastSettingsPane();
    setSettingsPane(target);
    saveLastSettingsPane(target);
    setSettingsOpen(true);
  }, []);
  useEffect(() => {
    const onSettings = (e: Event) => {
      const pane = (e as CustomEvent<{ pane?: SettingsPaneId }>).detail?.pane;
      openSettingsPane(pane);
    };
    window.addEventListener("studio-open-settings", onSettings);
    return () => window.removeEventListener("studio-open-settings", onSettings);
  }, [openSettingsPane]);
  useEffect(() => {
    const open = (e: Event) => {
      const pid = (e as CustomEvent<{ providerId?: string }>).detail?.providerId;
      setKeysFocus(typeof pid === "string" ? pid : null);
      openSettingsPane("ai");
    };
    window.addEventListener("studio-open-ai-keys", open);
    return () => window.removeEventListener("studio-open-ai-keys", open);
  }, [openSettingsPane]);
  const presetAccessKey = useRef("");
  const [openModelPresetsSeq, setOpenModelPresetsSeq] = useState(0);
  const [openMotionPresetsReq, setOpenMotionPresetsReq] = useState<{ seq: number; presetId?: string } | null>(null);
  const [loginPromptReason, setLoginPromptReason] = useState<string | null>(null);
  // Preset lists ask for the account pane when logged out (src/presets.tsx).
  useEffect(() => {
    const openAccount = () => openSettingsPane("account");
    const openPlans = () => openSettingsPane("plans");
    const promptLogin = (e: Event) => {
      const reason = (e as CustomEvent<{ reason?: string }>).detail?.reason;
      setLoginPromptReason(reason || t("此操作需要登录账号后才能继续。"));
    };
    window.addEventListener("studio-open-account", openAccount);
    window.addEventListener("studio-open-plans", openPlans);
    window.addEventListener("studio-prompt-login", promptLogin);
    return () => {
      window.removeEventListener("studio-open-account", openAccount);
      window.removeEventListener("studio-open-plans", openPlans);
      window.removeEventListener("studio-prompt-login", promptLogin);
    };
  }, [openSettingsPane, t]);
  // Keep top-bar credits and unlocked state current after unlocking from a preset list.
  useEffect(() => {
    const onChanged = () => {
      void apiJson<CommercialStatus>("/production/commercial/status")
        .then(setCommercialStatus)
        .catch((err) => reportErrorRef.current(err instanceof Error ? err.message : String(err)));
    };
    window.addEventListener("studio-presets-changed", onChanged);
    return () => window.removeEventListener("studio-presets-changed", onChanged);
  }, []);
  const [mcpCallCount, setMcpCallCount] = useState<number>(0);
  const [mcpPendingReview, setMcpPendingReview] = useState<McpPendingReview | null>(null);
  const [mcpLiveHud, setMcpLiveHud] = useState<{
    running: boolean;
    stage: string;
    detail: string;
    progress: number | null;
    source: string;
    clientIp: string;
    recent: Array<{ id: string; tool: string; action: string; label: string; ok: boolean; durationMs: number; source?: string }>;
  } | null>(null);
  const mcpLiveBar = useMcpLiveBar();
  const mcpLiveSeqRef = useRef<number>(0);
  const mcpLiveHideRef = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const mcpBroadcastSeqRef = useRef<number>(0);
  const [agentOpen, setAgentOpen] = useState(false);
  const [vfxPrompt, setVfxPrompt] = useState("");
  const [startingVfx, setStartingVfx] = useState<{sent:number;total:number}|null>(null);
  const composerKey = projectsSnap.loaded ? projectDraftKey("asset-studio.vfx.composer") : undefined;
  const vfxAgent = useWorkshopAgent({
    scope: "vfx",
    onCompleted: (turn) => {
      const firstLine = (turn.reply || "").replace(/[#*`]/g, "").split(/\r?\n/).find((l) => l.trim())?.trim() || "";
      notify(firstLine ? firstLine.slice(0, 72) : t("特效已更新"));
    },
    onError: (msg) => reportError(msg),
  });
  const [activeLlmLabel, setActiveLlmLabel] = useState<string | null>(null);
  const [activeCliLabel, setActiveCliLabel] = useState<string | null>(null);
  const [preferredCli, setPreferredCli] = useState<string>("auto");
  const [agentCliOptions, setAgentCliOptions] = useState<Array<{ id: string; label: string; installed: boolean; configured?: boolean }>>([]);
  const [commercialStatus, setCommercialStatus] = useState<CommercialStatus | null>(null);
  const { presets: vfxPresets } = useVfxPresets();
  const [envStatus, setEnvStatus] = useState<ProductionStatus | null>(null);
  const [envLoading, setEnvLoading] = useState(false);
  const [envFailed,setEnvFailed]=useState(false);
  const coreState: "ok" | "checking" | "down" = envFailed ? "down" : envStatus ? "ok" : "checking";
  const [statusSlots, setStatusSlots] = useState<StatusSlots>({ selection: null, counts: null });

  // A local daemon can still be starting when the workspace reconnects. A
  // late failed request must never overwrite a successful manual refresh.
  const envRequest = useRef(0);
  const envBackoff = useRef(0);
  const refreshEnv = useCallback(async () => {
    const request = ++envRequest.current;
    setEnvLoading(true);
    try {
      const next = await fetchProductionStatus();
      if (request !== envRequest.current) return;
      const recovered = envBackoff.current > 0;
      envBackoff.current = 0;
      setEnvStatus(next);
      setEnvFailed(false);
      if (recovered) window.dispatchEvent(new Event("studio-agent-cli-updated"));
    } catch {
      if (request !== envRequest.current) return;
      envBackoff.current = Math.min(30000, (envBackoff.current || 750) * 2);
      setEnvFailed(true);
    } finally {
      if (request === envRequest.current) setEnvLoading(false);
    }
  }, []);

  useEffect(() => {
    if (!envFailed || envLoading) return;
    const retry = () => { void refreshEnv(); };
    const handle = window.setTimeout(retry, envBackoff.current);
    window.addEventListener("online", retry);
    return () => {
      window.clearTimeout(handle);
      window.removeEventListener("online", retry);
    };
  }, [envFailed, envLoading, refreshEnv]);

  useEffect(() => {
    if (coreState === "ok" && !projectsSnap.loaded) {
      void refreshProjects();
    }
  }, [coreState, projectsSnap.loaded]);

  useEffect(() => {
    void refreshEnv();
    void apiJson<{ activeLlm: string | null; providers: Array<{ id: string; shortName: string; isActive: boolean }> }>(
      "/production/ai/keys",
    )
      .then((r) => {
        const cur = r.providers?.find((p) => p.isActive || p.id === r.activeLlm);
        setActiveLlmLabel(cur ? cur.shortName : null);
      })
      .catch((err) => {
        setActiveLlmLabel(null);
        reportErrorRef.current(err instanceof Error ? err.message : String(err));
      });
    const loadCli = () => {
      void apiJson<{
        activeCliLabel?: string | null;
        activeCli?: string | null;
        preferredCli?: string;
        cliOrder?: string[];
        clis?: Record<string, { id?: string; label?: string; installed?: boolean; configured?: boolean }>;
      }>("/production/agent-model/capabilities")
        .then((r) => {
          setActiveCliLabel(r.activeCliLabel || r.activeCli || null);
          setPreferredCli(r.preferredCli || "auto");
          const clis = r.clis || {};
          const order = Array.isArray(r.cliOrder) && r.cliOrder.length > 0 ? r.cliOrder : Object.keys(clis);
          setAgentCliOptions(
            order
              .map((id) => {
                const item = clis[id];
                if (!item) return null;
                return {
                  id,
                  label: item.label || id,
                  installed: Boolean(item.installed),
                  configured: Boolean(item.configured),
                };
              })
              .filter((x): x is { id: string; label: string; installed: boolean; configured: boolean } => x !== null),
          );
        })
        .catch((err) => {
          setActiveCliLabel(null);
          setAgentCliOptions([]);
          reportErrorRef.current(err instanceof Error ? err.message : String(err));
        });
    };
    loadCli();
    window.addEventListener("studio-agent-cli-updated", loadCli);
    void apiJson<CommercialStatus>("/production/commercial/status")
      .then((s) => setCommercialStatus(s))
      .catch((err) => {
        setCommercialStatus(null);
        reportErrorRef.current(err instanceof Error ? err.message : String(err));
      });
    return () => {
      window.removeEventListener("studio-agent-cli-updated", loadCli);
    };
  }, [refreshEnv]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setAgentOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key === "\\") {
        e.preventDefault();
        setDirectorMode((cur) => (cur === "split" ? "closed" : "split"));
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    function onPointerMove(e: PointerEvent) {
      if (!splitResizingRef.current || !splitShellRef.current) return;
      const rect = splitShellRef.current.getBoundingClientRect();
      if (rect.width <= 0) return;
      const rightPct = ((rect.right - e.clientX) / rect.width) * 100;
      setSplitStagePct(Math.max(30, Math.min(66, Math.round(rightPct * 10) / 10)));
    }
    function onPointerUp() {
      if (splitResizingRef.current) {
        splitResizingRef.current = false;
        document.body.style.cursor = "";
        document.body.style.userSelect = "";
      }
    }
    window.addEventListener("pointermove", onPointerMove);
    window.addEventListener("pointerup", onPointerUp);
    window.addEventListener("pointercancel", onPointerUp);
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerup", onPointerUp);
      window.removeEventListener("pointercancel", onPointerUp);
    };
  }, []);

  const buildAgentContext = useCallback(() => {
    return {
      workspaceSummary: {
        tab,
        frame: frameRef.current,
        sceneName: activeStudio.sceneTitle,
        selectedItemId: activeStudio.selectedId,
        selectedActorId,
        items: activeStudio.items.map((it) => ({
          id: it.id,
          assetId: it.assetId,
          name: it.name,
          kind: it.kind,
          color: it.color,
          x: it.x,
          y: it.y,
          z: it.z,
          scale: it.scale,
          intensity: it.intensity,
          startFrame: it.startFrame,
        })),
        actors: activeStudio.actors.map((ac) => ({
          id: ac.id,
          assetId: ac.assetId,
          name: ac.name,
          role: ac.role,
          x: ac.x,
          y: ac.y,
          z: ac.z,
          scale: ac.scale,
        })),
      },
      vfxCatalogBrief: vfxPresets.map((p) => ({ id: p.assetId, name: p.name, category: p.category })),
    };
  }, [tab, activeStudio.sceneTitle, activeStudio.selectedId, activeStudio.items, activeStudio.actors, selectedActorId]);

  const executeAgentCommands = useCallback(
    (commands: Array<Record<string, unknown>>): number => {
      let count = 0;
      for (const raw of commands) {
        const t = String(raw.type ?? "");
        if (t === "timeline.seek") {
          const f = Number(raw.frame ?? 0);
          if (Number.isFinite(f)) {
            const clamped = Math.max(0, Math.min(LAST_FRAME, Math.round(f)));
            frameRef.current = clamped;
            setFrame(clamped);
            count++;
          }
          continue;
        }
        if (t === "tab.switch") {
          const nextTab = String(raw.tab ?? "scene");
          if (
            nextTab === "scene" ||
            nextTab === "model" ||
            nextTab === "motion" ||
            nextTab === "vfx" ||
            nextTab === "sfx"
          ) {
            setTab(nextTab);
            count++;
          }
          continue;
        }
        if (t === "item.add" && typeof raw.originPreset === "string" && !raw.vfx) {
          // A paid preset named by reference: its design is fetched with this session, never sent through the agent.
          const { postPatch, ...addCmd } = raw;
          void withPresetDesigns(addCmd)
            .then((resolved) => {
              const res = activeStudio.dispatchCommand(resolved);
              const created = res.data as { id?: string } | undefined;
              if (res.ok && created?.id && postPatch && typeof postPatch === "object") {
                activeStudio.dispatchCommand({ type: "item.update", id: created.id, patch: postPatch });
              }
            })
            .catch((err) => reportError(presetErrorText(err)));
          continue;
        }
        if (t === "item.add" && raw.postPatch && typeof raw.postPatch === "object") {
          const { postPatch, ...addCmd } = raw;
          const res = activeStudio.dispatchCommand(addCmd);
          if (res.ok) {
            count++;
            const created = res.data as { id?: string } | undefined;
            if (created?.id) {
              activeStudio.dispatchCommand({ type: "item.update", id: created.id, patch: postPatch });
            }
          }
          continue;
        }
        const res = activeStudio.dispatchCommand(raw);
        if (res.ok) count++;
      }
      if (count > 0) {
        notify(t("AI 助手已应用 {n} 项修改（支持一键撤销）", { n: count }));
      }
      return count;
    },
    [activeStudio],
  );
  const [mobilePane, setMobilePane] = useState<"library" | "inspector" | null>(
    null,
  );
  const [vfxPublishing, setVfxPublishing] = useState<string>("");
  const [vfxTarget, setVfxTarget] = useState<PublishTarget|"glb">("glb");
  const [packageTarget, setPackageTarget] = useState("source");
  const nativeTarget = selected && selected.vfx?.design ? packageTarget : "";

  function guardVfxExport(itemsToCheck: SceneItem[]): boolean {
    const previewItem = itemsToCheck.find((it) => it.previewOnly);
    if (!previewItem) return true;
    if (!commercialStatus?.account.signedIn) {
      promptAccountLogin(t("导出云端特效「{name}」需要登录账号。", { name: previewItem.name }));
      return false;
    }
    const preset = vfxPresets.find((p) => p.assetId === previewItem.originPreset || p.assetId === previewItem.assetId);
    if (preset?.state === "expired" || (preset?.state === "locked" && preset.access === "plan")) {
      openPlansDialog();
      return false;
    }
    reportError(t("预览特效不能保存或导出，请先解锁。"));
    return false;
  }

  async function exportVfxSelection() {
    if (!nativeTarget || !selected?.vfx) return publishSceneVfx(vfxTarget);
    if (!guardVfxExport([selected])) return;
    if (nativeTarget === "source") return saveVfxSource(selected, selected.vfx);
    setVfxPublishing(nativeTarget);
    try {
      await downloadVfxPackage(selected, selected.vfx, nativeTarget);
      notify(nativeTarget === "unreal"
        ? t("已生成 UE 三维实例包和 Niagara 兼容版，安装方式见 README。")
        : t("已生成当前特效的引擎资源包，安装方法见包内 README。"));
    } catch (error) {
      reportError(error instanceof Error ? error.message : t("资源包导出失败"));
    } finally {
      setVfxPublishing("");
    }
  }
  const [notice, setNotice] = useState<{message:string; error:boolean; origin:string} | null>(null);
  const workspaceName = tab==="scene" ? t("场景导演台") : assetTabLabel(assetTab);
  const notifyTimer = useRef<ReturnType<typeof setTimeout> | undefined>(
    undefined,
  );

  useEffect(
    () => () => {
      clearTimeout(notifyTimer.current);
      clearTimeout(liveAiTimer.current);
    },
    [],
  );

  const postNotice = useCallback((text: string, error: boolean) => {
    clearTimeout(notifyTimer.current);
    setNotice({message:text,error,origin:workspaceName});
    // Long enough to read it: a result that lists what was left out takes longer than "saved".
    if(!error)notifyTimer.current = setTimeout(() => setNotice(null), Math.max(4200, text.length * 90));
  }, [workspaceName]);
  // The caller says which notices are errors: notify() for progress and results, reportError() for failures.
  const notify=useCallback((text:string)=>postNotice(text,false),[postNotice]);
  const reportError=useCallback((text:string)=>postNotice(text,true),[postNotice]);
  const reportErrorRef = useRef(reportError);
  reportErrorRef.current = reportError;
  // A draft or scene that opened without some of its rows, whoever opened it (start-up, project switch, an agent).
  // Said once: reportError itself changes with the open workshop, so these effects use the ref.
  useEffect(() => {
    if (studio.skippedRows.length) reportErrorRef.current(skippedRowsText(studio.skippedRows));
  }, [studio.skippedRows]);
  useEffect(() => {
    if (sceneStudio.skippedRows.length) reportErrorRef.current(skippedRowsText(sceneStudio.skippedRows));
  }, [sceneStudio.skippedRows]);
  const damagedCount = envStatus?.damagedRecords.length ?? 0;
  useEffect(() => {
    if (damagedCount) reportErrorRef.current(t("有 {n} 条本地记录已损坏，已跳过。在「设置 › 运行环境」查看是哪些文件。", { n: damagedCount }));
  }, [damagedCount]);
  const frameNotes = useFrameNotes(notesOpen || Boolean(liveAi?.active), reportError);
  // A design that names a volume this account cannot load is drawn with the basic one; say so (src/vfxVolume.ts).
  useEffect(() => onVolumeNotice(notify), [notify]);
  const showFrame = useCallback((next: number) => {
    frameRef.current = next;
    setFrame(next);
  }, []);
  const seek = useCallback(
    (next: number) => {
      setPlaying(false);
      setReplay(null);
      showFrame(Math.min(LAST_FRAME, Math.max(0, Math.round(next))));
    },
    [showFrame],
  );

  const jumpToNote = useCallback(
    (note: FrameNote) => {
      // The notes of this drawer belong to the VFX workshop; "scene" is the director stage.
      setTab("vfx");
      seek(note.frame);
      if (note.itemId && studio.items.some((i) => i.id === note.itemId)) {
        studio.select(note.itemId);
        setFocusedLayer(
          note.layerId ? { itemId: note.itemId, layerId: note.layerId } : null,
        );
      }
      setNotesOpen(true);
    },
    [seek, studio],
  );

  const vfxFrameNotes = frameNotes.notes.filter((n) => (n.scope ?? "vfx") === "vfx");
  const sceneFrameNotes = frameNotes.notes.filter((n) => n.scope === "scene");

  useEffect(() => {
    let alive = true;
    let initialized = false;
    const syncMcpLive = async () => {
      try {
        const res = await apiJson<{
          ok?: boolean;
          seq?: number;
          changed?: boolean;
          totalCalls?: number;
          active?: Array<{
            id: string;
            tool: string;
            action: string;
            label?: string;
            clientIp?: string;
            isRemote?: boolean;
            source?: string;
            targetTab?: string | null;
          }>;
          broadcast?: {
            seq: number;
            ts: number;
            stage: string;
            message: string;
            progress?: number | null;
            targetTab?: string | null;
            assetId?: string | null;
            done?: boolean;
            clientIp?: string;
            source?: string;
          } | null;
          pendingReview?: McpPendingReview | null;
          newEvents?: Array<{
            id: string;
            seq?: number;
            tool: string;
            action: string;
            ok: boolean;
            label?: string;
            durationMs?: number;
            assetId?: string | null;
            targetTab?: string | null;
            mutating?: boolean;
            clientIp?: string;
            source?: string;
          }>;
          recent?: Array<{
            id: string;
            tool: string;
            action: string;
            ok: boolean;
            label?: string;
            durationMs?: number;
            source?: string;
          }>;
        }>(`/mcp/live?since=${mcpLiveSeqRef.current}&limit=6`);
        if (!alive || !res) return;
        if (typeof res.totalCalls === "number") {
          setMcpCallCount(res.totalCalls);
        }
        setMcpPendingReview(res.pendingReview ?? null);
        const nextSeq = typeof res.seq === "number" ? res.seq : mcpLiveSeqRef.current;
        const active = Array.isArray(res.active) ? res.active : [];
        const newEvents = Array.isArray(res.newEvents) ? res.newEvents : [];
        const recent = (Array.isArray(res.recent) ? res.recent : []).slice(0, 4).map((r) => ({
          id: r.id,
          tool: r.tool,
          action: r.action,
          label: r.label || `${r.tool}.${r.action}`,
          ok: Boolean(r.ok),
          durationMs: Number(r.durationMs ?? 0),
          source: r.source,
        }));
        const bcast = res.broadcast ?? null;

        if (!initialized) {
          initialized = true;
          mcpLiveSeqRef.current = nextSeq;
          if (bcast) mcpBroadcastSeqRef.current = bcast.seq;
          if (active.length > 0 || (bcast && !bcast.done && Date.now() / 1000 - bcast.ts < 30)) {
            const first = active[0];
            setMcpLiveHud({
              running: true,
              stage: bcast && !bcast.done ? bcast.stage : `${first?.tool}.${first?.action}`,
              detail: bcast && !bcast.done ? bcast.message : first?.label || t("正在执行 MCP 指令…"),
              progress: bcast && !bcast.done ? (bcast.progress ?? null) : null,
              source: bcast?.source || first?.source || "local",
              clientIp: bcast?.clientIp || first?.clientIp || "127.0.0.1",
              recent,
            });
          }
          return;
        }

        const seqChanged = nextSeq > mcpLiveSeqRef.current;
        mcpLiveSeqRef.current = nextSeq;

        // 1. Auto-sync studios & live 3D viewport whenever MCP mutates or broadcasts an asset!
        let latestModelAssetId: string | undefined;
        let shouldRefreshAssets = false;
        let shouldRefreshMaster3d = false;
        let shouldRefreshAudio = false;
        let shouldRefreshUi = false;
        let focusTab: string | null = null;

        if (bcast && bcast.seq > mcpBroadcastSeqRef.current) {
          mcpBroadcastSeqRef.current = bcast.seq;
          if (bcast.assetId) {
            latestModelAssetId = bcast.assetId;
            shouldRefreshAssets = true;
          }
          if (bcast.targetTab) {
            focusTab = bcast.targetTab;
          }
        }

        for (const ev of [...newEvents].reverse()) {
          if (!ev.ok) continue;
          if (ev.assetId) {
            latestModelAssetId = ev.assetId;
            shouldRefreshAssets = true;
          }
          if (ev.mutating) {
            if (ev.tool === "assets" || ev.tool === "model_3d") {
              shouldRefreshAssets = true;
              if (ev.action.startsWith("task_")) shouldRefreshMaster3d = true;
              focusTab = "models";
            } else if (ev.tool === "motion" || ev.tool === "character_assembly") {
              shouldRefreshAssets = true;
              focusTab = "motion";
            } else if (ev.tool === "sfx") {
              shouldRefreshAudio = true;
              focusTab = "sfx";
            } else if (ev.tool === "ui") {
              shouldRefreshUi = true;
              focusTab = "ui";
            }
          }
        }

        if (focusTab === "models") {
          try {
            if (latestModelAssetId) sessionStorage.setItem(projectDraftKey("asset-studio.selection.model"), latestModelAssetId);
          } catch { /* The mounted workspace also handles the live events. */ }
          setTab("model");
        }
        else if (focusTab === "motion") setTab("motion");
        else if (focusTab === "sfx") setTab("sfx");
        else if (focusTab === "ui") setTab("ui");
        else if (focusTab === "vfx") setTab("vfx");

        if (shouldRefreshAssets) {
          window.dispatchEvent(
            new CustomEvent("studio-assets-changed", {
              detail: latestModelAssetId ? { selectAssetId: latestModelAssetId } : undefined,
            }),
          );
        }
        if (shouldRefreshMaster3d) {
          window.dispatchEvent(new CustomEvent("studio-master3d-updated"));
        }
        if (shouldRefreshAudio) {
          window.dispatchEvent(new CustomEvent("studio-audio-changed"));
        }
        if (shouldRefreshUi) {
          window.dispatchEvent(new CustomEvent("studio-ui-changed"));
        }

        // 2. Drive the global Live MCP Broadcast HUD (never a black box!)
        if (active.length > 0) {
          clearTimeout(mcpLiveHideRef.current);
          const cur = active[0];
          const useBcast = Boolean(bcast && !bcast.done && Date.now() / 1000 - bcast.ts < 45);
          setMcpLiveHud({
            running: true,
            stage: useBcast ? bcast!.stage : `${cur.tool}.${cur.action}`,
            detail: useBcast ? bcast!.message : cur.label || t("正在执行 MCP 指令…"),
            progress: useBcast ? (bcast!.progress ?? null) : null,
            source: cur.source || bcast?.source || "local",
            clientIp: cur.clientIp || bcast?.clientIp || "127.0.0.1",
            recent,
          });
        } else if (seqChanged) {
          clearTimeout(mcpLiveHideRef.current);
          const latest = newEvents[0];
          const hasLiveBcast = Boolean(bcast && Date.now() / 1000 - bcast.ts < 30);
          const runningBcast = Boolean(hasLiveBcast && !bcast!.done);
          setMcpLiveHud({
            running: runningBcast,
            stage: hasLiveBcast
              ? bcast!.stage
              : latest
                ? `${latest.tool}.${latest.action}`
                : t("MCP 实时同步"),
            detail: hasLiveBcast
              ? bcast!.message
              : latest
                ? `${latest.label || latest.action}${latest.durationMs ? ` (${Math.round(latest.durationMs)}ms)` : ""}`
                : t("已完成同步"),
            progress: hasLiveBcast ? (bcast!.progress ?? (bcast!.done ? 100 : null)) : null,
            source: latest?.source || bcast?.source || "local",
            clientIp: latest?.clientIp || bcast?.clientIp || "127.0.0.1",
            recent,
          });
          if (!runningBcast) {
            mcpLiveHideRef.current = setTimeout(() => {
              if (alive) setMcpLiveHud(null);
            }, 9000);
          }
        }
      } catch {
        // Backend offline: clear stale running HUD instead of freezing it on screen.
        if (alive) {
          clearTimeout(mcpLiveHideRef.current);
          setMcpLiveHud(null);
        }
      }
    };
    void syncMcpLive();
    const timer = setInterval(() => void syncMcpLive(), 750);
    return () => {
      alive = false;
      clearInterval(timer);
      clearTimeout(mcpLiveHideRef.current);
    };
  }, []);

  const routeMcpCommand = useCallback(
    (raw: unknown) => {
      const cmd = raw && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
      const type = String(cmd.type ?? "");
      const target = String(cmd.target ?? "");
      const isSceneTarget =
        target === "scene" ||
        type.startsWith("actor.") ||
        type.startsWith("audio.") ||
        type === "scene.load" ||
        (type === "workspace.read" && directorMode !== "closed");
      if (isSceneTarget) {
        if (type !== "workspace.read") {
          setDirectorMode((cur) => (cur === "closed" ? "fullscreen" : cur));
        }
        return sceneStudio.dispatchCommand(raw);
      }
      return studio.dispatchCommand(raw);
    },
    [directorMode, sceneStudio, studio],
  );

  useCommandReceiver(routeMcpCommand, {
    onWorkspaceView: ({ tab: nextTab, directorMode: nextMode }) => {
      if (nextTab === "models" || nextTab === "model") openAssetTab("model");
      else if (nextTab === "motion") openAssetTab("motion");
      else if (nextTab === "vfx") openAssetTab("vfx");
      else if (nextTab === "sfx") openAssetTab("sfx");
      else if (nextTab === "ui") openAssetTab("ui");
      else if (nextTab === "director" || nextTab === "scene") setDirectorMode("fullscreen");
      if (nextMode === "normal") setDirectorMode("closed");
      else if (nextMode === "immersive") setDirectorMode("fullscreen");
      else if (nextMode === "split") setDirectorMode("split");
    },
    onUiSync: async () => {
      await uiVectorControlRef.current?.reload();
    },
    onUiCapture: async (artboardId) => {
      openAssetTab("ui");
      for (let i = 0; i < 20; i++) {
        if (uiVectorControlRef.current) break;
        await new Promise<void>((r) => requestAnimationFrame(() => r()));
      }
      const handle = uiVectorControlRef.current;
      if (!handle) {
        return { ok: false, revision: "", error: t("UI 矢量工坊未挂载"), code: "UNAVAILABLE" };
      }
      const cap = await handle.capture(artboardId);
      if (!cap.ok) {
        return { ok: false, revision: "", error: cap.error || t("UI 截图失败") };
      }
      return { ok: true, revision: "", data: cap };
    },
    onSceneDirectorControl: async (command) => {
      setDirectorMode((cur) => (cur === "closed" ? "fullscreen" : cur));
      for (let i = 0; i < 20; i++) {
        if (directorControlRef.current) break;
        await new Promise<void>((r) => requestAnimationFrame(() => r()));
      }
      const ctrl = directorControlRef.current;
      if (!ctrl) {
        return {
          ok: false,
          revision: sceneStudio.currentRevision,
          error: t("场景导演台尚未完成挂载"),
          code: "UNAVAILABLE",
        };
      }
      const res = await ctrl.applyControl(command);
      return {
        ok: res.ok,
        revision: sceneStudio.currentRevision,
        ...(res.error ? { error: res.error } : {}),
        ...(res.data !== undefined ? { data: res.data } : {}),
      };
    },
    onSeek: (targetFrame, itemId, layerId) => {
      seek(targetFrame);
      if (itemId && studio.items.some((i) => i.id === itemId)) {
        studio.select(itemId);
        if (layerId !== undefined) {
          setFocusedLayer(layerId ? { itemId, layerId } : null);
        }
      }
    },
    onCapture: async ({ frame: targetFrame, itemId, layerId, maxWidth, target }) => {
      const wantsScene = target === "scene" || directorMode !== "closed";
      if (wantsScene) {
        setDirectorMode((cur) => (cur === "closed" ? "fullscreen" : cur));
        for (let i = 0; i < 20; i++) {
          if (directorControlRef.current) break;
          await new Promise<void>((r) => requestAnimationFrame(() => r()));
        }
      }
      if (targetFrame !== undefined) seek(targetFrame);
      const targetStore = wantsScene ? sceneStudio : studio;
      if (itemId && targetStore.items.some((i) => i.id === itemId)) {
        targetStore.select(itemId);
        if (!wantsScene && layerId !== undefined) {
          setFocusedLayer(layerId ? { itemId, layerId } : null);
        }
      }
      await new Promise<void>((r) =>
        requestAnimationFrame(() => requestAnimationFrame(() => r())),
      );
      const useDirectorViewport = wantsScene && Boolean(directorControlRef.current);
      const shot = useDirectorViewport
        ? directorControlRef.current?.capture(maxWidth ?? 960)
        : captureRef.current?.(maxWidth ?? 960);
      const rev = useDirectorViewport ? sceneStudio.currentRevision : studio.currentRevision;
      if (!shot) {
        return {
          ok: false,
          revision: rev,
          error: t("无法捕获当前 3D 视口画面"),
          code: "UNAVAILABLE",
        };
      }
      return {
        ok: true,
        revision: rev,
        data: {
          frame: targetFrame ?? frameRef.current,
          width: shot.width,
          height: shot.height,
          imageDataUrl: shot.imageDataUrl,
        },
      };
    },
    onLiveStatus: (status) => {
      clearTimeout(liveAiTimer.current);
      if (status.active) {
        const isSceneNote = status.scope === "scene";
        if (isSceneNote) {
          setDirectorMode((cur) => (cur === "closed" ? "fullscreen" : cur));
        } else {
          openAssetTab("vfx");
        }
        if (status.frame !== undefined) seek(status.frame);
        const noteStore = isSceneNote ? sceneStudio : studio;
        if (status.itemId && noteStore.items.some((i) => i.id === status.itemId)) {
          noteStore.select(status.itemId);
          if (!isSceneNote) {
            setFocusedLayer(
              status.layerId
                ? { itemId: status.itemId, layerId: status.layerId }
                : null,
            );
          }
        }
        setLiveAi(status);
      } else {
        setLiveAi(
          status.step
            ? { ...status, active: false }
            : null,
        );
        if (status.step) {
          liveAiTimer.current = setTimeout(() => setLiveAi(null), 4200);
        }
      }
      void frameNotes.refresh();
    },
    onCommandExecuted: (command, result) => {
      const type = String(command.type ?? "");
      if (
        result.ok &&
        ["vfx.node.update", "vfx.layer.update", "vfx.layer.texture", "item.update", "item.add"].includes(type)
      ) {
        const cmdFrame =
          typeof command.frame === "number" ? command.frame : undefined;
        const resData = result.data as { id?: string; item?: { id?: string } } | undefined;
        const cmdItem =
          (typeof command.id === "string" ? command.id : undefined) ??
          resData?.id ??
          resData?.item?.id;
        const cmdLayer =
          typeof command.layerId === "string" ? command.layerId : null;
        const cmdTargetStudio = String(command.target ?? "vfx") === "scene" ? sceneStudio : studio;
        if (cmdFrame !== undefined) seek(cmdFrame);
        if (cmdItem) {
          cmdTargetStudio.select(cmdItem);
          if (cmdLayer) setFocusedLayer({ itemId: cmdItem, layerId: cmdLayer });
        }
        const desc =
          type === "vfx.layer.texture"
            ? t("AI 已热替换图层贴图")
            : type === "vfx.node.update"
              ? t("AI 已更新逐帧节点参数")
              : type === "vfx.layer.update"
                ? t("AI 已调整图层显隐")
                : t("AI 已实时更新特效场景");
        clearTimeout(liveAiTimer.current);
        setLiveAi((prev) => ({
          active: prev?.active ?? false,
          noteId: prev?.noteId,
          frame: cmdFrame ?? prev?.frame ?? frameRef.current,
          itemId: cmdItem ?? prev?.itemId ?? null,
          layerId: cmdLayer ?? prev?.layerId ?? null,
          step: prev?.active && prev.step ? `${prev.step} · ${desc}` : desc,
          currentStep: prev?.currentStep ?? null,
          totalSteps: prev?.totalSteps ?? null,
        }));
        liveAiTimer.current = setTimeout(() => {
          setLiveAi((prev) => (prev?.active ? prev : null));
        }, 3800);
        void frameNotes.refresh();
      }
    },
  });
  const togglePlay = useCallback(() => {
    setReplay(null);
    if (!playing && frameRef.current === LAST_FRAME) showFrame(0);
    setPlaying((p) => !p);
  }, [playing, showFrame]);

  useEffect(() => {
    if (!playing) {
      sceneAudioEngine.stopTimeline();
      return;
    }
    const activeClips = isDirectorVisible ? sceneStudio.audioClips : [];
    const onAudioError = (err: Error) => reportError(err.message || t("音频解码或加载失败"));
    sceneAudioEngine.scheduleFromFrame(frameRef.current, activeClips, onAudioError);
    let startTime: number | undefined;
    const startFrame = frameRef.current;
    let lastWrapped = 0;
    let raf = 0;
    function step(now: number) {
      startTime ??= now;
      const next = startFrame + Math.floor(((now - startTime) * FPS) / 1000);
      if (next > LAST_FRAME && !loop) {
        showFrame(LAST_FRAME);
        setPlaying(false);
        return;
      }
      const cycle = Math.floor(next / (LAST_FRAME + 1));
      if (cycle > lastWrapped) {
        lastWrapped = cycle;
        sceneAudioEngine.scheduleFromFrame(0, activeClips, onAudioError);
      }
      showFrame(next % (LAST_FRAME + 1));
      raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    return () => {
      cancelAnimationFrame(raf);
      sceneAudioEngine.stopTimeline();
    };
  }, [playing, loop, showFrame, isDirectorVisible, sceneStudio.audioClips, reportError, t]);

  const replaySeq = replay?.seq ?? 0;
  const replayId = replay?.id ?? "";
  const replayLength = studio.items.find(i=>i.id===replayId)?.vfx?.design?.frames ?? 90;
  useEffect(() => {
    if (!replaySeq || !replayId) return;
    let startTime: number | undefined;
    let raf = 0;
    function step(now: number) {
      startTime ??= now;
      const f = Math.floor(((now - startTime) * FPS) / 1000);
      if (f >= replayLength) {
        setReplay(null);
        return;
      }
      setReplay((prev) =>
        prev && prev.seq === replaySeq
          ? prev.frame === f
            ? prev
            : { ...prev, frame: f }
          : prev,
      );
      raf = requestAnimationFrame(step);
    }
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [replaySeq, replayId,replayLength]);

  const keyStateRef = useRef({
    tab,
    isDirectorVisible,
    dialog,
    selected: activeStudio.items.find((item) => item.id === activeStudio.selectedId) ?? null,
    undo: activeStudio.undo,
    redo: activeStudio.redo,
    remove: activeStudio.remove,
    togglePlay,
    seek,
  });
  keyStateRef.current = {
    tab,
    isDirectorVisible,
    dialog,
    selected: activeStudio.items.find((item) => item.id === activeStudio.selectedId) ?? null,
    undo: activeStudio.undo,
    redo: activeStudio.redo,
    remove: activeStudio.remove,
    togglePlay,
    seek,
  };

  useEffect(() => {
    function handleKey(event: KeyboardEvent) {
      const cur = keyStateRef.current;
      const el = event.target;
      if (
        event.defaultPrevented ||
        (!cur.isDirectorVisible && cur.tab !== "vfx") ||
        cur.dialog ||
        !(el instanceof HTMLElement) ||
        el.closest("input,textarea,select,dialog,[contenteditable=true],[role=separator]") ||
        (cur.isDirectorVisible && !!el.closest(".as-split-left"))
      )
        return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
        event.preventDefault();
        if (event.shiftKey) cur.redo();
        else cur.undo();
      } else if (event.code === "Space" && !el.closest("button")) {
        event.preventDefault();
        cur.togglePlay();
      } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
        event.preventDefault();
        cur.seek(frameRef.current + (event.key === "ArrowLeft" ? -1 : 1));
      } else if (event.key === "Delete" && cur.selected) {
        cur.remove(cur.selected.id);
      }
    }
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, []);

  // A cloud preset is placed with its design, fetched through the preset store (docs/PRESET_DELIVERY.md); from then on
  // it is the user's own scene data.
  async function addPreset(assetId: string, x: number, z: number, anchor?: "preview") {
    try {
      const id = await studio.addPreset(assetId, x, z, anchor);
      if (id) {
        setReplay({ id, frame: 0, seq: ++seq.current });
        setMobilePane(null);
        notify(t("已添加场景实例"));
      }
    } catch (error) {
      const msg = presetErrorText(error);
      reportError(msg);
      const code = errorCode(error);
      if (code === "AUTH_REQUIRED" || code === "LICENCE_EXPIRED") {
        promptAccountLogin(msg);
      }
    }
  }

  function add(assetId: string, x = 0, z = 0, anchor?: "preview") {
    if (isPresetId(assetId)) {
      void addPreset(assetId, x, z, anchor);
      return;
    }
    const id = studio.add(assetId, x, z, anchor);
    if (id) {
      setReplay({ id, frame: 0, seq: ++seq.current });
      setMobilePane(null);
      notify(t("已添加场景实例"));
    }
  }

  // Restore the exact editable graph whose rendered revision passed the jury. Loading a
  // workflow on tab switches or reconnects must not add another instance to the scene.
  const openingVfx = useRef(new Set<string>());
  const lastVfxRequest = useRef("");
  async function openBakedVfx(assetId: string) {
    lastVfxRequest.current = assetId;
    if (openingVfx.current.has(assetId)) return;
    openingVfx.current.add(assetId);
    try {
      const history = await fetchAssetHistory(assetId);
      if (lastVfxRequest.current !== assetId) return;
      const operation = history.revisions.find(r => r.asset === assetId && r.source === "vfx" &&
        typeof r.operation === "object" && r.operation?.kind === "vfx_bake")?.operation;
      const spec = typeof operation === "object" && Array.isArray(operation?.items)
        ? operation.items[0] as GeneratedVfxSpec : undefined;
      if (!spec?.graph?.design) throw new Error(t("无法读取已审核的特效源文件"));
      await rememberAtlas(spec.graph.materialAtlas);
      if (lastVfxRequest.current !== assetId) return;
      const signature = JSON.stringify(normalizeGraph(spec.graph));
      const same = studio.customAssets.find(a => a.color === spec.color && a.kind === spec.kind &&
        a.name === spec.name && JSON.stringify(normalizeGraph(a.vfx)) === signature);
      if (same) {
        const id = studio.items.find(i => i.assetId === same.id)?.id ?? studio.add(same.id);
        if (id) {
          setSoloDesign(id);
          seek(spec.graph.design.event ?? Math.round(spec.graph.design.frames * .6));
          setReplay({id, frame:0, seq:++seq.current});
        }
      } else handleCreateVfx(spec);
    } catch(error) {
      if (lastVfxRequest.current === assetId)
        reportError(error instanceof Error ? error.message : t("无法读取已审核的特效源文件"));
    } finally {
      openingVfx.current.delete(assetId);
    }
  }

  function handleCreateVfx(spec: GeneratedVfxSpec): boolean {
    const created = studio.dispatchCommand({
      type: "vfx.create",
      name: spec.name,
      kind: spec.kind,
      color: spec.color,
      category: spec.category,
      tags: spec.tags,
      description: spec.description,
      graph: spec.graph,
    });
    if (created.ok && created.data && typeof (created.data as { assetId?: string }).assetId === "string") {
      const sourceId = (created.data as { assetId: string }).assetId;
      if (spec.graph.design) {
        const id = studio.add(sourceId);
        if (!id) {reportError(t("已生成源文件，加入场景失败"));return false;}
        setSoloDesign(id);
        // On completion of a one-shot, park on a representative frame instead of blank F000.
        seek(spec.graph.design.event ?? Math.round(spec.graph.design.frames*.60));
        setReplay({id,frame:0,seq:++seq.current});
        setMobilePane(null);
      } else add(sourceId);
      const tagText = spec.tags?.length ? " · " + spec.tags.slice(0, 3).map((tag) => "#" + tc(tag)).join(" ") : "";
      if(spec.planner==="import"){notify(t("已打开分层特效 {name}", { name: spec.name }));return true;}
      const created2 = { name: spec.name, category: tc(spec.category), tags: tagText };
      notify(t("AI已生成分层特效：{name}（{category}{tags}）", created2));
      return true;
    } else {
      reportError(created.error || t("特效创建失败"));
      return false;
    }
  }

  async function publishSceneVfx(target: PublishTarget|"glb") {
    if (!studio.items.length || vfxPublishing) return;
    if (!guardVfxExport(studio.items)) return;
    // Pre-check target engine availability before baking so user doesn't wait only to get HTTP 412
    const targetInfo = target==="glb" ? undefined : envStatus?.editors?.[target];
    if (targetInfo && !targetInfo.available) {
      reportError(t("未检测到本机安装的 {engine}，无法直接导出并启动该引擎。请先在「运行环境」配置路径。", { engine: target.toUpperCase() }));
      openSettingsPane("env");
      void refreshEnv();
      return;
    }
    setVfxPublishing(target);
    try {
      const items = studio.readWorkspace().items.filter(it=>!solo || it.id===solo).map(bakeItem);
      const { jobId } = await apiJson<{ jobId: string }>(
        "/production/vfx/bake",
        post({ name: studio.sceneTitle || t("分层特效"), items }),
      );
      let assetId = "";
      for (let i = 0; i < 120; i++) {
        const job = await apiJson<{ status: string; asset?: { id: string }; error?: string }>(
          "/production/jobs/" + encodeURIComponent(jobId),
        );
        if (job.status === "succeeded" && job.asset?.id) {
          assetId = job.asset.id;
          break;
        }
        if (job.status === "failed") throw Error(job.error || t("特效烘焙失败"));
        await new Promise((r) => setTimeout(r, 350));
      }
      if (!assetId) throw Error(t("特效烘焙超时"));
      window.dispatchEvent(new Event("studio-assets-changed"));
      if (target==="glb") {
        const bytes=await apiBytes("/assets/"+encodeURIComponent(assetId)+"/file");
        downloadGlb(bytes,studio.sceneTitle||t("分层特效"));
        notify(t("已烘焙 GLB 并请求下载。部分着色器和动态透明度已简化。"));
        return;
      }
      const receipt = await publishAsset(assetId, target, null, true);
      if (receipt.engineLaunched) {
        notify(t("GLB 简化烘焙已导出并打开 {engine} · 部分着色器和透明度已转换为网格动画 · {path}", { engine: target.toUpperCase(), path: receipt.path }));
      } else if (receipt.mode === "ue5_bundle") {
        notify(t("GLB 简化烘焙已导出 UE5 交换包 · 部分着色器和透明度已转换为网格动画 · {path}", { path: receipt.path }));
      } else {
        notify(t("GLB 简化烘焙已导入 {engine} · 部分着色器和透明度已转换为网格动画 · {path}", { engine: target.toUpperCase(), path: receipt.path }));
      }
    } catch (err) {
      reportError(err instanceof Error ? err.message : String(err));
      if (errorCode(err) === "EDITOR_NOT_FOUND") {
        openSettingsPane("env");
        void refreshEnv();
      }
    } finally {
      setVfxPublishing("");
    }
  }

  function arrangeCompare() {
    const list = studio.items;
    if (list.length < 2) return;
    const spacing = 5.4;
    const startX = -((list.length - 1) * spacing) / 2;
    list.forEach((item, idx) => {
      const targetX = Math.round((startX + idx * spacing) * 100) / 100;
      studio.update(item.id, {
        x: targetX,
        y: 0,
        z: 0,
        ...(item.anchor ? { anchor: undefined } : {}),
      });
    });
    setFrameAllKey((k) => k + 1);
    notify(t("已横向排列对比（可直接拖动特效或坐标轴微调）"));
  }

  function stackCenter() {
    const list = studio.items;
    if (list.length < 2) return;
    list.forEach((item) => {
      studio.update(item.id, {
        x: 0,
        y: 0,
        z: 0,
        ...(item.anchor ? { anchor: undefined } : {}),
      });
    });
    setResetKey((k) => k + 1);
    notify(t("已居中叠合为复合特效"));
  }

  useEffect(() => {
    if (!activeDrag) {
      if (springSwitchTimer.current) {
        clearTimeout(springSwitchTimer.current);
        springSwitchTimer.current = null;
      }
      setSceneDropHover("none");
    }
  }, [activeDrag]);

  const cancelSpringSwitch = useCallback(() => {
    if (springSwitchTimer.current) {
      clearTimeout(springSwitchTimer.current);
      springSwitchTimer.current = null;
    }
  }, []);

  const scheduleSpringSwitchToScene = useCallback(
    (delayMs = 360) => {
      if (directorMode !== "closed" || springSwitchTimer.current) return;
      springSwitchTimer.current = setTimeout(() => {
        springSwitchTimer.current = null;
        setSceneDropHover("none");
        setDirectorMode("split");
        notify(t("已展开右侧实时 3D 导演舞台 — 直接松手即可精准落位！"));
      }, delayMs);
    },
    [directorMode],
  );

  const dropCrossStudioAssetToScene = useCallback(
    async (payload: CrossStudioDragPayload | null, switchToScene: boolean) => {
      cancelSpringSwitch();
      setSceneDropHover("none");
      clearActiveStudioDrag();
      if (!payload) return;

      if (payload.kind === "model" || payload.kind === "motion") {
        const count = sceneStudio.actors.length;
        const offsetX = count === 0 ? 0 : ((count % 2 === 1 ? 1 : -1) * Math.ceil(count / 2) * 1.6);
        const createdId = sceneStudio.addActor({
          assetId: payload.id,
          name: payload.name,
          role: payload.role ?? (payload.kind === "motion" ? "character" : "prop"),
          x: offsetX,
          y: 0,
          z: 0,
        });
        if (createdId) {
          sceneStudio.select(null);
          setSelectedAudioId(null);
          setSelectedActorId(createdId);
          if (switchToScene) revealSceneStage();
          notify(
            switchToScene
              ? t("已将{kind}「{name}」拖入场景合成舞台", { kind: dragKindLabel(payload.kind), name: payload.name })
              : t("已放入场景合成：「{name}」（可继续拖入其他素材）", { name: payload.name }),
          );
        }
        return;
      }

      if (payload.kind === "vfx") {
        let targetAssetId = payload.id;
        const customDef = studio.customAssets.find((a) => a.id === payload.id);
        if (customDef && !sceneStudio.customAssets.some((a) => a.id === customDef.id)) {
          const createdCustom = sceneStudio.dispatchCommand({
            type: "vfx.create",
            name: customDef.name,
            kind: customDef.kind,
            color: customDef.color,
            category: customDef.category,
            tags: customDef.tags,
            description: customDef.description,
            graph: structuredClone(customDef.vfx ?? emptyGraph()),
          });
          const newId = (createdCustom.data as { assetId?: string } | undefined)?.assetId;
          if (newId) targetAssetId = newId;
        }
        const createdId = sceneStudio.add(targetAssetId, 0, 0);
        if (createdId) {
          if (switchToScene) revealSceneStage();
          notify(
            switchToScene
              ? t("已将特效「{name}」拖入场景合成舞台", { name: payload.name })
              : t("已放入场景合成：特效「{name}」（可继续拖入其他素材）", { name: payload.name }),
          );
        }
        return;
      }

      if (payload.kind === "sfx") {
        sceneStudio.addAudio({
          audioId: payload.id,
          name: payload.name,
          url: payload.url,
          startFrame: frameRef.current,
          durationSec: payload.durationSec || 1.6,
          volume: 0.9,
          muted: false,
          category: payload.category,
          prompt: payload.prompt,
          waveform: payload.waveform ?? Array.from({ length: 32 }, () => 0.45),
        });
        if (switchToScene) revealSceneStage();
        notify(
          switchToScene
            ? t("已将音效「{name}」拖入场景合成 {frame}", { name: payload.name, frame: "F" + String(frameRef.current).padStart(3, "0") })
            : t("已放入场景合成：音效「{name}」（可继续拖入其他素材）", { name: payload.name }),
        );
        return;
      }

    },
    [cancelSpringSwitch, sceneStudio, studio.customAssets],
  );

  useEffect(() => {
    return subscribeSendAssetToScene((payload, switchToScene) => {
      void dropCrossStudioAssetToScene(payload, switchToScene);
    });
  }, [dropCrossStudioAssetToScene]);

  function sendCurrentVfxToScene() {
    const targets = selected ? [selected] : studio.items;
    if (!targets.length) {
      setTab("scene");
      notify(t("已切换到场景合成舞台"));
      return;
    }
    let sentCount = 0;
    for (const item of targets) {
      let targetAssetId = item.assetId;
      const customDef = studio.customAssets.find((a) => a.id === item.assetId);
      if (customDef && !sceneStudio.customAssets.some((a) => a.id === customDef.id)) {
        const createdCustom = sceneStudio.dispatchCommand({
          type: "vfx.create",
          name: customDef.name,
          kind: customDef.kind,
          color: customDef.color,
          category: customDef.category,
          tags: customDef.tags,
          description: customDef.description,
          graph: structuredClone(item.vfx ?? customDef.vfx ?? emptyGraph()),
        });
        const newAssetId = (createdCustom.data as { assetId?: string } | undefined)?.assetId;
        if (newAssetId) targetAssetId = newAssetId;
      }
      const createdId = sceneStudio.add(targetAssetId, item.x, item.z);
      if (createdId) {
        sceneStudio.update(createdId, {
          name: item.name,
          color: item.color,
          y: item.y,
          rotation: item.rotation,
          scale: item.scale,
          intensity: item.intensity,
          startFrame: item.startFrame,
          ...(item.vfx ? { vfx: structuredClone(item.vfx) } : {}),
        });
        sentCount += 1;
      }
    }
    revealSceneStage();
    notify(
      sentCount === 1
        ? t("已将特效「{name}」发送到场景导演台", { name: targets[0].name })
        : t("已将 {n} 组特效发送到场景导演台", { n: sentCount }),
    );
  }

  function changeScene(action: () => void) {
    action();
    seek(0);
    setDialog(null);
    setMobilePane(null);
    setResetKey((k) => k + 1);
  }
  const currentError = activeStudio.storageError;
  const renderSceneDirector = (compactSplit = false) => (
    <Suspense fallback={loadingStudio}>
    <SceneDirectorStudio
      key={workshopKey}
      studio={sceneStudio}
      frame={frame}
      setFrame={(next) => {
        const resolved = typeof next === "function" ? next(frameRef.current) : next;
        seek(resolved);
      }}
      playing={playing}
      setPlaying={setPlaying}
      loop={loop}
      setLoop={setLoop}
      frameNotes={sceneFrameNotes}
      onAddFrameNote={async (f, text) => Boolean(await frameNotes.addNote({ frame: f, comment: text, scope: "scene" }))}
      onRemoveFrameNote={(id) => {
        void frameNotes.deleteNote(id);
      }}
      onNotice={notify}
      onError={reportError}
      onOpenTab={(targetTab) => openAssetTab(targetTab)}
      incomingSfx={incomingSfx}
      compactSplit={compactSplit}
      // Full screen: the stage header carries scene name, undo and save, and the top bar carries the way back.
      showWindowSlot={compactSplit}
      onExpandFullscreen={() => setDirectorMode("fullscreen")}
      onCloseSplit={() => setDirectorMode("closed")}
      controlRef={directorControlRef}
    />
    </Suspense>
  );

  const licenceCtx = useMemo(
    () => ({
      commercial: isCommercialStatus(commercialStatus),
      openPlans: () => openSettingsPane("plans"),
    }),
    [commercialStatus, openSettingsPane],
  );

  return (
    <LicenceContext.Provider value={licenceCtx}>
    <div className="studio-shell">
      <AppBar
        onOpenWorkflowRun={(run) => openWorkflowRun({ runId: run.id, domain: run.domain })}
        workshop={assetTab}
        directorMode={directorMode}
        sceneCount={sceneAssetTotal}
        onWorkshop={openAssetTab}
        onDirector={() => setDirectorMode("fullscreen")}
        onToggleSplit={() => setDirectorMode((cur) => (cur === "split" ? "closed" : "split"))}
        drop={{
          ready: !!activeDrag && directorMode === "closed",
          over: sceneDropHover === "tab",
          onDragOver: (e) => {
            if (directorMode !== "closed") return;
            if (
              activeDrag ||
              e.dataTransfer.types.includes(STUDIO_DRAG_MIME) ||
              e.dataTransfer.types.includes("text/asset-id")
            ) {
              e.preventDefault();
              e.dataTransfer.dropEffect = "copy";
              if (sceneDropHover !== "tab") setSceneDropHover("tab");
              scheduleSpringSwitchToScene(360);
            }
          },
          onDragLeave: () => {
            cancelSpringSwitch();
            if (sceneDropHover === "tab") setSceneDropHover("none");
          },
          onDrop: (e) => {
            if (directorMode !== "closed") return;
            e.preventDefault();
            void dropCrossStudioAssetToScene(readStudioDrag(e), true);
          },
        }}
        system={{
          core: coreState,
          mcpCalls: mcpCallCount,
          blender: envStatus
            ? { available: !!envStatus.editors?.blender?.available, version: envStatus.editors?.blender?.versionNumber ?? null }
            : null,
          credits: commercialStatus ? commercialStatus.credits : null,
          llmLabel: activeLlmLabel ? tc(activeLlmLabel) : null,
          agentCliLabel: activeCliLabel,
          agentPreferredCli: preferredCli,
          agentCliOptions,
          agentOpen,
        }}
        onOpen={(next) => {
          openSettingsPane(next);
          if (next === "env" || (!next && readLastSettingsPane() === "env")) void refreshEnv();
        }}
        onSelectAgentCli={(cliId) => {
          void apiJson("/production/agent-model/settings", {
            method: "PUT",
            body: JSON.stringify({ preferredCli: cliId }),
          })
            .then(() => {
              window.dispatchEvent(new CustomEvent("studio-agent-cli-updated"));
            })
            .catch((err) => {
              reportError(err instanceof Error ? err.message : String(err));
            });
        }}
        onToggleAgent={() => setAgentOpen((v) => !v)}
        locale={locale}
        onLocale={setLocale}
        theme={themeMode}
        onToggleTheme={toggleThemeMode}
      />

      {/* Cross-Studio Magnetic Drop Portal — shown ONLY when dragging an asset while Director Stage is closed */}
      {activeDrag && directorMode === "closed" && (
        <div className="as-drag-portal-wrap" role="region" aria-label={t("跨工坊拖拽入场区")}>
          <div className="as-drag-portal">
            <div className="as-drag-portal-meta">
              <span className="as-drag-kind-pill">{dragKindLabel(activeDrag.kind)}</span>
              <strong>{activeDrag.name}</strong>
              <span className="as-drag-scene-stat">
                {t("导演台内：{stats}", { stats: [
                  t("{n} 角色", { n: sceneStudio.actors.length }),
                  t("{n} 特效", { n: sceneStudio.items.length }),
                  t("{n} 音效", { n: sceneStudio.audioClips.length }),
                ].join(" · ") })}
              </span>
            </div>
            <div className="as-drag-portal-zones">
              <div
                className={`as-drop-zone is-quick${sceneDropHover === "quick" ? " is-over" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  e.dataTransfer.dropEffect = "copy";
                  cancelSpringSwitch();
                  if (sceneDropHover !== "quick") setSceneDropHover("quick");
                }}
                onDragLeave={() => {
                  if (sceneDropHover === "quick") setSceneDropHover("none");
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  void dropCrossStudioAssetToScene(readStudioDrag(e), false);
                }}
              >
                <Layers3 size={14} />
                <span>{t("松手放入导演台（留在本页继续挑）")}</span>
              </div>
              <div
                className={`as-drop-zone is-stage${sceneDropHover === "stage" ? " is-over" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  e.dataTransfer.dropEffect = "copy";
                  if (sceneDropHover !== "stage") setSceneDropHover("stage");
                  scheduleSpringSwitchToScene(340);
                }}
                onDragLeave={() => {
                  cancelSpringSwitch();
                  if (sceneDropHover === "stage") setSceneDropHover("none");
                }}
                onDrop={(e) => {
                  e.preventDefault();
                  void dropCrossStudioAssetToScene(readStudioDrag(e), true);
                }}
              >
                <Columns2 size={14} />
                <span>{t("悬停 {seconds} 展开分屏 3D 舞台精准落位", { seconds: "0.35s" })}</span>
              </div>
            </div>
          </div>
        </div>
      )}

      <StatusSlotContext.Provider value={statusSlots}>
      {isDirectorFull ? (
        <div className="studio-body--prod-wrap">
          <div className="studio-body studio-body--prod">
            {renderSceneDirector(false)}
          </div>
        </div>
      ) : (
        <div
          ref={splitShellRef}
          className={directorMode === "split" ? "as-split-shell" : "as-single-shell"}
        >
          <div className={directorMode === "split" ? "as-split-left" : "as-single-pane"}>
            <Suspense fallback={loadingStudio}>
            {assetTab === "model" ? (
              <div className="studio-body--prod-wrap">
                <BlenderMissingBanner
                  status={envStatus}
                  onRefresh={refreshEnv}
                  onOpenModal={() => {
                    openSettingsPane("env");
                    void refreshEnv();
                  }}
                />
                <div className="studio-body studio-body--prod">
                  <ModelStudio
                    key={workshopKey}
                    openPresetsSeq={openModelPresetsSeq}
                    onOpenEnv={() => {
                      openSettingsPane("env");
                      void refreshEnv();
                    }}
                    onSendToScene={(assetId, name, role) => {
                      const id = sceneStudio.addActor({ assetId, name, role });
                      if (id) {
                        sceneStudio.select(null);
                        setSelectedAudioId(null);
                        setSelectedActorId(id);
                        revealSceneStage();
                        notify(t("已将「{name}」放入场景导演台", { name }));
                      }
                    }}
                  />
                </div>
              </div>
            ) : assetTab === "motion" ? (
              <div className="studio-body--prod-wrap">
                <BlenderMissingBanner
                  status={envStatus}
                  onRefresh={refreshEnv}
                  onOpenModal={() => {
                    openSettingsPane("env");
                    void refreshEnv();
                  }}
                />
                <div className="studio-body studio-body--prod">
                  <MotionStudio
                    key={workshopKey}
                    openPresetsReq={openMotionPresetsReq}
                    onSendToScene={(assetId, name, role) => {
                      const id = sceneStudio.addActor({ assetId, name, role });
                      if (id) {
                        sceneStudio.select(null);
                        setSelectedAudioId(null);
                        setSelectedActorId(id);
                        revealSceneStage();
                        notify(t("已将动作模型「{name}」放入场景导演台", { name }));
                      }
                    }}
                  />
                </div>
              </div>
            ) : assetTab === "sfx" ? (
              <div className="studio-body--prod-wrap">
                <div className="studio-body studio-body--prod">
                  <SfxStudio
                    key={workshopKey}
                    onSendToScene={(clip) => {
                      incomingSfxSeq.current += 1;
                      setIncomingSfx({
                        id: clip.id,
                        name: clip.name,
                        url: clip.url,
                        durationSec: clip.durationSec,
                        targetFrame: clip.targetFrame ?? frame,
                        seq: incomingSfxSeq.current,
                      });
                      revealSceneStage();
                      notify(t("已将音效「{name}」送入场景导演台 {frame}", { name: clip.name, frame: "F" + String(clip.targetFrame ?? frame).padStart(3, "0") }));
                    }}
                    onNotice={notify}
                    onError={reportError}
                  />
                </div>
              </div>
            ) : assetTab === "ui" ? (
              <div className="studio-body--prod-wrap">
                <div className="studio-body studio-body--prod">
                  <UiVectorStudio
                    key={workshopKey}
                    controlRef={uiVectorControlRef}
                    onNotice={notify}
                    onError={reportError}
                  />
                </div>
              </div>
            ) : (
              <>
              {directorMode === "closed" && (
                <DocRow
                  label={t("特效组合")}
                  title={studio.sceneTitle}
                  canUndo={studio.canUndo}
                  canRedo={studio.canRedo}
                  onUndo={studio.undo}
                  onRedo={studio.redo}
                  onHistory={() => setDialog("history")}
                  onOpenScene={() => setDialog("library")}
                  onSave={() => setDialog("save")}
                />
              )}
              <div className="studio-body">
          {mobilePane && (
            <button
              className="pane-backdrop"
              aria-label={t("关闭侧栏")}
              onClick={() => setMobilePane(null)}
            />
          )}
          <aside
            className={
              "asset-panel side-panel " +
              (mobilePane === "library" ? "panel-open" : "")
            }
            aria-label={t("资源面板")}
          >
            <AssetLibrary
              onAdd={add}
              currentFrame={frame}
              onAddActor={(assetId, name, role: ActorRole) => {
                const id = studio.addActor({ assetId, name, role });
                if (id) {
                  studio.select(null);
                  setSelectedAudioId(null);
                  setSelectedActorId(id);
                  notify(t("已放入场景模型：{name}", { name }));
                }
              }}
              onAddAudio={(audio) => {
                const id = studio.addAudio(audio);
                if (id) {
                  studio.select(null);
                  setSelectedActorId(null);
                  setSelectedAudioId(id);
                  notify(t("已添加音效：{name}", { name: audio.name }));
                }
              }}
              customAssets={studio.customAssets}
              onCreateVfx={handleCreateVfx}
              onBakedVfx={openBakedVfx}
              onOpenCommercial={() => openSettingsPane("drops")}
              headerAction={
                <button
                  className="mobile-close"
                  aria-label={t("关闭资产库")}
                  onClick={() => setMobilePane(null)}
                >
                  <X size={15} />
                </button>
              }
            />
          </aside>
          <WorkflowLayer domain="vfx" note={vfxPrompt} onAsset={(id, run) => {
            if (run.status === "completed" && run.digest?.passed === true && run.digest.assetId === id) {
              window.dispatchEvent(new Event("studio-baked-vfx"));
              void openBakedVfx(id);
            }
          }}>
          <main className="stage-column">
            <div className="stage-header">
              <div>
                <button
                  className="mobile-tab"
                  aria-label={t("打开资产库")}
                  onClick={() => setMobilePane("library")}
                >
                  <PanelLeft size={17} />
                </button>
                <Box size={18} />
                <h1>{t("特效预览")}</h1>
              </div>
              <div>
                <button
                  type="button"
                  className="ms-pill-btn is-primary"
                  style={{ height: 26, marginRight: 6 }}
                  title={t("将当前选中的特效（含调色与分层参数）发送到独立的「场景合成」舞台")}
                  onClick={sendCurrentVfxToScene}
                >
                  <Send size={12} />
                  <span>{t("发送到场景")}</span>
                </button>
                {selected?.vfx?.design && <button type="button" className="ms-pill-btn"
                  aria-pressed={!!solo} onClick={()=>setSoloDesign(solo?null:selected.id)}
                  title={t("切换预览和烘焙范围，保留其他实例")}>{solo?t("显示全部"):t("仅看当前")}</button>}
                {selected?.vfx?.design && <button type="button" className="ms-pill-btn"
                  title={t("把当前特效交给工作流：出贴图和预览，在效果确认处停下给你看，通过后烘焙入库")}
                  onClick={()=>{
                    // The agent made or edited the effect; the workflow takes it from here (textures, check, bake).
                    startStudioRun("vfx", { prompt: tc(selected.name), graph: selected.vfx, kind: selected.kind, name: tc(selected.name), color: selected.color, category: selected.category })
                      .catch((e) => reportError(e instanceof Error ? e.message : t("特效审核没有开始")));
                  }}>{t("审核后烘焙")}</button>}
                <div className="vfx-quick-publish">
                  <Send size={12} />
                  <select aria-label={t("特效交付格式")} value={nativeTarget ? "pack-"+nativeTarget : vfxTarget}
                    disabled={!!vfxPublishing}
                    onChange={e=>{
                      const value = e.target.value;
                      if (value.startsWith("pack-")) setPackageTarget(value.slice(5));
                      else {
                        setPackageTarget("");
                        setVfxTarget(value as PublishTarget|"glb");
                      }
                    }}>
                    {selected?.vfx?.design && <option value="pack-source">{t("可编辑源文件")}</option>}
                    {selected?.vfx?.design && <optgroup label={t("当前特效 · 引擎包")}>
                      <option value="pack-godot">{t("{engine} 场景", { engine: "Godot" })}</option>
                      <option value="pack-unity">{t("{engine} 预制体", { engine: "Unity" })}</option>
                      <option value="pack-unreal">{t("UE 三维实例 + Niagara")}</option>
                    </optgroup>}
                    <optgroup label={solo ? t("当前特效 · 烘焙动画") : t("全部实例 · 烘焙动画")}>
                      <option value="glb">{selected?.vfx?.design?.surface === "flow" ? t("GLB · 静态材质") : "GLB"}</option>
                      <option value="blender">Blender</option>
                      {(["godot","unity","unreal"] as const).map(target=>
                        <option key={target} value={target}>{target.charAt(0).toUpperCase()+target.slice(1)}</option>)}
                    </optgroup>
                  </select>
                  <button type="button" disabled={!studio.items.length || !!vfxPublishing}
                    title={nativeTarget === "source" ? t("保留当前特效的图层、关键帧与贴图，可从工坊重新打开") : nativeTarget ? t("当前特效的引擎资源包，含源图层与安装说明") : t("导出可播放的 GLB 网格动画，部分着色器和动态透明度会简化")}
                    onClick={()=>void exportVfxSelection()}>
                    {vfxPublishing ? "…" : nativeTarget === "source" ? t("下载源文件") : nativeTarget ? t("下载引擎包") : t("烘焙导出")}
                  </button>
                </div>
                <span className="stage-count">
                  <i />
                  {t("{n} 个实例", { n: shownVfx.length })}
                </span>
                <button
                  className="mobile-tab inspector-tab"
                  aria-label={t("打开检查器")}
                  onClick={() => setMobilePane("inspector")}
                >
                  <PanelRight size={17} />
                </button>
              </div>
            </div>
            <WorkflowSlot name="stepper" className="dr vfx-stage-progress" />
            <div className="viewport-wrap" data-testid="viewport">
              <Viewport
                items={shownVfx}
                actors={[]}
                selectedId={studio.selectedId}
                selectedActorId={null}
                focusedLayerId={activeFocusedLayerId}
                frame={frame}
                onStageError={reportError}
                captureRef={captureRef}
                onSelect={(id) => {
                  if (id) {
                    setSelectedActorId(null);
                    setSelectedAudioId(null);
                  }
                  studio.select(id);
                  if (!id || id !== focusedLayer?.itemId) setFocusedLayer(null);
                }}
                onSelectActor={(id) => {
                  setSelectedAudioId(null);
                  setSelectedActorId(id);
                }}
                onActorMeta={(actorId, meta) => {
                  setActorMeta((prev) => ({ ...prev, [actorId]: meta }));
                }}
                onDropAsset={add}
                replay={replay ? { id: replay.id, frame: replay.frame } : null}
                grid={grid}
                view={view}
                resetKey={resetKey}
                frameAllKey={frameAllKey}
                anchorEnabled={anchorEnabled}
                onBeginMove={studio.beginEdit}
                onPreviewMove={studio.updatePreview}
                onCommitMove={studio.commitEdit}
              />
              {liveAi && (
                <div
                  className={
                    "viewport-ai-live-hud " + (liveAi.active ? "is-active" : "is-done")
                  }
                  role="status"
                  aria-label={t("AI 实时修改状态")}
                >
                  <i className="ai-live-dot" aria-hidden="true" />
                  <span>
                    <strong>{liveAi.active ? t("AI 实时修改中") : t("AI 修改完成")}</strong>
                    {liveAi.frame !== undefined && (
                      <em> F{String(liveAi.frame).padStart(3, "0")}</em>
                    )}
                    {liveAi.currentStep && liveAi.totalSteps
                      ? ` · ${t("步骤 {current}/{total}", { current: String(liveAi.currentStep), total: String(liveAi.totalSteps) })}`
                      : ""}
                    {liveAi.step ? ` · ${liveAi.step}` : ""}
                  </span>
                  <button
                    type="button"
                    className="viewport-layer-hud-close"
                    aria-label={t("关闭 AI 实时状态提示")}
                    onClick={() => setLiveAi(null)}
                  >
                    <X size={12} />
                  </button>
                </div>
              )}
              {!liveAi && activeFocusedLayerMeta && selected && (
                <div className="viewport-layer-hud" role="status" aria-label={t("当前高亮图层")}>
                  <Sparkles size={12} />
                  <span>
                    {t("高亮图层")} · <strong>{activeFocusedLayerMeta.name}</strong>
                  </span>
                  <button
                    type="button"
                    className="viewport-layer-hud-close"
                    title={t("退出图层高亮，恢复全部图层正常显示")}
                    aria-label={t("退出图层高亮")}
                    onClick={() => setFocusedLayer(null)}
                  >
                    <X size={12} />
                  </button>
                </div>
              )}
              <div className="view-toolbar">
                <div className="view-toolbar-left">
                  <div className="projection">
                    <Orbit size={14} />
                    <select
                      aria-label={t("场景视角")}
                      value={view}
                      onChange={(e) => setView(e.target.value as typeof view)}
                    >
                      <option value="perspective">{t("透视")}</option>
                      <option value="top">{t("顶视")}</option>
                    </select>
                    <ChevronDown size={12} />
                  </div>
                </div>
                <div className="view-tools">
                  {studio.items.length > 1 && (
                    <>
                      <button
                        aria-label={t("横向排列对比")}
                        title={t("横向排列对比：将场景内多个特效沿 X 轴并排展开")}
                        onClick={arrangeCompare}
                      >
                        <Columns3 size={15} />
                      </button>
                      <button
                        aria-label={t("居中叠合")}
                        title={t("居中叠合：将多个特效归零叠合为一个复合特效")}
                        onClick={stackCenter}
                      >
                        <Layers2 size={15} />
                      </button>
                    </>
                  )}
                  <button
                    aria-label={t("显示移动锚点")}
                    title={t("显示移动锚点：将特效拖到锚点可绑定")}
                    aria-pressed={anchorEnabled}
                    onClick={() => setAnchorEnabled(!anchorEnabled)}
                  >
                    <Route size={15} />
                  </button>
                  <button
                    aria-label={t("显示网格")}
                    title={t("显示网格")}
                    aria-pressed={grid}
                    onClick={() => setGrid(!grid)}
                  >
                    <Grid2X2 size={15} />
                  </button>
                  <button
                    aria-label={t("重置视角")}
                    title={t("重置视角")}
                    onClick={() => setResetKey((k) => k + 1)}
                  >
                    <Crosshair size={15} />
                  </button>
                </div>
              </div>
              <div className="viewport-foot">
                <span>
                  <MousePointer2 size={12} /> {t("拖动特效/坐标轴移动 · 空白处旋转 · 滚轮缩放")}
                </span>
                <span className="frame-hud">
                  F {String(frame).padStart(3, "0")}
                </span>
              </div>
              <FrameNotesDrawer
                open={notesOpen}
                frame={frame}
                selectedItem={selected}
                focusedLayerId={activeFocusedLayerId}
                currentRevision={studio.currentRevision}
                notes={vfxFrameNotes}
                onClose={() => setNotesOpen(false)}
                onAddNote={async (input) => {
                  const created = await frameNotes.addNote({ ...input, scope: "vfx" });
                  if (created) notify(t("已添加 {frame} 帧批注", { frame: "F" + String(created.frame).padStart(3, "0") }));
                  return created;
                }}
                onUpdateNote={frameNotes.updateNote}
                onDeleteNote={frameNotes.deleteNote}
                onJumpToNote={jumpToNote}
                onCheckoutRevision={(revId) => {
                  studio.checkoutRevision(revId);
                  notify(t("已切换修订对比"));
                }}
              />
              <WorkflowSlot name="overlay" className="dr vfx-workflow-overlay" />
            </div>
            <div className="dr vfx-composer-host">
              <WorkshopComposer
                className="vfx-composer"
                ariaLabel={t("特效 AI 指令栏")}
                placeholder={t("描述要创建的特效，或说明要修改的地方…")}
                placeholderNew={t("描述要新建的特效，当前实例保持不变…")}
                prompt={vfxPrompt}
                onPrompt={setVfxPrompt}
                agent={vfxAgent}
                disabled={!!startingVfx}
                submitting={startingVfx}
                activeTarget={
                  selected
                    ? {
                        key: selected.id,
                        label: tc(selected.name),
                        badge: `F${String(frame).padStart(3, "0")}`,
                        title: tc(selected.name),
                      }
                    : null
                }
                tags={
                  activeFocusedLayerMeta
                    ? [{ key: "layer", label: activeFocusedLayerMeta.name, onClear: () => setFocusedLayer(null), clearLabel: t("取消图层高亮") }]
                    : []
                }
                allowBatch
                associationKey={composerKey && composerKey + ".detached"}
                onSubmit={(detached, requests) => {
                  const text = vfxPrompt.trim();
                  if ((!text && vfxAgent.attachments.length === 0) || vfxAgent.busy || startingVfx) return;
                  if (detached) {
                    const pending = requests ?? [text];
                    const attachments = toAttachmentPayloads(vfxAgent.attachments);
                    setStartingVfx({ sent: 0, total: 1 });
                    void (async () => {
                      try {
                        // One durable workflow owns the unsent briefs and releases one child at a time.
                        const batch = pending.length > 1;
                        const title = batch ? t("批量特效 · {n} 件", { n: pending.length }) : pending[0].slice(0, 40);
                        await startStudioRun("vfx", batch
                          ? { batch: pending, attachments }
                          : { prompt: pending[0], attachments }, title, true);
                        setVfxPrompt(current => current.trim() === text ? "" : current);
                        vfxAgent.clearAttachments();
                        if (batch) notify(t("先制作首件，确认后再逐件继续"));
                      } catch (e) {
                        reportError(e instanceof Error ? e.message : t("特效制作没有开始"));
                      } finally {
                        setStartingVfx(null);
                      }
                    })();
                    return;
                  }
                  setVfxPrompt("");
                  void vfxAgent.start(
                    text,
                    {
                      itemId: selected?.id,
                      itemName: selected ? tc(selected.name) : undefined,
                      frame,
                      layerId: activeFocusedLayerId || undefined,
                    },
                  );
                }}
              />
            </div>
            <Timeline
              items={studio.items}
              actors={[]}
              audioClips={[]}
              actorMeta={{}}
              selectedId={studio.selectedId}
              selectedActorId={null}
              selectedAudioId={null}
              activeLayerId={activeFocusedLayerId}
              frame={frame}
              playing={playing}
              loop={loop}
              seek={seek}
              togglePlay={togglePlay}
              toggleLoop={() => setLoop(!loop)}
              select={(id) => {
                if (id) {
                  setSelectedActorId(null);
                  setSelectedAudioId(null);
                }
                studio.select(id);
              }}
              onSelectActor={setSelectedActorId}
              onSelectAudio={setSelectedAudioId}
              toggleVisible={(item) =>
                studio.update(item.id, { visible: !item.visible })
              }
              onToggleActorVisible={(actor) =>
                studio.updateActor(actor.id, { visible: !actor.visible })
              }
              onUpdateAudio={studio.updateAudio}
              onRemoveAudio={(id) => {
                studio.removeAudio(id);
                if (selectedAudioId === id) setSelectedAudioId(null);
              }}
              onAuditionAudio={(clip) => {
                void sceneAudioEngine.audition(clip.url, clip.volume).catch((err) => {
                  reportError(err instanceof Error ? err.message : t("音频解码或加载失败"));
                });
              }}
              onDispatchCommand={studio.dispatchCommand}
              onSelectLayer={(itemId, layerId) =>
                setFocusedLayer(layerId ? { itemId, layerId } : null)
              }
              onArrangeCompare={arrangeCompare}
              onStackCenter={stackCenter}
              onBeginEdit={studio.beginEdit}
              onUpdatePreview={studio.updatePreview}
              onCommitEdit={studio.commitEdit}
              onNotify={notify}
              notes={vfxFrameNotes}
              notesOpen={notesOpen}
              onToggleNotes={() => setNotesOpen((v) => !v)}
              onSelectNote={jumpToNote}
            />
          </main>
          </WorkflowLayer>
          <aside
            className={
              "inspector-panel side-panel " +
              (mobilePane === "inspector" ? "panel-open" : "")
            }
            aria-label={t("实例属性面板")}
          >
            <Inspector
              key={selected?.id ?? "empty"}
              item={selected}
              actors={[]}
              selectedActor={null}
              selectedAudio={null}
              actorMeta={{}}
              focusedLayerId={activeFocusedLayerId}
              onSelectLayer={(layerId) =>
                setFocusedLayer(
                  layerId && selected ? { itemId: selected.id, layerId } : null,
                )
              }
              currentFrame={frame}
              onSeekFrame={seek}
              onUpdate={studio.update}
              onUpdateActor={studio.updateActor}
              onRemoveActor={(id) => {
                studio.removeActor(id);
                if (selectedActorId === id) setSelectedActorId(null);
                notify(t("已移除场景模型"));
              }}
              onUpdateAudio={studio.updateAudio}
              onRemoveAudio={(id) => {
                studio.removeAudio(id);
                if (selectedAudioId === id) setSelectedAudioId(null);
                notify(t("已删除音效轨"));
              }}
              onAuditionAudio={(clip) => {
                void sceneAudioEngine.audition(clip.url, clip.volume).catch((err) => {
                  reportError(err instanceof Error ? err.message : t("音频解码或加载失败"));
                });
              }}
              onBeginEdit={studio.beginEdit}
              onUpdatePreview={studio.updatePreview}
              onCommitEdit={studio.commitEdit}
              onDispatchCommand={studio.dispatchCommand}
              onRemove={studio.remove}
              onDuplicate={studio.duplicate}
              onDetachAnchor={() => {
                if (selected?.anchor !== "preview") return;
                const anchor = previewAnchorAt(frameRef.current);
                studio.update(selected.id, {
                  anchor: undefined,
                  x: selected.x + anchor.x,
                  z: selected.z + anchor.z,
                });
              }}
              onReplay={(id) => setReplay({ id, frame: 0, seq: ++seq.current })}
              headerAction={
                <button
                  className="mobile-close"
                  aria-label={t("关闭检查器")}
                  onClick={() => setMobilePane(null)}
                >
                  <X size={15} />
                </button>
              }
            />
          </aside>
        </div>
              </>
            )}
            </Suspense>
          </div>
          {directorMode === "split" && (
            <>
              <div
                className="as-split-divider"
                role="separator"
                tabIndex={0}
                aria-valuemin={34}
                aria-valuemax={70}
                aria-valuenow={100-splitStagePct}
                onKeyDown={e=>{
                  if(!["ArrowLeft","ArrowRight","Home","End","Enter"].includes(e.key))return;
                  e.preventDefault();
                  setSplitStagePct(prev=>e.key==="Enter"?46:e.key==="Home"?66:e.key==="End"?30:
                    Math.max(30,Math.min(66,prev+(e.key==="ArrowLeft"?2:-2))));
                }}
                aria-orientation="vertical"
                aria-label={t("拖动调整工坊与 3D 舞台分屏比例")}
                title={t("左右拖动调整分屏宽度 · 双击复位 54/46")}
                onPointerDown={(e) => {
                  if (e.button !== 0) return;
                  e.preventDefault();
                  splitResizingRef.current = true;
                  document.body.style.cursor = "col-resize";
                  document.body.style.userSelect = "none";
                }}
                onDoubleClick={() => setSplitStagePct(46)}
              >
                <span className="as-split-grip" aria-hidden="true" />
              </div>
              <div className="as-split-right" style={{ width: `${splitStagePct}%` }}>
                {renderSceneDirector(true)}
              </div>
            </>
          )}
        </div>
      )}

      {notice && (
        <div className="dr">
          <div className={"toast app-toast " + (notice.error ? "error" : "success")} role={notice.error?"alert":"status"}>
            {notice.error?<AlertTriangle className="i" aria-hidden="true"/>:<Check className="i" aria-hidden="true"/>}
            <div className="fill"><div className="t">{notice.origin}</div><div className="b">{notice.message}</div></div>
            <button type="button" className="ibtn" aria-label={t("关闭工作区通知")} onClick={()=>setNotice(null)}><X className="i sm"/></button>
          </div>
        </div>
      )}
      </StatusSlotContext.Provider>
      <StatusLine
        state={currentError || envFailed ? "down" : coreState}
        text={currentError || (envFailed?t("本地服务连接失败，请检查运行环境"):envLoading||!envStatus?t("正在检测本地服务…"):t("本地服务已连接"))}
        onSlots={setStatusSlots}
        fallback={
          tab === "scene" ? (
            <>
              <Layers3 className="i" aria-hidden="true" />
              {sceneCounts} · {t("30 FPS 时间轴")}
            </>
          ) : tab === "vfx" ? (
            <>
              <Sparkles className="i" aria-hidden="true" />
              {t("{n} 个场景实例", { n: studio.items.length })} · {t("30 FPS 时间轴")}
            </>
          ) : tab === "model" ? (
            <>
              <Layers3 className="i" aria-hidden="true" />
              {t("全局 3D 模型资产库")}
            </>
          ) : tab === "sfx" ? (
            <>
              <Volume2 className="i" aria-hidden="true" />
              {t("4 层实时音效工坊 · 44.1kHz 立体声")}
            </>
          ) : tab === "ui" ? (
            <>
              <PenTool className="i" aria-hidden="true" />
              {t("UI 矢量工坊 · Auto-Layout / Design Tokens / 多引擎导出")}
            </>
          ) : (
            <>
              <SlidersHorizontal className="i" aria-hidden="true" />
              {t("全局动作库 · 30 FPS 时间轴")}
            </>
          )
        }
      />
      {(dialog === "save" || dialog === "library") && (
        <SceneDialog
          mode={dialog}
          name={activeStudio.sceneTitle}
          compositions={activeStudio.compositions}
          savedScenes={activeStudio.savedScenes}
          close={() => setDialog(null)}
          onSave={(name) => {
            const id = activeStudio.saveComposition(name);
            if (id) {
              setDialog(null);
              notify(t("完整场景已保存"));
            }
            return Boolean(id);
          }}
          onDelete={activeStudio.deleteComposition}
          onDeleteSavedScene={(id) => void activeStudio.deleteSavedScene(id)}
          onLoadSavedScene={(id) => {
            void activeStudio.loadSavedScene(id).then((skipped) => {
              if (!skipped) return;
              setDialog(null);
              setSelectedActorId(null);
              setSelectedAudioId(null);
              if (skipped.length) reportError(skippedRowsText(skipped));
              else notify(t("已载入完整场景"));
            });
          }}
          onExportSceneFile={() => {
            const ws = activeStudio.readWorkspace();
            const payload = {
              version: 1,
              name: ws.name,
              ...(ws.defaultName ? { defaultName: ws.defaultName } : {}),
              actors: ws.actors ?? [],
              items: ws.items,
              audioClips: ws.audioClips ?? [],
              audioCues: ws.audioCues ?? [],
              customAssets: ws.customAssets ?? [],
              exportedAt: new Date().toISOString(),
            };
            const blob = new Blob([JSON.stringify(payload, null, 2)], {
              type: "application/json",
            });
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = `${activeStudio.sceneTitle.replace(/[\\/:*?"<>|]/g, "_") || "scene"}.scene.json`;
            a.click();
            URL.revokeObjectURL(url);
            notify(t("已导出独立场景文件 (.scene.json)"));
          }}
          onImportSceneFile={(file) => {
            void file.text().then((raw) => {
              try {
                const parsed = JSON.parse(raw);
                const res = activeStudio.dispatchCommand({
                  type: "scene.load",
                  name: parsed.name || file.name.replace(/\.scene\.json$|\.json$/i, ""),
                  scene: parsed,
                });
                if (res.ok) {
                  setDialog(null);
                  setSelectedActorId(null);
                  setSelectedAudioId(null);
                  const skipped = activeStudio.readSkippedRows();
                  if (skipped.length) reportError(skippedRowsText(skipped));
                  else notify(t("已导入独立场景文件"));
                } else {
                  reportError(res.error || t("导入场景失败"));
                }
              } catch {
                reportError(t("场景 JSON 文件格式无效"));
              }
            });
          }}
          onNew={() => changeScene(activeStudio.newScene)}
          onLoad={(id) => changeScene(() => activeStudio.loadComposition(id))}
        />
      )}
      {dialog === "history" && (
        <HistoryDrawer
          revisions={activeStudio.revisions}
          currentRevision={activeStudio.currentRevision}
          onCheckout={(id) => {
            activeStudio.checkoutRevision(id);
            notify(t("已回溯到历史修订"));
          }}
          onBranch={(name) => {
            activeStudio.branch(name);
            notify(t("已创建分支：{name}", { name }));
          }}
          onReplay={(ids) => {
            const res = activeStudio.replayRevisions(ids);
            if (res.ok) notify(t("已重放所选修订"));
            else reportError(res.error || t("重放冲突"));
          }}
          onClose={() => setDialog(null)}
        />
      )}
      {mcpPendingReview && (
        <McpReviewModal
          review={mcpPendingReview}
          onResponded={(opt) => {
            setMcpPendingReview(null);
            notify(t("已向 MCP Agent 回传审核决定：「{decision}」", { decision: opt }));
          }}
        />
      )}
      <ProviderDock />
      {mcpLiveHud && mcpLiveBar && (
        <aside
          className={`mcp-live-broadcast ${mcpLiveHud.running ? "is-running" : "is-done"}`}
          role="status"
          aria-live="polite"
          aria-label={t("MCP 实时交互直播")}
        >
          <div className="mcp-live-bc-top">
            <span className={`mcp-live-bc-badge ${mcpLiveHud.running ? "is-live" : "is-ok"}`}>
              <i aria-hidden="true" />
              {mcpLiveHud.running ? t("MCP 实时直播") : t("MCP 已同步")}
            </span>
            <span className="mcp-live-bc-src">
              {mcpLiveHud.source === "tailscale"
                ? `Tailscale · ${mcpLiveHud.clientIp}`
                : mcpLiveHud.source === "lan"
                  ? t("局域网 · {ip}", { ip: mcpLiveHud.clientIp })
                  : t("本机 AI")}
            </span>
            <button
              type="button"
              className="mcp-live-bc-hub"
              onClick={() => openSettingsPane("mcp")}
            >
              {t("MCP 中心")}
            </button>
            <button
              type="button"
              className="mcp-live-bc-close"
              aria-label={t("关闭 MCP 直播条")}
              onClick={() => {
                setMcpLiveBar(false);
                notify(t("已关闭 MCP 直播条，可在 MCP 中心重新打开"));
              }}
            >
              <X size={14} />
            </button>
          </div>
          <div className="mcp-live-bc-main">
            <strong>{mcpLiveHud.stage}</strong>
            <span>{mcpLiveHud.detail}</span>
          </div>
          {mcpLiveHud.progress !== null && (
            <div className="mcp-live-bc-bar" aria-label={t("进度 {percent}", { percent: formatPercent(mcpLiveHud.progress ?? 0) })}>
              <div style={{ width: `${mcpLiveHud.progress}%` }} />
            </div>
          )}
          {mcpLiveHud.recent.length > 0 && (
            <div className="mcp-live-bc-trail">
              {mcpLiveHud.recent.slice(0, 3).map((item) => (
                <span key={item.id} className={`mcp-live-bc-chip ${item.ok ? "is-ok" : "is-err"}`}>
                  <code>{item.tool}.{item.action}</code>
                  <em>{Math.round(item.durationMs)}ms</em>
                </span>
              ))}
            </div>
          )}
        </aside>
      )}
      <SettingsWindow
        open={settingsOpen}
        pane={settingsPane}
        onSelectPane={(next) => {
          setSettingsPane(next);
          if (next === "env" && !envStatus) void refreshEnv();
        }}
        onClose={() => {
          setSettingsOpen(false);
          setKeysFocus(null);
        }}
        commercialStatus={commercialStatus}
        onCommercialStatusChange={(s) => {
          setCommercialStatus(s);
          // Login, logout, licence refresh and unlocks change which presets this account may use (src/presets.tsx).
          const key = [s.account.signedIn, s.account.accountId, s.plan, s.cloud?.licence.issuedAt, s.unlockedDrops.join()].join("|");
          if (key !== presetAccessKey.current) {
            presetAccessKey.current = key;
            window.dispatchEvent(new CustomEvent("studio-presets-changed"));
          }
        }}
        onOpenWorkshop={(kind, presetId) => {
          setSettingsOpen(false);
          setTab(kind);
          if (kind === "model") setOpenModelPresetsSeq((n) => n + 1);
          else if (kind === "motion") setOpenMotionPresetsReq((cur) => ({ seq: (cur?.seq ?? 0) + 1, presetId }));
          else if (kind === "vfx") setMobilePane("library");
        }}
        envStatus={envStatus}
        envLoading={envLoading}
        onRefreshEnv={refreshEnv}
        coreState={coreState}
        mcpCalls={mcpCallCount}
        activeLlmLabel={activeLlmLabel ? tc(activeLlmLabel) : null}
        activeCliLabel={activeCliLabel}
        keysFocusProviderId={keysFocus ?? undefined}
        onOpenAgentAsset={(assetId, turn) => {
          setSettingsOpen(false);
          openAssetTab("model");
          window.dispatchEvent(new CustomEvent("studio-agent-turn-focus", { detail: { assetId, turn } }));
        }}
        onAiKeysChanged={(res) => {
          const cur = res.providers.find((p) => p.isActive || p.id === res.activeLlm);
          setActiveLlmLabel(cur ? cur.shortName : null);
          window.dispatchEvent(new CustomEvent("studio-ai-keys-changed"));
        }}
        onNotice={notify}
        onError={reportError}
        locale={locale}
        onLocale={setLocale}
        theme={themeMode}
        onTheme={applyThemeMode}
      />
      {loginPromptReason && (
        <div className="dr">
          <div
            className="modal-layer"
            style={{ zIndex: 100 }}
            role="dialog"
            aria-modal="true"
            aria-label={t("需要登录账号")}
          >
            <div className="scrim" onClick={() => setLoginPromptReason(null)} />
            <div className="dialog" style={{ width: "min(400px, 100%)" }}>
              <div className="d-head">
                <div className="fill">
                  <div className="d-title">{t("需要登录账号")}</div>
                </div>
                <button
                  type="button"
                  className="ibtn"
                  aria-label={t("关闭")}
                  onClick={() => setLoginPromptReason(null)}
                >
                  <X className="i" />
                </button>
              </div>
              <div className="d-body">
                <p>{loginPromptReason}</p>
                <p className="dim">{t("是否前往登录页面？")}</p>
              </div>
              <div className="d-foot">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setLoginPromptReason(null)}
                >
                  {t("暂不登录")}
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => {
                    setLoginPromptReason(null);
                    openSettingsPane("account");
                  }}
                >
                  {t("前往登录")}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
      <StudioAgentDrawer
        open={agentOpen}
        onClose={() => setAgentOpen(false)}
        onOpenKeys={() => openSettingsPane("ai")}
        activeProviderLabel={activeLlmLabel}
        activeCliLabel={activeCliLabel}
        workspaceTab={tab}
        frame={frame}
        selectedLabel={selected?.name ?? selectedActor?.name ?? null}
        buildContext={buildAgentContext}
        onExecuteCommands={executeAgentCommands}
        onUndoLast={() => {
          if (activeStudio.canUndo) {
            activeStudio.undo();
            notify(t("已撤销上一步 AI 操作"));
          }
        }}
      />
      <GlobalContextMenu />
    </div>
    </LicenceContext.Provider>
  );
}
