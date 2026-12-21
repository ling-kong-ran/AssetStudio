import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle, Box, Focus, Grid3x3, ImagePlus, Import, Layers, Library, RotateCcw, Sparkles, Upload, WandSparkles, X,
} from "lucide-react";
import AssetLibraryPanel from "./AssetLibraryPanel";
import { readGameSpec, type GameSpec, type BudgetCategory } from "./ModelDelivery";
import Master3DStudioPanel, { type AgentModelJob } from "./Master3DStudioPanel";
import ConceptReview from "./ConceptReview";
import ModelViewer, { MODEL_VIEWER_FOCAL_MM, type ModelInfo, type ViewerJointApi, type ViewportVisualSnip, type WeaponPreviewSpec } from "./ModelViewer";
import TryMotionDock, { jointReadout, shortNames, useJointTryout } from "./JointTryout";
import SampleModels from "./SampleModels";
import { openPlansDialog, presetErrorText, presetName, promptAccountLogin, unlockPreset, type PresetEntry } from "./presets";
import { formatNumber, t, tcName, tRich, useT } from "./i18n";
import { projectDraftKey } from "./projects";
import {
  apiBytes,
  apiJson,
  chooseProject,
  downloadGlb,
  errorCode,
  fetchAssetHistory,
  publishAsset,
  type AssetRevision,
  type PublishReceipt,
  type PublishTarget,
} from "./coreApi";
import { isLegacyDefaultSceneName } from "./commandBus";
import { collapseAssetLineages, jsonPost, messageOf, useProduction, type ProductionAsset } from "./useProduction";
import { jointKindLabel } from "./modelJoints";
import type { InspectionMode } from "./modelInspection";
import type { ActorRole } from "./types";
import Rail, { useRailCollapsed, type RailEntry } from "./shell/Rail";
import { PlateHead, useSections } from "./shell/Plate";
import { StatusSlot } from "./shell/StatusLine";
import EngineDrawer, { isTerminalStage, stageLabel, useEngineGenerate } from "./model/EngineDrawer";
import ImportDrawer, { MODEL_IMPORT_ACCEPT, useModelImport } from "./model/ImportDrawer";
import PartsDrawerBody from "./model/PartsDrawer";
import ModelInspector, { ENGINE_LABELS, type InspectReport } from "./model/ModelInspector";
import TryOnSection from "./model/TryOnSection";
import Composer from "./model/Composer";
import { isRasterImageFile, toAttachmentPayloads, useAgentAttachments, type AgentAttachmentPayload } from "./agentAttachments";
import { cancelAgentTurn, fetchAgentTurn, listAgentTurns, parseAgentLogEvents, retryAgentTurn, type AgentLiveTurn, type AgentTurnEvent } from "./agentTurn";
import ModelStage from "./model/ModelStage";
import type { TouchUpTarget } from "./workflow/touchup/api";
import type { Tool as TouchUpTool } from "./workflow/touchup/viewer";

import ConceptDraftList from "./model/ConceptDraftCard";
import {
  BudgetConfirmDialog,
  getConfirmedBudget,
  SnipLightbox,
  type ModelingBudgetPayload,
} from "./model/ModelDialogs";
import { useWorkflowSurface } from "./workflow/useWorkflowSurface";
import "./model/model.css";

// Refine and LOD tools of the removed topology/material drawer (commit 030d16f, M8). Their handlers below are
// kept for the agent pipeline's parameters but have no control in the workshop.
const REFINE_OPS: Array<{
  id: string;
  label: string;
  mode: "none" | "ratio" | "height" | "levels" | "distance" | "color";
  defaultVal: string;
  hint: string;
}> = [
  { id: "quad_retopo", get label() { return t("智能四边面重拓扑"); }, mode: "none", defaultVal: "", get hint() { return t("使用上方智能四边面设置"); } },
  { id: "decimate", get label() { return t("减面重拓扑（按比例）"); }, mode: "ratio", defaultVal: "0.5", get hint() { return t("保留比例 (0.05–1.0)"); } },
  { id: "normalize", get label() { return t("规范化归底与高度"); }, mode: "height", defaultVal: "1.6", get hint() { return t("目标高度 (m)"); } },
  { id: "smooth", get label() { return t("几何平滑"); }, mode: "levels", defaultVal: "2", get hint() { return t("顶点平滑迭代次数 (1–10)"); } },
  { id: "shade_smooth", get label() { return t("平滑着色"); }, mode: "none", defaultVal: "", get hint() { return t("平滑表面法线，保留顶点位置"); } },
  { id: "subdivide", get label() { return t("网格细分"); }, mode: "levels", defaultVal: "1", get hint() { return t("细分级别 (1–2)"); } },
  { id: "recalc_normals", get label() { return t("统一法线朝向"); }, mode: "none", defaultVal: "", get hint() { return t("修复翻转法线"); } },
  { id: "merge_vertices", get label() { return t("合并重合顶点"); }, mode: "distance", defaultVal: "0.001", get hint() { return t("焊接距离 (m)"); } },
  { id: "smart_uv", get label() { return t("智能 UV 展开"); }, mode: "none", defaultVal: "", get hint() { return t("自动切缝打包"); } },
  { id: "material_color", get label() { return t("局部/整模材质改色"); }, mode: "color", defaultVal: "", get hint() { return t("目标基色 (#RRGGBB)"); } },
];

const LOD_PRESETS: Array<{ label: string; tris: number; desc: string }> = [
  { get label() { return t("30K 影视"); }, tris: 30000, get desc() { return t("高精特写 / 过场"); } },
  { label: "15K PC", tris: 15000, get desc() { return t("PC 主机主角标准"); } },
  { get label() { return t("8K 手游"); }, tris: 8000, get desc() { return t("移动端动作游戏"); } },
  { label: "3K LOD", tris: 3000, get desc() { return t("中远景 / 群怪"); } },
];
void LOD_PRESETS;

const monoNum = (text: string) => <span className="num">{text}</span>;

type LeftDrawerTab = "jobs" | "library" | "generate" | "import";

const STAGE_MIN_W = 480;
const DRAWER_W = 296;
const INSP_W = 300;
const GUTTER = 6;
const ENGINES_KEY = "asset-studio.model.engines";
const DOCK_KEY = "asset-studio.model.dock-collapsed";

const TouchUpStage = lazy(() => import("./workflow/touchup/TouchUpStage"));

function readEngines(): PublishTarget[] {
  try {
    const saved = JSON.parse(localStorage.getItem(projectDraftKey(ENGINES_KEY)) || "null");
    if (Array.isArray(saved)) return saved.filter((e): e is PublishTarget => ["blender", "godot", "unity", "unreal"].includes(e));
  } catch { /* private mode */ }
  return ["godot", "unity", "unreal"];
}

export default function ModelStudio({
  onSendToScene,
  onOpenEnv,
  openPresetsSeq,
}: {
  onSendToScene?: (assetId: string, name: string, role: ActorRole) => void;
  onOpenEnv?: () => void;
  openPresetsSeq?: number;
} = {}) {
  const prod = useProduction("model");
  const engine = useEngineGenerate(prod);
  const imp = useModelImport(prod);
  const [bytes, setBytes] = useState<ArrayBuffer | null>(null);
  const [previewPreset, setPreviewPreset] = useState<PresetEntry | null>(null);
  const [showPresets, setShowPresets] = useState(() => Boolean(openPresetsSeq));
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [inspectReport, setInspectReport] = useState<InspectReport | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [revisions, setRevisions] = useState<AssetRevision[]>([]);
  const [compareParent, setCompareParent] = useState(false);
  const [parentPreview, setParentPreview] = useState<{ id: string; bytes: ArrayBuffer } | null>(null);
  const [parentInfo, setParentInfo] = useState<ModelInfo | null>(null);
  const [op, setOp] = useState("normalize");
  const [part, setPart] = useState("");
  const [numVal, setNumVal] = useState("1.6");
  const [colorVal, setColorVal] = useState("");
  const [quadFaces, setQuadFaces] = useState("12000");
  const [quadOptions, setQuadOptions] = useState({
    faceRetopo: false, bakeMaps: true, transferWeights: true, symmetry: false,
  });
  const validQuadFaces = Number.isInteger(Number(quadFaces)) && Number(quadFaces) >= 500 && Number(quadFaces) <= 150000;
  const [lodBakeMaps, setLodBakeMaps] = useState(true);
  const [lodBakeRes, setLodBakeRes] = useState("2048");
  const [lodTargetTris, setLodTargetTris] = useState("15000");
  const [lodPreserveUv, setLodPreserveUv] = useState(true);
  const [lodAutoCage, setLodAutoCage] = useState(false);
  const [lodSharpAngle, setLodSharpAngle] = useState("");
  const validSharpAngle = !lodSharpAngle || (Number.isFinite(Number(lodSharpAngle))
    && Number(lodSharpAngle) >= 0 && Number(lodSharpAngle) <= 180);
  void [setPart, setNumVal, setColorVal, setQuadFaces, setQuadOptions, setLodBakeMaps, setLodBakeRes, setLodTargetTris,
    setLodPreserveUv, setLodAutoCage, setOp, validSharpAngle];
  const [publishing, setPublishing] = useState<string>("");
  const [receipt, setReceipt] = useState<PublishReceipt | null>(null);
  const [projectPaths, setProjectPaths] = useState<Record<string, string>>({});
  const t = useT();
  const [leftDrawer, setLeftDrawer] = useState<LeftDrawerTab | null>(null);
  const [clickPickMode, setClickPickMode] = useState(false);
  const [jointApi, setJointApi] = useState<ViewerJointApi | null>(null);
  const [quickPrompt, setQuickPrompt] = useState(() => {
    try { return sessionStorage.getItem(projectDraftKey("asset-studio.model.prompt")) || ""; } catch { return ""; }
  });
  useEffect(() => {
    try { sessionStorage.setItem(projectDraftKey("asset-studio.model.prompt"),quickPrompt); } catch { /* private tabs */ }
  }, [quickPrompt]);

  // ---------- shell layout: rail, drawer, stage, dock, composer, inspector (SPEC §3, §7 collapse priority) ----------
  const shellRef = useRef<HTMLDivElement>(null);
  const [shellSize, setShellSize] = useState({ w: 1440, h: 800 });
  useLayoutEffect(() => {
    const shell = shellRef.current;
    if (!shell) return;
    const measure = () => setShellSize({ w: shell.clientWidth, h: shell.clientHeight });
    measure();
    const resize = new ResizeObserver(measure);
    resize.observe(shell);
    return () => resize.disconnect();
  }, []);
  const [railPref, setRailPref] = useRailCollapsed();
  const sections = useSections("model", { "delivery-dirs": true });
  const [inspForced, setInspForced] = useState(false);
  const [dockPref, setDockPref] = useState(() => {
    try { return localStorage.getItem(DOCK_KEY) === "1"; } catch { return false; }
  });
  const setDockCollapsed = (next: boolean) => {
    setDockPref(next);
    try { localStorage.setItem(DOCK_KEY, next ? "1" : "0"); } catch { /* private mode */ }
  };
  const drawerW = DRAWER_W;
  const fullWidth = (rail: number, drawer: boolean, insp: number) =>
    shellSize.w - 2 * GUTTER - rail - GUTTER - (drawer ? drawerW + GUTTER : 0) - (insp ? insp + GUTTER : 0);
  // 1. the rail collapses; 2. the drawer closes (on shrink, below); 3. the inspector becomes a strip of icons.
  const railForced = fullWidth(68, !!leftDrawer, INSP_W) < STAGE_MIN_W;
  const railCollapsed = railPref || railForced;
  const railW = railCollapsed ? 44 : 68;
  const inspStrip = !inspForced && fullWidth(railW, !!leftDrawer, INSP_W) < STAGE_MIN_W;
  const lastWidth = useRef(shellSize.w);
  useEffect(() => {
    const shrinking = shellSize.w < lastWidth.current;
    lastWidth.current = shellSize.w;
    if (shrinking && leftDrawer && fullWidth(44, true, INSP_W) < STAGE_MIN_W) {
      setLeftDrawer(null);
    }
    // A user who expanded the strip gets it back when the window has no room for it.
    if (inspForced && fullWidth(railW, !!leftDrawer, INSP_W) < STAGE_MIN_W - 120) setInspForced(false);
  }, [shellSize.w]);

  const [quickRefImage, setQuickRefImage] = useState<{ name: string; dataUrl: string } | null>(null);
  const modelAttachments = useAgentAttachments({ onError: prod.setError });
  const [quickCreating, setQuickCreating] = useState(false);
  const [agentCaps, setAgentCaps] = useState<{
    available: boolean;
    activeCli?: string | null;
    activeCliLabel?: string | null;
    componentImageAvailable?: boolean;
    componentImageModel?: string | null;
    imageGeneration?: {
      configured: boolean;
      source?: "byok" | "none";
      byokConfigured?: boolean;
      providerName?: string;
    };
  } | null>(null);
  const [pendingBudgetConfirm, setPendingBudgetConfirm] = useState<{summary: string; instruction: string} | null>(null);
  const startingWorkflow = useRef(false);
  const quickRefInputRef = useRef<HTMLInputElement | null>(null);
  const quickPromptInputRef = useRef<HTMLInputElement | null>(null);
  const quickImport = useRef<HTMLInputElement>(null);
  const [tunerParams] = useState<Record<string, number>>({
    scale: 1.0,
    heightScale: 1.0,
    widthScale: 1.0,
    hueShift: 0.0,
    saturation: 1.0,
    brightness: 1.0,
    roughnessDelta: 0.0,
    metallicDelta: 0.0,
    normalStrength: 1.0,
    displaceStrength: 0.0,
    targetTris: 0,
  });
  const [tunerBusy, setTunerBusy] = useState(false);
  const [bindMotionId, setBindMotionId] = useState("");
  const [modelPlaying, setModelPlaying] = useState(true);
  const [overlayOutfitId, setOverlayOutfitId] = useState("");
  const [overlayBytes, setOverlayBytes] = useState<ArrayBuffer | null>(null);
  const [morphWeights, setMorphWeights] = useState<Record<string, number>>({});
  const [weaponBone, setWeaponBone] = useState("RightHand");
  const [weaponAssetId, setWeaponAssetId] = useState("");
  const [weaponGripPreset, setWeaponGripPreset] = useState<WeaponPreviewSpec["gripPreset"]>("staff_vertical");
  const [weaponGripFingers, setWeaponGripFingers] = useState(true);
  const [weaponLivePreview, setWeaponLivePreview] = useState(false);
  const [weaponScale, setWeaponScale] = useState(1.0);
  const [viewportSelectedParts, setViewportSelectedParts] = useState<string[]>([]);
  const lastPartAnchorRef = useRef<string | null>(null);
  const [viewportSnips, setViewportSnips] = useState<ViewportVisualSnip[]>([]);
  const [snipLightboxUrl, setSnipLightboxUrl] = useState<string | null>(null);
  const [triggerSnipSeq, setTriggerSnipSeq] = useState(0);
  const [activeMasterJob, setActiveMasterJob] = useState<AgentModelJob | null>(null);
  const [hasConceptJobs, setHasConceptJobs] = useState(false);
  const [masterJobEvents, setMasterJobEvents] = useState<AgentTurnEvent[]>([]);
  const [masterJobTick, setMasterJobTick] = useState(() => Date.now());
  const [dismissedMasterJobId, setDismissedMasterJobId] = useState<string | null>(null);
  const [masterJobWasRunningId, setMasterJobWasRunningId] = useState<string | null>(null);
  const [vpRefining, setVpRefining] = useState(false);
  const [liveTurn, setLiveTurn] = useState<AgentLiveTurn | null>(null);
  const [turnOpen, setTurnOpen] = useState(true);
  const turnTimerRef = useRef<number | null>(null);
  const handledTurnIdRef = useRef<string | null>(null);
  const lastTurnPayloadRef = useRef<{
    assetId: string | null;
    instruction: string;
    parts: string[];
    snips: Array<{ label: string; imageDataUrl: string }>;
    referenceImageBase64: string | null;
    attachments?: AgentAttachmentPayload[];
    jobId: string | null;
    budget?: ModelingBudgetPayload | null;
  } | null>(null);
  // Darkroom stage state
  const [inspection, setInspection] = useState<InspectionMode>("standard");
  const [hiddenParts, setHiddenParts] = useState<string[]>([]);
  const [viewRequest, setViewRequest] = useState<{ kind: "reset" | "focus"; part?: string | null; seq: number } | null>(null);
  const [showGrid, setShowGrid] = useState(true);
  const [budgetCategory, setBudgetCategory] = useState<BudgetCategory>("medium_prop");
  const [budgetPlatform, setBudgetPlatform] = useState<"pc" | "mobile">("pc");
  const [deliveryDraft, setDeliveryDraft] = useState<{
    asset: string | null;
    spec: GameSpec;
    variants: Record<string, GameSpec>;
  } | null>(null);
  const estimateRequest = useRef<AbortController | null>(null);
  const [estimatingBudget, setEstimatingBudget] = useState(false);
  const [engines, setEngines] = useState<PublishTarget[]>(readEngines);
  const toggleEngine = (target: PublishTarget) => {
    setEngines((prev) => {
      const next = prev.includes(target) ? prev.filter((x) => x !== target) : [...prev, target];
      try { localStorage.setItem(projectDraftKey(ENGINES_KEY), JSON.stringify(next)); } catch { /* private mode */ }
      return next;
    });
  };

  useEffect(() => {
    let alive = true;
    const loadCaps = () => {
      void apiJson<{
        available: boolean;
        activeCli?: string | null;
        activeCliLabel?: string | null;
            componentImageAvailable?: boolean;
        componentImageModel?: string | null;
        imageGeneration?: { configured: boolean };
      }>("/production/agent-model/capabilities")
        .then((res) => {
          if (alive) setAgentCaps(res);
        })
        .catch(() => { if (alive) setAgentCaps({ available: false }); });
    };
    loadCaps();
    window.addEventListener("studio-agent-cli-updated", loadCaps);
    return () => {
      alive = false;
      window.removeEventListener("studio-agent-cli-updated", loadCaps);
    };
  }, []);

  const friendlyPartLabel = useCallback((rawPartId: string): string => {
    return rawPartId.replace(/[_-]+/g, " ").trim() || rawPartId;
  }, []);

  // Collapse all versions of the same model (revision lineage via parentAssetId + same canonical name / R1..Rn rounds)
  // so the Model Library shows ONLY the latest version of each model, while every version stays switchable in the
  // right-hand Inspector "版本" panel.
  const { collapsedLibraryAssets, modelHistoryById, selectedCanonicalId } = useMemo(() => {
    const roundRe = /\s*·\s*R(\d+)$/i;
    const canonicalModelName = (raw: string): string =>
      raw
        .replace(/\.glb$/i, "")
        .replace(roundRe, "")
        .replace(/(?:_lod_\d+k?|_decimate|_quad_retopo|_normalize|_smooth|_v\d+)$/i, "")
        .trim() || raw;

    const isNonModelGlb = (a: ProductionAsset): boolean => {
      const cat = String(a.category || "").toLowerCase();
      const src = String(a.source || "").toLowerCase();
      const opKind =
        a.operation && typeof a.operation === "object"
          ? String((a.operation as Record<string, unknown>).kind || "").toLowerCase()
          : "";
      const tags = (a.tags ?? []).map((t) => t.toLowerCase());
      if (cat === "motion_clip") return true;
      if (src === "vfx" || opKind === "vfx_bake" || tags.includes("vfx") || tags.includes("特效烘焙")) return true; // i18n-ignore: tag data
      if (isLegacyDefaultSceneName(a.name)) return true;
      return false;
    };

    const models = prod.assets.filter((a) => !isNonModelGlb(a));
    const { heads, historyById, selectedCanonicalId } = collapseAssetLineages(models, prod.selected, {
      canonicalName: canonicalModelName,
      cleanTags: (tags) => tags.filter((t) => !/^评分\d+$/.test(t)),
      tieBreak: (a, b) => Number(b.name.match(roundRe)?.[1] ?? 0) - Number(a.name.match(roundRe)?.[1] ?? 0),
    });
    return {
      collapsedLibraryAssets: heads,
      modelHistoryById: historyById,
      selectedCanonicalId,
    };
  }, [prod.assets, prod.selected]);

  const currentModelHistory = useMemo(
    () => (prod.selected ? modelHistoryById.get(prod.selected) ?? [] : []),
    [modelHistoryById, prod.selected],
  );

  // Clear viewport selection when switching to a different model family
  useEffect(() => {
    setViewportSelectedParts([]);
    setViewportSnips([]);
    setHiddenParts([]);
    setClickPickMode(false);
    lastPartAnchorRef.current = null;
  }, [prod.selected]);

  const startPollingTurn = useCallback((tid: string) => {
    if (turnTimerRef.current !== null) {
      window.clearInterval(turnTimerRef.current);
    }
    const pollOnce = async () => {
      try {
        const latest = await fetchAgentTurn(tid);
        setLiveTurn(latest);
        if (latest.status !== "running") {
          await finalizeLiveTurn(latest);
        }
      } catch (err) {
        if (turnTimerRef.current !== null) {
          window.clearInterval(turnTimerRef.current);
          turnTimerRef.current = null;
        }
        setVpRefining(false);
        prod.setError(messageOf(err));
      }
    };
    turnTimerRef.current = window.setInterval(() => {
      void pollOnce();
    }, 500);
  }, []);

  useEffect(() => {
    let alive = true;
    void listAgentTurns("model_3d", 1)
      .then((turns) => {
        if (!alive || turns.length === 0) return;
        const latest = turns[0];
        if (latest.status === "running" || latest.status === "failed" || latest.status === "cancelled") {
          setLiveTurn(latest);
          setTurnOpen(true);
          if (latest.status === "running") {
            handledTurnIdRef.current = null;
            setVpRefining(true);
            startPollingTurn(latest.id);
          }
        }
      })
      .catch(() => {});
    const onFocusTurn = (e: Event) => {
      const detail = (e as CustomEvent<{ turn?: AgentLiveTurn; assetId?: string }>).detail;
      if (detail?.assetId) {
        prod.setSelected(detail.assetId);
        void prod.refresh(detail.assetId);
      }
      if (detail?.turn && detail.turn.scope === "model_3d") {
        setLiveTurn(detail.turn);
        setTurnOpen(true);
        if (detail.turn.status === "running") {
          handledTurnIdRef.current = null;
          setVpRefining(true);
          startPollingTurn(detail.turn.id);
        }
      }
    };
    window.addEventListener("studio-agent-turn-focus", onFocusTurn);
    return () => {
      alive = false;
      window.removeEventListener("studio-agent-turn-focus", onFocusTurn);
      if (turnTimerRef.current !== null) {
        window.clearInterval(turnTimerRef.current);
        turnTimerRef.current = null;
      }
    };
  }, [startPollingTurn]);

  async function finalizeLiveTurn(doneTurn: AgentLiveTurn) {
    if (handledTurnIdRef.current === doneTurn.id) return;
    handledTurnIdRef.current = doneTurn.id;
    if (turnTimerRef.current !== null) {
      window.clearInterval(turnTimerRef.current);
      turnTimerRef.current = null;
    }
    setVpRefining(false);
    setLiveTurn(doneTurn);
    if (doneTurn.status === "completed") {
      if (doneTurn.assetId) {
        await prod.refresh(doneTurn.assetId);
        window.dispatchEvent(new CustomEvent("studio-assets-changed"));
      }
      const summary = (doneTurn.reply || "").replace(/\s+/g, " ").trim().slice(0, 120);
      prod.setNotice(
        summary
          ? t("Agent 已完成（{agent}）：{summary}", { agent: doneTurn.label || "Agent", summary })
          : t("Agent 已完成（{agent}）", { agent: doneTurn.label || "Agent" }),
      );
    } else if (doneTurn.status === "cancelled") {
      prod.setNotice(t("已手动停止本次 Agent 执行"));
    } else if (doneTurn.error) {
      prod.setError(doneTurn.error);
    }
  }

  async function handleCancelLiveTurn() {
    if (!liveTurn || liveTurn.status !== "running") return;
    try {
      const updated = await cancelAgentTurn(liveTurn.id);
      await finalizeLiveTurn(updated);
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  async function startModelTurnRequest(payload: {
    assetId: string | null;
    instruction: string;
    parts: string[];
    snips: Array<{ label: string; imageDataUrl: string }>;
    referenceImageBase64: string | null;
    attachments?: AgentAttachmentPayload[];
    jobId: string | null;
    budget?: ModelingBudgetPayload | null;
  }) {
    if (vpRefining || quickCreating) return;
    lastTurnPayloadRef.current = payload;
    setVpRefining(true);
    prod.setError("");
    prod.setNotice("");
    try {
      const res = await apiJson<{ ok: boolean; turn: AgentLiveTurn }>(
        "/production/agent-model/turn",
        jsonPost(payload),
      );
      const started = res.turn;
      handledTurnIdRef.current = null;
      setLiveTurn(started);
      setTurnOpen(true);
      setQuickPrompt("");
      setQuickRefImage(null);
      modelAttachments.clear();
      setViewportSnips([]);
      setViewportSelectedParts([]);
      setClickPickMode(false);
      lastPartAnchorRef.current = null;

      if (started.status !== "running") {
        await finalizeLiveTurn(started);
        return;
      }

      startPollingTurn(started.id);
    } catch (err) {
      setVpRefining(false);
      prod.setError(messageOf(err));
    }
  }

  async function handleAgentInstruct(overrideText?: string, budget: ModelingBudgetPayload | null = null) {
    const rawInstruction = (overrideText ?? quickPrompt).trim();
    const attPayloads = toAttachmentPayloads(modelAttachments.attachments);
    if ((!rawInstruction && viewportSnips.length === 0 && !quickRefImage && attPayloads.length === 0) || vpRefining || quickCreating) return;
    await startModelTurnRequest({
      assetId: prod.selected || null,
      instruction: rawInstruction,
      parts: viewportSelectedParts,
      snips: viewportSnips.map((s) => ({ label: s.label, imageDataUrl: s.imageDataUrl })),
      referenceImageBase64: quickRefImage?.dataUrl ?? null,
      ...(attPayloads.length > 0 ? { attachments: attPayloads } : {}),
      jobId: activeMasterJob?.id ?? null,
      ...(budget ? { budget } : {}),
    });
  }

  async function handleRetryLiveTurn() {
    if (vpRefining || quickCreating) return;
    if (liveTurn && liveTurn.canRetry !== false) {
      setVpRefining(true);
      prod.setError("");
      prod.setNotice("");
      try {
        const restarted = await retryAgentTurn(liveTurn.id);
        handledTurnIdRef.current = null;
        setLiveTurn(restarted);
        setTurnOpen(true);
        if (restarted.status !== "running") {
          await finalizeLiveTurn(restarted);
        } else {
          startPollingTurn(restarted.id);
        }
        return;
      } catch (err) {
        setVpRefining(false);
        prod.setError(messageOf(err));
        return;
      }
    }
    const saved = lastTurnPayloadRef.current;
    if (saved) {
      await startModelTurnRequest(saved);
    } else if (liveTurn?.prompt) {
      await startModelTurnRequest({
        assetId: prod.selected || null,
        instruction: liveTurn.prompt,
        parts: [],
        snips: [],
        referenceImageBase64: null,
        jobId: activeMasterJob?.id ?? null,
      });
    }
  }

  function handleQuickRefFile(file: File | null | undefined) {
    if (!file) return;
    const lower = file.name.toLowerCase();
    const isImg =
      file.type.startsWith("image/") ||
      lower.endsWith(".png") ||
      lower.endsWith(".jpg") ||
      lower.endsWith(".jpeg") ||
      lower.endsWith(".webp");
    if (!isImg) {
      prod.setError(t("请上传 PNG、JPG 或 WebP 格式的参考图"));
      return;
    }
    if (file.size > 15 * 1024 * 1024) {
      prod.setError(t("参考图体积请控制在 {size} 以内", { size: formatNumber(15, { style: "unit", unit: "megabyte" }) }));
      return;
    }
    prod.setError("");
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setQuickRefImage({ name: file.name || "参考图.png" /* i18n-ignore: file name */, dataUrl: reader.result });
      }
    };
    reader.readAsDataURL(file);
  }

  function handleComposerFiles(files: File[]) {
    if (!files.length) return;
    if (
      files.length === 1 &&
      !quickRefImage &&
      modelAttachments.attachments.length === 0 &&
      isRasterImageFile(files[0])
    ) {
      handleQuickRefFile(files[0]);
      return;
    }
    void modelAttachments.addFiles(files);
  }

  // A library selection is automatic. Only explicit picks or annotations target the current model.
  const submitSingle = !!quickRefImage && !viewportSnips.length && !viewportSelectedParts.length;

  async function handleQuickCapsuleSubmit() {
    const txt = quickPrompt.trim();
    const hasQuickRef = Boolean(quickRefImage);
    const hasExtraFiles = modelAttachments.attachments.length > 0;
    if ((!txt && !hasQuickRef && !hasExtraFiles && viewportSnips.length === 0) || quickCreating || vpRefining) return;
    if (surface.interceptSubmit()) return;
    if (submitSingle || (!prod.selected && !viewportSnips.length && (txt || hasQuickRef || hasExtraFiles))) {
      // Several models can be built at once: the new run is shown here, the others go on and stay in the task list.
      if (agentCaps && !agentCaps.available) {
        prod.setError(t("请先安装或配置本地 Agent 命令行，也可在左侧「引擎」中使用 Tripo / Meshy 生成。"));
        return;
      }
      if (startingWorkflow.current) return;
      startingWorkflow.current = true;
      setQuickCreating(true);
      try {
        await startWorkflowModel(txt);
      } finally {
        startingWorkflow.current = false;
        setQuickCreating(false);
      }
      return;
    }
    // Editing an already-loaded model or sending attached files directly should run immediately.
    if (prod.selected || hasExtraFiles) {
      await handleAgentInstruct(txt, null);
      return;
    }
    const cachedTurn = getConfirmedBudget(budgetPlatform, null, null, txt);
    if (cachedTurn.hit) {
      await handleAgentInstruct(txt, cachedTurn.budget);
      return;
    }
    setPendingBudgetConfirm({
      summary: txt || t("按视口红圈标注修改模型"),
      instruction: txt,
    });
  }

  async function handleEstimateInspectorBudget() {
    if (estimatingBudget) return;
    const request = new AbortController();
    estimateRequest.current = request;
    setEstimatingBudget(true);
    prod.setError("");
    try {
      const res = await apiJson<{
        ok: boolean;
        category?: BudgetCategory;
        maxTriangles?: number;
        reason?: string;
      }>(
        "/production/agent-model/estimate-budget",
        { signal: request.signal, ...jsonPost({
          prompt: selectedAssetName || quickPrompt.trim(),
          platform: gameSpec.platform,
          assetId: prod.selected || null,
        }) },
      );
      if (request.signal.aborted) return;
      const spec = readGameSpec({ ...gameSpec, ...res, platform: gameSpec.platform,
        category: res.category ?? gameSpec.category, maxTriangles: Math.round(res.maxTriangles ?? 0) });
      if (spec) saveSpec(spec);
      if (res.reason) {
        prod.setNotice(t("Agent 评估：{reason}", { reason: res.reason }));
      }
    } catch (err) {
      if (!request.signal.aborted) prod.setError(messageOf(err));
    } finally {
      if (estimateRequest.current === request) {
        estimateRequest.current = null;
        setEstimatingBudget(false);
      }
    }
  }

  function handleDecimateToBudget(targetTris: number) {
    if (!prod.selected || prod.busy) return;
    const clamped = Math.max(200, Math.min(2000000, Math.round(targetTris)));
    void prod.start(
      t("按预算拓扑烘焙（≤ {count} 三角面）", { count: formatNumber(clamped) }),
      "/production/refine/" + encodeURIComponent(prod.selected),
      jsonPost({
        operation: "decimate",
        targetTriangles: clamped,
        preserveUv: true,
        bakeMaps: true,
        bakeResolution: 2048,
      }),
    );
  }

  const setErrorRef = useRef(prod.setError);
  setErrorRef.current = prod.setError;

  useEffect(() => {
    if (!openPresetsSeq) return;
    setShowPresets(true);
    setLeftDrawer(null);
    prod.setSelected("");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openPresetsSeq]);

  const handleMasterSelectAsset = useCallback(
    (assetId: string) => {
      if (!assetId) return;
      setShowPresets(false);
      prod.setSelected(assetId);
      void prod.refresh(assetId);
    },
    [prod.setSelected, prod.refresh],
  );

  useEffect(() => {
    let alive = true;
    setInspectReport(null);
    setReceipt(null);
    setCompareParent(false);
    setParentPreview(null);
    setParentInfo(null);
    setModelInfo(null);
    setBytes(null);
    setRevisions([]);
    if (!prod.selected) return;
    setPreviewPreset(null);
    apiBytes("/assets/" + encodeURIComponent(prod.selected) + "/file")
      .then((buf) => {
        if (alive) setBytes(buf);
      })
      .catch((err) => {
        if (alive) prod.setError(messageOf(err));
      });
    fetchAssetHistory(prod.selected)
      .then((res) => {
        if (alive) setRevisions(res.revisions);
      })
      .catch(() => {
        if (alive) setRevisions([]);
      });
    return () => {
      alive = false;
    };
  }, [prod.selected]);

  useEffect(() => {
    setMorphWeights({});
  }, [prod.selected]);

  useEffect(() => {
    if (!overlayOutfitId) {
      setOverlayBytes(null);
      return;
    }
    let alive = true;
    apiBytes("/assets/" + encodeURIComponent(overlayOutfitId) + "/file")
      .then((buf) => {
        if (alive) setOverlayBytes(buf);
      })
      .catch(() => {
        if (alive) setOverlayBytes(null);
      });
    return () => {
      alive = false;
    };
  }, [overlayOutfitId]);

  const revision = revisions.find(rev => rev.asset === prod.selected);
  const parent = revisions.find(rev => rev.id === revision?.parent);
  const parentId = parent?.asset;
  const showingParent = compareParent && parentPreview !== null && parentPreview.id === parentId;
  const previewBytes = showingParent ? parentPreview.bytes : bytes;
  const previewInfo = showingParent ? parentInfo : modelInfo;
  useEffect(() => {
    if (!compareParent || !parentId || parentPreview?.id === parentId) return;
    let alive = true;
    apiBytes("/assets/" + encodeURIComponent(parentId) + "/file")
      .then(buf => { if (alive) setParentPreview({ id: parentId, bytes: buf }); })
      .catch(err => {
        if (alive) {
          setCompareParent(false);
          setErrorRef.current(messageOf(err));
        }
      });
    return () => { alive = false; };
  }, [compareParent, parentId, parentPreview]);

  const currentOp = REFINE_OPS.find((item) => item.id === op) ?? REFINE_OPS[0];

  async function handleInspect() {
    if (!prod.selected) return;
    setInspecting(true);
    prod.setError("");
    try {
      const res = await apiJson<{ report: InspectReport }>(
        "/production/inspect/" + encodeURIComponent(prod.selected),
        { method: "POST" },
      );
      setInspectReport(res.report);
      prod.setNotice(t("网格体检完成"));
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setInspecting(false);
    }
  }

  function handleRefine(e: React.FormEvent) {
    e.preventDefault();
    if (!prod.selected) return;
    const payload: Record<string, unknown> = { operation: op };
    if (op === "quad_retopo") {
      if (!validQuadFaces) return;
      Object.assign(payload, quadOptions, { targetFaces: Number(quadFaces) });
    }
    if (part) payload.part = part;
    if (currentOp.mode === "color") {
      if (!colorVal) return;
      payload.color = colorVal;
    } else if (currentOp.mode !== "none") {
      const parsed = Number(numVal);
      if (Number.isFinite(parsed)) payload[currentOp.mode] = parsed;
    }
    void prod.start(
      t("精修 · {name}", { name: currentOp.label }),
      "/production/refine/" + encodeURIComponent(prod.selected),
      jsonPost(payload),
    );
  }

  function handleQuickLodDecimate() {
    if (!prod.selected) return;
    const parsed = Math.max(100, Math.min(2000000, Math.round(Number(lodTargetTris) || 15000)));
    const labelK = parsed >= 1000 ? `${(parsed / 1000).toFixed(parsed % 1000 === 0 ? 0 : 1)}K` : String(parsed);
    void prod.start(
      t("游戏减面 LOD ({count} 三角面)", { count: labelK }),
      "/production/refine/" + encodeURIComponent(prod.selected),
      jsonPost({
        operation: "decimate",
        targetTriangles: parsed,
        preserveUv: lodPreserveUv,
        bakeMaps: lodBakeMaps,
        bakeResolution: Number(lodBakeRes),
        ...(lodBakeMaps && lodAutoCage && { useAutoCage: true }),
        ...(lodSharpAngle && { sharpAngle: Number(lodSharpAngle) }),
      }),
    );
  }

  async function handleGenerateTunedVariant() {
    if (!prod.selected || tunerBusy) return;
    setTunerBusy(true);
    prod.setError("");
    try {
      const res = await apiJson<{ ok: boolean; asset: { id: string; name: string } }>(
        `/production/models/assets/${encodeURIComponent(prod.selected)}/variant`,
        jsonPost({ params: tunerParams }),
      );
      if (res?.asset?.id) {
        window.dispatchEvent(new CustomEvent("studio-assets-changed"));
        await prod.refresh(res.asset.id);
        prod.setNotice(t("已基于当前模型生成无损调校变体「{name}」", { name: res.asset.name }));
      }
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setTunerBusy(false);
    }
  }
  void [handleRefine, handleQuickLodDecimate, handleGenerateTunedVariant];

  async function handlePublish(target: PublishTarget) {
    if (!prod.selected) return false;
    setPublishing(target);
    prod.setError("");
    try {
      const res = await publishAsset(prod.selected, target, projectPaths[target] || null, true);
      setReceipt(res);
      if (res.engineLaunched) {
        prod.setNotice(t("已导出并自动打开 {engine}：{path}", { engine: target.toUpperCase(), path: res.path }));
      } else if (res.mode === "ue5_bundle") {
        prod.setNotice(t("已导出 UE5 交换包 (FBX + GLB + import_to_ue5.py)：{path}", { path: res.path }));
      } else {
        prod.setNotice(t("已导入 {engine}：{path}", { engine: target.toUpperCase(), path: res.path }));
      }
      return true;
    } catch (err) {
      prod.setError(messageOf(err));
      if (onOpenEnv && errorCode(err) === "EDITOR_NOT_FOUND") {
        onOpenEnv();
      }
      return false;
    } finally {
      setPublishing("");
    }
  }

  /** 交付: import the selected model into every chosen engine, one after another. */
  async function handleDeliver() {
    for (const target of engines) {
      if (!(await handlePublish(target))) break;
    }
  }

  async function pickProject(target: PublishTarget) {
    const dir = await chooseProject(target);
    if (dir) setProjectPaths((prev) => ({ ...prev, [target]: dir }));
  }

  const stageProgressText =
    prod.progress ||
    (engine.automation && !isTerminalStage(engine.automation.stage)
      ? `${engine.automation.provider === "meshy" ? "Meshy" : "Tripo"} · ${stageLabel(engine.automation.stage)}`
      : "");

  const toggleLeftDrawer = (tab: LeftDrawerTab) => {
    setLeftDrawer((cur) => (cur === tab ? null : tab));
    setInspForced(false);
  };

  const selectedAssetName = useMemo(() => {
    const raw = prod.assets.find((a) => a.id === prod.selected)?.name ?? "";
    return raw.replace(/\.glb$/i, "").replace(/\s*·\s*R\d+$/i, "");
  }, [prod.assets, prod.selected]);

  const tryout = useJointTryout(showingParent ? null : prod.selected, jointApi);
  const partNames = previewInfo?.parts ?? [];
  const shortPart = useMemo(() => shortNames(partNames), [partNames]);
  const selectedJoint = tryout.selected;
  const activePart = selectedJoint?.name ?? (viewportSelectedParts.length > 0 ? viewportSelectedParts[viewportSelectedParts.length - 1] : null);
  const applyPartSelection = useCallback((next: string[], syncPickMode: boolean) => {
    setViewportSelectedParts(next);
    if (syncPickMode) {
      setClickPickMode(next.length > 0);
    }
    if (next.length === 1 && tryout.jointOf(next[0])) {
      tryout.select(next[0]);
    } else {
      tryout.select(null);
    }
  }, [tryout]);
  const selectPart = (name: string, opts: { ctrl: boolean; shift: boolean }) => {
    const prev = viewportSelectedParts;
    let next: string[];
    if (opts.shift && lastPartAnchorRef.current) {
      const a = partNames.indexOf(lastPartAnchorRef.current);
      const b = partNames.indexOf(name);
      if (a >= 0 && b >= 0) {
        const range = partNames.slice(Math.min(a, b), Math.max(a, b) + 1);
        if (opts.ctrl) {
          const merged = new Set(prev);
          for (const p of range) merged.add(p);
          next = partNames.filter((p) => merged.has(p));
        } else {
          next = range;
        }
      } else {
        next = [name];
        lastPartAnchorRef.current = name;
      }
    } else if (opts.ctrl) {
      next = prev.includes(name) ? prev.filter((p) => p !== name) : [...prev, name];
      lastPartAnchorRef.current = name;
    } else {
      next = prev.includes(name) ? prev.filter((p) => p !== name) : [name];
      lastPartAnchorRef.current = next.includes(name) ? name : (next[next.length - 1] ?? null);
    }
    applyPartSelection(next, true);
  };

  const hasSnipOrPartSelection = viewportSnips.length > 0 || viewportSelectedParts.length > 0;

  const [touchUp, setTouchUp] = useState<{ target: TouchUpTarget; tool: TouchUpTool; part: string | null } | null>(null);
  const surface = useWorkflowSurface({
    onTouchUp: (r) => setTouchUp({ target: r.runId ? { kind: "run", runId: r.runId, assetId: r.assetId } : { kind: "asset", assetId: r.assetId }, tool: r.tool ?? "part", part: r.part ?? null }),
    domain: "model_3d",
    parts: viewportSelectedParts,
    snips: viewportSnips.map((s) => s.imageDataUrl),
    note: quickPrompt,
    partLabel: friendlyPartLabel,
    onAsset: (id) => {
      setShowPresets(false);
      prod.previewWorkflowAsset(id);
    },
    onDoubt: (d) => {
      const part = d.componentId;
      if (!part) return;
      if (partNames.includes(part)) applyPartSelection([part], true);
      setViewRequest((r) => ({ kind: "focus", part, seq: (r?.seq ?? 0) + 1 }));
    },
    onClearSelection: () => {
      setViewportSnips([]);
      setViewportSelectedParts([]);
      setClickPickMode(false);
      setQuickPrompt("");
    },
  });
  // The active run may be unrelated to the asset selected in the library.
  // A user edit takes precedence even if history or a workflow poll arrives late.
  const run = surface.wf.run;
  const revisionOp = (showingParent ? parent : revision)?.operation;
  const viewedAsset = showingParent ? parentId : prod.selected;
  const delivered = viewedAsset
    ? (run?.assetId === viewedAsset ? readGameSpec(run.digest?.deliverySpec) : null)
      ?? readGameSpec(typeof revisionOp === "object" ? revisionOp?.deliverySpec : null)
    : null;
  const draft = !showingParent && deliveryDraft?.asset === prod.selected ? deliveryDraft : null;
  const gameSpec: GameSpec = draft?.spec
    ?? delivered ?? { category: budgetCategory, platform: budgetPlatform, maxTriangles: null };
  function saveSpec(spec: GameSpec) {
    if (showingParent) return;
    setDeliveryDraft({
      asset: prod.selected,
      spec,
      variants: { ...draft?.variants, [spec.platform + "/" + spec.category]: spec },
    });
  }
  const editSpec = (change: Partial<GameSpec>) => {
    estimateRequest.current?.abort();
    saveSpec({ ...gameSpec, ...change });
  };
  const switchTarget = (platform: GameSpec["platform"], category: BudgetCategory) => {
    const previous = draft?.variants[platform + "/" + category]
      ?? (delivered?.platform === platform && delivered.category === category ? delivered : null);
    editSpec(previous ?? { platform, category, maxTriangles: null, lodLevels: undefined });
  };
  useEffect(() => {
    setDeliveryDraft(null);
    return () => estimateRequest.current?.abort();
  }, [prod.selected]);
  useEffect(() => {
    if (showingParent) estimateRequest.current?.abort();
  }, [showingParent]);
  const workflowError = surface.wf.error;
  useEffect(() => {
    if (!workflowError) return;
    prod.setError(workflowError);
    surface.wf.clearError();
  }, [workflowError]);

  /** A new model from a concept image or text goes through the workflow; edits of a loaded model keep the agent turn. */
  async function startWorkflowModel(txt: string) {
    const image = quickRefImage?.dataUrl ?? null;
    const cached = getConfirmedBudget(budgetPlatform, null, image, txt);
    const targets = engines.filter(target => ["godot", "unity", "unreal"].includes(target));
    const started = await surface.wf.start({
      engines: targets.length ? targets : ["generic"],
      ...(targets.length === 1 && projectPaths[targets[0]] ? { projectPath: projectPaths[targets[0]] } : {}),
      prompt: txt,
      cli: agentCaps?.activeCli || undefined,
      imageBase64: image,
      attachments: toAttachmentPayloads(modelAttachments.attachments),
      budget: cached.hit ? cached.budget : null,
      platform: budgetPlatform,
    }, txt.slice(0, 40) || quickRefImage?.name);
    if (started) {
      setQuickPrompt("");
      setQuickRefImage(null);
      modelAttachments.clear();
    }
  }

  async function handlePreviewModelPreset(p: PresetEntry) {
    setShowPresets(false);
    prod.setSelected("");
    setPreviewPreset(p);
    setInspectReport(null);
    setReceipt(null);
    setModelInfo(null);
    setBytes(null);
    try {
      const buf = await apiBytes("/production/models/presets/" + encodeURIComponent(p.id) + "/preview");
      setBytes(buf);
    } catch (err) {
      prod.setError(presetErrorText(err));
    }
  }

  function guardPreviewModelExport(): boolean {
    if (!previewPreset) return true;
    if (previewPreset.state === "login") {
      promptAccountLogin(t("导出云端模型「{name}」需要登录账号。", { name: presetName(previewPreset) }));
      return false;
    }
    if (previewPreset.state === "expired" || (previewPreset.state === "locked" && previewPreset.access === "plan")) {
      openPlansDialog();
      return false;
    }
    if (previewPreset.state === "locked" && previewPreset.access === "credits") {
      void unlockPreset(previewPreset).catch((err) => prod.setError(presetErrorText(err)));
      return false;
    }
    return false;
  }

  const sendSelectedToScene = prod.selected && onSendToScene ? () => {
    const asset = prod.assets.find((a) => a.id === prod.selected);
    onSendToScene(
      prod.selected!,
      asset?.name || t("3D 模型"),
      modelInfo?.bones.length ? "character" : "environment",
    );
  } : undefined;

  const rigged = (previewInfo?.bones?.length ?? 0) > 0;
  const morphs = previewInfo?.morphs ?? [];
  const tryOn = previewInfo && (rigged || morphs.length > 0) ? (
    <TryOnSection
      bones={previewInfo.bones}
      morphs={morphs}
      outfits={prod.assets.filter(
        (a) =>
          a.id !== prod.selected &&
          ((a.tags ?? []).includes("独立服装") || /独立服装|比基尼|服装|罩衫|热裤|连衣裙|外套|套装/.test(a.name)), // i18n-ignore: tag and name patterns matched as data
      )}
      outfitId={overlayOutfitId}
      onOutfit={setOverlayOutfitId}
      motions={prod.allAssets.filter((a) => a.category === "motion_clip")}
      motionId={bindMotionId}
      onMotion={setBindMotionId}
      onBindMotion={() => {
        if (!prod.selected || !bindMotionId) return;
        void prod.start(
          t("绑定动作库动作至当前模型"),
          "/production/motion/retarget/" + encodeURIComponent(bindMotionId),
          jsonPost({
            modelId: prod.selected,
            alignRestPose: true,
            groundFeet: true,
            loopBlendFrames: 6,
          }),
        );
      }}
      weapons={prod.allAssets.filter((a) => a.category === "weapon_prop" || (a.tags ?? []).includes("武器挂件"))} // i18n-ignore: tag matched as data
      weapon={{ grip: weaponGripPreset, bone: weaponBone, assetId: weaponAssetId, scale: weaponScale, live: weaponLivePreview, fingers: weaponGripFingers }}
      onWeapon={(patch) => {
        if (patch.grip !== undefined) setWeaponGripPreset(patch.grip);
        if (patch.bone !== undefined) setWeaponBone(patch.bone);
        if (patch.assetId !== undefined) setWeaponAssetId(patch.assetId);
        if (patch.scale !== undefined) setWeaponScale(patch.scale);
        if (patch.live !== undefined) setWeaponLivePreview(patch.live);
        if (patch.fingers !== undefined) setWeaponGripFingers(patch.fingers);
      }}
      onBakeWeapon={() => {
        if (!prod.selected) return;
        void prod.start(
          t("角色骨骼语义武器挂装"),
          "/production/motion/attach-weapon/" + encodeURIComponent(prod.selected),
          jsonPost({
            weaponId: weaponAssetId || null,
            weaponPreset: "rune_staff",
            gripPreset: weaponGripPreset,
            gripFingers: weaponGripFingers,
            autoPalmCenter: true,
            boneName: weaponBone,
            rotationDeg: [0, 0, 0],
            scale: weaponScale,
          }),
        );
      }}
      morphWeights={morphWeights}
      onMorph={(name, value) => setMorphWeights((prev) => ({ ...prev, [name]: value }))}
      onResetMorphs={() => setMorphWeights({})}
      busy={prod.busy}
      hasSelection={!!prod.selected}
    />
  ) : null;

  // ---------- grid tracks ----------
  const showDock = tryout.moving.length > 0;
  const showComposer = true;
  const showInsp = true;
  const dockCollapsed = dockPref || (showDock && shellSize.h - (36 + Math.min(4, tryout.moving.length) * 38 + 6) - 44 - 3 * GUTTER - 40 < 360);
  const columns = [`${railW}px`, leftDrawer ? `${drawerW}px` : null, "minmax(0, 1fr)", showInsp ? (inspStrip ? "44px" : `${INSP_W}px`) : null].filter(Boolean);
  const rowNames = ["stage", ...(showDock ? ["dock"] : []), ...(showComposer ? ["composer"] : [])];
  const areas = rowNames.map((row) => `"rail ${leftDrawer ? "drawer " : ""}${row}${showInsp ? " insp" : ""}"`).join(" ");
  const rows = ["minmax(0, 1fr)", ...rowNames.slice(1).map(() => "auto")].join(" ");

  const masterJobRunning = Boolean(
    activeMasterJob && ["queued", "preparing", "launching", "modeling", "delivering"].includes(activeMasterJob.stage),
  );

  // Stream background Agent modeling job logs (`agent.log`) into the bottom Composer session panel.
  useEffect(() => {
    if (!activeMasterJob) {
      setMasterJobEvents([]);
      return;
    }
    if (masterJobRunning) {
      setMasterJobWasRunningId(activeMasterJob.id);
      setDismissedMasterJobId((prev) => (prev === activeMasterJob.id ? null : prev));
    }
    const shouldShow =
      masterJobRunning ||
      activeMasterJob.stage === "failed" ||
      activeMasterJob.stage === "cancelled" ||
      masterJobWasRunningId === activeMasterJob.id;
    if (!shouldShow || dismissedMasterJobId === activeMasterJob.id) return;

    let alive = true;
    const jobId = activeMasterJob.id;
    const fetchLog = async () => {
      try {
        const res = await apiJson<{ content?: string; exists?: boolean }>(
          `/production/agent-model/jobs/${encodeURIComponent(jobId)}/log?tail=220`,
        );
        if (!alive) return;
        const parsed = res.exists && res.content ? parseAgentLogEvents(res.content) : [];
        setMasterJobEvents(parsed);
      } catch {
        // tolerate transient poll errors
      }
    };
    void fetchLog();
    if (!masterJobRunning) {
      return () => {
        alive = false;
      };
    }
    const logTimer = window.setInterval(() => void fetchLog(), 1500);
    const clockTimer = window.setInterval(() => setMasterJobTick(Date.now()), 1000);
    return () => {
      alive = false;
      window.clearInterval(logTimer);
      window.clearInterval(clockTimer);
    };
  }, [activeMasterJob?.id, activeMasterJob?.stage, masterJobRunning, masterJobWasRunningId, dismissedMasterJobId]);

  const masterJobLiveTurn = useMemo<AgentLiveTurn | null>(() => {
    if (!activeMasterJob || dismissedMasterJobId === activeMasterJob.id) return null;
    const show =
      masterJobRunning ||
      activeMasterJob.stage === "failed" ||
      activeMasterJob.stage === "cancelled" ||
      masterJobWasRunningId === activeMasterJob.id;
    if (!show) return null;
    const status: AgentLiveTurn["status"] = masterJobRunning
      ? "running"
      : activeMasterJob.stage === "completed"
        ? "completed"
        : activeMasterJob.stage === "cancelled"
          ? "cancelled"
          : "failed";
    const startedAt = activeMasterJob.agent?.startedAt || activeMasterJob.createdAt || masterJobTick / 1000;
    const finishedAt = status === "running" ? null : (activeMasterJob.updatedAt || masterJobTick / 1000);
    const elapsedSec = Math.max(0, Math.floor((finishedAt ?? masterJobTick / 1000) - startedAt));
    const events: AgentTurnEvent[] = masterJobEvents.length > 0
      ? masterJobEvents
      : activeMasterJob.message
        ? [{ seq: 1, ts: startedAt, kind: status === "failed" ? "error" : "status", text: activeMasterJob.message }]
        : [];
    const cli = activeMasterJob.agent?.cli || "agent";
    return {
      id: activeMasterJob.id,
      status,
      scope: "model_3d",
      cli,
      label: cli === "antigravity" ? "Antigravity CLI" : cli,
      prompt: activeMasterJob.name || activeMasterJob.input?.prompt || t("3D 建模任务"),
      startedAt,
      updatedAt: activeMasterJob.updatedAt || startedAt,
      finishedAt,
      elapsedSec,
      events,
      reply: activeMasterJob.error || activeMasterJob.message || "",
      toolLogs: [],
      assetId: activeMasterJob.assetId ?? null,
      createdNewAsset: Boolean(activeMasterJob.assetId),
      error: activeMasterJob.error ?? null,
      canRetry: status !== "running",
    };
  }, [activeMasterJob, dismissedMasterJobId, masterJobRunning, masterJobWasRunningId, masterJobEvents, masterJobTick, t]);

  async function handleRetryMasterJob(jobId: string) {
    try {
      setDismissedMasterJobId(null);
      setMasterJobEvents([]);
      setTurnOpen(true);
      const res = await apiJson<{ job?: AgentModelJob }>(
        `/production/agent-model/jobs/${encodeURIComponent(jobId)}/retry`,
        { method: "POST" },
      );
      if (res?.job) {
        setActiveMasterJob(res.job);
        window.dispatchEvent(new CustomEvent("studio-agent-model-updated", { detail: { job: res.job } }));
        prod.setNotice(t("已重新启动建模任务"));
      } else {
        window.dispatchEvent(new Event("studio-agent-model-updated"));
      }
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  const effectiveLiveTurn = liveTurn ?? masterJobLiveTurn;
  const usingMasterJobTurn = !liveTurn && Boolean(masterJobLiveTurn);

  const railItems: RailEntry[] = [
    { id: "library", icon: <Library className="i" />, label: t("模型库"), tip: t("3D 模型库（带预览图：我的作品与内置资产库）"), active: leftDrawer === "library", drawer: true, onClick: () => toggleLeftDrawer("library") },
    { id: "generate", icon: <WandSparkles className="i" />, label: t("引擎"), tip: t("高级生成底座（Tripo / Meshy）"), active: leftDrawer === "generate", dot: engine.automationActive && leftDrawer !== "generate", drawer: true, onClick: () => toggleLeftDrawer("generate") },
    { id: "import", icon: <Import className="i" />, label: t("导入"), tip: t("导入本地 3D 模型（GLB / FBX / OBJ / USDZ / BLEND 等）"), active: leftDrawer === "import", drawer: true, onClick: () => toggleLeftDrawer("import") },
    ...(activeMasterJob || hasConceptJobs || leftDrawer === "jobs"
      ? [{ id: "jobs", icon: <Layers className="i" />, label: t("任务"), tip: t("查看 Agent 建模进度、拆件四视图审核与运行日志"), active: leftDrawer === "jobs", dot: masterJobRunning && leftDrawer !== "jobs", separated: true, drawer: true, onClick: () => toggleLeftDrawer("jobs") }]
      : []),
  ];

  const triangles = previewInfo?.partTriangles ? Object.values(previewInfo.partTriangles).reduce((a, b) => a + b, 0) : 0;
  const stageMeta = previewInfo && previewInfo.parts.length > 0 ? (
    <>
      {tRich("<num>{n}</num> 部件", { n: previewInfo.parts.length, num: monoNum })}
      {" · "}{tRich("<num>{n}</num> 三角面", { n: triangles, num: monoNum })}
      {previewInfo.bones.length > 0 && <>{" · "}{tRich("<num>{n}</num> 骨骼", { n: previewInfo.bones.length, num: monoNum })}</>}
    </>
  ) : undefined;

  const calloutLabel = selectedJoint ? (() => {
    const { number, unit } = jointReadout(selectedJoint, tryout.valueOf(selectedJoint));
    return <>{tryout.short(selectedJoint.name)} · <span className="num">{number}{unit === "cm" ? " cm" : unit}</span></>;
  })() : null;

  const notice = prod.error || prod.notice || (receipt ? t("已导出 [{engine}]：{path}", { engine: receipt.target.toUpperCase(), path: receipt.path }) : "");

  return (
    <div className="dr ms-scope">
    <div
      ref={shellRef}
      className="work model ms-root"
      style={{ gridTemplateColumns: columns.join(" "), gridTemplateRows: rows, gridTemplateAreas: areas }}
    >
      <Rail
        className="ms-rail"
        label={t("创作与资产导航")}
        items={railItems}
        collapsed={railCollapsed}
        forced={railForced && !railPref}
        onCollapse={setRailPref}
      />

      {/* Drawer plate. The Agent task panel stays mounted while hidden to keep polling active jobs. */}
      <section
        className="plate drawer ms-drawer"
        hidden={!leftDrawer}
        aria-label={leftDrawer ? t("左侧面板") : undefined}
      >
        <div className="ms-drawer-pane" hidden={leftDrawer !== "jobs"}>
          <PlateHead title={t("建模任务")} onClose={() => setLeftDrawer(null)} closeLabel={t("收起左侧面板")} />
          <PartsDrawerBody
            agentAvailable={!!agentCaps?.available}
            review={<ConceptReview visible={leftDrawer === "jobs"} onSelect={handleMasterSelectAsset} onError={prod.setError} onHasJobs={setHasConceptJobs}/>}
            jobs={
              <Master3DStudioPanel
                visible={leftDrawer === "jobs"}
                selectedAssetId={prod.selected}
                onSelectAsset={handleMasterSelectAsset}
                onActiveJobChange={setActiveMasterJob}
                onFillPrompt={(text) => {
                  setQuickPrompt(text);
                  requestAnimationFrame(() => quickPromptInputRef.current?.focus());
                }}
                onSendToScene={
                  onSendToScene
                    ? (assetId, name) => {
                        const matched = prod.assets.find((a) => a.id === assetId);
                        const role: ActorRole =
                          matched?.id === prod.selected && modelInfo?.bones.length
                            ? "character"
                            : "environment";
                        onSendToScene(assetId, matched?.name || name || t("3D 模型"), role);
                      }
                    : undefined
                }
                onNotice={prod.setNotice}
                onError={prod.setError}
              />
            }
          />
        </div>
        {leftDrawer === "library" && (
          <div className="ms-drawer-pane">
            <AssetLibraryPanel
              title={t("模型库")}
              emptyHint={t("当前筛选下暂无 3D 模型，可直接在底部输入生成或导入本地模型。")}
              assets={collapsedLibraryAssets}
              selected={selectedCanonicalId}
              onSelect={(id) => {
                setShowPresets(false);
                prod.setSelected(id);
              }}
              onRefresh={prod.refresh}
              onError={prod.setError}
              onNotice={prod.setNotice}
              onClose={() => setLeftDrawer(null)}
              allowedCategories={["rigged_char", "character_anim", "weapon_prop", "scene_prop", "draft"]}
            />
          </div>
        )}
        {leftDrawer === "generate" && (
          <div className="ms-drawer-pane"><EngineDrawer engine={engine} onClose={() => setLeftDrawer(null)} /></div>
        )}
        {leftDrawer === "import" && (
          <div className="ms-drawer-pane"><ImportDrawer imp={imp} onClose={() => setLeftDrawer(null)} /></div>
        )}
      </section>

      <ModelStage
        title={previewPreset ? presetName(previewPreset) : tcName(selectedAssetName)
          || (prod.selected && (surface.wf.run?.assetId === prod.selected
            || surface.wf.run?.interrupts.some(i => i.assetId === prod.selected))
            ? [t("工作流"), t("预览")].join(" · ") : t("未选择模型"))}
        meta={stageMeta}
        progress={stageProgressText}
        inspection={inspection}
        onInspection={setInspection}
        inspectionDisabled={!bytes}
        playing={modelPlaying}
        onPlay={(previewInfo?.clips.length ?? 0) > 0 ? () => setModelPlaying((v) => !v) : undefined}
        onSendToScene={sendSelectedToScene}
        subhead={surface.stepper}
        onTouchUp={prod.selected && bytes && !previewPreset ? () => setTouchUp({ target: { kind: "asset", assetId: prod.selected! }, tool: "part", part: null }) : undefined}
      >
        <ModelViewer
              bytes={previewBytes}
              overlayBytes={overlayBytes}
              morphWeights={morphWeights}
              weaponPreview={
                weaponLivePreview && (previewInfo?.bones?.length ?? 0) > 0
                  ? {
                      enabled: true,
                      boneName: weaponBone,
                      gripPreset: weaponGripPreset,
                      offset: [0, 0, 0],
                      rotationDeg: [0, 0, 0],
                      scale: weaponScale,
                    }
                  : null
              }
              framingGroup={prod.selected}
              playing={modelPlaying}
              partSelectEnabled={Boolean(bytes)}
              hidePartToolbar
              hideOverlayControls
              inspection={inspection}
              showGroundGrid={showGrid}
              hiddenParts={hiddenParts}
              viewRequest={viewRequest}
              clickPickEnabled={clickPickMode}
              selectedParts={viewportSelectedParts}
              onSelectParts={(next) => {
                lastPartAnchorRef.current = next[next.length - 1] ?? null;
                applyPartSelection(next, false);
              }}
              triggerSnipSeq={triggerSnipSeq}
              onCaptureSnip={(snip) => {
                setViewportSnips((prev) => [...prev.slice(-3), snip]);
              }}
              onInfo={(info) => {
                if (showingParent) {
                  setParentInfo(info);
                } else {
                  setModelInfo(info);
                  const hand = info.bones.find((b) => /righthand|hand_r|r_hand/i.test(b));
                  if (hand) setWeaponBone(hand);
                }
              }}
              onError={prod.setError}
              onJointApi={setJointApi}
              stageOverlays={bytes ? {
                callout: selectedJoint && calloutLabel ? { part: selectedJoint.name, label: calloutLabel } : null,
                readout: <span className="stage-chip">{t("透视")} · <span className="num">{MODEL_VIEWER_FOCAL_MM} mm</span></span>,
                buttons: (
                  <>
                    <button type="button" className="stage-btn" disabled={!activePart} title={t("对焦选中")} aria-label={t("对焦选中")}
                      onClick={() => setViewRequest((r) => ({ kind: "focus", part: activePart, seq: (r?.seq ?? 0) + 1 }))}>
                      <Focus className="i sm" />
                    </button>
                    <button type="button" className="stage-btn" title={t("重置视角")} aria-label={t("重置视角")}
                      onClick={() => setViewRequest((r) => ({ kind: "reset", seq: (r?.seq ?? 0) + 1 }))}>
                      <RotateCcw className="i sm" />
                    </button>
                  </>
                ),
                gridLabel: previewInfo?.gridCell ? (
                  <button type="button" className={"stage-chip is-btn" + (showGrid ? "" : " is-off")} aria-pressed={showGrid}
                    title={showGrid ? t("隐藏地面网格") : t("显示地面网格")} onClick={() => setShowGrid((v) => !v)}>
                    <Grid3x3 className="i xs" />{t("网格")} <span className="num">{formatNumber(previewInfo.gridCell * 100, { maximumFractionDigits: previewInfo.gridCell < 0.1 ? 1 : 0 })} cm</span>
                  </button>
                ) : undefined,
              } : undefined}
            />
            {surface.overlay}
            {touchUp && (
              <Suspense fallback={null}>
                <TouchUpStage key={touchUp.target.assetId} target={touchUp.target} tool={touchUp.tool} part={touchUp.part} partLabel={friendlyPartLabel}
                  onClose={() => setTouchUp(null)}
                  onApplied={(r) => { setTouchUp(null); if (r.assetId) handleMasterSelectAsset(r.assetId); }} />
              </Suspense>
            )}
            {(!bytes || showPresets) && (
              <div className="empty ms-empty">
                <ConceptDraftList variant="stage" onOpenJob={() => setLeftDrawer("jobs")} />
                <div className="glyph"><Box className="i" /></div>
                <div className="t">{prod.loaded?t("等待 Agent 交付模型"):t("正在读取模型库…")}</div>
                <div className="b">{t("在下方输入描述或上传概念图交给 Agent 建模，也可导入本地 3D 模型")}</div>
                <div className="btn-group ms-empty-actions">
                  <button type="button" className="btn btn-secondary has-icon" onClick={()=>quickRefInputRef.current?.click()}><ImagePlus className="i"/>{t("上传概念图")}</button>
                  <button type="button" className="btn btn-secondary has-icon" onClick={()=>quickImport.current?.click()}><Upload className="i"/>{t("导入本地模型")}</button>
                  <input ref={quickImport} type="file" accept={MODEL_IMPORT_ACCEPT} hidden onChange={imp.handleUpload}/>
                </div>
                {prod.loaded && <SampleModels onOpen={handleMasterSelectAsset} onPreview={(p) => void handlePreviewModelPreset(p)} onError={prod.setError}/>}
              </div>
            )}
            {agentCaps && !agentCaps.available && !quickRefImage && quickPrompt.trim() && (
              <div className="banner warning ms-agent-missing" role="status">
                <AlertTriangle className="i" />
                <span>{t("没有找到已安装的本地 Agent 命令行（支持 Antigravity / Claude Code / Codex / Gemini / Cursor / OpenCode / Qwen / Copilot 或自定义 CLI）。安装或配置自定义命令后再试，也可直接在你的 Agent 中调用 AssetStudio MCP。")}</span>
              </div>
            )}
            {notice && createPortal(
              <div className="dr"><div className={"toast app-toast ms-toast " + (prod.error ? "error" : "success")} role="status" aria-live="polite">
                {prod.error ? <AlertTriangle className="i" /> : <Sparkles className="i" />}
                <div className="fill"><div className="b ms-toast-text">{notice}</div></div>
                <button
                  type="button"
                  className="ibtn"
                  aria-label={t("关闭提示")}
                  onClick={() => {
                    prod.setError("");
                    prod.setNotice("");
                    setReceipt(null);
                  }}
                >
                  <X className="i sm" />
                </button>
              </div></div>,
              document.body,
            )}
      </ModelStage>

      {showDock && (
        <TryMotionDock tryout={tryout} collapsed={dockCollapsed} onCollapse={setDockCollapsed} />
      )}

      <input
        ref={quickRefInputRef}
        type="file"
        multiple
        hidden
        onChange={(e) => {
          const picked = Array.from(e.target.files ?? []);
          if (picked.length > 0) handleComposerFiles(picked);
          e.target.value = "";
        }}
      />
      {showComposer && (
        <Composer
          hasModel={!!prod.selected && !!bytes}
          prompt={quickPrompt}
          onPrompt={setQuickPrompt}
          inputRef={quickPromptInputRef}
          refImage={quickRefImage}
          onPickImage={() => quickRefInputRef.current?.click()}
          onClearImage={() => setQuickRefImage(null)}
          onFiles={handleComposerFiles}
          attachments={modelAttachments.attachments}
          uploadingFiles={modelAttachments.uploading}
          onRemoveAttachment={modelAttachments.remove}
          onClearAttachments={modelAttachments.clear}
          busy={quickCreating || vpRefining}
          submitLabel={
            vpRefining
              ? t("执行中…")
              : quickCreating
                ? t("启动中…")
                : viewportSnips.length > 0
                  ? t("按图修改")
                  : viewportSelectedParts.length > 0
                    ? t("修改选中组件")
                    : submitSingle
                      ? t("开始建模")
                      : t("交给 Agent")
          }
          submitTitle={submitSingle ? t("从参考图启动建模工作流，并行制作高模，装配复核后派生游戏资产") : undefined}
          onSubmit={() => void handleQuickCapsuleSubmit()}
          onOpenJobs={activeMasterJob ? () => setLeftDrawer("jobs") : undefined}
          canSnip={!!bytes}
          onSnip={() => setTriggerSnipSeq((s) => s + 1)}
          pickMode={clickPickMode}
          onPickMode={() => setClickPickMode((v) => !v)}
          snips={bytes ? viewportSnips : []}
          onRemoveSnip={(id) => setViewportSnips((prev) => prev.filter((x) => x.id !== id))}
          onClearSnips={() => setViewportSnips([])}
          onZoomSnip={setSnipLightboxUrl}
          pickedParts={bytes && hasSnipOrPartSelection ? viewportSelectedParts : []}
          partLabel={friendlyPartLabel}
          onRemovePart={(pid) => {
            const next = viewportSelectedParts.filter((x) => x !== pid);
            if (lastPartAnchorRef.current === pid) {
              lastPartAnchorRef.current = next[next.length - 1] ?? null;
            }
            applyPartSelection(next, true);
          }}
          onClearParts={() => {
            lastPartAnchorRef.current = null;
            applyPartSelection([], true);
          }}
          top={surface.top}
          topState={surface.topState}
          liveTurn={effectiveLiveTurn}
          turnOpen={turnOpen}
          onToggleTurn={() => setTurnOpen((v) => !v)}
          onCancelTurn={() => {
            if (usingMasterJobTurn && activeMasterJob) {
              void apiJson(`/production/agent-model/jobs/${encodeURIComponent(activeMasterJob.id)}/cancel`, { method: "POST" })
                .then(() => window.dispatchEvent(new Event("studio-agent-model-updated")))
                .catch((err) => prod.setError(messageOf(err)));
              return;
            }
            void handleCancelLiveTurn();
          }}
          onRetryTurn={() => {
            if (usingMasterJobTurn && activeMasterJob) {
              void handleRetryMasterJob(activeMasterJob.id);
              return;
            }
            void handleRetryLiveTurn();
          }}
          onDismissTurn={() => {
            if (usingMasterJobTurn && activeMasterJob) {
              setDismissedMasterJobId(activeMasterJob.id);
              return;
            }
            setLiveTurn(null);
          }}
        />
      )}

      {showInsp && (
        <ModelInspector
          sections={sections}
          strip={inspStrip}
          onExpand={(id) => {
            sections.set(id, false);
            setInspForced(true);
            setLeftDrawer(null);
          }}
          info={previewInfo}
          bytes={previewBytes}
          hasModel={!!prod.selected && !!bytes}
          shortName={shortPart}
          hiddenParts={hiddenParts}
          onToggleHidden={(name) => setHiddenParts((prev) => (prev.includes(name) ? prev.filter((x) => x !== name) : [...prev, name]))}
          onShowAll={() => setHiddenParts([])}
          selectedParts={viewportSelectedParts}
          onSelectPart={selectPart}
          tryout={tryout}
          tryOn={tryOn}
          delivery={{
            fileName: selectedAssetName,
            onError: (e) => prod.setError(messageOf(e)),
            onDerive: showingParent ? undefined : async (maxTriangles) => {
              if (!prod.selected || startingWorkflow.current) return;
              startingWorkflow.current = true;
              try {
                const targets = engines.filter(target => target !== "blender");
                await surface.wf.start({
                  inputKind: "model",
                  sourceAssetId: prod.selected,
                  deriveFromMaster: true,
                  name: selectedAssetName.replace(/\.glb$/i, ""),
                  prompt: "", imageBase64: null,
                  platform: gameSpec.platform,
                  budget: { category: gameSpec.category, maxTriangles, source: "user" },
                  engines: targets.length ? targets : ["generic"],
                }, t("从高模母版派生游戏资产"));
              } finally {
                startingWorkflow.current = false;
              }
            },
            category: gameSpec.category,
            setCategory: (c) => {
              if (c !== gameSpec.category) switchTarget(gameSpec.platform, c);
            },
            platform: gameSpec.platform,
            setPlatform: (p) => {
              if (p === gameSpec.platform) return;
              setBudgetPlatform(p);
              switchTarget(p, gameSpec.category);
            },
            lodLevels: gameSpec.lodLevels,
            customMaxTriangles: gameSpec.maxTriangles,
            onChangeMaxTriangles: (maxTriangles) => editSpec({ maxTriangles }),
            onEstimateBudget: showingParent ? undefined : () => void handleEstimateInspectorBudget(),
            estimatingBudget,
            engines,
            toggleEngine,
            projectPaths,
            pickProject: (target) => void pickProject(target),
            publishing,
            onDecimateToBudget: showingParent ? undefined : handleDecimateToBudget,
            decimating: prod.busy,
          }}
          inspect={{ report: showingParent ? null : inspectReport, busy: inspecting || !prod.selected, run: () => void handleInspect() }}
          versions={{
            revisions,
            history: currentModelHistory,
            selected: prod.selected,
            onSelect: (id) => prod.setSelected(id),
            parentName: parent ? parent.name : undefined,
            compareParent,
            showingParent,
            onCompare: () => setCompareParent((value) => !value),
          }}
          onExport={() => {
            if (!guardPreviewModelExport()) return;
            if (!prod.selected) return;
            // The saved copy carries the licence mark; the bytes in the viewport are the stored file as it is.
            apiBytes("/assets/" + encodeURIComponent(prod.selected) + "/file?export=1")
              .then((buf) => downloadGlb(buf, selectedAssetName))
              .catch((err) => prod.setError(messageOf(err)));
          }}
          onDeliver={() => {
            if (!guardPreviewModelExport()) return;
            void handleDeliver();
          }}
        />
      )}

      <StatusSlot slot="selection">
        {activePart && (
          <span className="ms-status-sel">
            {(() => {
              const joint = tryout.jointOf(activePart);
              if (!joint) return t("已选 {name}", { name: shortPart(activePart) });
              const { number, unit } = jointReadout(joint, tryout.valueOf(joint));
              return <>{t("已选 {name}", { name: tryout.short(joint.name) })} · {jointKindLabel[joint.type]} · <span className="num">{number}{unit === "cm" ? " cm" : unit}</span></>;
            })()}
          </span>
        )}
        {publishing && <span className="ms-status-sel">{t("正在导入 {engine}…", { engine: ENGINE_LABELS[publishing as PublishTarget] ?? publishing })}</span>}
      </StatusSlot>
      <StatusSlot slot="counts">
        <span className="ms-status-count"><Library className="i" />{t("模型库")} · {t("{n} 项", { n: collapsedLibraryAssets.length })}</span>
      </StatusSlot>

    </div>
      {pendingBudgetConfirm && (
        <BudgetConfirmDialog
          summary={pendingBudgetConfirm.summary}
          prompt={pendingBudgetConfirm.instruction}
          imageBase64={quickRefImage?.dataUrl ?? null}
          assetId={prod.selected || null}
          category={budgetCategory}
          onCategory={setBudgetCategory}
          platform={budgetPlatform}
          onPlatform={setBudgetPlatform}
          onCancel={() => setPendingBudgetConfirm(null)}
          onConfirm={(budget) => {
            const action = pendingBudgetConfirm;
            setPendingBudgetConfirm(null);
            editSpec(budget);
            void handleAgentInstruct(action.instruction, budget);
          }}
          onConfirmUnlimited={() => {
            const action = pendingBudgetConfirm;
            setPendingBudgetConfirm(null);
            editSpec({ maxTriangles: null });
            void handleAgentInstruct(action.instruction, null);
          }}
        />
      )}

      {snipLightboxUrl && <SnipLightbox url={snipLightboxUrl} onClose={() => setSnipLightboxUrl(null)} />}
    </div>
  );
}
