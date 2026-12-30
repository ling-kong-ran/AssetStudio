import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal, flushSync } from "react-dom";
import {
  AlertTriangle, Box, Focus, Grid3x3, ImagePlus, Import, Layers, Library, RotateCcw, Sparkles, Upload, X,
} from "lucide-react";
import AssetLibraryPanel from "./AssetLibraryPanel";
import { readGameSpec, type GameSpec, type BudgetCategory } from "./ModelDelivery";
import Master3DStudioPanel, { ACTIVE_STAGES, type AgentModelJob } from "./Master3DStudioPanel";
import ConceptReview from "./ConceptReview";
import ModelViewer, { MODEL_VIEWER_FOCAL_MM, type ModelInfo, type ViewerJointApi, type ViewportVisualSnip } from "./ModelViewer";
import TryMotionDock, { jointReadout, shortNames, useJointTryout } from "./JointTryout";
import ModelPresets from "./ModelPresets";
import { openPlansDialog, presetErrorText, presetName, promptAccountLogin, unlockPreset, type PresetEntry } from "./presets";
import { formatNumber, tcName, tRich, useT } from "./i18n";
import { useDeliveryPrefs } from "./model/deliveryPrefs";
import { useUnityDestination } from "./model/UnityDestination";
import { useDeliveredVersions } from "./model/deliveredVersions";
import { projectDraftKey } from "./projects";
import {
  apiBytes,
  apiJson,
  chooseProject,
  downloadGlb,
  errorCode,
  fetchAssetHistory,
  fetchDeliveries,
  publishAsset,
  type AssetRevision,
  type PublishReceipt,
  type PublishTarget,
} from "./coreApi";
import { collapseAssetLineages, jsonPost, messageOf, useProduction, type ProductionAsset } from "./useProduction";
import { jointKindLabel } from "./modelJoints";
import type { InspectionMode } from "./modelInspection";
import Rail, { useRailCollapsed, type RailEntry } from "./shell/Rail";
import { PlateHead, useSections } from "./shell/Plate";
import { StatusSlot } from "./shell/StatusLine";
import ImportDrawer, { MODEL_IMPORT_ACCEPT, useModelImport } from "./model/ImportDrawer";
import PartsDrawerBody from "./model/PartsDrawer";
import { ENGINE_LABELS } from "./model/EngineDelivery";
import ModelInspector, { type InspectReport } from "./model/ModelInspector";
import { useAutoRig } from "./model/AutoRig";
import Composer from "./model/Composer";
import MaterialButton from "./materials/MaterialButton";
import { isRasterImageFile, readDataUrl, toAttachmentPayloads } from "./agentAttachments";
import { parseAgentLogEvents, type AgentLiveTurn, type AgentTurnEvent } from "./agentTurn";
import ModelStage from "./model/ModelStage";
import type { TouchUpTarget } from "./workflow/touchup/api";
import type { Tool as TouchUpTool } from "./workflow/touchup/viewer";

import ConceptDraftList from "./model/ConceptDraftCard";
import { SnipLightbox } from "./model/ModelDialogs";
import { useBoxDraft } from "./workflow/useBoxDraft";
import { useWorkflowSurface } from "./workflow/useWorkflowSurface";
import { isActiveStatus } from "./workflow/useWorkflow";
import { workflowApi } from "./workflow/api";
import { chosenWorkflow, workflowWithoutForm } from "./workflow/definitions";
import { useMark } from "./workflow/Marks";
import { runNotice } from "./WorkshopComposer";
import "./model/model.css";

const monoNum = (text: string) => <span className="num">{text}</span>;

type LeftDrawerTab = "jobs" | "library" | "import";

const STAGE_MIN_W = 480;
const DRAWER_W = 296;
const INSP_W = 300;
const GUTTER = 6;
const DOCK_KEY = "asset-studio.model.dock-collapsed";

const TouchUpStage = lazy(() => import("./workflow/touchup/TouchUpStage"));

export default function ModelStudio({
  onSendToScene,
  onOpenEnv,
  openPresetsSeq,
}: {
  onSendToScene?: (assetId: string, name: string) => void;
  onOpenEnv?: () => void;
  openPresetsSeq?: number;
} = {}) {
  const prod = useProduction("model", (id) => mark.set(id));
  const mark = useMark(projectDraftKey("asset-studio.mark.model_3d"), prod.selected);
  const imp = useModelImport(prod, mark.set);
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
  const unityDestination = useUnityDestination();
  const [publishing, setPublishing] = useState<string>("");
  const [receipt, setReceipt] = useState<PublishReceipt | null>(null);
  const { engines, toggleEngine, engineFolders, setEngineFolder, platform: projectPlatform } = useDeliveryPrefs();
  const deliveredVersions = useDeliveredVersions(
    prod.selected ? { id: prod.selected, ask: (target, folder) => fetchDeliveries(prod.selected, target, folder) } : null, engines, engineFolders);
  const t = useT();
  const [leftDrawer, setLeftDrawer] = useState<LeftDrawerTab | null>(null);
  const [clickPickMode, setClickPickMode] = useState(false);
  const [jointApi, setJointApi] = useState<ViewerJointApi | null>(null);
  const [quickPrompt, setQuickPrompt] = useState("");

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
  const sections = useSections("model", { "delivery-dirs": true, autorig: true });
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

  const [quickCreating, setQuickCreating] = useState(false);
  const [agentCaps, setAgentCaps] = useState<{
    available: boolean;
    activeCli?: string | null;
    activeCliLabel?: string | null;
  } | null>(null);
  const startingWorkflow = useRef(false);
  const quickRefInputRef = useRef<HTMLInputElement | null>(null);
  const quickPromptInputRef = useRef<HTMLInputElement | null>(null);
  const quickImport = useRef<HTMLInputElement>(null);
  const [modelPlaying, setModelPlaying] = useState(true);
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
  const [turnOpen, setTurnOpen] = useState(true);
  // Darkroom stage state
  const [inspection, setInspection] = useState<InspectionMode>("standard");
  const [hiddenParts, setHiddenParts] = useState<string[]>([]);
  const [viewRequest, setViewRequest] = useState<{ kind: "reset" | "focus"; part?: string | null; seq: number } | null>(null);
  const [showGrid, setShowGrid] = useState(true);
  const budgetCategory: BudgetCategory = "medium_prop";
  const [chosenPlatform, setBudgetPlatform] = useState<"pc" | "mobile" | null>(null);
  const budgetPlatform = chosenPlatform ?? projectPlatform ?? "pc";
  const [deliveryDraft, setDeliveryDraft] = useState<{
    asset: string | null;
    spec: GameSpec;
    variants: Record<string, GameSpec>;
  } | null>(null);
  const estimateRequest = useRef<AbortController | null>(null);
  const [estimatingBudget, setEstimatingBudget] = useState(false);

  useEffect(() => {
    let alive = true;
    const loadCaps = () => {
      void apiJson<{
        available: boolean;
        activeCli?: string | null;
        activeCliLabel?: string | null;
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

  // Collapse explicit parent->child revision lineage so the Model Library shows the latest version
  // of each lineage while every version stays switchable in the right-hand Inspector panel.
  const { collapsedLibraryAssets, modelHistoryById, selectedCanonicalId } = useMemo(() => {
    const roundOf = (a: ProductionAsset): number => {
      if (typeof a.round === "number") return a.round;
      if (a.operation && typeof a.operation === "object" && typeof (a.operation as Record<string, unknown>).round === "number") {
        return Number((a.operation as Record<string, unknown>).round);
      }
      return 0;
    };

    const isNonModelGlb = (a: ProductionAsset): boolean => {
      const cat = String(a.category || "").toLowerCase();
      const src = String(a.source || "").toLowerCase();
      const opKind =
        a.operation && typeof a.operation === "object"
          ? String((a.operation as Record<string, unknown>).kind || "").toLowerCase()
          : "";
      if (cat === "motion_clip") return true;
      if (src === "vfx" || opKind === "vfx_bake") return true;
      return false;
    };

    const models = prod.assets.filter((a) => !isNonModelGlb(a));
    const { heads, historyById, selectedCanonicalId } = collapseAssetLineages(models, prod.selected, {
      tieBreak: (a, b) => roundOf(b) - roundOf(a),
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
  const materialRoot = useMemo(() => {
    const versions = new Map(currentModelHistory.map(a => [a.id, a]));
    const seen = new Set<string>();
    let child = versions.get(prod.selected);
    while (child?.source === "pbr_variant") {
      if (!child.parentAssetId || seen.has(child.id)) return;
      seen.add(child.id);
      child = versions.get(child.parentAssetId);
    }
    return seen.size ? child : undefined;
  }, [currentModelHistory, prod.selected]);
  const [comparisonSource, setComparisonSource] = useState<{ asset: string; revision: string; run: string; workflow: string }>();
  const rootId = materialRoot?.id;
  const rootRevision = materialRoot?.revisionId;
  useEffect(() => {
    let live = true;
    setComparisonSource(undefined);
    if (!rootId || !rootRevision) return;
    // References to an imported copy may have blank operations. Read the origin's
    // own recorded revision and never pick a run by title or by recency.
    void fetchAssetHistory(rootId).then(async ({ revisions }) => {
      const op = revisions.find(row => row.id === rootRevision && row.asset === rootId)?.operation;
      if (!live || !op || typeof op !== "object" || op.kind !== "highpoly_master"
          || !op.masterOnly || typeof op.runId !== "string") return;
      const source = await workflowApi.run(op.runId);
      if (live && source.status === "completed" && source.assetId === rootId && source.digest?.masterReview) {
        setComparisonSource({ asset: rootId, revision: rootRevision, run: source.id, workflow: source.workflow });
      }
    }).catch(err => { if (live) prod.setError(messageOf(err)); });
    return () => { live = false; };
  }, [rootId, rootRevision]);

  // Clear viewport selection when switching to a different model family
  useEffect(() => {
    setViewportSelectedParts([]);
    setViewportSnips([]);
    setHiddenParts([]);
    setClickPickMode(false);
    lastPartAnchorRef.current = null;
  }, [prod.selected]);

  // The history of agent sessions asks for a model.
  useEffect(() => {
    const onShow = (e: Event) => {
      const id = (e as CustomEvent<{ assetId: string }>).detail.assetId;
      mark.set(id);
      prod.setSelected(id);
      void prod.refresh(id);
    };
    window.addEventListener("studio-show-model", onShow);
    return () => window.removeEventListener("studio-show-model", onShow);
  }, [prod.refresh, prod.setSelected, mark.set]);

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
    prod.setError("");
    modelAttachments.setPicture(readDataUrl(file).then((dataUrl) => ({ name: file.name || "参考图.png" /* i18n-ignore: file name */, dataUrl })));
  }

  function handleComposerFiles(files: File[]) {
    if (!files.length) return;
    // The first picture beside a marked model, with nothing picked on it, is most likely of another one. The line over the
    // box says so, and one click there makes it a reference for the marked one.
    const picturesBefore = Boolean(quickRefImage) || modelAttachments.attachments.some((a) => a.kind === "image");
    // Taken off before the files are added: they belong to what the box is about then.
    if (mark.on && !hasPicks && !surface.answering?.on && !picturesBefore && files.some(isRasterImageFile)) flushSync(() => mark.set(null));
    const single = files.length === 1 && !quickRefImage && modelAttachments.attachments.length === 0 && isRasterImageFile(files[0]);
    if (single) handleQuickRefFile(files[0]);
    else void modelAttachments.addFiles(files);
  }

  async function handleQuickCapsuleSubmit() {
    const txt = quickPrompt.trim();
    const answering = surface.answering?.on ? surface.answering : null;
    // Several models can be worked on at once: the new run is shown here, the others go on and stay in the task list.
    if (!answering && agentCaps && !agentCaps.available) {
      prod.setError(t("请先安装或配置本地 Agent 命令行。"));
      return;
    }
    if (startingWorkflow.current) return;
    startingWorkflow.current = true;
    setQuickCreating(true);
    try {
      await (answering ? answering.send(txt) : mark.on ? startModelEdit(txt) : startWorkflowModel(txt));
    } finally {
      startingWorkflow.current = false;
      setQuickCreating(false);
    }
  }

  async function handleEstimateInspectorBudget() {
    if (!prod.selected || estimatingBudget || showingParent) return;
    const request = new AbortController();
    estimateRequest.current = request;
    setEstimatingBudget(true);
    prod.setError("");
    try {
      const res = await apiJson<{ ok: boolean; source: string }>("/production/model/triangle-budget", {
        signal: request.signal, ...jsonPost({
          assetId: prod.selected, platform: gameSpec.platform, category: gameSpec.category,
        }),
      });
      if (request.signal.aborted) return;
      const spec = readGameSpec(res);
      if (!spec || !res.ok || res.source !== "geometry" || spec.category !== gameSpec.category || spec.platform !== gameSpec.platform) {
        throw new Error(t("面数计算结果无效，请重新计算"));
      }
      saveSpec({ ...gameSpec, maxTriangles: spec.maxTriangles });
    } catch (err) {
      if (!request.signal.aborted) prod.setError(messageOf(err));
    } finally {
      if (estimateRequest.current === request) {
        estimateRequest.current = null;
        setEstimatingBudget(false);
      }
    }
  }

  function handleDecimateToBudget(count: number) {
    if (!prod.selected || prod.busy) return;
    void prod.start(
      t("按预算拓扑烘焙（≤ {count} 三角面）", { count: formatNumber(count) }),
      "/production/refine/" + encodeURIComponent(prod.selected),
      jsonPost({
        operation: "decimate",
        targetTriangles: count,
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
      mark.set(assetId);
      prod.setSelected(assetId);
      void prod.refresh(assetId);
    },
    [prod.setSelected, prod.refresh, mark.set],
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
      .catch((err) => {
        if (alive) {
          setRevisions([]);
          prod.setError(messageOf(err));
        }
      });
    return () => {
      alive = false;
    };
  }, [prod.selected]);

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

  /** Export: import the selected model into every chosen engine, one after another. One that fails does not stop the others. */
  async function handleDeliver() {
    const asset = prod.selected;
    if (!asset) return;
    prod.setError("");
    const done: string[] = [];
    const failed: Array<{ engine: string; error: unknown }> = [];
    try {
      for (const target of engines) {
        const engine = ENGINE_LABELS[target];
        setPublishing(target);
        try {
          const choice = target === "unity" ? await unityDestination.choose(engineFolders.unity ?? undefined) : "folder";
          if (!choice) continue;
          const live = choice === "folder" ? null : choice;
          const folder = live?.projectPath ?? engineFolders[target] ?? null;
          const replaces = live && folder !== engineFolders[target] ? null : await deliveredVersions.resolve(target);
          const res = await publishAsset(asset, target, folder, !live, replaces, live?.session);
          setReceipt(res);
          if (res.updated) done.push(t("已更新 {engine} 中的模型，工程里的引用保持不变：{path}", { engine, path: res.path }));
          else done.push(res.mode === "ue5_bundle" ? t("没有选 Unreal 工程，只导出了 UE5 交换包，要在工程里运行其中的 import_to_ue5.py 导入：{path}", { path: res.path })
            : res.engineLaunched ? t("已导出并自动打开 {engine}：{path}", { engine, path: res.path })
              : t("已导入 {engine}：{path}", { engine, path: res.path }));
          if (res.missingParts?.length) {
            const names = res.missingParts.join(", ");
            // Unreal keeps every part as an asset of its own, so the old one is still there.
            done.push(target === "unreal" ? t("新版本没有这些部件或动画，工程里的旧版保持原样：{names}", { names })
              : t("新版本没有这些部件或动画，工程里对它们的修改不再生效：{names}", { names }));
          }
          if (res.playScene && !res.reused) done.push(t("打开 {scene} 就能用键盘控制这个角色", { scene: res.playScene }));
          if (res.unplacedClips?.length) {
            done.push(t("你改过工程里的状态机，这些动作没有自动接进去，请手动添加：{names}", { names: res.unplacedClips.join(", ") }));
          }
          if (res.withoutStateMachine) done.push(t("{engine} 收到了全部动作，但还不会自动生成状态机", { engine }));
          if (res.keptAssets?.length) {
            done.push(t("这些你在工程里改过，保留了你的版本：{names}", { names: res.keptAssets.join(", ") }));
          }
          if (res.retiredFiles?.length) {
            done.push(t("新版本不再用这些材质和贴图，仍留在工程里：{names}", { names: res.retiredFiles.join(", ") }));
          }
          done.push(...(res.notes ?? []));
          if (live) {
            try {
              if (await unityDestination.offer(asset, live)) done.push(t("已放入当前场景"));
            } catch (error) {
              failed.push({ engine: t("放入当前场景"), error });
            }
          }
        } catch (error) {
          failed.push({ engine, error });
        }
      }
    } finally {
      setPublishing("");
      deliveredVersions.reload();
    }
    if (!failed.length && !done.length) return;
    if (!failed.length) prod.setNotice(done.join("\n"));
    else {
      // One message box: it also has to say which engines did get the model.
      prod.setError([
        ...failed.map((f) => f.engine + " · " + messageOf(f.error)),
        ...done,
      ].join("\n"));
      if (!done.length && failed.some((f) => errorCode(f.error) === "EDITOR_NOT_FOUND")) onOpenEnv?.();
    }
  }

  async function pickProject(target: PublishTarget) {
    try {
      const dir = await chooseProject(target);
      if (dir) setEngineFolder(target, dir);
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  const toggleLeftDrawer = (tab: LeftDrawerTab) => {
    setLeftDrawer((cur) => (cur === tab ? null : tab));
    setInspForced(false);
  };

  const selectedAssetName = useMemo(() => {
    const raw = prod.assets.find((a) => a.id === prod.selected)?.name ?? "";
    return raw.replace(/\.glb$/i, "").replace(/\s*·\s*R\d+$/i, "");
  }, [prod.assets, prod.selected]);

  const tryout = useJointTryout(showingParent ? null : prod.selected, jointApi, prod.setError);
  const autoRig = useAutoRig(showingParent ? null : prod.selected, prod.start, prod.setError);
  const partNames = previewInfo?.parts ?? [];
  const shortPart = useMemo(() => shortNames(partNames), [partNames]);
  const selectedJoint = tryout.selected;
  const activePart = selectedJoint?.name ?? (viewportSelectedParts.length > 0 ? viewportSelectedParts[viewportSelectedParts.length - 1] : null);
  const applyPartSelection = useCallback((next: string[], syncPickMode: boolean) => {
    setViewportSelectedParts(next);
    if (next.length > 0) mark.set(prod.selected);
    if (syncPickMode) {
      setClickPickMode(next.length > 0);
    }
    if (next.length === 1 && tryout.jointOf(next[0])) {
      tryout.select(next[0]);
    } else {
      tryout.select(null);
    }
  }, [tryout, mark.set, prod.selected]);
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

  const hasPicks = viewportSnips.length > 0 || viewportSelectedParts.length > 0;

  /** An answer that could not be used brings its circled places back. */
  const clearedSnips = useRef<ViewportVisualSnip[]>([]);
  function clearViewportPicks() {
    clearedSnips.current = viewportSnips;
    setViewportSnips([]);
    applyPartSelection([], true);
    lastPartAnchorRef.current = null;
  }

  const [touchUp, setTouchUp] = useState<{ target: TouchUpTarget; tool: TouchUpTool; part: string | null } | null>(null);
  const materialReview = comparisonSource && comparisonSource.asset === rootId && comparisonSource.revision === rootRevision
    && !showingParent && !previewPreset && prod.selected ? {
      workflow: comparisonSource.workflow, title: t("版本对照") + " · " + selectedAssetName,
      input: { reviewRunId: comparisonSource.run, sourceAssetId: prod.selected, cli: agentCaps?.activeCli || undefined },
    } : undefined;
  const revisionOp = (showingParent ? parent : revision)?.operation;
  const approval = typeof revisionOp === "object" && revisionOp?.userApproval;
  const approvedRun = typeof revisionOp === "object" && typeof revisionOp?.runId === "string"
    && approval && typeof approval === "object" && "modelSha256" in approval && "interruptId" in approval
    && revisionOp.masterId === "glb-" + approval.modelSha256 ? revisionOp.runId : undefined;
  const surface = useWorkflowSurface({
    approvedRun,
    onTouchUp: (r) => setTouchUp({ target: r.runId ? { kind: "run", runId: r.runId, assetId: r.assetId } : { kind: "asset", assetId: r.assetId }, tool: r.tool ?? "part", part: r.part ?? null }),
    domain: "model_3d",
    marked: mark.on,
    parts: viewportSelectedParts,
    snips: viewportSnips.map((s) => s.imageDataUrl),
    note: quickPrompt,
    onNote: setQuickPrompt,
    partLabel: friendlyPartLabel,
    viewedAsset: showingParent || previewPreset ? null : prod.selected,
    materialReview,
    onAsset: (id) => {
      setShowPresets(false);
      setCompareParent(false);
      prod.previewWorkflowAsset(id);
    },
    onDoubt: (d) => {
      const part = d.componentId;
      if (!part) return;
      if (partNames.includes(part)) applyPartSelection([part], true);
      setViewRequest((r) => ({ kind: "focus", part, seq: (r?.seq ?? 0) + 1 }));
    },
    onClearPicks: clearViewportPicks,
    onAnswered: (note, key) => modelAttachments.answered(note, key),
    onReturned: ({ note = "", selectedParts = [], viewportSnips: pictures = [] }) => {
      setQuickPrompt((now) => (now.trim() ? now : note));
      if (hasPicks) return;
      setViewportSnips(clearedSnips.current.filter((s) => pictures.includes(s.imageDataUrl)));
      const parts = selectedParts.filter((name) => partNames.includes(name));
      if (parts.length > 0) applyPartSelection(parts, true);
    },
    onFinished: (done) => {
      if (done.digest?.visualReview) {
        prod.setNotice(t("版本对照") + " · " + t("已完成"));
        return;
      }
      if (done.assetId) mark.set(done.assetId);
      window.dispatchEvent(new CustomEvent("studio-assets-changed"));
      prod.setNotice(runNotice(done, t("模型已完成")));
    },
  });
  const modelAttachments = useBoxDraft({ domain: "model_3d", wf: surface.wf, marked: mark.id, prompt: quickPrompt, onPrompt: setQuickPrompt, onError: prod.setError });
  const quickRefImage = modelAttachments.picture;
  // The active run may be unrelated to the asset selected in the library.
  // Keep the selected platform and any measured result across workflow polls.
  const run = surface.wf.run;
  const archivedRun = run?.nodes.find((node) => node.id === "arc" && node.status === "done") ? run.id : null;
  useEffect(() => {
    if (archivedRun) window.dispatchEvent(new CustomEvent("studio-assets-changed"));
  }, [archivedRun]);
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

  /** A new model from pictures or text. */
  async function startWorkflowModel(txt: string) {
    const image = quickRefImage?.dataUrl ?? null, files = toAttachmentPayloads(modelAttachments.attachments);
    const targets = engines.filter(target => ["godot", "unity", "unreal"].includes(target));
    let workflow: string | null;
    try {
      workflow = await chosenWorkflow("model_3d");
    } catch (err) {
      prod.setError(messageOf(err));
      return;
    }
    if (workflow === null) return; // its start form has opened meanwhile, with the price
    const started = await surface.wf.start(workflow, {
      engines: targets.length ? targets : ["generic"],
      ...(targets.length === 1 && engineFolders[targets[0]] ? { projectPath: engineFolders[targets[0]] } : {}),
      prompt: txt,
      cli: agentCaps?.activeCli || undefined,
      imageBase64: image,
      attachments: files,
      platform: budgetPlatform,
    }, txt || quickRefImage?.name || files[0]?.name);
    if (started) modelAttachments.sent(txt, files, quickRefImage);
  }

  /** Change the selected model, at the picked parts and circled places if there are any. */
  async function startModelEdit(txt: string) {
    const files = toAttachmentPayloads(modelAttachments.attachments);
    let workflow: string | null;
    try {
      workflow = await chosenWorkflow("model_3d");
    } catch (err) {
      prod.setError(messageOf(err));
      return;
    }
    if (workflow === null) return; // its start form has opened meanwhile, with the price
    const started = await surface.wf.start(workflow, {
      prompt: txt,
      cli: agentCaps?.activeCli || undefined,
      context: { assetId: prod.selected },
      parts: viewportSelectedParts,
      snips: viewportSnips.map((s) => ({ label: s.label, image: s.imageDataUrl })),
      imageBase64: quickRefImage?.dataUrl ?? null,
      attachments: files,
      jobId: activeMasterJob?.id ?? null,
    }, txt || t("按视口红圈标注修改模型"));
    if (started) {
      modelAttachments.sent(txt, files, quickRefImage);
      clearViewportPicks();
    }
  }

  function handlePreviewModelPreset(p: PresetEntry) {
    setShowPresets(false);
    prod.setSelected("");
    setPreviewPreset({ ...p }); // A second click on the same preset also starts a new download.
    setInspectReport(null);
    setReceipt(null);
    setModelInfo(null);
    setBytes(null);
  }

  useEffect(() => {
    if (prod.selected || !previewPreset) return;
    const request = new AbortController();
    void apiBytes("/production/models/presets/" + encodeURIComponent(previewPreset.id) + "/preview", { signal: request.signal })
      .then((buf) => { if (!request.signal.aborted) setBytes(buf); })
      .catch((err) => { if (!request.signal.aborted) setErrorRef.current(presetErrorText(err)); });
    return () => request.abort();
  }, [prod.selected, previewPreset]);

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
    onSendToScene(prod.selected!, asset?.name || t("3D 模型"));
  } : undefined;

  // ---------- grid tracks ----------
  const showDock = tryout.moving.length > 0;
  const showComposer = true;
  const showInsp = true;
  const dockCollapsed = dockPref || (showDock && shellSize.h - (36 + Math.min(4, tryout.moving.length) * 38 + 6) - 44 - 3 * GUTTER - 40 < 360);
  const columns = [`${railW}px`, leftDrawer ? `${drawerW}px` : null, "minmax(0, 1fr)", showInsp ? (inspStrip ? "44px" : `${INSP_W}px`) : null].filter(Boolean);
  const rowNames = ["stage", ...(showDock ? ["dock"] : []), ...(showComposer ? ["composer"] : [])];
  const areas = rowNames.map((row) => `"rail ${leftDrawer ? "drawer " : ""}${row}${showInsp ? " insp" : ""}"`).join(" ");
  const rows = ["minmax(0, 1fr)", ...rowNames.slice(1).map(() => "auto")].join(" ");

  const masterJobRunning = !!activeMasterJob && ACTIVE_STAGES.has(activeMasterJob.stage);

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
    const hasLog = activeMasterJob.hasLog;
    const fetchLog = async () => {
      if (!hasLog) {
        setMasterJobEvents([]);
        return;
      }
      try {
        const res = await apiJson<{ content?: string; exists?: boolean }>(
          `/production/agent-model/jobs/${encodeURIComponent(jobId)}/log?tail=220`,
        );
        if (!alive) return;
        const parsed = res.exists && res.content ? parseAgentLogEvents(res.content) : [];
        setMasterJobEvents(parsed);
      } catch (err) {
        if (alive) {
          setMasterJobEvents((prev) => [
            ...prev.filter((e) => e.seq !== -1),
            { seq: -1, kind: "error", text: messageOf(err), ts: Date.now() / 1000 },
          ]);
        }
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
  }, [activeMasterJob?.id, activeMasterJob?.stage, activeMasterJob?.hasLog, masterJobRunning, masterJobWasRunningId, dismissedMasterJobId]);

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
      prompt: activeMasterJob.name,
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

  const railItems: RailEntry[] = [
    { id: "library", icon: <Library className="i" />, label: t("模型库"), tip: t("3D 模型库（带预览图：我的作品与内置资产库）"), active: leftDrawer === "library", drawer: true, onClick: () => toggleLeftDrawer("library") },
    { id: "import", icon: <Import className="i" />, label: t("导入"), tip: t("导入本地 3D 模型（GLB / FBX / OBJ / USDZ / BLEND 等）"), active: leftDrawer === "import", drawer: true, onClick: () => toggleLeftDrawer("import") },
    ...(activeMasterJob || hasConceptJobs || leftDrawer === "jobs"
      ? [{ id: "jobs", icon: <Layers className="i" />, label: t("任务"), tip: t("查看 Agent 建模进度与运行日志"), active: leftDrawer === "jobs", dot: masterJobRunning && leftDrawer !== "jobs", separated: true, drawer: true, onClick: () => toggleLeftDrawer("jobs") }]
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

  // A model a run shows is not in the library before the run is through.
  const itemName = tcName(selectedAssetName) || (prod.selected && (run?.assetId === prod.selected || run?.interrupts.some((i) => i.assetId === prod.selected))
    ? [t("工作流"), t("预览")].join(" · ") : "");
  const title = previewPreset ? presetName(previewPreset) : itemName || t("未选择模型");

  return (
    <div className="dr ms-scope">
    {unityDestination.dialog}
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
                onSendToScene={
                  onSendToScene
                    ? (assetId, name) => {
                        const matched = prod.assets.find((a) => a.id === assetId);
                        onSendToScene(assetId, matched?.name || name || t("3D 模型"));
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
                mark.set(id);
                prod.setSelected(id);
              }}
              onRefresh={prod.refresh}
              onError={prod.setError}
              onNotice={prod.setNotice}
              onClose={() => setLeftDrawer(null)}
              allowedCategories={["rigged_char", "character_anim", "weapon_prop", "scene_prop", "draft", "uncategorized"]}
            />
          </div>
        )}
        {leftDrawer === "import" && (
          <div className="ms-drawer-pane"><ImportDrawer imp={imp} onClose={() => setLeftDrawer(null)} /></div>
        )}
      </section>

      <ModelStage
        title={title}
        materials={viewedAsset && previewBytes && !previewPreset && <MaterialButton model={{
          id: viewedAsset, name: selectedAssetName, bytes: previewBytes, select: handleMasterSelectAsset,
        }} />}
        meta={stageMeta}
        progress={prod.progress}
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
              framingGroup={prod.selected}
              playing={modelPlaying}
              partSelectEnabled={Boolean(bytes)}
              hidePartToolbar
              hideOverlayControls
              inspection={inspection}
              showGroundGrid={showGrid}
              hiddenParts={hiddenParts}
              viewRequest={viewRequest}
              clickPickEnabled={clickPickMode && !autoRig.overlay}
              rigJoints={autoRig.overlay}
              onRigJointSelect={autoRig.select}
              onRigJointMove={autoRig.move}
              selectedParts={viewportSelectedParts}
              onSelectParts={(next) => {
                lastPartAnchorRef.current = next[next.length - 1] ?? null;
                applyPartSelection(next, false);
              }}
              triggerSnipSeq={triggerSnipSeq}
              onCaptureSnip={(snip) => {
                mark.set(prod.selected);
                setViewportSnips((prev) => [...prev, snip]);
              }}
              onInfo={(info) => {
                if (showingParent) {
                  setParentInfo(info);
                } else {
                  setModelInfo(info);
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
                {prod.loaded && <ModelPresets onOpen={handleMasterSelectAsset} onPreview={handlePreviewModelPreset} onError={prod.setError}/>}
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
          prompt={quickPrompt}
          onPrompt={setQuickPrompt}
          onSent={modelAttachments.sent}
          inputRef={quickPromptInputRef}
          refImage={quickRefImage}
          onPickImage={() => quickRefInputRef.current?.click()}
          onClearImage={() => modelAttachments.setPicture(null)}
          onFiles={handleComposerFiles}
          attachments={modelAttachments.attachments}
          uploadingFiles={modelAttachments.uploading}
          onRemoveAttachment={modelAttachments.remove}
          onClearAttachments={modelAttachments.clear}
          busy={quickCreating}
          onSubmit={() => void handleQuickCapsuleSubmit()}
          mark={mark}
          item={prod.selected && itemName ? { id: prod.selected, label: itemName } : null}
          parts={bytes ? viewportSelectedParts.map((pid) => ({
            key: pid, label: friendlyPartLabel(pid), title: pid,
            onClear: () => {
              const next = viewportSelectedParts.filter((x) => x !== pid);
              if (lastPartAnchorRef.current === pid) lastPartAnchorRef.current = next[next.length - 1] ?? null;
              applyPartSelection(next, true);
            },
          })) : []}
          snips={bytes ? viewportSnips.map((snip) => ({
            key: snip.id, label: snip.label, src: snip.imageDataUrl,
            onOpen: () => setSnipLightboxUrl(snip.imageDataUrl),
            onClear: () => setViewportSnips((prev) => prev.filter((x) => x.id !== snip.id)),
          })) : []}
          onClearPicks={clearViewportPicks}
          answering={surface.answering}
          onOpenJobs={activeMasterJob ? () => setLeftDrawer("jobs") : undefined}
          canSnip={!!prod.selected && !!bytes}
          onSnip={() => setTriggerSnipSeq((s) => s + 1)}
          pickMode={clickPickMode}
          onPickMode={() => setClickPickMode((v) => !v)}
          top={surface.top}
          topState={surface.topState}
          liveTurn={masterJobLiveTurn}
          turnOpen={turnOpen}
          onToggleTurn={() => setTurnOpen((v) => !v)}
          onCancelTurn={() => {
            if (!activeMasterJob) return;
            void apiJson(`/production/agent-model/jobs/${encodeURIComponent(activeMasterJob.id)}/cancel`, { method: "POST" })
              .then(() => window.dispatchEvent(new Event("studio-agent-model-updated")))
              .catch((err) => prod.setError(messageOf(err)));
          }}
          onRetryTurn={() => { if (activeMasterJob) void handleRetryMasterJob(activeMasterJob.id); }}
          onDismissTurn={() => { if (activeMasterJob) setDismissedMasterJobId(activeMasterJob.id); }}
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
          autoRig={{ state: autoRig, busy: prod.busy }}
          delivery={{
            fileName: selectedAssetName,
            onError: (e) => prod.setError(messageOf(e)),
            onDerive: showingParent ? undefined : async () => {
              if (!prod.selected || startingWorkflow.current) return;
              startingWorkflow.current = true;
              try {
                const targets = engines.filter(target => target !== "blender");
                await surface.wf.start(await workflowWithoutForm("model_3d"), {
                  inputKind: "model",
                  sourceAssetId: prod.selected,
                  deriveFromMaster: true,
                  cli: agentCaps?.activeCli || undefined,
                  name: selectedAssetName.replace(/\.glb$/i, ""),
                  prompt: "", imageBase64: null,
                  platform: gameSpec.platform,
                  budget: { category: gameSpec.category,
                    ...(gameSpec.includeColliders !== undefined ? { includeColliders: gameSpec.includeColliders } : {}) },
                  engines: targets.length ? targets : ["generic"],
                }, t("从高模母版派生游戏资产"));
              } catch (err) {
                prod.setError(messageOf(err));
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
            includeColliders: gameSpec.includeColliders,
            measuredTriangles: gameSpec.maxTriangles,
            deliveredSpec: delivered,
            onEstimateBudget: showingParent ? undefined : () => void handleEstimateInspectorBudget(),
            estimatingBudget,
            engines,
            toggleEngine,
            engineFolders,
            pickProject: (target) => void pickProject(target),
            clearProject: (target) => setEngineFolder(target, null),
            deliveredVersions,
            publishing,
            onDecimateToBudget: showingParent ? undefined : handleDecimateToBudget,
            decimating: prod.busy,
          }}
          inspect={{ report: showingParent ? null : inspectReport, busy: inspecting || !prod.selected, run: () => void handleInspect() }}
          versions={{
            revisions,
            history: currentModelHistory,
            selected: prod.selected,
            review: materialReview && !isActiveStatus(run?.status) ? {
              busy: surface.wf.busy || surface.wf.loading,
              start: () => void surface.wf.start(materialReview.workflow, materialReview.input, materialReview.title),
            } : undefined,
            onSelect: (id) => { mark.set(id); prod.setSelected(id); },
            parentName: parent ? parent.name : undefined,
            compareParent,
            showingParent,
            onCompare: () => setCompareParent((value) => !value),
          }}
          onExport={async () => {
            if (!guardPreviewModelExport()) return;
            if (!prod.selected) return;
            // The saved copy carries the licence mark; the bytes in the viewport are the stored file as it is.
            const saved = await apiBytes("/assets/" + encodeURIComponent(prod.selected) + "/file?export=1");
            downloadGlb(saved, selectedAssetName);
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
      {snipLightboxUrl && <SnipLightbox url={snipLightboxUrl} onClose={() => setSnipLightboxUrl(null)} />}
    </div>
  );
}
