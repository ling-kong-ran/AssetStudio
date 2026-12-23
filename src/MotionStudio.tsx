import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Bone,
  Eye,
  Film,
  FileUp,
  LayoutGrid,
  Layers,
  Library,
  Link2,
  Plus,
  RotateCcw,
  Sparkles,
  Trash2,
  Users,
  Video,
  X,
} from "lucide-react";
import DopeSheet, { type ContactIntervalItem } from "./DopeSheet";
import ModelViewer, { type ModelInfo } from "./ModelViewer";
import MotionExportModal from "./MotionExportModal";
import { useWorkshopAgent, WorkshopComposer } from "./WorkshopAgent";
import WorkflowLayer from "./workflow/WorkflowLayer";
import { startStudioRun } from "./workflow/start";
import { chosenWorkflow } from "./workflow/definitions";
import type { GizmoTransformMode, MotionAnalysisTrajectories, PoseBoneOverride } from "./poseGizmo";
import {
  apiBytes,
  apiJson,
  batchDeleteAssets,
  deleteAsset,
  errorCode,
  errorPayload,
  fetchAssetHistory,
  type AssetRevision,
} from "./coreApi";
import { collapseAssetLineages, jsonPost, messageOf, useProduction, type ProductionAsset } from "./useProduction";
import { openContextMenu } from "./ContextMenu";
import { projectDraftKey } from "./projects";
import { buildMoveToProjectEntry } from "./projectMenu";
import { clearActiveStudioDrag, dispatchSendAssetToScene, startStudioDrag } from "./studioDragBridge";
import type { ActorRole } from "./types";
import { formatFixed, formatNumber, tc, tRich, useT, type ContentI18n } from "./i18n";
import Rail, { useRailCollapsed, type RailEntry } from "./shell/Rail";
import { PlateHead } from "./shell/Plate";
import { StatusSlot } from "./shell/StatusLine";
import {
  QUICK_PROMPTS,
  QUICK_PROMPT_LABELS,
  cleanMotionTitle,
  frameLabel,
  motionTitle,
  type AiEngineStatus,
  type MotionCategoryFilter,
  type MotionPreset,
  type RigMapInfo,
  type SequenceEntry,
} from "./motion/model";
import MotionLibrary from "./motion/MotionLibrary";
import { fetchPreset, openPlansDialog, presetErrorText, presetName, promptAccountLogin, unlockPreset, usePresetList } from "./presets";
import { ImportPane, TemplatePane, VideoPane, type MotionDrawerId } from "./motion/MotionDrawer";
import MotionStage, { DisplayMenu, type CameraView } from "./motion/MotionStage";
import MotionInspector, { type InspectorTab } from "./motion/MotionInspector";
import CharacterSetPanel, { useCharacterSet } from "./motion/CharacterSet";
import "./motion/motion.css";

const DEFAULT_JOINTS = [
  "Hips",
  "Spine",
  "Chest",
  "Neck",
  "Head",
  "LeftUpperArm",
  "LeftLowerArm",
  "LeftHand",
  "RightUpperArm",
  "RightLowerArm",
  "RightHand",
  "LeftUpperLeg",
  "LeftLowerLeg",
  "LeftFoot",
  "RightUpperLeg",
  "RightLowerLeg",
  "RightFoot",
];

const DRAFT_KEY = "assetstudio.motion.draft.v1";
type MotionDraft = {
  prompt: string;
  sequenceName: string;
  sequenceItems: SequenceEntry[];
  sequenceLoop: boolean;
};

function readMotionDraft(): Partial<MotionDraft> {
  try {
    const draft = JSON.parse(sessionStorage.getItem(projectDraftKey(DRAFT_KEY)) ?? "{}");
    return draft && typeof draft.prompt === "string" && Array.isArray(draft.sequenceItems) ? draft : {};
  } catch {
    return {};
  }
}

// Shell geometry (SPEC §2.2, §3, §7).
const GUTTER = 6;
const DRAWER_W = 296;
const INSP_W = 300;
const DESK_H = 206;
const STAGE_MIN_W = 480;
const monoNum = (text: string) => <span className="num">{text}</span>;

export default function MotionStudio({
  onSendToScene: _onSendToScene,
  onDeliver,
  openPresetsReq,
}: {
  /** Show a finished character where models are delivered to the engines. */
  onDeliver?: (assetId: string) => void;
  onSendToScene?: (assetId: string, name: string, role: ActorRole) => void;
  openPresetsReq?: { seq: number; presetId?: string } | null;
} = {}) {
  const t = useT();
  const prod = useProduction("motion");
  const [draft] = useState(readMotionDraft);
  const [prompt, setPrompt] = useState(draft.prompt ?? "");
  const [footLock, setFootLock] = useState(true);
  const [bytes, setBytes] = useState<ArrayBuffer | null>(null);
  const [previewPreset, setPreviewPreset] = useState<MotionPreset | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [revisions, setRevisions] = useState<AssetRevision[]>([]);
  const [playing, setPlaying] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [clipIndex, setClipIndex] = useState(0);
  const [scrubTime, setScrubTime] = useState<number | undefined>(undefined);
  const [cameraPreset, setCameraPreset] = useState<{ view: "iso" | "front" | "side" | "back"; seq: number } | null>(
    null,
  );
  const [hideHandlesWhilePlaying, setHideHandlesWhilePlaying] = useState(true);

  // Library UI filters
  const [drawer, setDrawer] = useState<MotionDrawerId | null>(() => (openPresetsReq ? "template" : "library"));
  const [libQuery, setLibQuery] = useState("");
  const [libCat, setLibCat] = useState<MotionCategoryFilter>("all");
  const { presets, store: presetStore, reload: reloadPresets } = usePresetList<MotionPreset>("/production/presets?family=motion", "/production/presets?family=motion&bundledOnly=true");
  const [selectedPreset, setSelectedPreset] = useState(() => openPresetsReq?.presetId || "walk_cycle");
  const [presetFraction, setPresetFraction] = useState<number | null>(null);
  const [aiEngines, setAiEngines] = useState<AiEngineStatus | null>(null);

  // Viewport preview & rig mapping
  const [mannequin, setMannequin] = useState<"female" | "male">("female");
  const [previewModelId, setPreviewModelId] = useState("");
  const [previewReloadSeq, setPreviewReloadSeq] = useState(0);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [retargetModelId, setRetargetModelId] = useState("");
  const [alignRestPose, setAlignRestPose] = useState(true);
  const [groundFeet, setGroundFeet] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [showGroundGrid, setShowGroundGrid] = useState(true);
  const [rigMapInfo, setRigMapInfo] = useState<RigMapInfo | null>(null);
  const [stageRigMap, setStageRigMap] = useState<Record<string, string> | null>(null);
  const [draftBoneMap, setDraftBoneMap] = useState<Record<string, string>>({});
  const [draftSkeletonStandard, setDraftSkeletonStandard] = useState<string>("");
  const [rigMapExpanded, setRigMapExpanded] = useState(false);
  const [rigMapBusy, setRigMapBusy] = useState(false);

  // Timeline, Gizmo & Physics
  const [liveTime, setLiveTime] = useState(0);
  const [trimStart, setTrimStart] = useState(0);
  const [trimEnd, setTrimEnd] = useState(36);
  const [loopBlendFrames, setLoopBlendFrames] = useState(6);
  const [gizmoEnabled, setGizmoEnabled] = useState(true);
  const [transformMode, setTransformMode] = useState<GizmoTransformMode>("translate");
  const [lockLeftFoot, setLockLeftFoot] = useState(true);
  const [lockRightFoot, setLockRightFoot] = useState(true);
  const [showCom, setShowCom] = useState(true);
  const [showTrajectories, setShowTrajectories] = useState(true);
  const [showGhosting, setShowGhosting] = useState(false);
  const [autoPhysics, setAutoPhysics] = useState(false);
  const [physicsBlend, setPhysicsBlend] = useState(0.65);
  const [selectedBoneLabel, setSelectedBoneLabel] = useState<string | null>(null);
  const [trajectories, setTrajectories] = useState<MotionAnalysisTrajectories | null>(null);
  const [contacts, setContacts] = useState<ContactIntervalItem[]>([]);
  const [sourceKeyframes, setSourceKeyframes] = useState<number[]>([]);
  const [sourceJointNames, setSourceJointNames] = useState<string[]>([]);
  const [sourceNeedsRigMap, setSourceNeedsRigMap] = useState(false);
  const [poseOverrides, setPoseOverrides] = useState<Array<PoseBoneOverride & { frame: number }>>([]);
  const [undoStack, setUndoStack] = useState<Array<Array<PoseBoneOverride & { frame: number }>>>([]);
  const [redoStack, setRedoStack] = useState<Array<Array<PoseBoneOverride & { frame: number }>>>([]);
  const [poseResetToken, setPoseResetToken] = useState(0);

  // Right inspector tabs: Real-Time Style | Character & Rig | Sequencer
  const [rightTab, setRightTab] = useState<InspectorTab>("style");

  // Phase 2 Real-Time Style, 52-Bone Hand Pose & Anti-Clipping controls
  const [styleSpeed, setStyleSpeed] = useState(1.0);
  const [styleAmplitude, setStyleAmplitude] = useState(1.0);
  const [styleArmSpace, setStyleArmSpace] = useState(0.0);
  const [stylePosture, setStylePosture] = useState(0.0);
  const [sourceRootMode, setSourceRootMode] = useState<"in_place" | "root_motion">("in_place");
  const [styleRootMode, setStyleRootMode] = useState<"in_place" | "root_motion">("in_place");
  const [leftHandPose, setLeftHandPose] = useState<string>("");
  const [rightHandPose, setRightHandPose] = useState<string>("");
  const [antiClip, setAntiClip] = useState<boolean>(true);

  // Advanced FK / Layer blend (progressive disclosure)
  const [joint, setJoint] = useState("RightUpperArm");
  const [editFrame, setEditFrame] = useState(15);
  const [rotX, setRotX] = useState(0);
  const [rotY, setRotY] = useState(0);
  const [rotZ, setRotZ] = useState(-45);
  const [blendOverlayId, setBlendOverlayId] = useState("");
  const [blendMask, setBlendMask] = useState<"upper_body" | "right_arm" | "left_arm" | "full">("upper_body");
  const [blendWeight, setBlendWeight] = useState(1.0);

  // Phase 2 Motion Sequencer
  const [sequenceItems, setSequenceItems] = useState<SequenceEntry[]>(draft.sequenceItems ?? []);
  const [sequenceName, setSequenceName] = useState(draft.sequenceName ?? t("连续组合动作"));
  const [sequenceLoop, setSequenceLoop] = useState(draft.sequenceLoop ?? false);

  useEffect(() => {
    try {
      sessionStorage.setItem(projectDraftKey(DRAFT_KEY), JSON.stringify({ prompt, sequenceName, sequenceItems, sequenceLoop }));
    } catch {
      // Editing remains available when browser storage is disabled.
    }
  }, [prompt, sequenceName, sequenceItems, sequenceLoop]);

  const motionAgent = useWorkshopAgent({
    scope: "motion",
    onCompleted: async (turn) => {
      await prod.refresh(turn.assetId || undefined);
      if (turn.assetId) prod.setSelected(turn.assetId);
      setPreviewReloadSeq((s) => s + 1);
      window.dispatchEvent(new CustomEvent("studio-assets-changed"));
      const firstLine = (turn.reply || "").replace(/[#*`]/g, "").split(/\r?\n/).find((l) => l.trim())?.trim() || "";
      prod.setNotice(firstLine ? firstLine.slice(0, 72) : t("动作已更新"));
    },
    onError: (msg) => prod.setError(msg),
  });

  useEffect(() => {
    if (!openPresetsReq) return;
    setDrawer("template");
    if (openPresetsReq.presetId) setSelectedPreset(openPresetsReq.presetId);
    reloadPresets();
  }, [openPresetsReq, reloadPresets]);

  useEffect(() => {
    if (drawer === "template") reloadPresets();
  }, [drawer, reloadPresets]);

  // Another motion was chosen, or a preset just became one of the library's: the stage shows that one.
  useEffect(() => setPreviewPreset(null), [prod.selected]);

  // Catalogue presets: handle online/subscription states, unlock a credit-priced one, download if needed, then import.
  async function addPreset(preset: MotionPreset) {
    if (preset.state === "login") {
      promptAccountLogin(t("使用云端动作模板「{name}」需要登录账号。", { name: presetName(preset) }));
      return;
    }
    if (preset.state === "online_required") {
      reloadPresets();
      return;
    }
    if (preset.state === "expired") {
      openPlansDialog();
      return;
    }
    try {
      if (preset.state === "locked") {
        if (preset.subscriptionRequired || preset.access === "plan") {
          openPlansDialog();
          return;
        }
        if (await unlockPreset(preset)) reloadPresets();
        return;
      }
      if (preset.state === "download" && preset.assetId) {
        setPresetFraction(0);
        await fetchPreset(preset.assetId, setPresetFraction);
        reloadPresets();
      }
    } catch (err) {
      prod.setError(presetErrorText(err));
      return;
    } finally {
      setPresetFraction(null);
    }
    void prod.start(t("生成内置高精度动作"), "/production/motion/preset", jsonPost({ presetId: preset.id, targetModelId: null }));
  }

  // Phase 3 Export modal
  const [exportOpen, setExportOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    apiJson<AiEngineStatus>("/production/motion/ai-engines")
      .then((res) => {
        if (alive) setAiEngines(res);
      })
      .catch((err) => {
        if (alive) prod.setError(messageOf(err));
      });
    return () => {
      alive = false;
    };
  }, []);

  // Effect 1: when the selected clip / character / reload token changes, reset transient edits and load history + analysis.
  useEffect(() => {
    let alive = true;
    if (!prod.loaded && !prod.selected) return;
    setScrubTime(undefined);
    setLiveTime(0);
    setPoseOverrides([]);
    setUndoStack([]);
    setRedoStack([]);
    setPoseResetToken((t) => t + 1);
    setStyleSpeed(1.0);
    setStyleAmplitude(1.0);
    setStyleArmSpace(0.0);
    setStylePosture(0.0);
    setSourceRootMode("in_place");
    setStyleRootMode("in_place");
    setBytes(null);
    setModelInfo(null);
    setRevisions([]);
    setTrajectories(null);
    setContacts([]);
    setSourceKeyframes([]);
    setSourceJointNames([]);
    setSourceNeedsRigMap(false);
    if (!prod.selected) return () => { alive = false; };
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
    apiJson<{
      trajectories?: MotionAnalysisTrajectories;
      contacts?: ContactIntervalItem[];
      keyframes?: number[];
      joints?: Array<{ name: string; canonical?: string }>;
      frameCount?: number;
      needsRigMap: boolean;
    }>(
      "/production/motion/analyze/" +
        encodeURIComponent(prod.selected) +
        "?clipIndex=" +
        encodeURIComponent(String(clipIndex)),
    )
      .then((info) => {
        if (!alive) return;
        setSourceNeedsRigMap(info.needsRigMap);
        setTrajectories(info.needsRigMap ? null : info.trajectories ?? null);
        setContacts(Array.isArray(info.contacts) ? info.contacts : []);
        setSourceKeyframes(Array.isArray(info.keyframes) ? info.keyframes : []);
        const names = (info.joints ?? []).map((j) => j.name).filter(Boolean);
        setSourceJointNames(names);
        if (info.frameCount && info.frameCount > 1) {
          setTrimStart(0);
          setTrimEnd(info.frameCount - 1);
        }
        // Detect actual hip XZ travel in the source clip so the 根运动 toggle reflects reality on load.
        const hips = info.trajectories?.hips;
        if (Array.isArray(hips) && hips.length >= 2) {
          let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
          for (const pt of hips) {
            if (!Array.isArray(pt) || pt.length < 3) continue;
            if (pt[0] < minX) minX = pt[0];
            if (pt[0] > maxX) maxX = pt[0];
            if (pt[2] < minZ) minZ = pt[2];
            if (pt[2] > maxZ) maxZ = pt[2];
          }
          const detected: "in_place" | "root_motion" =
            Number.isFinite(minX) && (maxX - minX) + (maxZ - minZ) > 0.25 ? "root_motion" : "in_place";
          setSourceRootMode(detected);
          setStyleRootMode(detected);
        }
      })
      .catch((err) => {
        if (alive) {
          setTrajectories(null);
          setContacts([]);
          setSourceKeyframes([]);
          prod.setError(messageOf(err));
        }
      });
    return () => {
      alive = false;
    };
  }, [prod.loaded, prod.selected, previewReloadSeq, clipIndex]);

  // Effect 2: live-fetch the retargeted + stylized preview GLB whenever clip, character, hand pose,
  // anti-clip, style sliders, or 根运动 (原地 / 真实位移) changes — without blanking the viewport!
  useEffect(() => {
    let alive = true;
    if (!prod.loaded && !prod.selected) return;
    const hasSliderDiff =
      Math.abs(styleSpeed - 1) > 0.01 ||
      Math.abs(styleAmplitude - 1) > 0.01 ||
      Math.abs(styleArmSpace) > 0.01 ||
      Math.abs(stylePosture) > 0.01;
    const hasRootDiff = styleRootMode !== sourceRootMode;
    const delayMs = hasSliderDiff ? 140 : 0;
    const timer = window.setTimeout(() => {
      if (!alive) return;
      setPreviewLoading(true);
      const baseQuery = previewModelId
        ? "?modelId=" + encodeURIComponent(previewModelId)
        : "?mannequin=" + encodeURIComponent(mannequin);
      const handQuery =
        (leftHandPose ? "&leftHandPose=" + encodeURIComponent(leftHandPose) : "") +
        (rightHandPose ? "&rightHandPose=" + encodeURIComponent(rightHandPose) : "");
      let previewQuery =
        baseQuery +
        handQuery +
        "&antiClip=" +
        (antiClip ? "true" : "false");
      if (hasSliderDiff || hasRootDiff) {
        previewQuery +=
          "&speed=" + encodeURIComponent(styleSpeed.toFixed(2)) +
          "&amplitude=" + encodeURIComponent(styleAmplitude.toFixed(2)) +
          "&armSpace=" + encodeURIComponent(styleArmSpace.toFixed(2)) +
          "&posture=" + encodeURIComponent(stylePosture.toFixed(2)) +
          "&rootMotionMode=" + encodeURIComponent(styleRootMode);
      }
      const previewPath = previewPreset
        ? "/production/motion/presets/" +
          encodeURIComponent(previewPreset.id) +
          "/preview?mannequin=" +
          encodeURIComponent(mannequin) +
          handQuery +
          "&antiClip=" +
          (antiClip ? "true" : "false")
        // Nothing chosen: the stage walks the bundled sample, which needs no account.
        : "/production/motion/preview/" + (prod.selected ? encodeURIComponent(prod.selected) : "sample-walk-cycle") + previewQuery;
      apiBytes(previewPath)
        .then((buf) => {
          if (alive) setBytes(buf);
        })
        .catch((err) => {
          if (!alive) return;
          if (!previewPreset && errorCode(err) === "RIG_MAP_REQUIRED" && errorPayload(err)?.assetId === prod.selected) {
            // Not a failure: the stage says what this clip needs first and leads there.
            setBytes(null);
            setSourceNeedsRigMap(true);
          } else prod.setError(messageOf(err));
        })
        .finally(() => {
          if (alive) setPreviewLoading(false);
        });
    }, delayMs);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [
    prod.loaded,
    prod.selected,
    previewPreset,
    mannequin,
    previewModelId,
    previewReloadSeq,
    leftHandPose,
    rightHandPose,
    antiClip,
    styleSpeed,
    styleAmplitude,
    styleArmSpace,
    stylePosture,
    styleRootMode,
    sourceRootMode,
  ]);

  // A clip nobody has mapped cannot be put on any character, so its own map comes before the character's.
  const activeRigTargetId = (sourceNeedsRigMap && prod.selected) || retargetModelId || previewModelId;

  // The pose handles sit on the character on the stage, which need not be the one chosen for retargeting.
  useEffect(() => {
    let alive = true;
    setStageRigMap(null);
    apiJson<{ effectiveMap: Record<string, string> }>(previewModelId
      ? "/production/motion/rig-map/" + encodeURIComponent(previewModelId)
      : "/production/motion/mannequins/" + mannequin + "/rig-map")
      .then((info) => { if (alive) setStageRigMap(info.effectiveMap); })
      .catch((err) => { if (alive) prod.setError(messageOf(err)); });
    return () => { alive = false; };
  }, [previewModelId, mannequin, rigMapInfo]);

  useEffect(() => {
    let alive = true;
    if (!activeRigTargetId) {
      setRigMapInfo(null);
      setDraftBoneMap({});
      setDraftSkeletonStandard("");
      return;
    }
    apiJson<NonNullable<typeof rigMapInfo>>(
      "/production/motion/rig-map/" + encodeURIComponent(activeRigTargetId),
    )
      .then((info) => {
        if (!alive) return;
        setRigMapInfo(info);
        setDraftBoneMap(info.savedMap && Object.keys(info.savedMap).length ? info.savedMap : info.effectiveMap || {});
        setDraftSkeletonStandard(info.skeletonStandard || "");
      })
      .catch((err) => {
        if (alive) {
          setRigMapInfo(null);
          setDraftBoneMap({});
          setDraftSkeletonStandard("");
          prod.setError(messageOf(err));
        }
      });
    return () => {
      alive = false;
    };
  }, [activeRigTargetId]);

  // Keyboard shortcuts: Space=Play/Pause, W=Translate, E=Rotate, Ctrl+Z=Undo, Ctrl+Y=Redo
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.code === "Space") {
        e.preventDefault();
        setPlaying((p) => {
          if (p) setScrubTime(liveTime);
          else setScrubTime(undefined);
          return !p;
        });
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (undoStack.length > 0) {
          const prev = undoStack[undoStack.length - 1];
          setUndoStack((s) => s.slice(0, -1));
          setRedoStack((s) => [...s, poseOverrides]);
          setPoseOverrides(prev);
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        if (redoStack.length > 0) {
          const next = redoStack[redoStack.length - 1];
          setRedoStack((s) => s.slice(0, -1));
          setUndoStack((s) => [...s, poseOverrides]);
          setPoseOverrides(next);
        }
      } else if (!e.ctrlKey && !e.metaKey && !e.altKey) {
        if (e.key.toLowerCase() === "w") setTransformMode("translate");
        else if (e.key.toLowerCase() === "e") setTransformMode("rotate");
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undoStack, redoStack, poseOverrides, liveTime]);

  const allMotionAssets = useMemo(
    () => prod.assets.filter((a) => a.category === "motion_clip"),
    [prod.assets],
  );
  const {
    heads: motionAssets,
    historyById: motionHistoryById,
    selectedCanonicalId: selectedCanonicalMotionId,
  } = useMemo(() => {
    return collapseAssetLineages(allMotionAssets, prod.selected, {
      canonicalName: (raw: string) => raw.replace(/\.glb$/i, "").trim() || raw,
      preferRootName: true,
    });
  }, [allMotionAssets, prod.selected]);

  const effectiveRevisions = useMemo<AssetRevision[]>(() => {
    const group = prod.selected ? motionHistoryById.get(prod.selected) : undefined;
    if (!group || group.length <= 1) return revisions;
    const revByAsset = new Map(revisions.map((r) => [r.asset, r]));
    return [...group].reverse().map((item) => {
      const existing = revByAsset.get(item.id);
      if (existing) return existing;
      return {
        id: item.revisionId || item.id,
        asset: item.id,
        parent: item.parentAssetId ?? null,
        operation: item.operation ?? "import",
        name: item.name,
        source: item.source,
        created: item.createdAt ?? 0,
      };
    });
  }, [motionHistoryById, prod.selected, revisions]);

  const riggedModels = prod.allAssets
    .filter((a) => a.id !== prod.selected && (a.category === "rigged_char" || a.category === "character_anim"))
    .sort((a, b) => (a.category === "rigged_char" ? 0 : 1) - (b.category === "rigged_char" ? 0 : 1));

  const joints = sourceJointNames.length
    ? sourceJointNames
    : modelInfo?.bones.length
      ? modelInfo.bones
      : DEFAULT_JOINTS;
  const duration = modelInfo?.clipDurations?.[clipIndex] ?? 2;
  const totalFrames = Math.max(1, Math.round(duration * 30));
  const displayTime = scrubTime !== undefined ? scrubTime : liveTime;
  const loopRange: [number, number] | null =
    trimStart > 0 || trimEnd < totalFrames ? [trimStart / 30, Math.min(duration, trimEnd / 30)] : null;

  function handleSelectPreviewModel(modelId: string) {
    prod.setError("");
    setPreviewModelId(modelId);
    if (modelId) setRetargetModelId(modelId);
  }

  function handlePoseViewportCommit(changes: PoseBoneOverride[]) {
    setPlaying(false);
    const frame = Math.max(0, Math.round(displayTime * 30));
    setScrubTime(frame / 30);
    setEditFrame(frame);
    setUndoStack((s) => [...s.slice(-24), poseOverrides]);
    setRedoStack([]);
    setPoseOverrides((prev) => {
      const next = [...prev];
      for (const ch of changes) {
        const idx = next.findIndex((item) => item.frame === frame && item.canonical === ch.canonical);
        const stamped = { ...ch, frame };
        if (idx >= 0) next[idx] = stamped;
        else next.push(stamped);
      }
      return next;
    });
  }

  function handleMoveKeyFrame(fromFrame: number, toFrame: number) {
    setPoseOverrides((prev) =>
      prev.map((item) => (item.frame === fromFrame ? { ...item, frame: toFrame } : item)),
    );
  }

  function handleDeleteKeyFrame(frame: number) {
    setUndoStack((s) => [...s.slice(-24), poseOverrides]);
    setRedoStack([]);
    setPoseOverrides((prev) => prev.filter((item) => item.frame !== frame));
  }

  function handleCommitMotionDoc(replaceSource: boolean) {
    if (!prod.selected) return;
    void prod.start(
      autoPhysics ? t("应用关键帧与物理校正") : t("应用视口姿态修改"),
      "/production/motion/doc/" + encodeURIComponent(prod.selected) + "/commit",
      jsonPost({
        assetId: prod.selected,
        clipIndex,
        fps: 30,
        rootMotionMode: styleRootMode,
        overrides: poseOverrides.map((ov) => ({
          frame: ov.frame,
          bone: ov.canonical || ov.bone,
          rotation: ov.rotation,
          translation: ov.translation ?? null,
          ease: "smooth",
        })),
        contacts,
        autoPhysics,
        physicsBlend,
        replaceSource,
      }),
    );
  }

  function handleApplyStylize(replaceSource: boolean) {
    if (!prod.selected) return;
    void prod.start(
      t("应用实时动作风格与根运动调校"),
      "/production/motion/stylize/" + encodeURIComponent(prod.selected),
      jsonPost({
        speed: styleSpeed,
        amplitude: styleAmplitude,
        armSpace: styleArmSpace,
        posture: stylePosture,
        rootMotionMode: styleRootMode,
        replaceSource,
        clipIndex,
      }),
    );
  }

  function handleTrimLoop(replaceSource = true) {
    if (!prod.selected) return;
    void prod.start(
      t("裁切时间区间并无缝循环"),
      "/production/motion/trim/" + encodeURIComponent(prod.selected),
      jsonPost({
        startFrame: Math.max(0, Math.round(trimStart)),
        endFrame: Math.max(1, Math.round(trimEnd)),
        loopBlendFrames: Math.max(0, Math.round(loopBlendFrames)),
        preserveRootMotion: styleRootMode === "root_motion",
        replaceSource,
        clipIndex,
      }),
    );
  }

  function handleMirrorMotion() {
    if (!prod.selected) return;
    void prod.start(
      t("一键左右对称镜像"),
      "/production/motion/mirror/" + encodeURIComponent(prod.selected),
      jsonPost({}),
    );
  }

  function handleEditMotion() {
    if (!prod.selected) return;
    void prod.start(
      t("逐帧关节精修"),
      "/production/motion/edit/" + encodeURIComponent(prod.selected),
      jsonPost({
        joint,
        frame: Math.max(0, Math.round(editFrame)),
        rotation: [rotX, rotY, rotZ],
        speed: 1,
        clipIndex,
      }),
    );
  }

  function handleBlendLayers() {
    if (!prod.selected || !blendOverlayId) return;
    void prod.start(
      t("上下身分层融合"),
      "/production/motion/blend",
      jsonPost({
        baseAssetId: prod.selected,
        overlayAssetId: blendOverlayId,
        mask: blendMask,
        weight: blendWeight,
        clipIndex,
      }),
    );
  }

  async function handleSaveRigMap() {
    const targetId = activeRigTargetId;
    if (!targetId || rigMapBusy) return;
    setRigMapBusy(true);
    prod.setError("");
    try {
      const info = await apiJson<NonNullable<typeof rigMapInfo>>(
        "/production/motion/rig-map/" + encodeURIComponent(targetId),
        jsonPost({
          boneMap: draftBoneMap,
          skeletonStandard: draftSkeletonStandard,
        }),
      );
      setRigMapInfo(info);
      setDraftBoneMap(info.savedMap && Object.keys(info.savedMap).length ? info.savedMap : info.effectiveMap || {});
      setDraftSkeletonStandard(info.skeletonStandard || "");
      if (targetId !== prod.selected && previewModelId !== targetId) setPreviewModelId(targetId);
      setPreviewReloadSeq((s) => s + 1);
      prod.setNotice(
        t("骨架映射已保存：已对齐 {matched}/{total} 根核心骨骼", {
          matched: String(info.coverage.matched),
          total: String(info.coverage.total),
        }),
      );
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setRigMapBusy(false);
    }
  }

  function handleApplySpatialProposal() {
    if (!rigMapInfo?.spatialProposal) return;
    setDraftBoneMap((prev) => ({ ...rigMapInfo.spatialProposal, ...prev }));
    setRigMapExpanded(true);
    prod.setNotice(t("已填入空间建议草稿，请核对后点击「保存映射」生效"));
  }

  function handleRetarget() {
    if (!prod.selected || !retargetModelId) return;
    void prod.start(
      t("保存绑定角色成品至 3D 模型库"),
      "/production/motion/retarget/" + encodeURIComponent(prod.selected),
      jsonPost({
        modelId: retargetModelId,
        alignRestPose,
        groundFeet,
        loopBlendFrames: Math.max(0, Math.round(loopBlendFrames)),
        boneMap: Object.keys(draftBoneMap).length ? draftBoneMap : undefined,
        leftHandPose: leftHandPose || null,
        rightHandPose: rightHandPose || null,
        antiClip,
      }),
    );
  }

  const characterSet = useCharacterSet(prod.allAssets, prod.setError);

  function addToCharacterSet(asset: ProductionAsset) {
    characterSet.add(asset);
    setRightTab("set");
    prod.setNotice(t("已加入动作集：{name}，请选择它的用途", { name: motionTitle(asset.name) }));
  }

  async function bakeCharacterSet() {
    prod.setError("");
    try {
      const id = await characterSet.save();
      await prod.start(t("合成角色"), `/production/assemblies/${encodeURIComponent(id)}/bake`, { method: "POST" });
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  function addToSequence(asset: ProductionAsset) {
    setSequenceItems((prev) => [
      ...prev,
      {
        uid: `${asset.id}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        assetId: asset.id,
        name: cleanMotionTitle(asset.name),
        speed: 1.0,
        blendFrames: 8,
      },
    ]);
    setRightTab("sequence");
    prod.setNotice(t("已加入拼接序列：{name}", { name: motionTitle(asset.name) }));
  }

  function moveSequenceItem(idx: number, delta: -1 | 1) {
    setSequenceItems((prev) => {
      const target = idx + delta;
      if (target < 0 || target >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(target, 0, item);
      return copy;
    });
  }

  function handleRunSequence() {
    if (sequenceItems.length < 2) return;
    void prod.start(
      t("多段动作无缝拼接"),
      "/production/motion/sequence",
      jsonPost({
        name: sequenceName.trim() || t("连续组合动作"),
        clips: sequenceItems.map((it) => ({
          assetId: it.assetId,
          clipIndex: 0,
          speed: it.speed,
          blendFrames: it.blendFrames,
        })),
        loopBlendFrames: sequenceLoop ? 8 : 0,
      }),
    );
  }

  async function handleVideoUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    prod.setError("");
    void prod.start(
      t("3D 视频动捕提取（含 Savitzky-Golay 平滑与防滑步）"),
      "/production/motion/video?name=" + encodeURIComponent(file.name) + "&footLock=" + String(footLock),
      { method: "POST", body: file, headers: { "Content-Type": file.type || "video/mp4" } },
    );
  }

  async function handleMocapUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    prod.setError("");
    void prod.start(
      t("导入外部动捕文件"),
      "/production/motion/import-mocap?name=" + encodeURIComponent(file.name),
      { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } },
    );
  }

  async function handleDeleteMotion(asset: ProductionAsset) {
    try {
      const group = motionHistoryById.get(asset.id);
      if (group && group.length > 1) {
        await batchDeleteAssets(group.map((g) => g.id));
      } else {
        await deleteAsset(asset.id);
      }
      await prod.refresh();
      prod.setNotice(t("已删除动作：{name}", { name: motionTitle(asset.name) }));
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  const hasStyleChanges =
    Math.abs(styleSpeed - 1) > 0.01 ||
    Math.abs(styleAmplitude - 1) > 0.01 ||
    Math.abs(styleArmSpace) > 0.01 ||
    Math.abs(stylePosture) > 0.01 ||
    styleRootMode !== sourceRootMode;

  const displayOptions: Array<{ id: string; label: string; hint: string; on: boolean; toggle: () => void }> = [
    { id: "skeleton", label: t("骨架"), hint: t("叠加显示驱动骨骼"), on: showSkeleton, toggle: () => setShowSkeleton((v) => !v) },
    { id: "grid", label: t("地面网格"), hint: t("地面参考线"), on: showGroundGrid, toggle: () => setShowGroundGrid((v) => !v) },
    { id: "traj", label: t("运动轨迹"), hint: t("手、脚与重心的运动路径"), on: showTrajectories, toggle: () => setShowTrajectories((v) => !v) },
    { id: "com", label: t("重心"), hint: t("重心位置与平衡范围"), on: showCom, toggle: () => setShowCom((v) => !v) },
    { id: "ghost", label: t("前后残影"), hint: t("显示前后几帧的姿态"), on: showGhosting, toggle: () => setShowGhosting((v) => !v) },
  ];
  const selectedAsset = allMotionAssets.find((a) => a.id === prod.selected);

  const [viewRequest, setViewRequest] = useState<{ kind: "reset"; seq: number } | null>(null);

  // ---------- shell layout: rail, drawer, stage, inspector, desk (SPEC §3, §7 collapse priority) ----------
  const shellRef = useRef<HTMLDivElement>(null);
  const [shellW, setShellW] = useState(1440);
  useLayoutEffect(() => {
    const shell = shellRef.current;
    if (!shell) return;
    const measure = () => setShellW(shell.clientWidth);
    measure();
    const resize = new ResizeObserver(measure);
    resize.observe(shell);
    return () => resize.disconnect();
  }, []);
  const [railPref, setRailPref] = useRailCollapsed();
  const [inspForced, setInspForced] = useState(false);
  const stageWidth = (rail: number, open: boolean, insp: number) =>
    shellW - 2 * GUTTER - rail - GUTTER - (open ? DRAWER_W + GUTTER : 0) - (insp ? insp + GUTTER : 0);
  // 1. the rail collapses; 2. the drawer closes (on shrink, below); 3. the inspector becomes a strip of icons.
  const railForced = stageWidth(68, !!drawer, INSP_W) < STAGE_MIN_W;
  const railCollapsed = railPref || railForced;
  const railW = railCollapsed ? 44 : 68;
  const inspStrip = !inspForced && stageWidth(railW, !!drawer, INSP_W) < STAGE_MIN_W;
  const lastWidth = useRef(shellW);
  useEffect(() => {
    const shrinking = shellW < lastWidth.current;
    lastWidth.current = shellW;
    if (shrinking && drawer && stageWidth(44, true, INSP_W) < STAGE_MIN_W) setDrawer(null);
    // A user who expanded the strip gets it back when the window has no room for it.
    if (inspForced && stageWidth(railW, !!drawer, INSP_W) < STAGE_MIN_W - 120) setInspForced(false);
  }, [shellW]);

  const columns = [`${railW}px`, drawer ? `${DRAWER_W}px` : null, "minmax(0, 1fr)", inspStrip ? "44px" : `${INSP_W}px`].filter(Boolean);
  const areas = [
    `"rail ${drawer ? "drawer " : ""}stage insp"`,
    `"rail ${drawer ? "drawer " : ""}composer insp"`,
    `"rail ${drawer ? "drawer " : ""}desk desk"`,
  ].join(" ");

  const toggleDrawer = (id: MotionDrawerId) => setDrawer((cur) => (cur === id ? null : id));
  const railItems: RailEntry[] = [
    { id: "library", icon: <Library className="i" />, label: t("动作库"), active: drawer === "library", drawer: true, onClick: () => toggleDrawer("library") },
    { id: "template", icon: <LayoutGrid className="i" />, label: t("模板"), tip: t("内置动作模板"), active: drawer === "template", drawer: true, onClick: () => toggleDrawer("template") },
    { id: "video", icon: <Video className="i" />, label: t("视频动捕"), tip: t("从视频提取动作"), active: drawer === "video", drawer: true, onClick: () => toggleDrawer("video") },
    { id: "import", icon: <FileUp className="i" />, label: t("导入"), tip: t("导入动捕文件"), active: drawer === "import", separated: true, drawer: true, onClick: () => toggleDrawer("import") },
  ];
  const drawerTitle: Record<MotionDrawerId, string> = {
    library: t("动作库"),
    template: t("模板"),
    video: t("视频动捕"),
    import: t("导入"),
  };

  const libraryRowProps = (asset: ProductionAsset) => ({
    draggable: true,
    onDragStart: (e: React.DragEvent<HTMLDivElement>) => {
      startStudioDrag(e, { kind: "motion", id: asset.id, name: cleanMotionTitle(asset.name), role: "character" });
    },
    onDragEnd: clearActiveStudioDrag,
    onContextMenu: (e: React.MouseEvent<HTMLDivElement>) => {
      const title = motionTitle(asset.name);
      const moveEntry = buildMoveToProjectEntry("asset", [asset.id], asset.projectId, {
        onMoved: (projName, count) => {
          void prod.refresh();
          prod.setNotice(t("已将 {n} 项移动到「{project}」", { n: count, project: projName }));
        },
        onError: (msg) => prod.setError(msg),
      });
      openContextMenu(e, [
        { type: "header", label: title },
        { label: t("预览此动作"), icon: <Eye size={13} />, onClick: () => prod.setSelected(asset.id) },
        {
          label: t("发送到场景合成（并切换）"),
          icon: <Film size={13} />,
          onClick: () => dispatchSendAssetToScene({ kind: "motion", id: asset.id, name: title, role: "character" }, true),
        },
        {
          label: t("加入场景合成（留在本页）"),
          icon: <Layers size={13} />,
          onClick: () => dispatchSendAssetToScene({ kind: "motion", id: asset.id, name: title, role: "character" }, false),
        },
        { label: t("加入动作拼接队列"), icon: <Link2 size={13} />, onClick: () => addToSequence(asset) },
        { label: t("加入角色动作集"), icon: <Users size={13} />, onClick: () => addToCharacterSet(asset) },
        ...(moveEntry ? [{ type: "divider" as const }, moveEntry] : []),
        { type: "divider" },
        {
          label: t("删除此动作"),
          icon: <Trash2 size={13} />,
          danger: true,
          onClick: () => {
            void handleDeleteMotion(asset);
          },
        },
      ]);
    },
  });

  function openSequenceMenu(e: React.MouseEvent, idx: number) {
    const it = sequenceItems[idx];
    if (!it) return;
    openContextMenu(e, [
      { type: "header", label: t("拼接序列 #{index} · {name}", { index: String(idx + 1), name: motionTitle(it.name) }) },
      { label: t("在 3D 舞台预览此段动作"), icon: <Eye size={13} />, onClick: () => prod.setSelected(it.assetId) },
      { label: t("上移一位"), icon: <ArrowUp size={13} />, disabled: idx === 0, onClick: () => moveSequenceItem(idx, -1) },
      { label: t("下移一位"), icon: <ArrowDown size={13} />, disabled: idx === sequenceItems.length - 1, onClick: () => moveSequenceItem(idx, 1) },
      {
        label: t("复制一份到此段之后"),
        icon: <Plus size={13} />,
        onClick: () =>
          setSequenceItems((prev) => {
            const copy = { ...it, uid: `${it.assetId}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}` };
            const next = [...prev];
            next.splice(idx + 1, 0, copy);
            return next;
          }),
      },
      {
        label: t("速度复位为 {speed}", { speed: "1.0×" }),
        icon: <Layers size={13} />,
        disabled: Math.abs(it.speed - 1) < 0.01,
        onClick: () => setSequenceItems((prev) => prev.map((x) => (x.uid === it.uid ? { ...x, speed: 1 } : x))),
      },
      { type: "divider" },
      {
        label: t("从拼接序列移除"),
        icon: <Trash2 size={13} />,
        danger: true,
        onClick: () => setSequenceItems((prev) => prev.filter((x) => x.uid !== it.uid)),
      },
    ]);
  }

  const promptText = prompt.trim();
  const canGenerate = !prod.busy && !motionAgent.busy && !!promptText;
  const engineLabel = motionAgent.activeCliLabel
    ? t("当前 Agent：{cli}", { cli: motionAgent.activeCliLabel })
    : aiEngines
      ? tc(aiEngines.textToMotion.providers.find((p) => p.id === aiEngines.textToMotion.active)?.label) || t("本地动作库")
      : null;
  const libraryHead = (
    <div className="mo-lib-head">
      <span className="t">{t("动作库")}</span>
      <span className="count num">{formatNumber(motionAssets.length)}</span>
    </div>
  );
  const library = (
    <MotionLibrary
      assets={motionAssets}
      builtin={presets.filter((p) => p.bundled)}
      previewed={previewPreset?.id ?? null}
      onPreview={(preset) => {
        setSelectedPreset(preset.id);
        setPreviewPreset(preset);
      }}
      onAdd={(preset) => void addPreset(preset)}
      adding={prod.busy || presetFraction !== null}
      query={libQuery}
      onQuery={setLibQuery}
      category={libCat}
      onCategory={setLibCat}
      selected={previewPreset ? null : selectedCanonicalMotionId}
      onSelect={(id) => {
        setPreviewPreset(null);
        prod.setSelected(id);
      }}
      onAddToSequence={addToSequence}
      onDelete={(asset) => void handleDeleteMotion(asset)}
      rowProps={libraryRowProps}
      head={drawer === "library" ? undefined : libraryHead}
    />
  );

  const currentFrame = Math.round(displayTime * 30);
  // The same object while nothing in it changes: this renders on every played frame, and the viewer sets up its handles anew
  // for a new one.
  const poseGizmo = useMemo(() => ({
    enabled: Boolean(prod.selected) && gizmoEnabled,
    transformMode,
    lockLeftFoot,
    lockRightFoot,
    showCom,
    showTrajectories,
    showGhosting,
    hideHandlesWhilePlaying,
    trajectories,
    boneMap: stageRigMap,
  }), [prod.selected, gizmoEnabled, transformMode, lockLeftFoot, lockRightFoot, showCom, showTrajectories, showGhosting,
    hideHandlesWhilePlaying, trajectories, stageRigMap]);
  const rootLabel = styleRootMode === "in_place" ? t("原地") : t("真实位移");
  const boneCount = modelInfo?.bones.length ?? 0;
  const stageMeta = bytes ? (
    <>
      <span>{tRich("<num>{n}</num> 帧", { n: totalFrames, num: monoNum })}</span>
      <span>{" · "}<span className="num">30</span> FPS</span>
      {boneCount > 0 && <span>{" · "}{tRich("<num>{n}</num> 骨骼", { n: boneCount, num: monoNum })}</span>}
    </>
  ) : undefined;
  const notice = prod.error || prod.notice;

  return (
    <div className="dr mo-scope" style={{ display: "flex", flexDirection: "column" }}>
      <WorkflowLayer domain="motion" onAsset={(id) => prod.setSelected(id)}>
      <div
        ref={shellRef}
        className="work motion mo-root"
        style={{ flex: "1 1 0", height: "auto", gridTemplateColumns: columns.join(" "), gridTemplateRows: `minmax(0, 1fr) auto ${DESK_H}px`, gridTemplateAreas: areas }}
      >
        <Rail
          className="mo-rail"
          label={t("动作创建方式")}
          items={railItems}
          collapsed={railCollapsed}
          forced={railForced && !railPref}
          onCollapse={setRailPref}
        />

        {drawer && (
          <section className="plate drawer mo-drawer" aria-label={drawerTitle[drawer]}>
            <PlateHead
              title={drawerTitle[drawer]}
              count={drawer === "library" ? formatNumber(motionAssets.length) : undefined}
              onClose={() => setDrawer(null)}
              closeLabel={t("收起左侧面板")}
            />
            <div className="mo-drawer-body">
              {drawer === "template" && (
                <TemplatePane
                  presets={presets}
                  store={presetStore}
                  value={selectedPreset}
                  onChange={(id) => {
                    setSelectedPreset(id);
                    const found = presets.find((p) => p.id === id) ?? null;
                    setPreviewPreset(found);
                  }}
                  busy={prod.busy || presetFraction !== null}
                  fraction={presetFraction}
                  onAdd={(preset) => void addPreset(preset)}
                />
              )}
              {drawer === "video" && (
                <VideoPane
                  footLock={footLock}
                  onFootLock={setFootLock}
                  gvhmr={aiEngines ? aiEngines.videoMocap.gvhmrAvailable : null}
                  onVideo={(e) => void handleVideoUpload(e)}
                />
              )}
              {drawer === "import" && <ImportPane onMocap={(e) => void handleMocapUpload(e)} />}
              {drawer !== "library" && <div className="hair" />}
              {library}
            </div>
          </section>
        )}

        <MotionStage
          title={previewPreset ? motionTitle(presetName(previewPreset)) : selectedAsset ? motionTitle(selectedAsset.name) : t("示例 · 自然行走循环")}
          meta={stageMeta}
          progress={previewLoading ? t("正在载入预览…") : prod.progress || undefined}
          character={previewModelId || mannequin}
          characters={riggedModels.map((a) => ({ value: a.id, label: motionTitle(a.name) }))}
          onCharacter={(value) => {
            if (value === "female" || value === "male") {
              setPreviewModelId("");
              setMannequin(value);
            } else {
              handleSelectPreviewModel(value);
            }
          }}
          view={cameraPreset?.view ?? "iso"}
          onView={(view: CameraView) => setCameraPreset((prev) => ({ view, seq: (prev?.seq ?? 0) + 1 }))}
          viewsDisabled={!bytes}
          onExport={() => {
            if (previewPreset) {
              if (previewPreset.state === "login") {
                promptAccountLogin(t("导出云端动作「{name}」需要登录账号。", { name: presetName(previewPreset) }));
              } else if (previewPreset.state === "expired" || (previewPreset.state === "locked" && previewPreset.access === "plan")) {
                openPlansDialog();
              } else {
                void addPreset(previewPreset);
              }
              return;
            }
            setExportOpen(true);
          }}
          exportDisabled={!prod.selected && !previewPreset}
          onReview={prod.selected && !previewPreset ? () => {
            // The agent made or edited the motion; the workflow takes it from here (retarget, check, export).
            chosenWorkflow("motion", "action")
              .then((workflow) => startStudioRun(workflow, { motionId: prod.selected, ...(previewModelId ? { modelId: previewModelId } : { mannequin }) }))
              .catch((e) => prod.setError(e instanceof Error ? e.message : t("动作审核没有开始")));
          } : undefined}
        >
          <ModelViewer
            bytes={bytes}
            framingGroup={`${prod.selected ?? ""}:${previewModelId || mannequin}`}
            clipIndex={clipIndex}
            playing={playing}
            playbackRate={playbackRate}
            loopRange={loopRange}
            cameraPreset={cameraPreset}
            viewRequest={viewRequest}
            time={scrubTime}
            onTimeChange={setLiveTime}
            showSkeleton={showSkeleton}
            showGroundGrid={showGroundGrid}
            mannequinMode="none"
            hideOverlayControls={true}
            poseGizmo={poseGizmo}
            poseResetToken={poseResetToken}
            onSelectBone={(info) => {
              setSelectedBoneLabel(info?.label ?? null);
              if (info?.bone) setJoint(info.bone);
              if (info) {
                setPlaying(false);
                setScrubTime(displayTime);
                setEditFrame(Math.round(displayTime * 30));
              }
            }}
            onPoseCommit={handlePoseViewportCommit}
            onInfo={(info) => {
              setModelInfo(info);
              const frames = Math.max(10, Math.round((info.clipDurations?.[clipIndex] ?? 2) * 30));
              setTrimEnd(frames);
            }}
            onError={prod.setError}
            stageOverlays={bytes ? {
              readout: (
                <span className="stage-chip">
                  <span className="num">{frameLabel(currentFrame)}</span> · <span className="num">{formatFixed(displayTime, 2)} s</span>
                  {Boolean(prod.selected) && gizmoEnabled && stageRigMap && Object.keys(stageRigMap).length < 4 && (
                    <> · {t("未配置骨架映射，姿态手柄不可用")}</>
                  )}
                </span>
              ),
              buttons: (
                <>
                  <DisplayMenu options={displayOptions} pure={hideHandlesWhilePlaying} onPure={() => setHideHandlesWhilePlaying((v) => !v)} />
                  <button type="button" className="stage-btn" title={t("重置视角")} aria-label={t("重置视角")}
                    onClick={() => setViewRequest((r) => ({ kind: "reset", seq: (r?.seq ?? 0) + 1 }))}>
                    <RotateCcw className="i sm" />
                  </button>
                </>
              ),
              gridLabel: (
                <>
                  {contacts.some((c) => c.effector === "left_foot" || c.effector === "right_foot") && (
                    <span className="stage-chip">
                      <i className="mo-foot l" />{t("左脚着地")}
                      <i className="mo-foot r" />{t("右脚着地")}
                    </span>
                  )}
                  <span className="stage-chip">{t("根运动")} · {rootLabel}</span>
                </>
              ),
            } : undefined}
          />
          {!bytes && !previewPreset && sourceNeedsRigMap && !previewLoading ? (
            <div className="empty mo-empty" role="status">
              <div className="glyph"><Bone className="i" /></div>
              <div className="t">{t("这段动作还没有骨骼映射")}</div>
              <div className="b">{t("先为动作指定骨架标准或逐根选择骨骼，才能套到角色上预览。")}</div>
              <button type="button" className="btn btn-secondary has-icon" onClick={() => setRightTab("bind")}>
                <Bone className="i" />{t("设置骨骼映射")}
              </button>
            </div>
          ) : !bytes && (
            <div className="empty mo-empty" role="status">
              <div className="glyph"><Sparkles className="i" /></div>
              <div className="t">{previewLoading ? t("载入角色动作…") : t("选择一个动作开始")}</div>
              <div className="b">{previewLoading ? t("正在匹配角色骨架") : t("从动作库选择或用文字编排。")}</div>
            </div>
          )}
          {notice && (
            <div className={"toast mo-toast " + (prod.error ? "error" : "success")} role="status" aria-live="polite">
              {prod.error ? <AlertTriangle className="i" /> : <Sparkles className="i" />}
              <div className="fill"><div className="b">{notice}</div></div>
              <button type="button" className="ibtn" aria-label={t("关闭提示")} onClick={() => { prod.setError(""); prod.setNotice(""); }}>
                <X className="i sm" />
              </button>
            </div>
          )}
        </MotionStage>

        <WorkshopComposer
          className="mo-composer"
          workshop="motion"
          ariaLabel={t("动作 AI 指令栏")}
          placeholder={t("描述新建动作，或说明要修改当前动作哪里（如加快下砸、修复滑步）…")}
          placeholderNew={t("描述要全新创建的动作（不影响当前动作），由 Agent 用 IK 编排并审片…")}
          prompt={prompt}
          onPrompt={setPrompt}
          disabled={prod.busy}
          agent={motionAgent}
          activeTarget={
            selectedAsset
              ? {
                  key: selectedAsset.id,
                  label: motionTitle(selectedAsset.name),
                  badge: frameLabel(currentFrame),
                  title: motionTitle(selectedAsset.name),
                }
              : null
          }
          tags={
            selectedBoneLabel
              ? [{ key: "bone", label: selectedBoneLabel, onClear: () => setSelectedBoneLabel(null), clearLabel: t("取消骨骼焦点") }]
              : []
          }
          menuGroups={[
            ...(selectedAsset
              ? [{
                  label: t("快捷修改当前动作"),
                  items: [
                    { label: t("增强发力与停顿"), text: t("优化当前动作的发力节奏：加强蓄力前摇、打击阶段加速，并在命中后增加短暂冲击停顿与收招缓冲") },
                    { label: t("修复接地与滑步"), text: t("检查并修复当前动作的双脚接地与重心平衡，消除浮空、穿地和脚底滑步") },
                    { label: t("优化手臂与握姿"), text: t("调整当前动作的双臂轨迹与握持间距，消除僵硬感并增强躯干协同扭转") },
                    { label: t("精修当前帧姿态"), text: t("围绕当前第 {frame} 帧精修动作姿态与重心，让动作更自然有张力", { frame: frameLabel(currentFrame) }) },
                  ],
                }]
              : []),
            {
              label: t("示例描述"),
              items: QUICK_PROMPTS.map((q) => ({ label: QUICK_PROMPT_LABELS[q] ?? q, text: q })),
            },
          ]}
          onSubmit={(detached) => {
            const text = promptText;
            if (!text && motionAgent.attachments.length === 0) return;
            setPrompt("");
            void motionAgent.start(
              text,
              detached
                ? { createNew: true, targetModelId: previewModelId || undefined }
                : {
                    assetId: prod.selected || undefined,
                    assetName: selectedAsset ? motionTitle(selectedAsset.name) : undefined,
                    currentFrame,
                    currentTime: Number(displayTime.toFixed(3)),
                    totalFrames,
                    selectedBone: selectedBoneLabel || undefined,
                    targetModelId: previewModelId || undefined,
                  },
            );
          }}
        />

        <MotionInspector
          tab={rightTab}
          onTab={setRightTab}
          strip={inspStrip}
          onExpand={(tab) => {
            setRightTab(tab);
            setInspForced(true);
            setDrawer(null);
          }}
          hasMotion={!!prod.selected}
          busy={prod.busy}
          style={{
            speed: styleSpeed,
            amplitude: styleAmplitude,
            armSpace: styleArmSpace,
            posture: stylePosture,
            rootMode: styleRootMode,
            setSpeed: setStyleSpeed,
            setAmplitude: setStyleAmplitude,
            setArmSpace: setStyleArmSpace,
            setPosture: setStylePosture,
            setRootMode: setStyleRootMode,
            changed: hasStyleChanges,
            onApply: handleApplyStylize,
            onMirror: handleMirrorMotion,
          }}
          pose={{
            joint,
            joints,
            setJoint,
            boneLabel: selectedBoneLabel,
            rot: [rotX, rotY, rotZ],
            setRot: (axis, v) => (axis === 0 ? setRotX(v) : axis === 1 ? setRotY(v) : setRotZ(v)),
            frame: editFrame,
            onApply: handleEditMotion,
          }}
          hands={{
            left: leftHandPose,
            right: rightHandPose,
            setLeft: setLeftHandPose,
            setRight: setRightHandPose,
            antiClip,
            setAntiClip,
          }}
          blend={{
            overlayId: blendOverlayId,
            setOverlayId: setBlendOverlayId,
            mask: blendMask,
            setMask: setBlendMask,
            weight: blendWeight,
            setWeight: setBlendWeight,
            candidates: motionAssets.filter((a) => a.id !== prod.selected),
            onRun: handleBlendLayers,
          }}
          revisions={effectiveRevisions}
          selected={prod.selected}
          onSelectRevision={(id) => {
            setPreviewPreset(null);
            prod.setSelected(id);
          }}
          bind={{
            targetId: retargetModelId,
            onTarget: (nextId) => {
              setRetargetModelId(nextId);
              if (nextId) setPreviewModelId(nextId);
            },
            models: riggedModels,
            alignRestPose,
            setAlignRestPose,
            groundFeet,
            setGroundFeet,
            onRetarget: handleRetarget,
            rigMap: activeRigTargetId ? rigMapInfo : null,
            rigMapIsClip: Boolean(activeRigTargetId) && activeRigTargetId === prod.selected,
            draftMap: draftBoneMap,
            draftStandard: draftSkeletonStandard,
            setDraftStandard: setDraftSkeletonStandard,
            setDraftBone: (slot, bone) => setDraftBoneMap((prev) => ({ ...prev, [slot]: bone })),
            expanded: rigMapExpanded,
            setExpanded: setRigMapExpanded,
            busy: rigMapBusy,
            onSaveMap: () => void handleSaveRigMap(),
            onApplySpatialProposal: handleApplySpatialProposal,
          }}
          sequence={{
            items: sequenceItems,
            name: sequenceName,
            setName: setSequenceName,
            loop: sequenceLoop,
            setLoop: setSequenceLoop,
            motions: motionAssets,
            onAdd: addToSequence,
            onMove: moveSequenceItem,
            onPatch: (uid, patch) => setSequenceItems((prev) => prev.map((x) => (x.uid === uid ? { ...x, ...patch } : x))),
            onRemove: (uid) => setSequenceItems((prev) => prev.filter((x) => x.uid !== uid)),
            onItemMenu: openSequenceMenu,
            onRun: handleRunSequence,
          }}
          characterSet={
            <CharacterSetPanel
              set={characterSet}
              library={prod.allAssets}
              motions={motionAssets}
              busy={prod.busy}
              onBake={() => void bakeCharacterSet()}
              onDeliver={onDeliver}
            />
          }
        />

        <section className="plate mo-desk" aria-label={t("关键帧时间轴")}>
          <DopeSheet
            currentTime={displayTime}
            duration={duration}
            playing={playing}
            playbackRate={playbackRate}
            onPlaybackRate={setPlaybackRate}
            onTogglePlay={() => {
              if (playing) {
                setPlaying(false);
                setScrubTime(displayTime);
                setEditFrame(Math.round(displayTime * 30));
              } else {
                setScrubTime(undefined);
                setPlaying(true);
              }
            }}
            onScrub={(t) => {
              setPlaying(false);
              setScrubTime(t);
              setLiveTime(t);
              setEditFrame(Math.round(t * 30));
            }}
            trimStart={trimStart}
            trimEnd={trimEnd}
            onTrimRangeChange={(s, e) => {
              setTrimStart(s);
              setTrimEnd(e);
            }}
            onApplyTrim={() => handleTrimLoop(true)}
            gizmoEnabled={gizmoEnabled}
            onToggleGizmo={() => setGizmoEnabled((v) => !v)}
            transformMode={transformMode}
            onTransformMode={setTransformMode}
            lockLeftFoot={lockLeftFoot}
            lockRightFoot={lockRightFoot}
            onToggleLockLeft={() => setLockLeftFoot((v) => !v)}
            onToggleLockRight={() => setLockRightFoot((v) => !v)}
            autoPhysics={autoPhysics}
            onToggleAutoPhysics={() => setAutoPhysics((v) => !v)}
            physicsBlend={physicsBlend}
            onPhysicsBlend={setPhysicsBlend}
            sourceKeyframes={sourceKeyframes}
            editedKeys={poseOverrides}
            onMoveKeyFrame={handleMoveKeyFrame}
            onDeleteKeyFrame={handleDeleteKeyFrame}
            contacts={contacts}
            selectedBoneLabel={selectedBoneLabel}
            canUndo={undoStack.length > 0}
            canRedo={redoStack.length > 0}
            onUndo={() => {
              if (undoStack.length === 0) return;
              const prev = undoStack[undoStack.length - 1];
              setUndoStack((s) => s.slice(0, -1));
              setRedoStack((s) => [...s, poseOverrides]);
              setPoseOverrides(prev);
              setPoseResetToken((t) => t + 1);
            }}
            onRedo={() => {
              if (redoStack.length === 0) return;
              const next = redoStack[redoStack.length - 1];
              setRedoStack((s) => s.slice(0, -1));
              setUndoStack((s) => [...s, poseOverrides]);
              setPoseOverrides(next);
            }}
            onCommit={() => handleCommitMotionDoc(true)}
            onCommitCopy={() => handleCommitMotionDoc(false)}
            onClearKeys={() => {
              setPoseOverrides([]);
              setUndoStack([]);
              setRedoStack([]);
              setPoseResetToken((t) => t + 1);
            }}
            busy={prod.busy}
          />
        </section>

        <StatusSlot slot="selection">
          {selectedBoneLabel && (
            <span>{t("已选 {name}", { name: selectedBoneLabel })} · <span className="num">{frameLabel(editFrame)}</span></span>
          )}
        </StatusSlot>
        <StatusSlot slot="counts">
          <span className="mo-status-count">
            <Library className="i" />{t("动作库")} · {t("{n} 项", { n: motionAssets.length })} · <span className="num">30</span> FPS
          </span>
        </StatusSlot>
      </div>
      </WorkflowLayer>

      <MotionExportModal
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        selectedMotionId={prod.selected}
        motions={motionAssets}
        riggedModels={riggedModels}
        defaultModelId={previewModelId || retargetModelId}
        onNotice={prod.setNotice}
        onError={prod.setError}
      />
    </div>
  );
}
