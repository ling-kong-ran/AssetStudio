import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Bone,
  Eye,
  Film,
  FileUp,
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
import DopeSheet, { type ContactIntervalItem, type TrimEdit } from "./DopeSheet";
import ModelViewer, { type ModelInfo } from "./ModelViewer";
import MotionExportModal from "./MotionExportModal";
import { runNotice, WorkshopComposer } from "./WorkshopComposer";
import WorkflowLayer from "./workflow/WorkflowLayer";
import type { WorkflowRunDetail } from "./workflow/types";
import { startStudioRun } from "./workflow/start";
import { workflowWithoutForm } from "./workflow/definitions";
import { useMark } from "./workflow/Marks";
import { PoseRigController, type GizmoTransformMode, type JointPose, type PoseGizmoOptions } from "./poseGizmo";
import { JOINT_SLOTS, jointLabel, posedWith } from "./jointSlots";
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
import { formatFixed, formatNumber, tRich, useT } from "./i18n";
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
  type BoneReference,
  type MotionCategoryFilter,
  type MotionPreset,
  type RigMapInfo,
  type SequenceEntry,
} from "./motion/model";
import MotionLibrary from "./motion/MotionLibrary";
import { fetchPreset, openPlansDialog, presetErrorText, presetName, presetStateHint, promptAccountLogin, unlockPreset, usePresetList } from "./presets";
import { ImportPane, VideoPane, type MotionDrawerId } from "./motion/MotionDrawer";
import MotionStage, { DisplayMenu, type CameraView } from "./motion/MotionStage";
import MotionInspector, { type InspectorTab } from "./motion/MotionInspector";
import { TYPED_IN } from "./motion/controls";
import type { Piece } from "./motion/sequence";
import { checkDestination, initialPlayback, placement, sceneDestination } from "./motion/playback";
import CharacterSetPanel, { useCharacterSet } from "./motion/CharacterSet";
import { momentOf, sameBody, type MotionAt, type PoseKey, type Quat, type StageBody } from "./motion/poseKeys";
import { anglesOf, clipId, poseAt, turnedBy, usePoseKeys, type StageClip } from "./motion/usePoseKeys";
import "./motion/motion.css";

const NO_KEYS: PoseKey[] = [];

const DRAFT_KEY = "assetstudio.motion.draft.v1";
type MotionDraft = {
  sequenceName: string;
  sequenceItems: SequenceEntry[];
  sequenceLoop: boolean;
  sequenceLoopFrames: number;
};

function readMotionDraft(): Partial<MotionDraft> {
  try {
    const draft = JSON.parse(sessionStorage.getItem(projectDraftKey(DRAFT_KEY)) ?? "{}");
    return draft && Array.isArray(draft.sequenceItems) ? draft : {};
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
  sceneDocument,
  onSendToScene: _onSendToScene,
  onDeliver,
  openPresetsReq,
}: {
  sceneDocument: string;
  /** Show a finished character where models are delivered to the engines. */
  onDeliver?: (assetId: string) => void;
  onSendToScene?: (assetId: string, name: string) => void;
  openPresetsReq?: { seq: number; presetId?: string } | null;
}) {
  const t = useT();
  const prod = useProduction("motion", (id) => mark.set(id));
  const [draft] = useState(readMotionDraft);
  const [prompt, setPrompt] = useState("");
  const [footLock, setFootLock] = useState(true);
  const [bytes, setBytes] = useState<ArrayBuffer | null>(null);
  const [previewPreset, setPreviewPreset] = useState<MotionPreset | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [revisions, setRevisions] = useState<AssetRevision[]>([]);
  const [playing, setPlaying] = useState(true);
  const [playbackRate, setPlaybackRate] = useState(1);
  const clipIndex = 0;
  const [scrubTime, setScrubTime] = useState<number | undefined>(undefined);
  const [cameraPreset, setCameraPreset] = useState<{ view: "iso" | "front" | "side" | "back"; seq: number } | null>(
    null,
  );
  const [hideHandlesWhilePlaying, setHideHandlesWhilePlaying] = useState(true);

  // Library UI filters
  const [drawer, setDrawer] = useState<MotionDrawerId | null>("library");
  const [libQuery, setLibQuery] = useState("");
  const [libCat, setLibCat] = useState<MotionCategoryFilter>("all");
  const { presets, error: presetError, skipped: presetsSkipped, reload: reloadPresets } = usePresetList<MotionPreset>("/production/presets?family=motion", "/production/presets?family=motion&bundledOnly=true");
  const [fetching, setFetching] = useState<{ id: string; fraction: number } | null>(null);
  // The preset the settings asked to open: shown as soon as the list has it.
  const [wantedPreset, setWantedPreset] = useState<string | null>(null);
  const [aiEngines, setAiEngines] = useState<AiEngineStatus | null>(null);

  // Viewport preview & rig mapping
  const [mannequin, setMannequin] = useState<"female" | "male">("female");
  const [previewModelId, setPreviewModelId] = useState("");
  const [previewReloadSeq, setPreviewReloadSeq] = useState(0);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [retargetModelId, setRetargetModelId] = useState("");
  const [sceneIntent, setSceneIntent] = useState<{ source: string; open: boolean; target: ReturnType<typeof sceneDestination> } | null>(null);
  const sceneNow = useRef(sceneDocument);
  useLayoutEffect(() => { sceneNow.current = sceneDocument; }, [sceneDocument]);
  const sendAttempt = useRef(0);
  const [alignRestPose, setAlignRestPose] = useState(true);
  const [groundFeet, setGroundFeet] = useState(true);
  const [showSkeleton, setShowSkeleton] = useState(false);
  const [showGroundGrid, setShowGroundGrid] = useState(true);
  const [rigMapInfo, setRigMapInfo] = useState<RigMapInfo | null>(null);
  const [stageRig, setStageRig] = useState<{ body: StageBody; nodes: Record<string, number> } | null>(null);
  const [shownBody, setShownBody] = useState<StageBody | null>(null);
  const [draftBoneMap, setDraftBoneMap] = useState<Record<string, BoneReference>>({});
  const rigSelection = useRef(0);
  const [draftSkeletonStandard, setDraftSkeletonStandard] = useState<string>("");
  const [rigMapExpanded, setRigMapExpanded] = useState(false);
  const [rigMapBusy, setRigMapBusy] = useState(false);

  // Timeline, Gizmo & Physics
  const [liveTime, setLiveTime] = useState(0);
  const [trimRange, setTrimRange] = useState<[number, number] | null>(null);
  const [gizmoEnabled, setGizmoEnabled] = useState(true);
  const [transformMode, setTransformMode] = useState<GizmoTransformMode>("translate");
  const [lockLeftFoot, setLockLeftFoot] = useState(true);
  const [lockRightFoot, setLockRightFoot] = useState(true);
  const [showCom, setShowCom] = useState(true);
  const [showTrajectories, setShowTrajectories] = useState(true);
  const [showGhosting, setShowGhosting] = useState(false);
  /** The chosen joint, by its slot in the rig map. */
  const [joint, setJoint] = useState<string | null>(null);
  /** The chosen span of time, in frames. */
  const [timeRange, setTimeRange] = useState<[number, number] | null>(null);
  const [contacts, setContacts] = useState<ContactIntervalItem[]>([]);
  const [sourceKeyframes, setSourceKeyframes] = useState<number[]>([]);
  const [sourceNeedsRigMap, setSourceNeedsRigMap] = useState(false);
  const [bodyNeedsRigMap, setBodyNeedsRigMap] = useState(false);

  // What is on the stage: one motion on one body. Everything that shows, changes or saves a motion goes by these.
  const stageClip = useMemo<StageClip>(
    () => (previewPreset ? { presetId: previewPreset.id } : prod.selected ? { assetId: prod.selected } : { sample: "walk" }),
    [previewPreset, prod.selected],
  );
  const stageAsset = previewPreset ? "" : prod.selected;
  useEffect(() => {
    setSceneIntent((value) => value?.source === stageAsset ? value : null);
    return () => { sendAttempt.current++; };
  }, [stageAsset]);
  const mark = useMark(projectDraftKey("asset-studio.mark.motion"), stageAsset);
  const body = useMemo<StageBody>(
    () => (previewModelId && !previewPreset ? { modelId: previewModelId } : { mannequin }),
    [previewModelId, previewPreset, mannequin],
  );
  const stageRigMap = stageRig?.body === body && shownBody === body ? stageRig.nodes : null;
  const poseKeys = usePoseKeys(previewReloadSeq, prod.setError, (job) => prod.resume(job, t("应用视口姿态修改")));
  /** The keys are not part of the picture: the viewer lays them on. */
  const [keysOn, setKeysOn] = useState(false);
  /** The next motion on the stage is the saved version of the one there now. */
  const saved = useRef(false);
  const [framing, setFraming] = useState("");
  const motionAt = useRef<MotionAt | null>(null);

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

  // Layer blend (progressive disclosure)
  const [blendOverlayId, setBlendOverlayId] = useState("");
  const [blendMask, setBlendMask] = useState<"upper_body" | "right_arm" | "left_arm" | "full">("upper_body");
  const [blendWeight, setBlendWeight] = useState(1.0);

  // Phase 2 Motion Sequencer
  const [sequenceItems, setSequenceItems] = useState<SequenceEntry[]>(draft.sequenceItems ?? []);
  const [sequenceName, setSequenceName] = useState(draft.sequenceName ?? t("连续组合动作"));
  const [sequenceLoop, setSequenceLoop] = useState(draft.sequenceLoop ?? false);
  const [sequenceLoopFrames, setSequenceLoopFrames] = useState(draft.sequenceLoopFrames ?? 8);

  useEffect(() => {
    try {
      sessionStorage.setItem(projectDraftKey(DRAFT_KEY), JSON.stringify({ sequenceName, sequenceItems, sequenceLoop, sequenceLoopFrames }));
    } catch {
      // Editing remains available when browser storage is disabled.
    }
  }, [sequenceName, sequenceItems, sequenceLoop, sequenceLoopFrames]);

  const showFinishedRun = async (run: WorkflowRunDetail) => {
    const kept = poseKeys.dirty && !!run.assetId && run.assetId !== stageAsset;
    // It is on the stage before the library has it, and what is sent meanwhile changes it.
    if (run.assetId) mark.set(run.assetId);
    await prod.refresh(run.assetId || undefined);
    if (run.assetId) prod.setSelected(run.assetId);
    setPreviewReloadSeq((s) => s + 1);
    window.dispatchEvent(new CustomEvent("studio-assets-changed"));
    prod.setNotice([runNotice(run, t("动作已更新")), kept && t("没有应用的姿态修改留在原来的版本上，回到那个版本就能接着改")].filter(Boolean).join(" · "));
  };

  useEffect(() => {
    if (!openPresetsReq) return;
    setDrawer("library");
    setLibQuery("");
    setLibCat("all");
    setWantedPreset(openPresetsReq.presetId ?? null);
    reloadPresets();
  }, [openPresetsReq, reloadPresets]);

  // Another motion was chosen, or a preset just became one of the library's: the stage shows that one.
  useEffect(() => setPreviewPreset(null), [prod.selected]);

  useEffect(() => {
    const found = presets.find((p) => p.id === wantedPreset);
    if (!found) return;
    setPreviewPreset(found);
    setWantedPreset(null);
  }, [presets, wantedPreset]);

  /** Brings a built-in motion that is only online onto this computer. */
  async function downloadPreset(preset: MotionPreset) {
    if (preset.state !== "download" || !preset.assetId) return;
    setFetching({ id: preset.id, fraction: 0 });
    try {
      await fetchPreset(preset.assetId, (fraction) => setFetching({ id: preset.id, fraction }));
    } finally {
      setFetching(null);
    }
    reloadPresets();
  }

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
      await downloadPreset(preset);
    } catch (err) {
      prod.setError(presetErrorText(err));
      return;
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

  // Effect 1: another motion on the stage, or the same one anew: the view starts over, and its history and analysis are loaded.
  // The saved version of a motion whose keys were changed goes on where the person was.
  useEffect(() => {
    let alive = true;
    if (!prod.loaded && !prod.selected) return;
    if (!saved.current) {
      setScrubTime(undefined);
      setLiveTime(0);
      setJoint(null);
      setTimeRange(null);
      setFraming(clipId(stageClip));
      if (stageAsset) {
        setBytes(null);
        setModelInfo(null);
      }
    }
    saved.current = false;
    setTrimRange(null);
    setStyleSpeed(1.0);
    setStyleAmplitude(1.0);
    setStyleArmSpace(0.0);
    setStylePosture(0.0);
    setSourceRootMode("in_place");
    setStyleRootMode("in_place");
    setRevisions([]);
    setContacts([]);
    setSourceKeyframes([]);
    setSourceNeedsRigMap(false);
    if (!stageAsset) return () => { alive = false; };
    fetchAssetHistory(stageAsset)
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
      trajectories?: { hips?: Array<[number, number, number]> };
      contacts?: ContactIntervalItem[];
      keyframes?: number[];
      needsRigMap: boolean;
    }>(
      "/production/motion/analyze/" +
        encodeURIComponent(stageAsset) +
        "?clipIndex=" +
        encodeURIComponent(String(clipIndex)),
    )
      .then((info) => {
        if (!alive) return;
        setSourceNeedsRigMap(info.needsRigMap);
        setContacts(Array.isArray(info.contacts) ? info.contacts : []);
        setSourceKeyframes(Array.isArray(info.keyframes) ? info.keyframes : []);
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
          setContacts([]);
          setSourceKeyframes([]);
          prod.setError(messageOf(err));
        }
      });
    return () => {
      alive = false;
    };
  }, [prod.loaded, stageClip, previewReloadSeq, clipIndex]);

  const hasSliderDiff =
    Math.abs(styleSpeed - 1) > 0.01 ||
    Math.abs(styleAmplitude - 1) > 0.01 ||
    Math.abs(styleArmSpace) > 0.01 ||
    Math.abs(stylePosture) > 0.01;
  const hasStyleChanges = hasSliderDiff || styleRootMode !== sourceRootMode;

  // Effect 2: live-fetch the retargeted + stylized preview GLB whenever clip, character, hand pose,
  // anti-clip, style sliders, or 根运动 (原地 / 真实位移) changes — without blanking the viewport!
  useEffect(() => {
    let alive = true;
    if (!prod.loaded && !prod.selected) return;
    const delayMs = hasSliderDiff ? 140 : 0;
    const timer = window.setTimeout(async () => {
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
      if (hasStyleChanges) {
        previewQuery +=
          "&speed=" + encodeURIComponent(styleSpeed.toFixed(2)) +
          "&amplitude=" + encodeURIComponent(styleAmplitude.toFixed(2)) +
          "&armSpace=" + encodeURIComponent(styleArmSpace.toFixed(2)) +
          "&posture=" + encodeURIComponent(stylePosture.toFixed(2)) +
          "&rootMotionMode=" + encodeURIComponent(styleRootMode);
      }
      try {
        // A style is worked out from the saved motion, keys and all.
        const layered = !hasStyleChanges && (await poseKeys.layered(stageClip));
        if (!alive) return;
        const previewPath = previewPreset
          ? "/production/motion/presets/" +
            encodeURIComponent(previewPreset.id) +
            "/preview?mannequin=" +
            encodeURIComponent(mannequin) +
            handQuery +
            "&antiClip=" +
            (antiClip ? "true" : "false")
          // Nothing chosen: the stage walks the bundled sample, which needs no account.
          : "/production/motion/preview/" + (prod.selected ? encodeURIComponent(prod.selected) : "sample-walk-cycle") + previewQuery +
            (layered ? "&withoutKeys=true" : "");
        const [buf, show] = await Promise.all([apiBytes(previewPath), poseKeys.open(stageClip, body)]);
        if (!alive) return;
        show();
        setKeysOn(layered);
        setBodyNeedsRigMap(false);
        setBytes(buf);
        setShownBody(body);
      } catch (err) {
        if (!alive) return;
        // A picture of another motion or body must not stay under the name of this one.
        if (!ready) setBytes(null);
        const unmapped = errorCode(err) === "RIG_MAP_REQUIRED" ? errorPayload(err)?.assetId : null;
        if (unmapped && (unmapped === stageAsset || unmapped === body.modelId)) {
          // Not a failure: the stage says what this clip or character needs first and leads there.
          setBytes(null);
          setSourceNeedsRigMap(unmapped === stageAsset);
          setBodyNeedsRigMap(unmapped !== stageAsset);
        } else prod.setError(messageOf(err));
      } finally {
        if (alive) setPreviewLoading(false);
      }
    }, delayMs);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [
    prod.loaded,
    stageClip,
    body,
    previewReloadSeq,
    poseKeys.dirty && poseKeys.savedWithMore,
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
    setStageRig(null);
    apiJson<{ effectiveNodes: Record<string, number> }>(body.modelId
      ? "/production/motion/rig-map/" + encodeURIComponent(body.modelId)
      : "/production/motion/mannequins/" + body.mannequin + "/rig-map")
      .then((info) => { if (alive) setStageRig({ body, nodes: info.effectiveNodes }); })
      .catch((err) => { if (alive) prod.setError(messageOf(err)); });
    return () => { alive = false; };
  }, [body, previewReloadSeq]);

  useEffect(() => {
    let alive = true;
    rigSelection.current++;
    setRigMapInfo(null);
    setDraftBoneMap({});
    setDraftSkeletonStandard("");
    if (!activeRigTargetId) {
      return;
    }
    apiJson<NonNullable<typeof rigMapInfo>>(
      "/production/motion/rig-map/" + encodeURIComponent(activeRigTargetId),
    )
      .then((info) => {
        if (!alive) return;
        setRigMapInfo(info);
        if (Object.keys(info.mappingIssues).length) setRigMapExpanded(true);
        setDraftBoneMap(info.savedMap);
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
      rigSelection.current++;
    };
  }, [activeRigTargetId]);

  // Space plays and pauses, W moves, E turns, K sets a key, Escape lets go of the joint, Ctrl+Z / Ctrl+Y undo and redo.
  const onShortcut = useRef<(e: KeyboardEvent) => void>(() => undefined);
  onShortcut.current = (e) => {
    const target = e.target as HTMLElement | null;
    if (target?.closest?.(TYPED_IN) || document.querySelector("[aria-modal]")) return;
    const key = e.key.toLowerCase();
    if (e.code === "Space") {
      if (target?.closest?.("input")) return; // it switches a check box
      e.preventDefault();
      togglePlay();
    } else if (e.ctrlKey || e.metaKey) {
      if (key !== "z" && key !== "y") return;
      e.preventDefault();
      if (key === "y" || e.shiftKey) poseKeys.redo();
      else poseKeys.undo();
    } else if (!e.altKey) {
      if (key === "w") setTransformMode("translate");
      else if (key === "e") setTransformMode("rotate");
      else if (key === "k") keyHere();
      else if (key === "escape") setJoint(null);
    }
  };
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => onShortcut.current(e);
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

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
    const known = new Map(revisions.map((r) => [r.asset, r]));
    for (const item of (stageAsset && motionHistoryById.get(stageAsset)) || []) {
      if (known.has(item.id)) continue;
      known.set(item.id, {
        id: item.revisionId || item.id,
        asset: item.id,
        parent: item.parentAssetId ?? null,
        operation: item.operation ?? "import",
        name: item.name,
        source: item.source,
        created: item.createdAt ?? 0,
      });
    }
    return [...known.values()].sort((a, b) => a.created - b.created);
  }, [motionHistoryById, stageAsset, revisions]);

  const riggedModels = prod.allAssets
    .filter((a) => a.id !== prod.selected && (a.category === "rigged_char" || a.category === "character_anim"))
    .sort((a, b) => (a.category === "rigged_char" ? 0 : 1) - (b.category === "rigged_char" ? 0 : 1));

  const duration = modelInfo?.clipDurations?.[clipIndex] ?? 2;
  const totalFrames = Math.max(1, Math.round(duration * 30));
  const [trimStart, trimEnd] = trimRange ?? [0, totalFrames];
  const displayTime = scrubTime !== undefined ? scrubTime : liveTime;
  /** The person picks a motion of the library as what the next request changes. */
  const pickMotion = (id: string) => {
    setPreviewPreset(null);
    mark.set(id);
    prod.setSelected(id);
  };
  const loopRange: [number, number] | null =
    trimStart > 0 || trimEnd < totalFrames ? [trimStart / 30, Math.min(duration, trimEnd / 30)] : null;

  // ---------- posing ----------
  const stage = poseKeys.stage;
  const ready = Boolean(bytes && stage && clipId(stage.clip) === clipId(stageClip) && sameBody(stage.body, body));
  // A motion of a single pose has no frame after the first, though the time line draws one.
  const currentFrame = Math.min(ready ? stage!.lastFrame : totalFrames, Math.round(displayTime * 30));
  const span = useMemo(() => ({ fps: 30, lastFrame: stage?.lastFrame ?? 0, loop: stage?.loop ?? false }), [stage]);
  const joints = useMemo(() => {
    const known = JOINT_SLOTS.filter((slot) => stage?.joints.includes(slot));
    return [...known, ...(stage?.joints ?? []).filter((slot) => !known.includes(slot))];
  }, [stage]);
  const lockedPreset = previewPreset ? presetStateHint(previewPreset) : "";
  /** Why the motion on the stage cannot be posed now. */
  const poseBlocked = lockedPreset
    ? t("这段动作现在只能看，不能修改：{reason}", { reason: lockedPreset })
    : hasStyleChanges
      ? t("正在预览调校，应用或复位后才能摆姿势")
      : ready && !joints.length
        ? t("这段动作和角色没有共同的关节，不能摆姿势")
        : null;
  const posable = ready && !poseBlocked && !poseKeys.saving && !poseKeys.waiting;
  const poseOf = (slot: string) => motionAt.current && poseAt(slot, currentFrame, keysOn ? poseKeys.keys : NO_KEYS, motionAt.current, span);
  const pose = posable && joint && !playing
    ? poseOf(joint)
    : null;
  const keyedHere = poseKeys.keys.filter((key) => joint && posedWith(joint).includes(key.bone) && momentOf(key.frame, span) === momentOf(currentFrame, span));

  function scrubTo(seconds: number) {
    setPlaying(false);
    setScrubTime(seconds);
    setLiveTime(seconds);
  }

  function togglePlay() {
    if (playing) scrubTo(currentFrame / 30);
    else {
      setScrubTime(undefined);
      setPlaying(true);
    }
  }

  // What is picked inside a motion of the library marks it: the next request is about that.
  const markStage = () => { if (stageAsset) mark.set(stageAsset); };
  function chooseJoint(slot: string | null) {
    setJoint(slot);
    if (!slot) return;
    markStage();
    if (playing) scrubTo(currentFrame / 30);
  }
  function chooseRange(range: [number, number] | null) {
    setTimeRange(range);
    if (range) markStage();
  }
  const secondsAt = (at: number) => Number(Math.min(duration, at / 30).toFixed(3));

  function handlePoseCommit(poses: JointPose[]) {
    scrubTo(currentFrame / 30);
    poseKeys.set(currentFrame, poses);
  }

  /** Holds the pose the chosen joint has at this frame. Only the hips have a place of their own. */
  function keyHere() {
    if (!joint || !pose || keyedHere.length) return;
    const poses = posedWith(joint).filter((slot) => joints.includes(slot)).map((slot) => ({ bone: slot, pose: poseOf(slot)! }));
    poseKeys.set(currentFrame, poses.map(({ bone, pose: { rotation, translation } }) => ({ bone, rotation, translation: bone === "hips" ? translation : null })));
  }

  function setAngle(axis: 0 | 1 | 2, degrees: number) {
    if (!joint || !pose) return;
    const angles = anglesOf(pose.motion, pose.rotation);
    angles[axis] = degrees;
    poseKeys.set(currentFrame, [{ bone: joint, rotation: turnedBy(pose.motion, angles), translation: null }], `${joint} ${currentFrame}`);
  }

  /** Everything but saving starts from the saved motion, so changes that are not saved come first. */
  function hasUnsaved(): boolean {
    if (poseKeys.dirty) prod.setError(t("先应用或放弃未保存的姿态修改，再做这一步"));
    return poseKeys.dirty;
  }

  async function saveKeys(replaceSource: boolean) {
    const request = poseKeys.request(styleRootMode, replaceSource);
    if (!request || !posable) return;
    const clip = stageClip;
    poseKeys.saves(clip, "");
    try {
      if (previewPreset) await downloadPreset(previewPreset);
    } catch (err) {
      poseKeys.saves(clip, null);
      prod.setError(presetErrorText(err));
      return;
    }
    poseKeys.saves(clip, await prod.start(poseKeys.physics.on ? t("应用关键帧与物理校正") : t("应用视口姿态修改"), ...request));
  }

  useEffect(() => {
    if (!prod.ended) return;
    const { id, assetId } = prod.ended, clip = poseKeys.settle(id, assetId !== null);
    if (assetId && prod.ended.after !== undefined) {
      setSceneIntent(null);
      try {
        const send = placement(prod.ended.after, sceneNow.current);
        dispatchSendAssetToScene({ kind: "motion", id: assetId, name: send.name }, send.open);
      } catch (error) { prod.setError(messageOf(error)); }
    }
    if (!clip || !assetId || clip !== clipId(stageClip)) return;
    // Keys that change nothing give the same motion again, whose document is another one now.
    if (clip === clipId({ assetId })) setPreviewReloadSeq((n) => n + 1);
    else saved.current = true;
  }, [prod.ended]);
  // One job is watched at a time, and the one that is over is settled by now: a job that was left has its turn.
  useEffect(() => { if (!prod.busy) poseKeys.takeUpGone(); }, [prod.busy]);

  async function restoreVersion(id: string) {
    if (!stageAsset || hasUnsaved()) return;
    try {
      const { asset } = await apiJson<{ asset: ProductionAsset }>("/production/motion/versions/" + encodeURIComponent(id) + "/restore", jsonPost({ inPlaceOf: stageAsset }));
      mark.set(asset.id);
      window.dispatchEvent(new CustomEvent("studio-assets-changed", { detail: { selectAssetId: asset.id } }));
      prod.setNotice(t("已换回这个版本；刚才的版本留在修订历史里"));
    } catch (err) {
      prod.setError(messageOf(err));
    }
  }

  function handleSelectPreviewModel(modelId: string) {
    prod.setError("");
    setPreviewModelId(modelId);
    if (modelId) setRetargetModelId(modelId);
  }

  function handleApplyStylize(replaceSource: boolean) {
    if (!stageAsset || hasUnsaved()) return;
    void prod.start(
      t("应用实时动作风格与根运动调校"),
      "/production/motion/stylize/" + encodeURIComponent(stageAsset),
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

  function handleTrimLoop(edit: TrimEdit) {
    if (!stageAsset || hasUnsaved() || hasStyleChanges) return;
    void prod.start(
      edit.loopBlendFrames ? t("裁切时间区间并无缝循环") : t("裁切"),
      "/production/motion/trim/" + encodeURIComponent(stageAsset),
      jsonPost({ ...edit, clipIndex }),
    );
  }

  function handleMirrorMotion() {
    if (!stageAsset || hasUnsaved()) return;
    void prod.start(
      t("一键左右对称镜像"),
      "/production/motion/mirror/" + encodeURIComponent(stageAsset),
      jsonPost({}),
    );
  }

  function handleBlendLayers() {
    if (!stageAsset || !blendOverlayId || hasUnsaved()) return;
    void prod.start(
      t("上下身分层融合"),
      "/production/motion/blend",
      jsonPost({
        baseAssetId: stageAsset,
        overlayAssetId: blendOverlayId,
        mask: blendMask,
        weight: blendWeight,
        clipIndex,
      }),
    );
  }

  async function inspectStandard(standard: string) {
    const targetId = activeRigTargetId;
    if (!targetId || rigMapBusy || targetId !== rigMapInfo?.modelId) return;
    const selection = rigSelection.current;
    setRigMapBusy(true);
    try {
      const info = await apiJson<RigMapInfo>(
        "/production/motion/rig-map/" + encodeURIComponent(targetId) + "?skeletonStandard=" + encodeURIComponent(standard),
      );
      if (selection !== rigSelection.current) return;
      setRigMapInfo(info);
      setDraftSkeletonStandard(standard);
      if (Object.keys(info.mappingIssues).length) setRigMapExpanded(true);
    } catch (err) {
      prod.setError(messageOf(err));
    } finally {
      setRigMapBusy(false);
    }
  }

  async function handleSaveRigMap() {
    const targetId = activeRigTargetId;
    if (!targetId || rigMapBusy || targetId !== rigMapInfo?.modelId) return;
    const selection = rigSelection.current;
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
      if (selection !== rigSelection.current) return;
      setRigMapInfo(info);
      setDraftBoneMap(info.savedMap);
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

  async function handleRetarget() {
    if (!stageAsset || !retargetModelId || hasUnsaved()) return;
    const target = riggedModels.find((asset) => asset.id === retargetModelId);
    if (!target) {
      prod.setError(t("请选择目标角色模型"));
      return;
    }
    const send = sceneIntent?.source === stageAsset ? sceneIntent : null;
    if (send) {
      try { checkDestination(send.target, sceneDocument); }
      catch (error) { setSceneIntent(null); prod.setError(messageOf(error)); return; }
    }
    await prod.start(
      t("保存绑定角色成品至 3D 模型库"),
      "/production/motion/retarget/" + encodeURIComponent(stageAsset),
      jsonPost({
        modelId: retargetModelId,
        alignRestPose,
        groundFeet,
        // Binding saves the preview, including the end of a one-shot. A loop is a separate edit.
        loopBlendFrames: 0,
        boneMap: rigMapInfo?.modelId === retargetModelId && activeRigTargetId === retargetModelId
          && Object.keys(draftBoneMap).length ? draftBoneMap : undefined,
        leftHandPose: leftHandPose || null,
        rightHandPose: rightHandPose || null,
        antiClip,
      }),
      send ? { kind: "addActor", ...send.target, name: motionTitle(target.name), open: send.open } : undefined,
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

  function handleRunSequence(clips: Piece[]) {
    if (!clips.length) return;
    void prod.start(
      clips.length === 1 ? t("提取动作片段") : t("多段动作无缝拼接"),
      "/production/motion/sequence",
      jsonPost({
        name: sequenceName.trim() || t("连续组合动作"),
        clips,
        loopBlendFrames: sequenceLoop ? sequenceLoopFrames : 0,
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

  const displayOptions: Array<{ id: string; label: string; hint: string; on: boolean; toggle: () => void }> = [
    { id: "skeleton", label: t("骨架"), hint: t("播放时也显示骨骼；暂停时一直显示"), on: showSkeleton, toggle: () => setShowSkeleton((v) => !v) },
    { id: "grid", label: t("地面网格"), hint: t("地面参考线"), on: showGroundGrid, toggle: () => setShowGroundGrid((v) => !v) },
    { id: "traj", label: t("运动轨迹"), hint: t("手、脚与重心的运动路径"), on: showTrajectories, toggle: () => setShowTrajectories((v) => !v) },
    { id: "com", label: t("重心"), hint: t("重心位置与平衡范围"), on: showCom, toggle: () => setShowCom((v) => !v) },
    { id: "ghost", label: t("前后残影"), hint: t("显示前后几帧的姿态"), on: showGhosting, toggle: () => setShowGhosting((v) => !v) },
  ];
  const selectedAsset = allMotionAssets.find((a) => a.id === stageAsset);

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
    { id: "video", icon: <Video className="i" />, label: t("视频动捕"), tip: t("从视频提取动作"), active: drawer === "video", drawer: true, onClick: () => toggleDrawer("video") },
    { id: "import", icon: <FileUp className="i" />, label: t("导入"), tip: t("导入动捕文件"), active: drawer === "import", separated: true, drawer: true, onClick: () => toggleDrawer("import") },
  ];
  const drawerTitle: Record<MotionDrawerId, string> = {
    library: t("动作库"),
    video: t("视频动捕"),
    import: t("导入"),
  };

  async function sendMotion(asset: ProductionAsset, open: boolean) {
    if (hasUnsaved()) return;
    const attempt = ++sendAttempt.current, target = sceneDestination(sceneDocument);
    prod.setError("");
    try {
      const { hasMesh } = await initialPlayback(asset.id);
      if (attempt !== sendAttempt.current) return;
      checkDestination(target, sceneNow.current);
      if (hasMesh) {
        setSceneIntent(null);
        dispatchSendAssetToScene({ kind: "motion", id: asset.id, name: motionTitle(asset.name) }, open);
        return;
      }
      // A skeleton-only clip has no surface to display or export in the director. Ask for
      // an actual target and send the result of this specific binding job, never the source.
      pickMotion(asset.id);
      setSceneIntent({ source: asset.id, open, target });
      setRightTab("bind");
      if (inspStrip) {
        setDrawer(null);
        setInspForced(true);
      }
    } catch (error) {
      if (attempt === sendAttempt.current) prod.setError(messageOf(error));
    }
  }

  const libraryRowProps = (asset: ProductionAsset) => ({
    draggable: true,
    onDragStart: (e: React.DragEvent<HTMLDivElement>) => {
      startStudioDrag(e, { kind: "motion", id: asset.id, name: cleanMotionTitle(asset.name) });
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
        { label: t("预览此动作"), icon: <Eye size={13} />, onClick: () => pickMotion(asset.id) },
        {
          label: t("发送到场景合成（并切换）"),
          icon: <Film size={13} />,
          onClick: () => sendMotion(asset, true),
        },
        {
          label: t("加入场景合成（留在本页）"),
          icon: <Layers size={13} />,
          onClick: () => sendMotion(asset, false),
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
      { label: t("打开源动作"), icon: <Eye size={13} />, onClick: () => pickMotion(it.assetId) },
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

  const libraryHead = (
    <div className="mo-lib-head">
      <span className="t">{t("动作库")}</span>
      <span className="count num">{formatNumber(motionAssets.length)}</span>
    </div>
  );
  const library = (
    <MotionLibrary
      assets={motionAssets}
      presets={presets}
      presetError={presetError}
      presetsSkipped={presetsSkipped}
      previewed={previewPreset?.id ?? null}
      onPreview={setPreviewPreset}
      onAdd={(preset) => void addPreset(preset)}
      adding={prod.busy || fetching !== null}
      fetching={fetching}
      query={libQuery}
      onQuery={setLibQuery}
      category={libCat}
      onCategory={setLibCat}
      selected={previewPreset ? null : selectedCanonicalMotionId}
      onSelect={pickMotion}
      onAddToSequence={addToSequence}
      onDelete={(asset) => void handleDeleteMotion(asset)}
      rowProps={libraryRowProps}
      head={drawer === "library" ? undefined : libraryHead}
    />
  );

  // The same object while nothing in it changes: this renders on every played frame, and the viewer sets up its handles anew
  // for a new one.
  const poseGizmo = useMemo<PoseGizmoOptions>(() => ({
    enabled: posable && gizmoEnabled,
    bones: showSkeleton ? "always" : gizmoEnabled ? "paused" : "never",
    transformMode,
    lockLeftFoot,
    lockRightFoot,
    showCom,
    showTrajectories,
    showGhosting,
    hideHandlesWhilePlaying,
    boneMap: stageRigMap,
    joints,
    selected: joint,
    keys: keysOn ? poseKeys.keys : NO_KEYS,
    ...span,
  }), [posable, gizmoEnabled, showSkeleton, transformMode, lockLeftFoot, lockRightFoot, showCom, showTrajectories, showGhosting,
    hideHandlesWhilePlaying, stageRigMap, joints, joint, keysOn, poseKeys.keys, span]);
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
      <WorkflowLayer domain="motion" onAsset={(id) => prod.setSelected(id)} onFinished={(run) => void showFinishedRun(run)}>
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
          character={body.modelId ?? mannequin}
          // A built-in motion is only shown on the mannequins until it is in the library.
          characters={previewPreset ? [] : riggedModels.map((a) => ({ value: a.id, label: motionTitle(a.name) }))}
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
            if (!hasUnsaved()) setExportOpen(true);
          }}
          exportDisabled={!stageAsset && !previewPreset}
          onReview={stageAsset ? () => {
            if (hasUnsaved()) return;
            // The agent made or edited the motion; the workflow takes it from here (retarget, check, export).
            workflowWithoutForm("motion")
              .then((workflow) => startStudioRun(workflow, { deliver: { assetId: stageAsset, ...body } }))
              .catch((e) => prod.setError(e instanceof Error ? e.message : t("动作审核没有开始")));
          } : undefined}
        >
          <ModelViewer
            bytes={bytes}
            framingGroup={`${framing}:${body.modelId ?? mannequin}`}
            clipIndex={clipIndex}
            playing={playing}
            playbackRate={playbackRate}
            loopRange={loopRange}
            cameraPreset={cameraPreset}
            viewRequest={viewRequest}
            time={scrubTime}
            onTimeChange={setLiveTime}
            showSkeleton={showSkeleton && !stageRigMap}
            showGroundGrid={showGroundGrid}
            mannequinMode="none"
            hideOverlayControls={true}
            poseGizmo={poseGizmo}
            onSelectBone={chooseJoint}
            onPoseCommit={handlePoseCommit}
            motionAt={motionAt}
            onInfo={setModelInfo}
            onError={prod.setError}
            stageOverlays={bytes ? {
              readout: (
                <span className="stage-chip">
                  <span className="num">{frameLabel(currentFrame)}</span> · <span className="num">{formatFixed(displayTime, 2)} s</span>
                  {gizmoEnabled && poseBlocked && <> · {poseBlocked}</>}
                  {!poseBlocked && poseKeys.dirty && (poseKeys.savedWithMore || poseKeys.physics.on) && <> · {t("物理校正在保存时计算，画面上先不显示")}</>}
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
          {!bytes && (sourceNeedsRigMap || bodyNeedsRigMap) && !previewLoading ? (
            <div className="empty mo-empty" role="status">
              <div className="glyph"><Bone className="i" /></div>
              <div className="t">{sourceNeedsRigMap ? t("这段动作还没有骨骼映射") : t("这个角色还没有骨骼映射")}</div>
              <div className="b">{sourceNeedsRigMap
                ? t("先为动作指定骨架标准或逐根选择骨骼，才能套到角色上预览。")
                : t("先为角色指定骨架标准或逐根选择骨骼，动作才能套上去，关节才能摆姿势。")}</div>
              <button type="button" className="btn btn-secondary has-icon" onClick={() => setRightTab("bind")}>
                <Bone className="i" />{t("设置骨骼映射")}
              </button>
            </div>
          ) : !bytes && (
            <div className="empty mo-empty" role="status">
              <div className="glyph"><Sparkles className="i" /></div>
              <div className="t">{previewLoading ? t("载入角色动作…") : t("选择一个动作开始")}</div>
              <div className="b">{previewLoading ? t("正在匹配角色骨架") : t("从动作库选择，或用文字描述来生成。")}</div>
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
          placeholder={t("说明要怎么改这个动作（如加快下砸、修复滑步）…")}
          placeholderNew={t("描述要新建的动作…")}
          prompt={prompt}
          onPrompt={setPrompt}
          disabled={prod.busy}
          context={{ targetModelId: body.modelId }}
          markContext={{
            assetId: stageAsset,
            assetName: selectedAsset ? motionTitle(selectedAsset.name) : undefined,
            currentTime: Number(displayTime.toFixed(3)),
            joints: joint ? [joint] : undefined,
            span: timeRange ? { from: secondsAt(timeRange[0]), to: secondsAt(timeRange[1]) } : undefined,
          }}
          mark={mark}
          item={selectedAsset ? { id: selectedAsset.id, label: motionTitle(selectedAsset.name), badge: frameLabel(currentFrame) } : null}
          things={[
            ...(joint ? [{ key: "joint", label: jointLabel(joint), onClear: () => setJoint(null) }] : []),
            ...(timeRange ? [{ key: "span", label: t("{from}–{to} 秒", { from: formatFixed(secondsAt(timeRange[0]), 2), to: formatFixed(secondsAt(timeRange[1]), 2) }), onClear: () => setTimeRange(null) }] : []),
          ]}
          onClearThings={() => { setJoint(null); setTimeRange(null); }}
          notice={poseKeys.dirty || hasStyleChanges ? { label: t("未存的修改不会带上"), title: t("AI 从存下的版本改起。要带上现在的修改，请先存下来。") } : undefined}
          menuGroups={[
            ...(mark.on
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
          hasMotion={!!stageAsset}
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
            blocked: previewPreset ? t("内置动作加入动作库后才能调校") : poseKeys.dirty ? t("先应用或放弃未保存的姿态修改，再调校") : null,
            onApply: handleApplyStylize,
            onMirror: handleMirrorMotion,
          }}
          pose={{
            joint,
            joints,
            setJoint: chooseJoint,
            angles: pose && anglesOf(pose.motion, pose.rotation as Quat),
            setAngle,
            onAngleDone: poseKeys.endStep,
            frame: currentFrame,
            lastFrame: totalFrames,
            keyed: keyedHere.length > 0,
            onKey: keyHere,
            onRemoveKey: () => poseKeys.remove(keyedHere),
            range: timeRange,
            setRange: chooseRange,
            notes: [
              poseBlocked,
              poseKeys.doc?.keysInClip ? t("这段动作里已经合并了以前的姿态修改，不能再单独调整；新的关键帧叠加在它上面") : null,
              poseKeys.absent > 0 ? t("有 {n} 个关键帧落在这个角色没有的关节上，会照样保留", { n: formatNumber(poseKeys.absent) }) : null,
            ].filter((note): note is string => Boolean(note)),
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
            candidates: motionAssets.filter((a) => a.id !== stageAsset),
            onRun: handleBlendLayers,
          }}
          revisions={effectiveRevisions}
          selected={stageAsset}
          onRestoreRevision={(id) => void restoreVersion(id)}
          onSelectRevision={pickMotion}
          bind={{
            targetId: retargetModelId,
            scene: sceneIntent?.source === stageAsset ? { open: sceneIntent.open, cancel: () => setSceneIntent(null) } : null,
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
            rigMap: activeRigTargetId === rigMapInfo?.modelId ? rigMapInfo : null,
            rigMapIsClip: Boolean(activeRigTargetId) && activeRigTargetId === prod.selected,
            draftMap: draftBoneMap,
            draftStandard: draftSkeletonStandard,
            setDraftStandard: (value) => void inspectStandard(value),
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
            loopFrames: sequenceLoopFrames,
            setLoopFrames: setSequenceLoopFrames,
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
            onTogglePlay={togglePlay}
            onScrub={scrubTo}
            trimStart={trimStart}
            trimEnd={trimEnd}
            onTrimRangeChange={(s, e) => setTrimRange([s, e])}
            onApplyTrim={handleTrimLoop}
            trimBlocked={!stageAsset ? t("先加入动作库，再裁切")
              : hasStyleChanges ? t("正在预览调校，应用或复位后才能裁切")
              : poseKeys.dirty ? t("先应用或放弃未保存的姿态修改，再做这一步")
              : !bytes || previewLoading || !modelInfo ? t("正在载入预览…")
              : duration <= 0 ? t("裁切需要至少两帧") : null}
            gizmoEnabled={gizmoEnabled}
            onToggleGizmo={() => setGizmoEnabled((v) => !v)}
            transformMode={joint ? PoseRigController.modeFor(joint, transformMode, joints) : transformMode}
            onTransformMode={setTransformMode}
            lockLeftFoot={lockLeftFoot}
            lockRightFoot={lockRightFoot}
            onToggleLockLeft={() => setLockLeftFoot((v) => !v)}
            onToggleLockRight={() => setLockRightFoot((v) => !v)}
            autoPhysics={poseKeys.physics.on}
            onToggleAutoPhysics={() => poseKeys.setPhysics({ on: !poseKeys.physics.on })}
            physicsBlend={poseKeys.physics.blend}
            onPhysicsBlend={(blend) => poseKeys.setPhysics({ blend })}
            sourceKeyframes={sourceKeyframes}
            keys={poseKeys.keys}
            span={span}
            joint={joint}
            canEdit={posable}
            canKey={Boolean(pose) && !keyedHere.length}
            onKeyHere={keyHere}
            onMoveKeys={poseKeys.move}
            onCopyKeys={poseKeys.copy}
            onDeleteKeys={poseKeys.remove}
            onReach={poseKeys.reach}
            range={timeRange}
            onRange={chooseRange}
            contacts={contacts}
            dirty={poseKeys.dirty}
            savesCopy={!stageAsset}
            canUndo={poseKeys.canUndo && !poseKeys.saving}
            canRedo={poseKeys.canRedo && !poseKeys.saving}
            onUndo={poseKeys.undo}
            onRedo={poseKeys.redo}
            onCommit={() => void saveKeys(true)}
            onCommitCopy={() => void saveKeys(false)}
            onClearKeys={poseKeys.discard}
            busy={prod.busy || poseKeys.saving}
          />
        </section>

        <StatusSlot slot="selection">
          {joint && (
            <span>{t("已选 {name}", { name: jointLabel(joint) })} · <span className="num">{frameLabel(currentFrame)}</span></span>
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
