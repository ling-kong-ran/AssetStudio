import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  ImagePlus,
  LayoutGrid,
  Loader2,
  Maximize2,
  Play,
  Trash2,
  X,
} from "lucide-react";
import { createPortal } from "react-dom";
import { apiBytes, apiJson, post } from "./coreApi";
import { formatFixed, formatList, formatNumber, formatRelativeTime, t, useT } from "./i18n";
import { ConceptUploadCheck } from "./model/ConceptDraftCard";
import "./reference3d.css";

type Stage = "queued" | "preparing" | "review" | "checking" | "generating" | "building" | "completed" | "failed";
type Method = "local" | "tripo_web" | "tripo";
const METHOD_ORDER: Method[] = ["local", "tripo_web", "tripo"];
type Verdict = "consistent" | "minor_inconsistency" | "inconsistent";

interface ViewScore {
  geometry?: number | null;
  iou?: number | null;
  boundaryF?: number | null;
  appearance?: number | null;
  structure?: number | null;
  overall?: number | null;
  /** construction: the model was built from this view; held_out: it never saw it */
  role?: "construction" | "held_out" | "unspecified";
}

interface StageScores {
  geometryScore?: number | null;
  appearanceScore?: number | null;
  structureScore?: number | null;
  overallScore?: number | null;
}

interface Hint {
  view?: string;
  kind?: "missing" | "excess" | string;
  areaPct?: number;
  u?: number;
  v?: number;
}

type IsoCheck = { view: string; silhouetteIoU: number; missingPct?: number; excessPct?: number };

interface GlbDelivery {
  meshCount: number;
  structure?: { distinctPivotCount?: number };
  perViewIoU?: Record<string, number>;
  heldOut?: IsoCheck | null;
  mappedTextureAreaPct?: number;
  texturedAreaPct?: number;
  surfaceMaterials?: {
    projectedAreaPct: number;
    inferredAreaPct: number;
    roughnessAreaPct: number;
    metallicAreaPct: number;
    normalAreaPct: number;
  };
}

export interface Reference3DJob {
  id: string;
  name: string;
  stage: Stage;
  createdAt: number;
  startedAt?: number;
  finishedAt?: number;
  error?: string;
  referenceUrl: string;
  kind?: "concept";
  sourceUrl?: string;
  viewUrls?: Record<string, string>;
  conceptWarnings?: string[];
  conceptMethod?: string;
  editedViews?: string[];
  parts?: { id: string; color?: string; visibleIn?: string[]; symmetricX?: boolean }[];
  referenceSize?: [number, number];
  params?: { targetLength?: number | null; method?: "auto" | Method };
  /** "hull" is the old Blender workflow. Keep its original reports in history. */
  method?: Method | "hull";
  stats?: {
    triangles: number;
    isWatertight?: boolean;
    perViewIoU?: Record<string, number>;
    textureCount?: number;
    textureCoveragePct?: number;
    targetLength?: number;
  };
  audit?: {
    method?: "component_loft" | "visual_hull" | "byte_copy";
    pairCount?: number;
    delivery?: GlbDelivery | null;
    constructionViews?: string[];
    unobservedViews?: string[];
    inferredViews?: string[];
    heldOut?: IsoCheck | null;
  } | null;
  warnings?: string[];
  tripo?: {
    status?: string;
    progress?: number;
    taskId?: string;
    model?: string;
    creditsConsumed?: number | null;
    via?: "web";
    assetId?: string;
    inputUrl?: string;
  };
  base?: { triangles?: number } | null;
  referenceCheck?: {
    verdict?: Verdict;
    geometryCeiling?: number;
    summary?: string;
    worstView?: string;
    crossViewAspectErrorPct?: number;
    sheetUrl?: string;
  };
  scores?: StageScores & {
    geometryCeiling?: number | null;
    geometryVsCeiling?: number | null;
    /** views the headline scores (the model never saw them); empty = all views count */
    heldOutViews?: string[];
    constructionScore?: number | null;
    isoScored?: boolean;
  };
  perView?: Record<string, ViewScore>;
  hints?: Hint[];
  timingsS?: Record<string, number>;
  summary?: string;
  renderUrls?: Record<string, string>;
  fidelitySheetUrl?: string;
  assetId?: string | null;
}

const ACTIVE: Stage[] = ["queued", "preparing", "checking", "generating", "building"];
const isActive = (j?: Reference3DJob | null) => !!j && ACTIVE.includes(j.stage);
// iso first: when it is scored it is the view the model never saw, so it carries the headline
const VIEW_ORDER = ["iso", "top", "side", "front"] as const;
const RENDER_ORDER = ["iso", "top", "front", "side"] as const;
const PANEL_ORDER = ["iso", "top", "front", "right"] as const;
const LOCAL_VIEWS = ["front", "right", "top", "back", "left", "bottom"];

const TEXT = {
    get title() { return t("参考图建模"); },
    get concept() { return t("单张概念图"); },
    get sheetMode() { return t("已有四视图"); },
    get conceptIntro() { return t("根据概念图推算多视图，逐张确认或替换后再将模型入库。"); },
    get conceptDrop() { return t("点击、拖入或粘贴概念图"); },
    get conceptHint() { return t("PNG / JPG / WebP · 主体完整，背景简洁"); },
    get prepare() { return t("生成多视图预览"); },
    get preparing() { return t("正在生成视图，可能需要几分钟。"); },
    get building() { return t("正在本机处理已确认的视图"); },
    get reviewReady() { return t("待确认"); },
    get reviewTitle() { return t("确认建模视图"); },
    get reviewNoteConcept() { return t("以下视图根据单图推算。请核对背面、比例和遮挡处，原图不能独立验证这些细节。"); },
    get approve() { return t("确认视图并本地建模"); },
    get undo() { return t("撤销"); },
    get source() { return t("原概念图"); },
    get parts() { return t("跨视图匹配的色块"); },
    get textures() { return t("贴图"); },
    get coverage() { return t("贴图覆盖率"); },
    get areaNote() { return t("具有有效基础色贴图坐标的表面积占比"); },
    get projected() { return t("原图投影"); },
    get synthesized() { return t("推断补全"); },
    get finish() { return t("材质贴图覆盖率"); },
    get finishLabels() { return [t("粗糙度"), t("金属度"), t("法线")]; },
    get finishNote() { return t("按网格表面积统计。推断区域含镜像和采样补色。材质参数为估算值。"); },
    get delivery() { return t("最终 GLB 检查"); },
    get meshes() { return t("网格节点"); },
    get pivots() { return t("不同轴心"); },
    get pivotNote() { return t("请在引擎中验证各部件能否独立运动。"); },
    pairCount(n: number) { return t("对称候选 · {n} 对", { n }); },
    get deliveryIoU() { return t("导出模型的轮廓交并比 (IoU)"); },
    get loft() { return t("本地分件放样"); },
    get hull() { return t("本地轮廓交集"); },
    get inferred() { return t("推算视图"); },
    get readyToReview() { return t("查看待确认的视图"); },
    get drawnViews() { return t("图像模型推算的视图"); },
    get estimate() { return t("本地轮廓推算"); },
    get sourceOnly() { return t("由单张概念图推算，未提供独立验收视图。"); },
    get viewSheet() { return t("查看多视图预览"); },
    get route() { return t("本机离线"); },
    get remote() { return t("联网生成"); },
    get sub() { return t("三视图决定外形，斜视图用于复核。凹槽、遮挡面和细小结构仍需人工检查。"); },
    get method() { return t("生成方式"); },
    get methods() { return { local: [t("本地重建"), t("在本机生成 GLB 草模，图片不上传，无需 API 或点数。")], tripo_web: [t("Tripo 网页版"), t("通过桌面版向 Tripo 上传斜视图，消耗网页账号额度。")], tripo: [t("Tripo API"), t("向 Tripo 上传斜视图，消耗单独购买的 API 额度。")] } as Record<Method, [string, string]>; },
    get confirmRemote() { return t("同意本次上传斜视图并使用 Tripo 额度"); },
    get checking() { return t("正在检查渠道状态…"); },
    get build() { return t("建模"); },
    get check() { return t("复核"); },
    get length() { return t("最长边 (m)"); },
    get optional() { return t("可选"); },
    get lengthHint() { return t("最长边须大于 0.05 米且不超过 500 米"); },
    get report() { return t("建模阶段的轮廓交并比"); },
    get consistency() { return t("只衡量输入轮廓的自洽度，不计入验收。"); },
    get review() { return t("斜视复核"); },
    get reviewNote() { return t("用估计的相机角度比较投影轮廓。重叠比例不能代表实物还原率。"); },
    get noReview() { return t("缺少有效的斜视复核结果，请在视窗中检查外形。"); },
    get unseen() { return t("未观测"); },
    get watertight() { return t("网格封闭"); },
    get openMesh() { return t("网格未封闭"); },
    get aspect() { return t("比例偏差"); },
    get inspect() { return t("查看参考图与三视图自检"); },
    get localStart() { return t("在本机重建 GLB"); },
    get localReady() { return t("本地草模已入库"); },
    get done() { return t("已入库"); },
    get tripoMissing() { return t("还没有配置 Tripo API Key"); },
    get legacyMethod() { return t("旧任务"); },
    get tripoSetup() { return t("去填写"); },
    get desktopMissing() { return t("没有连上 AssetStudio 桌面版：网页版需要打开桌面版（在桌面版里登录 Tripo）"); },
    get webHint() { return t("如果 Tripo 窗口要求登录或提示点击按钮，请在桌面版里操作"); },
    get tripoStatus() { return { uploading: t("上传斜视图"), queued: t("Tripo 排队中"), running: t("Tripo 生成中"), success: t("下载模型"), downloaded: t("已下载"), waiting_desktop: t("等桌面版接手"), web_running: t("Tripo 网页版生成中") } as Record<string, string>; },
    get credits() { return t("Tripo 额度"); },
    get tripoInput() { return t("Tripo 输入"); },
    get drop() { return t("拖入、粘贴或点击选择四视图"); },
    get dropHint() { return t("PNG / JPG / WebP，四个视图排成 2×2"); },
    get replace() { return t("更换"); },
    get name() { return t("名称"); },
    get namePh() { return t("可不填，默认用图片文件名"); },
    get start() { return t("开始生成"); },
    get starting() { return t("提交中…"); },
    get steps() { return { local: [t("检查三视图比例"), t("重建网格与复核轮廓")], tripo_web: [t("参考图自检"), t("Tripo 网页版生成"), t("对齐与评分")], tripo: [t("参考图自检"), t("Tripo 生成"), t("对齐与评分")] } as Record<Method, string[]>; },
    get queued() { return t("排队中"); },
    get elapsed() { return t("已用时"); },
    get verdict() { return { consistent: t("三视图一致"), minor_inconsistency: t("三视图略有出入"), inconsistent: t("三视图互相矛盾") }; },
    get ceiling() { return t("参考图可达上限"); },
    get geometry() { return t("几何"); },
    get appearance() { return t("外观"); },
    get structure() { return t("轮廓结构"); },
    get overall() { return t("综合"); },
    get ofCeiling() { return t("达到上限的"); },
    get orthoGeometry() { return t("三视图几何"); },
    get overallHeld() { return t("综合 · 未见视图"); },
    heldOutNote(held: string, score: string) { return t("综合分只计模型没见过的视图（{held}）。建模所用的视图天然吻合，自洽度 {score}，不计入综合。", { held, score }); },
    get roleHeld() { return t("未见"); },
    get roleBuilt() { return t("建模用"); },
    get perView() { return t("逐视图"); },
    get view() { return { top: t("俯视"), side: t("侧视"), right: t("右视"), front: t("正视"), iso: t("斜视"), left: t("左视"), back: t("后视"), bottom: t("仰视") } as Record<string, string>; },
    get renders() { return t("渲染结果"); },
    get sheet() { return t("对比图（参考 · 渲染 · 差异）"); },
    get hints() { return t("主要差异"); },
    get missing() { return t("缺失"); },
    get excess() { return t("多出"); },
    get openViewer() { return t("在视窗中查看"); },
    get delete() { return t("删除"); },
    get history() { return t("最近任务"); },
    get empty() { return t("还没有任务"); },
    get failed() { return t("生成失败"); },
    get tris() { return t("三角面"); },
    get pos() { return { top: t("上部"), middle: t("中部"), bottom: t("下部"), left: t("左", { _: "position" }), center: t("中", { _: "position" }), right: t("右", { _: "position" }) }; },
};

function useAuthedImage(route?: string | null): { src: string | null; failed: boolean } {
  const [src, setSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    setSrc(null);
    setFailed(false);
    if (!route) return;
    let alive = true;
    let url: string | undefined;
    apiBytes(route)
      .then((buf) => {
        if (!alive) return;
        url = URL.createObjectURL(new Blob([buf], { type: "image/png" }));
        setSrc(url);
      })
      .catch(() => {
        if (alive) {
          setSrc(null);
          setFailed(true);
        }
      });
    return () => {
      alive = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [route]);
  return { src, failed };
}

function AuthedImg({ route, alt, className, onOpen }: { route?: string | null; alt: string; className?: string; onOpen?: (src: string) => void }) {
  const t = useT();
  const { src, failed } = useAuthedImage(route);
  if (failed) {
    return (
      <div className={`r3d-img-ph ${className ?? ""}`} role="alert" aria-label={alt}>
        <span>{t("图像读取失败")}</span>
      </div>
    );
  }
  if (!src) {
    return (
      <div className={`r3d-img-ph ${className ?? ""}`} aria-label={alt}>
        <Box size={16} />
      </div>
    );
  }
  if (!onOpen) return <img src={src} alt={alt} className={className} />;
  return (
    <button type="button" className={`r3d-img-btn ${className ?? ""}`} onClick={() => onOpen(src)} title={alt}>
      <img src={src} alt={alt} />
      <span className="r3d-img-zoom" aria-hidden>
        <Maximize2 size={12} />
      </span>
    </button>
  );
}

const fmt = (v?: number | null, d = 1) => (typeof v === "number" && Number.isFinite(v) ? formatFixed(v, d) : "—");

function ViewOverlap({ values, labels }: { values: Record<string, number>; labels: Record<string, string> }) {
  const scores: Record<string, number> = { ...values, right: values.right ?? values.side };
  return (
    <dl className="r3d-iou">
      {LOCAL_VIEWS.filter((key) => Number.isFinite(scores[key])).map((key) => (
        <div key={key}><dt>{labels[key]}</dt><dd>{fmt(scores[key], 2)}%</dd></div>
      ))}
    </dl>
  );
}

function tone(score?: number | null): "good" | "ok" | "weak" | "none" {
  if (typeof score !== "number") return "none";
  return score >= 92 ? "good" : score >= 80 ? "ok" : "weak";
}

function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result));
    r.onerror = () => reject(r.error ?? new Error("read failed"));
    r.readAsDataURL(file);
  });
}

function timeAgo(ts: number): string {
  const s = Math.max(0, Date.now() / 1000 - ts);
  if (s < 60) return t("刚刚");
  if (s < 3600) return formatRelativeTime(-Math.floor(s / 60), "minute");
  if (s < 86400) return formatRelativeTime(-Math.floor(s / 3600), "hour");
  return formatRelativeTime(-Math.floor(s / 86400), "day");
}

export default function Reference3DPanel({
  active = true,
  onReviewDraft,
  onSelectAsset,
  onNotice,
  onError,
}: {
  /** The panel stays mounted (so a running job keeps polling); paste is only taken while it is shown. */
  active?: boolean;
  onReviewDraft?: (draft: { jobId: string; name: string } | null) => void;
  onSelectAsset?: (assetId: string) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
}) {
  const t = useT();
  const tx = TEXT;
  const fileRequest = useRef(0);
  const [preview, setPreview] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [length, setLength] = useState("");
  const [concept, setConcept] = useState(true);
  const [refresh, setRefresh] = useState(0);
  const [edits, setEdits] = useState<Record<string, Record<string, string>>>({});
  const [reading, setReading] = useState(false);
  const [inspecting, setInspecting] = useState<string | null>(null);
  const reviewFocus = useRef(true);
  const [method, setMethod] = useState<Method>("local");
  const [confirmed, setConfirmed] = useState(false);
  const [tripoReady, setTripoReady] = useState<boolean | null>(null);
  const [webReady, setWebReady] = useState<boolean | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [jobs, setJobs] = useState<Reference3DJob[]>([]);
  const [pollError, setPollError] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());
  const inputRef = useRef<HTMLInputElement>(null);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;
  const onNoticeRef = useRef(onNotice);
  onNoticeRef.current = onNotice;

  const selected = useMemo(() => jobs.find((j) => j.id === selectedId) ?? jobs[0] ?? null, [jobs, selectedId]);
  const onReviewDraftRef = useRef(onReviewDraft);
  onReviewDraftRef.current = onReviewDraft;
  useEffect(() => {
    onReviewDraftRef.current?.(active && selected?.stage === "review"
      ? { jobId: selected.id, name: selected.name }
      : null);
  }, [active, selected?.id, selected?.name, selected?.stage]);
  const local = method === "local";
  const providerReady = method === "tripo_web" ? webReady : tripoReady;
  const validLength = !length || (Number(length) > 0.05 && Number(length) <= 500);
  const canStart = !!preview && !submitting && validLength && (local || (confirmed && providerReady === true));
  const isCheckView = (key: string) => local ? key === "iso" : key !== "iso";
  const panelLabel = (key: string) => `${tx.view[key]} · ${isCheckView(key) ? tx.check : tx.build}`;
  const delivery = selected?.audit?.delivery;
  const maps = delivery?.surfaceMaterials;
  const held = delivery?.heldOut ?? selected?.audit?.heldOut;
  const coverage = delivery?.mappedTextureAreaPct ?? delivery?.texturedAreaPct ?? selected?.stats?.textureCoveragePct;

  // The MCP process can submit a concept while this drawer is open. Keep one
  // queue poll for both entry points and notice transitions just once.
  const revision = useRef(0);
  const previousStages = useRef(new Map<string, Stage>());
  const hasActive = jobs.some(isActive);
  const reviewJobs = jobs.filter((j) => j.stage === "review");
  const pending = reviewJobs.find((j) => j.id !== selected?.id);
  const changes = selected ? edits[selected.id] ?? {} : {};
  useEffect(() => {
    if (active) reviewFocus.current = true;
  }, [active]);
  useEffect(() => {
    const update = () => {
      setRefresh((n) => n + 1);
      reviewFocus.current = true;
    };
    window.addEventListener("studio-reference-updated", update);
    window.addEventListener("studio-project-changed", update);
    window.addEventListener("studio-project-items-changed", update);
    return () => {
      window.removeEventListener("studio-reference-updated", update);
      window.removeEventListener("studio-project-changed", update);
      window.removeEventListener("studio-project-items-changed", update);
    };
  }, []);
  useEffect(() => {
    if (!active && !hasActive) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    async function tick() {
      const generation = revision.current;
      try {
        const res = await apiJson<{ jobs: Reference3DJob[] }>("/production/reference3d/jobs");
        if (!cancelled && generation === revision.current) {
          const fresh = res.jobs ?? [];
          if (reviewFocus.current) {
            const next = fresh.find((j) => j.stage === "review" || j.stage === "preparing");
            if (next) setSelectedId(next.id);
            reviewFocus.current = false;
          }
          for (const j of fresh) {
            const last = previousStages.current.get(j.id);
            if (!last || last === j.stage) continue;
            if (j.stage === "completed") {
              window.dispatchEvent(new CustomEvent("studio-assets-changed", {
                detail: j.assetId ? { selectAssetId: j.assetId } : undefined,
              }));
              const result = j.method === "local" ? tx.localReady : `${tx.overall} ${fmt(j.scores?.overallScore)}`;
              onNoticeRef.current?.(`${j.name} · ${result}`);
            } else if (j.stage === "failed") {
              onErrorRef.current?.(j.error || tx.failed);
            } else if (j.stage === "review") {
              onNoticeRef.current?.(`${j.name} · ${tx.readyToReview}`);
            }
          }
          previousStages.current = new Map(fresh.map((j) => [j.id, j.stage]));
          setJobs(fresh);
          setPollError("");
        }
      } catch (err) {
        if (!cancelled) setPollError(err instanceof Error ? err.message : String(err));
      }
      if (!cancelled) timer = setTimeout(tick, hasActive ? 1700 : 3500);
    }
    void tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [active, hasActive, refresh, t]);

  function trackJob(job: Reference3DJob) {
    revision.current++;
    previousStages.current.set(job.id, job.stage);
    setJobs((prev) => [job, ...prev.filter((j) => j.id !== job.id)]);
    setSelectedId(job.id);
  }

  // A provider becoming available must never change the selected generation route.
  const loadCaps = useCallback(async () => {
    try {
      const res = await apiJson<{ tripo?: { configured?: boolean }; tripoWeb?: { desktopOnline?: boolean } }>(
        "/production/reference3d/capabilities",
      );
      const api = !!res.tripo?.configured;
      const web = !!res.tripoWeb?.desktopOnline;
      setTripoReady(api);
      setWebReady(web);
    } catch {
      setTripoReady(null);
      setWebReady(null);
    }
  }, []);
  useEffect(() => {
    if (!active) {
      setMethod("local");
      setConfirmed(false);
      return;
    }
    if (local) return;
    void loadCaps();
    const id = window.setInterval(() => void loadCaps(), 8000);
    const onKeys = () => void loadCaps();
    window.addEventListener("studio-ai-keys-changed", onKeys);
    return () => {
      window.clearInterval(id);
      window.removeEventListener("studio-ai-keys-changed", onKeys);
    };
  }, [active, local, loadCaps]);

  useEffect(() => {
    if (!isActive(selected)) return;
    const id = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(id);
  }, [selected?.id, selected?.stage]);

  useEffect(() => {
    if (!lightbox) return;
    const close = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightbox(null);
    };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [lightbox]);

  const pickFile = useCallback(
    async (f: File | null | undefined) => {
      if (!f) return;
      if (!/^image\/(png|jpe?g|webp)$/i.test(f.type)) {
        onErrorRef.current?.(t("请选择 PNG、JPG 或 WebP 图片"));
        return;
      }
      if (f.size > 25 * 1024 * 1024) {
        onErrorRef.current?.(t("参考图超过 25 MB"));
        return;
      }
      const request = ++fileRequest.current;
      setConfirmed(false);
      setPreview(null);
      try {
        const data = await fileToDataUrl(f);
        if (request !== fileRequest.current) return;
        setPreview(data);
        setName((current) => current || f.name.replace(/\.[^.]+$/, "").slice(0, 60));
      } catch {
        onErrorRef.current?.(t("无法读取图片"));
      }
    },
    [t],
  );

  useEffect(() => {
    if (!active) return;
    const onPaste = (e: ClipboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && /^(INPUT|TEXTAREA)$/.test(target.tagName)) return;
      const item = Array.from(e.clipboardData?.items ?? []).find((i) => i.type.startsWith("image/"));
      const f = item?.getAsFile();
      if (f) {
        e.preventDefault();
        void pickFile(f);
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [active, pickFile]);

  const onDrop = (e: DragEvent<HTMLElement>) => {
    e.preventDefault();
    setDragOver(false);
    void pickFile(e.dataTransfer.files?.[0]);
  };

  async function start() {
    if (!canStart) return;
    setSubmitting(true);
    setConfirmed(false);
    try {
      const res = await apiJson<{ ok: boolean; job: Reference3DJob }>(
        concept ? "/production/reference3d/concept" : "/production/reference3d/start",
        post({
          imageBase64: preview,
          name: name.trim(),
          ...(concept ? {} : { method }),
          targetLength: length ? Number(length) : null,
        }),
      );
      trackJob(res.job);
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  function setMode(next: boolean) {
    if (next === concept) return;
    fileRequest.current++;
    setConcept(next);
    setMethod("local");
    setConfirmed(false);
    setName("");
    setPreview(null);
  }

  async function editView(jobId: string, view: string, file: File | null) {
    setReading(true);
    try {
      if (file && file.size > 25 * 1024 * 1024) throw new Error(t("图片超过 25 MB"));
      const url = file ? await fileToDataUrl(file) : "";
      setEdits((prev) => {
        const next = { ...prev[jobId] };
        if (url) next[view] = url;
        else delete next[view];
        return { ...prev, [jobId]: next };
      });
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      setReading(false);
    }
  }

  async function approve(jobId: string) {
    if (submitting || reading) return;
    setSubmitting(true);
    try {
      const res = await apiJson<{ job: Reference3DJob }>(
        `/production/reference3d/jobs/${encodeURIComponent(jobId)}/approve`, post({ replacements: edits[jobId] ?? {} }),
      );
      trackJob(res.job);
      setEdits(({ [jobId]: _, ...rest }) => rest);
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    } finally {
      setSubmitting(false);
    }
  }

  async function remove(job: Reference3DJob) {
    try {
      await apiJson(`/production/reference3d/jobs/${encodeURIComponent(job.id)}`, { method: "DELETE" });
      revision.current++;
      setEdits(({ [job.id]: _, ...rest }) => rest);
      setJobs((prev) => prev.filter((j) => j.id !== job.id));
      if (selectedId === job.id) setSelectedId(null);
    } catch (err) {
      onErrorRef.current?.(err instanceof Error ? err.message : String(err));
    }
  }

  const hintText = (h: Hint) => {
    const v = h.v ?? 0.5;
    const u = h.u ?? 0.5;
    const row = v < 0.34 ? tx.pos.top : v > 0.66 ? tx.pos.bottom : tx.pos.middle;
    const col = u < 0.34 ? tx.pos.left : u > 0.66 ? tx.pos.right : tx.pos.center;
    const where = t("{col}{row}", { col, row });
    return `${tx.view[h.view ?? ""] ?? h.view} · ${where} · ${h.kind === "excess" ? tx.excess : tx.missing} ${fmt(h.areaPct)}%`;
  };

  const stepIndex = (s: Stage) =>
    s === "queued" || s === "checking" ? 0 : s === "generating" ? 1 : s === "building" ? 2 : 3;
  const jobMethod = (j: Reference3DJob): Method => (j.method === "tripo" || j.method === "tripo_web" ? j.method : "local");
  const methodLabel = (j: Reference3DJob) => {
    if (j.audit?.method === "component_loft") return tx.loft;
    if (j.audit?.method === "visual_hull") return tx.hull;
    if (j.kind === "concept") {
      if (!j.conceptMethod) return tx.concept;
      return j.conceptMethod === "turnaround" ? tx.drawnViews : tx.estimate;
    }
    return j.method === "hull" || !j.method ? tx.legacyMethod : tx.methods[jobMethod(j)][0];
  };

  return (
    <div className="r3d-root">
      {pollError && (
        <div className="r3d-error" role="alert">
          {pollError}
        </div>
      )}
      {pending && (
        <button type="button" className="r3d-secondary r3d-pending" onClick={() => setSelectedId(pending.id)}>
          <LayoutGrid size={14} />{tx.readyToReview} ({reviewJobs.length})
        </button>
      )}
      <header className="r3d-hero">
        <div className="r3d-hero-top">
          <span className="r3d-hero-title">
            <LayoutGrid size={14} />
            {tx.title}
          </span>
          <span className={`r3d-pill is-${method}`}>{local ? tx.route : tx.remote}</span>
        </div>
        <div className="r3d-modes">
          <button type="button" aria-pressed={concept} disabled={submitting} onClick={() => setMode(true)}>{tx.concept}</button>
          <button type="button" aria-pressed={!concept} disabled={submitting} onClick={() => setMode(false)}>{tx.sheetMode}</button>
        </div>
        {!concept && <label className="r3d-method">
          <span>{tx.method}</span>
          <select
            value={method}
            disabled={submitting}
            onChange={(e) => {
              setConfirmed(false);
              setMethod(e.target.value as Method);
            }}
          >
            {METHOD_ORDER.map((m) => <option key={m} value={m}>{tx.methods[m][0]}</option>)}
          </select>
        </label>}
        <p>{concept ? tx.conceptIntro : tx.methods[method][1]}</p>
      </header>

      <section
        className={`r3d-drop ${dragOver ? "is-over" : ""} ${preview ? "has-image" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
      >
        {preview ? (
          <div className="r3d-sheet">
            <img src={preview} alt={tx.title} />
            {!concept && <div className="r3d-sheet-grid" aria-hidden>
              {PANEL_ORDER.map((k) => (
                <span key={k}>{panelLabel(k)}</span>
              ))}
            </div>}
            <button type="button" className="r3d-sheet-replace" onClick={() => inputRef.current?.click()}>
              {tx.replace}
            </button>
          </div>
        ) : (
          <button type="button" className="r3d-drop-btn" onClick={() => inputRef.current?.click()}>
            <ImagePlus size={22} />
            <strong>{concept ? tx.conceptDrop : tx.drop}</strong>
            <span>{concept ? tx.conceptHint : tx.dropHint}</span>
            {!concept && <span className="r3d-layout-key">
              {PANEL_ORDER.map((k) => (
                <i key={k} className={isCheckView(k) ? "is-check" : ""}>{panelLabel(k)}</i>
              ))}
            </span>}
          </button>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          hidden
          onChange={(e) => {
            void pickFile(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
      </section>

      {concept && preview && <ConceptUploadCheck imageDataUrl={preview} description={name} compact />}
      {local && !concept && <p className="r3d-note">{tx.sub}</p>}
      {!local && (
        <div className="r3d-method-note">
          {providerReady === null ? tx.checking : providerReady ? (
            <label className="r3d-consent">
              <input type="checkbox" checked={confirmed} disabled={!preview || submitting}
                onChange={(e) => setConfirmed(e.target.checked)} />
              {tx.confirmRemote}
            </label>
          ) : method === "tripo_web" ? tx.desktopMissing : (
            <>
              {tx.tripoMissing}
              <button type="button"
                onClick={() => window.dispatchEvent(new CustomEvent("studio-open-ai-keys", { detail: { providerId: "tripo_api" } }))}>
                {tx.tripoSetup}
              </button>
            </>
          )}
        </div>
      )}

      <section className="r3d-options">
        <label className="r3d-field r3d-field-grow">
          <span>{tx.name}</span>
          <input value={name} maxLength={60} placeholder={tx.namePh} onChange={(e) => setName(e.target.value)} />
        </label>
        <label className="r3d-field r3d-length">
          <span>{tx.length}</span>
          <input type="number" step="any" min="0.05" max="500" placeholder={tx.optional} value={length}
            aria-invalid={!validLength} onChange={(e) => setLength(e.target.value)} />
        </label>
        {!validLength && <p className="r3d-note" role="alert">{tx.lengthHint}</p>}
      </section>

      <button type="button" className="r3d-cta" disabled={!canStart} onClick={() => void start()}>
        {submitting ? <Loader2 size={14} className="r3d-spin" /> : <Play size={14} />}
        {submitting ? tx.starting : concept ? tx.prepare : local ? tx.localStart : tx.start}
      </button>

      {selected && (
        <article key={selected.id} className={`r3d-job is-${selected.stage}${selected.kind === "concept" ? " is-concept" : ""}`}>
          <div className="r3d-job-head">
            <div className="r3d-job-title">
              <strong title={selected.name}>{selected.name}</strong>
              <span>{methodLabel(selected)} · {timeAgo(selected.createdAt)}</span>
            </div>
            {!isActive(selected) && !submitting && (
              <button type="button" className="r3d-icon-btn" title={tx.delete} aria-label={tx.delete} onClick={() => void remove(selected)}>
                <Trash2 size={13} />
              </button>
            )}
          </div>

          {isActive(selected) && selected.kind === "concept" && (
            <div className="r3d-progress" role="status">
              {selected.stage === "preparing" && <AuthedImg route={selected.sourceUrl} alt={tx.source} onOpen={setLightbox} />}
              <div className="r3d-note">{selected.stage === "preparing" ? tx.preparing : selected.stage === "queued" ? tx.queued : tx.building}</div>
              <div className="r3d-progress-bar"><span /></div>
              <span className="r3d-progress-meta">{tx.elapsed} {Math.max(0, Math.round(now / 1000 - (selected.startedAt ?? selected.createdAt)))} s</span>
            </div>
          )}

          {isActive(selected) && selected.kind !== "concept" && (
            <div className="r3d-progress">
              <ol className="r3d-steps">
                {tx.steps[jobMethod(selected)].map((label, i) => {
                  const cur = stepIndex(selected.stage);
                  return (
                    <li key={label} className={i < cur ? "is-done" : i === cur ? "is-current" : ""}>
                      <span className="r3d-step-dot">{i < cur ? <CheckCircle2 size={12} /> : i === cur ? <Loader2 size={12} className="r3d-spin" /> : i + 1}</span>
                      {label}
                    </li>
                  );
                })}
              </ol>
              <div className="r3d-progress-meta">
                {selected.stage === "queued"
                  ? tx.queued
                  : `${
                      selected.stage === "generating" && selected.tripo?.status
                        ? `${tx.tripoStatus[selected.tripo.status] ?? selected.tripo.status}${
                            selected.tripo.status === "running" ? ` ${selected.tripo.progress ?? 0}%` : ""
                          } · `
                        : ""
                    }${tx.elapsed} ${Math.max(0, Math.round(now / 1000 - (selected.startedAt ?? selected.createdAt)))} s`}
              </div>
              <div className="r3d-progress-bar">
                <span />
              </div>
              {selected.stage === "generating" && selected.method === "tripo_web" && (
                <div className="r3d-progress-hint">{tx.webHint}</div>
              )}
            </div>
          )}

          {selected.stage === "failed" && (
            <div className="r3d-error">
              <AlertTriangle size={14} />
              <div>
                <strong>{tx.failed}</strong>
                <p>{selected.error}</p>
              </div>
            </div>
          )}

          {selected.stage === "review" && selected.viewUrls && (
            <section className="r3d-block r3d-review">
              <strong>{tx.reviewTitle}</strong>
              <p className="r3d-note">{tx.reviewNoteConcept}</p>
              <AuthedImg route={selected.sourceUrl} alt={tx.source} className="r3d-source" onOpen={setLightbox} />
              <div className="r3d-view-grid">
                {Object.entries(selected.viewUrls).map(([key, url]) => (
                  <figure key={key}>
                    <figcaption>{tx.view[key] ?? key}</figcaption>
                    {changes[key] ? (
                      <button type="button" className="r3d-img-btn is-edited" onClick={() => setLightbox(changes[key])}>
                        <img src={changes[key]} alt={tx.view[key]} />
                      </button>
                    ) : <AuthedImg route={url} alt={tx.view[key]} onOpen={setLightbox} />}
                    <label className="r3d-replace">
                      {tx.replace}
                      <input type="file" accept="image/png,image/jpeg,image/webp" disabled={reading || submitting}
                        aria-label={`${tx.replace} · ${tx.view[key]}`}
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          if (file) void editView(selected.id, key, file);
                          e.target.value = "";
                        }} />
                    </label>
                    {changes[key] && (
                      <button type="button" disabled={reading || submitting} className="r3d-undo"
                        onClick={() => void editView(selected.id, key, null)}>{tx.undo}</button>
                    )}
                  </figure>
                ))}
              </div>
              {!!selected.conceptWarnings?.length && (
                <ul className="r3d-warnings">{selected.conceptWarnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
              )}
              <button type="button" disabled={submitting || reading} className="r3d-cta"
                onClick={() => void approve(selected.id)}>
                {submitting ? <Loader2 size={14} className="r3d-spin" /> : <CheckCircle2 size={14} />}
                {tx.approve}
              </button>
            </section>
          )}

          {!!selected.parts?.length && (
            <details className="r3d-details">
              <summary>{tx.parts} ({selected.parts.length})</summary>
              <ul className="r3d-parts">
                {selected.parts.map((part) => (
                  <li key={part.id}>
                    <span style={{ backgroundColor: part.color }} />{part.id}
                    <small>{part.visibleIn?.map((v) => tx.view[v] ?? v).join(" · ")}</small>
                  </li>
                ))}
              </ul>
            </details>
          )}

          {selected.referenceCheck?.verdict && (
            <div className={`r3d-verdict is-${selected.referenceCheck.verdict}`}>
              {selected.referenceCheck.verdict === "consistent" ? <CheckCircle2 size={13} /> : <AlertTriangle size={13} />}
              <span>{tx.verdict[selected.referenceCheck.verdict] ?? selected.referenceCheck.verdict}</span>
              {selected.method === "local" ? (
                typeof selected.referenceCheck.crossViewAspectErrorPct === "number" &&
                <em>{tx.aspect} <b>{fmt(selected.referenceCheck.crossViewAspectErrorPct)}%</b></em>
              ) : <em>
                {tx.ceiling} <b>{fmt(selected.referenceCheck.geometryCeiling)}</b>
              </em>}
            </div>
          )}

          {selected.stage === "completed" && selected.method === "local" && (
            <section className="r3d-block r3d-local">
              {selected.assetId && onSelectAsset && (
                <button type="button" className="r3d-secondary" onClick={() => onSelectAsset(selected.assetId!)}>
                  <Box size={13} />{tx.openViewer}
                </button>
              )}
              {selected.stats && (
                <p className="r3d-note">
                  {tx.tris} {formatNumber(selected.stats.triangles)}
                  {typeof selected.stats.isWatertight === "boolean" && ` · ${selected.stats.isWatertight ? tx.watertight : tx.openMesh}`}
                  {typeof selected.stats.textureCount === "number" && ` · ${tx.textures} ${selected.stats.textureCount}`}
                  {selected.params?.targetLength && ` · ${selected.params.targetLength} m`}
                </p>
              )}
              {delivery ? (
                <section className="r3d-delivery" aria-label={tx.delivery}>
                  <div className="r3d-delivery-head">
                    <strong>{tx.delivery}</strong>
                    {typeof selected.audit?.pairCount === "number" && <span>{tx.pairCount(selected.audit.pairCount)}</span>}
                  </div>
                  <dl className="r3d-iou">
                    <div><dt>{tx.meshes}</dt><dd>{fmt(delivery.meshCount, 0)}</dd></div>
                    <div><dt>{tx.pivots}</dt><dd>{fmt(delivery.structure?.distinctPivotCount, 0)}</dd></div>
                    <div title={tx.areaNote}><dt>{tx.coverage}</dt><dd>{typeof coverage === "number" ? `${fmt(coverage, 2)}%` : "—"}</dd></div>
                  </dl>
                  <p className="r3d-note">{tx.pivotNote}</p>
                  {maps && (
                    <div className="r3d-finishes">
                      {maps.projectedAreaPct + maps.inferredAreaPct > 0 && (
                        <>
                          <div className="r3d-coverage-bar" aria-hidden="true">
                            <span style={{ width: `${maps.projectedAreaPct}%` }} />
                            <span style={{ width: `${maps.inferredAreaPct}%` }} />
                          </div>
                          <div className="r3d-coverage-key">
                            <span>{tx.projected} <b>{fmt(maps.projectedAreaPct, 1)}%</b></span>
                            <span>{tx.synthesized} <b>{fmt(maps.inferredAreaPct, 1)}%</b></span>
                          </div>
                        </>
                      )}
                      <div className="r3d-block-label">{tx.finish}</div>
                      <dl className="r3d-iou">
                        {[maps.roughnessAreaPct, maps.metallicAreaPct, maps.normalAreaPct].map((area, index) => (
                          <div key={tx.finishLabels[index]}>
                            <dt>{tx.finishLabels[index]}</dt>
                            <dd>{typeof area === "number" ? `${fmt(area, 1)}%` : "—"}</dd>
                          </div>
                        ))}
                      </dl>
                      <p className="r3d-note">{tx.finishNote}</p>
                    </div>
                  )}
                  {delivery.perViewIoU && Object.keys(delivery.perViewIoU).length > 0 && (
                    <>
                      <div className="r3d-block-label">{tx.deliveryIoU}</div>
                      <ViewOverlap values={delivery.perViewIoU} labels={tx.view} />
                    </>
                  )}
                </section>
              ) : typeof coverage === "number" && (
                <p className="r3d-note">{tx.coverage} · {fmt(coverage)}%</p>
              )}
              {selected.kind === "concept" ? (
                <p className="r3d-note">{tx.sourceOnly}</p>
              ) : (
                <div className="r3d-measurement">
                  <strong>{tx.review}</strong>
                  {held?.view === "iso" && typeof held.silhouetteIoU === "number" ? (
                    <>
                      <b>{fmt(held.silhouetteIoU)}% IoU</b>
                      {typeof held.missingPct === "number" && typeof held.excessPct === "number" && (
                        <p>{tx.missing} {fmt(held.missingPct)}% · {tx.excess} {fmt(held.excessPct)}%</p>
                      )}
                      <p>{tx.reviewNote}</p>
                    </>
                  ) : <p>{tx.noReview}</p>}
                </div>
              )}
              {selected.stats?.perViewIoU && Object.keys(selected.stats.perViewIoU).length > 0 && (
                <details className="r3d-details" open={!delivery && selected.kind !== "concept"}>
                  <summary>{tx.report}</summary>
                  <ViewOverlap values={selected.stats.perViewIoU} labels={tx.view} />
                  <p className="r3d-note">{tx.consistency}</p>
                </details>
              )}
              {!!selected.audit?.inferredViews?.length && (
                <p className="r3d-note">{tx.inferred} · {selected.audit.inferredViews.map((v) => tx.view[v] ?? v).join(" / ")}</p>
              )}
              {selected.kind !== "concept" && !!selected.audit?.unobservedViews?.length && (
                <p className="r3d-note">{tx.unseen} · {selected.audit.unobservedViews.map((v) => tx.view[v] ?? v).join(" / ")}</p>
              )}
              {!!selected.warnings?.length && (
                <ul className="r3d-warnings">{selected.warnings.map((w, i) => <li key={i}>{w}</li>)}</ul>
              )}
              <details className="r3d-details" onToggle={(e) => setInspecting(e.currentTarget.open ? selected.id : null)}>
                <summary>{selected.kind === "concept" ? tx.viewSheet : tx.inspect}</summary>
                {inspecting === selected.id && (selected.viewUrls ? (
                  <div className="r3d-view-grid">
                    {Object.entries(selected.viewUrls).map(([key, url]) => (
                      <figure key={key}>
                        <figcaption>{tx.view[key] ?? key}</figcaption>
                        <AuthedImg route={url} alt={tx.view[key]} onOpen={setLightbox} />
                      </figure>
                    ))}
                  </div>
                ) : <AuthedImg route={selected.referenceUrl} alt={tx.title} className="r3d-sheet-thumb" onOpen={setLightbox} />)}
                {inspecting === selected.id && selected.referenceCheck?.sheetUrl && (
                  <AuthedImg route={selected.referenceCheck.sheetUrl} alt={tx.inspect} className="r3d-sheet-thumb" onOpen={setLightbox} />
                )}
              </details>
            </section>
          )}

          {selected.stage === "completed" && selected.scores && (
            <>
              <div className="r3d-scores">
                {(
                  [
                    ["overallScore", selected.scores.heldOutViews?.length ? tx.overallHeld : tx.overall],
                    ["geometryScore", tx.geometry],
                    ["appearanceScore", tx.appearance],
                    ["structureScore", tx.structure],
                  ] as const
                ).map(([key, label]) => {
                  const v = selected.scores?.[key];
                  return (
                    <div key={key} className={`r3d-score is-${tone(v)} ${key === "overallScore" ? "is-primary" : ""}`}>
                      <span>{label}</span>
                      <b>{fmt(v)}</b>
                      <i style={{ width: `${Math.max(0, Math.min(100, v ?? 0))}%` }} />
                    </div>
                  );
                })}
              </div>
              {!!selected.scores.heldOutViews?.length && (
                <p className="r3d-ceiling-note">
                  {tx.heldOutNote(
                    formatList(selected.scores.heldOutViews.map((k) => tx.view[k] ?? k)),
                    fmt(selected.scores.constructionScore),
                  )}
                </p>
              )}
              {typeof selected.scores.geometryVsCeiling === "number" && (
                <p className="r3d-ceiling-note">
                  {tx.orthoGeometry} {tx.ofCeiling} <b>{fmt(selected.scores.geometryVsCeiling)}%</b>
                  {selected.base?.triangles ? ` · ${tx.tris} ${formatFixed(selected.base.triangles / 1000, 0)}k` : ""}
                  {typeof selected.tripo?.creditsConsumed === "number" && selected.method === "tripo"
                    ? ` · ${tx.credits} ${selected.tripo.creditsConsumed}`
                    : ""}
                </p>
              )}

              {selected.perView && (
                <div className="r3d-block">
                  <div className="r3d-block-label">{tx.perView}</div>
                  <table className="r3d-table">
                    <thead>
                      <tr>
                        <th />
                        <th>{tx.geometry}</th>
                        <th>IoU</th>
                        <th>{tx.appearance}</th>
                        <th>{tx.overall}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {VIEW_ORDER.filter((k) => selected.perView?.[k]).map((k) => {
                        const v = selected.perView![k];
                        return (
                          <tr key={k} className={v.role === "construction" ? "is-construction" : undefined}>
                            <th>
                              {tx.view[k]}
                              {v.role === "held_out" && <span className="r3d-role is-held">{tx.roleHeld}</span>}
                              {v.role === "construction" && <span className="r3d-role">{tx.roleBuilt}</span>}
                            </th>
                            <td className={`is-${tone(v.geometry)}`}>{fmt(v.geometry)}</td>
                            <td>{fmt(v.iou)}</td>
                            <td className={`is-${tone(v.appearance)}`}>{fmt(v.appearance)}</td>
                            <td className={`is-${tone(v.overall)}`}>{fmt(v.overall)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {selected.renderUrls && Object.keys(selected.renderUrls).length > 0 && (
                <div className="r3d-block">
                  <div className="r3d-block-label">{tx.renders}</div>
                  <div className="r3d-renders">
                    {selected.tripo?.inputUrl && (
                      <figure>
                        <AuthedImg route={selected.tripo.inputUrl} alt={tx.tripoInput} onOpen={setLightbox} />
                        <figcaption>{tx.tripoInput}</figcaption>
                      </figure>
                    )}
                    {RENDER_ORDER.filter((k) => selected.renderUrls?.[k]).map((k) => (
                      <figure key={k}>
                        <AuthedImg route={selected.renderUrls![k]} alt={tx.view[k]} onOpen={setLightbox} />
                        <figcaption>{tx.view[k]}</figcaption>
                      </figure>
                    ))}
                  </div>
                </div>
              )}

              {selected.fidelitySheetUrl && (
                <div className="r3d-block">
                  <div className="r3d-block-label">{tx.sheet}</div>
                  <AuthedImg route={selected.fidelitySheetUrl} alt={tx.sheet} className="r3d-sheet-thumb" onOpen={setLightbox} />
                </div>
              )}

              {selected.hints && selected.hints.length > 0 && (
                <div className="r3d-block">
                  <div className="r3d-block-label">{tx.hints}</div>
                  <ul className="r3d-hints">
                    {selected.hints.slice(0, 4).map((h, i) => (
                      <li key={i} className={h.kind === "excess" ? "is-excess" : "is-missing"}>
                        {hintText(h)}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {selected.assetId && onSelectAsset && (
                <button type="button" className="r3d-secondary" onClick={() => onSelectAsset(selected.assetId!)}>
                  <Box size={13} />
                  {tx.openViewer}
                </button>
              )}
            </>
          )}
        </article>
      )}

      <section className="r3d-block">
        <div className="r3d-block-label">{tx.history}</div>
        {jobs.length === 0 ? (
          <p className="r3d-empty">{tx.empty}</p>
        ) : (
          <ul className="r3d-history">
            {jobs.map((j) => (
              <li key={j.id}>
                <button
                  type="button"
                  className={j.id === selected?.id ? "is-selected" : ""}
                  onClick={() => setSelectedId(j.id)}
                >
                  <AuthedImg route={j.referenceUrl} alt={j.name} className="r3d-history-thumb" />
                  <span className="r3d-history-name">
                    <strong>{j.name}</strong>
                    <small>
                      {methodLabel(j)} · {timeAgo(j.createdAt)}
                    </small>
                  </span>
                  {j.stage === "review" ? (
                    <span className="r3d-chip is-running">{tx.reviewReady}</span>
                  ) : j.stage === "completed" && j.method === "local" ? (
                    <span className="r3d-chip is-good">{tx.done}</span>
                  ) : j.stage === "completed" ? (
                    <span className={`r3d-chip is-${tone(j.scores?.overallScore)}`}>{fmt(j.scores?.overallScore)}</span>
                  ) : j.stage === "failed" ? (
                    <span className="r3d-chip is-weak">
                      <AlertTriangle size={11} />
                    </span>
                  ) : (
                    <span className="r3d-chip is-running">
                      <Loader2 size={11} className="r3d-spin" />
                    </span>
                  )}
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {lightbox &&
        createPortal(
          <div className="r3d-lightbox" role="dialog" aria-modal onClick={() => setLightbox(null)}>
            <img src={lightbox} alt="" onClick={(e) => e.stopPropagation()} />
            <button type="button" className="r3d-lightbox-close" aria-label="close" onClick={() => setLightbox(null)}>
              <X size={16} />
            </button>
          </div>,
          document.body,
        )}
    </div>
  );
}
