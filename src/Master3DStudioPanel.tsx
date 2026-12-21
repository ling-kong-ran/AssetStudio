import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  Box,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  FileText,
  Loader2,
  RefreshCw,
  Send,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { apiBytes, apiJson } from "./coreApi";
import { formatFixed, formatList, t, tRich, useT } from "./i18n";
import "./master3d.css";
import "./componentSheets.css";

export interface AgentModelRound {
  round: number;
  fidelity?: {
    overallScore?: number;
    geometryScore?: number;
    appearanceScore?: number;
    structureScore?: number;
    orthoGeometryScore?: number;
    isoScored?: boolean;
    constructionViews?: string[];
    heldOutViews?: string[];
    perView?: Record<string, { overall?: number; role?: string; geometry?: { score?: number } }>;
  };
  renders?: Record<string, string>;
  renderUrls?: Record<string, string>;
  note?: string;
  ts?: number;
}

export interface ParallelDecision {
  mode: "parallel" | "serial";
  source: string;
  reason: string;
}

export type ParallelComponentState =
  | "queued"
  | "modeling"
  | "checking"
  | "done"
  | "retrying"
  | "failed"
  | "cancelled";

export interface ParallelComponentRow {
  id: string;
  label: string;
  instanceCount?: number;
  state: ParallelComponentState;
  currentStep?: string | null;
  attempts?: number;
  maxAttempts?: number;
  error?: string | null;
  elapsedSec?: number | null;
}

export interface ParallelRunState {
  mode?: "parallel" | "serial";
  stage?: string;
  concurrency?: number;
  runningCount?: number;
  decision?: ParallelDecision;
  order?: string[];
  components?: Record<string, ParallelComponentRow>;
  assembly?: {
    state?: string;
    attempts?: number;
    error?: string | null;
    sendBacks?: Array<{ componentId: string; mismatch: string }>;
  };
}

export interface AgentModelJob {
  id: string;
  name: string;
  createdAt: number;
  updatedAt?: number;
  source: "ui" | "agent";
  hasLog?: boolean;
  singleAssetWorkflow?: boolean;
  componentWorkflow?: boolean;
  componentSetId?: string;
  parallelMode?: "auto" | "parallel" | "off";
  parallelConcurrency?: number;
  parallelDecision?: ParallelDecision;
  parallel?: ParallelRunState;
  canResumeParallel?: boolean;
  input: {
    kind: "sheet" | "image" | "text";
    prompt?: string;
    referenceFile?: string;
    referenceUrl?: string;
  };
  stage:
    | "queued"
    | "preparing"
    | "launching"
    | "modeling"
    | "delivering"
    | "completed"
    | "failed"
    | "cancelled";
  progress: number;
  message: string;
  agent?: {
    cli?: string;
    pid?: number;
    log?: string;
    startedAt?: number;
  };
  referenceCheck?: {
    available?: boolean;
    verdict?: string;
    geometryCeiling?: number;
    summary?: string;
    worstView?: string;
  };
  rounds: AgentModelRound[];
  best: {
    round: number;
    heldOut?: boolean;
    isoOverall: number;
    orthoGeometry: number;
    passed: boolean;
  };
  assetId?: string | null;
  deliverables?: Record<string, unknown>;
  error?: string | null;
}

export type Master3DJob = AgentModelJob;

export interface Master3DStudioPanelProps {
  visible?: boolean;
  selectedAssetId?: string | null;
  onSelectAsset: (assetId: string) => void;
  onSendToScene?: (assetId: string, name: string) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  onActiveJobChange?: (job: AgentModelJob | null) => void;
  onFillPrompt?: (prompt: string) => void;
}

const STAGE_LABELS: Record<AgentModelJob["stage"], string> = {
  get queued() { return t("排队中"); },
  get preparing() { return t("准备中"); },
  get launching() { return t("启动 Agent"); },
  get modeling() { return t("建模迭代中"); },
  get delivering() { return t("规范交付中"); },
  get completed() { return t("已完成"); },
  get failed() { return t("失败"); },
  get cancelled() { return t("已取消"); },
};

const ACTIVE_STAGES = new Set<AgentModelJob["stage"]>([
  "queued",
  "preparing",
  "launching",
  "modeling",
  "delivering",
]);

// Local media requires the same authenticated IPC/fetch path as the job itself.
function JobImage({ route, ...props }: { route: string } & React.ImgHTMLAttributes<HTMLImageElement>) {
  const t = useT();
  const [image, setImage] = useState<{ route: string; src?: string }>();
  const direct = /^(https?:|data:|blob:)/i.test(route);
  useEffect(() => {
    if (direct) return;
    let stale = false;
    let url: string | undefined;
    void apiBytes(route.replace(/^\/__studio\/api\//, "/")).then(bytes => {
      if (stale) return;
      url = URL.createObjectURL(new Blob([bytes], { type: "image/png" }));
      setImage({ route, src: url });
    }).catch(() => {
      if (!stale) setImage({ route });
    });
    return () => {
      stale = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [route, direct]);
  if (!direct && image?.route !== route) return <Loader2 size={16} className="spin" aria-label={t("读取图像")} />;
  if (!direct && !image?.src) return <span role="alert">{t("图像读取失败")}</span>;
  return <img {...props} src={direct ? route : image?.src} />;
}

const viewNames = {
  get iso() { return t("斜视"); },
  get top() { return t("俯视"); },
  get front() { return t("正视"); },
  get right() { return t("右视"); },
};
const evidenceNames = {
  get observed() { return t("原图可见"); },
  get completed() { return t("局部补全"); },
  get inferred() { return t("推断复用"); },
  get replacement() { return t("替换图"); },
  get provided() { return t("提供的视图"); },
  get agent_drawing() { return t("Agent 补绘"); },
  get agent_image() { return t("外部四视图"); },
  get channel_redraw() { return t("图像渠道"); },
  get mcp_redraw() { return t("生图 MCP"); },
  get external_sheet() { return t("外部四视图"); },
};

function JobLightbox({ route, onClose }: { route: string; onClose: () => void }) {
  const t = useT();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => { dialog.current?.showModal(); }, []);
  return (
    <dialog className="m3d-job-lightbox" ref={dialog} aria-label={t("建模图像预览")} onClose={onClose}
      onClick={e => { if (e.target === e.currentTarget) dialog.current?.close(); }}>
      <JobImage route={route} alt={t("预览")} />
      <button type="button" className="m3d-vp-lightbox-close" aria-label={t("关闭预览")} onClick={() => dialog.current?.close()}>
        <X size={16} />
      </button>
    </dialog>
  );
}

interface ComponentSheet {
  id: string;
  label: string;
  source: "channel_redraw" | "mcp_redraw" | "agent_image" | "mirror" | "instance" | "provided" | "regions" | "agent_drawing" | "external_sheet";
  sheetUrl: string;
  mirrorOf?: string;
  instanceOf?: string;
  generation?: { model: string; seed: number; description: string; correction?: string; redrawViews?: (keyof typeof viewNames)[];
    redrawBoxes?: Partial<Record<keyof typeof viewNames, number[][]>>;
    viewNotes?: Partial<Record<keyof typeof viewNames, string>>; retryReason?: string; isolationSha256?: string };
  details?: string[];
  review?: { accept?: boolean; views: Record<keyof typeof viewNames, string>; details: string[] };
  check?: { geometryCeiling?: number; projection?: { correction?: string };
    landmarks?: { measurements: { name: string; view: keyof typeof viewNames; count: number | null; expected: number }[] };
    radialCounts?: Partial<Record<keyof typeof viewNames, { count?: number; expected: number }>> };
  views?: Partial<Record<keyof typeof viewNames, { source: keyof typeof evidenceNames }>>;
  warnings: string[];
}

interface ComponentSet {
  id: string;
  workflow?: string;
  imageModel?: string;
  imageRedrawAvailable?: boolean;
  stage: "planning" | "generating" | "review" | "incomplete";
  count: number;
  activeComponent?: string;
  activeLabel?: string;
  pendingReview?: string[];
  inventory?: Record<string, string>;
  missingComponents?: string[];
  generationPlan?: { independentSheets: number; reusedSheets: number; mirrorInstances: number; minimumModelCalls: number; deferred?: string[] };
  generationUsage?: { calls: number; seconds: number; totalCalls: number; totalSeconds: number };
  planChanges?: { id: string; field: string }[];
  components: ComponentSheet[];
  errors: { id: string; message: string }[];
  parallelDecision?: ParallelDecision;
  parallel?: ParallelRunState;
}

const parallelRowState: Record<ParallelComponentState, string> = {
  get queued() { return t("排队中"); },
  get modeling() { return t("建模中"); },
  get checking() { return t("检查中"); },
  get done() { return t("已完成"); },
  get retrying() { return t("重试中"); },
  get failed() { return t("失败"); },
  get cancelled() { return t("已取消"); },
};

const assemblyStateLabel: Record<string, string> = {
  get pending() { return t("待装配"); },
  get running() { return t("装配中"); },
  get checking() { return t("接口检查中"); },
  get done() { return t("已完成"); },
  get retrying() { return t("返工重装中"); },
  get failed() { return t("装配失败"); },
  get cancelled() { return t("已取消"); },
};

const sheetStage = {
  get planning() { return t("规划拆件"); },
  get generating() { return t("生成中"); },
  get review() { return t("可审阅"); },
  get incomplete() { return t("待重新生成"); },
};
const sheetSource = {
  get mirror() { return t("镜像复用"); },
  get instance() { return t("实例复用"); },
  get provided() { return t("外部四视图"); },
  get regions() { return t("选区合成"); },
  get agent_drawing() { return t("Agent 补绘 · 含推断"); },
  get agent_image() { return t("外部四视图"); },
  get channel_redraw() { return t("图像渠道 · 含推断"); },
  get mcp_redraw() { return t("生图 MCP"); },
  get external_sheet() { return t("外部四视图"); },
};

function ComponentSheets({
  job,
  refresh,
  onCancel,
  onResume,
}: {
  job: AgentModelJob;
  refresh: number;
  onCancel?: (jobId: string) => void;
  onResume?: (jobId: string) => void;
}) {
  const t = useT();
  const [set, setResult] = useState<ComponentSet>();
  const [error, setError] = useState("");
  const [selection, select] = useState<string>();
  const dialog = useRef<HTMLDialogElement>(null);
  const running = ACTIVE_STAGES.has(job.stage);
  useEffect(() => {
    if (!job.componentSetId && !job.parallel) return;
    let stale = false;
    let timer: number | undefined;
    async function load() {
      try {
        const { data } = await apiJson<{ data: ComponentSet }>(
          `/production/agent-model/jobs/${encodeURIComponent(job.id)}/components`,
        );
        if (stale || (job.componentSetId && data.id && data.id !== job.componentSetId)) return;
        setResult(data);
        setError("");
      } catch (err) {
        if (!stale) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (running && !stale) timer = window.setTimeout(load, 2500);
      }
    }
    void load();
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
  }, [job.id, job.componentSetId, job.parallel, running, refresh]);

  const parallel = set?.parallel ?? job.parallel;
  const decision = set?.parallelDecision ?? parallel?.decision ?? job.parallelDecision;
  const parallelOrder = parallel?.order ?? Object.keys(parallel?.components ?? {});
  const parallelMap = parallel?.components ?? {};
  const parts = set?.components ?? [];
  const partIds = new Set(parts.map((p) => p.id));
  const extraParallelRows = parallelOrder
    .filter((id) => !partIds.has(id) && parallelMap[id])
    .map((id) => parallelMap[id]);
  const parallelRunning = parallel?.runningCount ?? 0;
  const parallelLimit = parallel?.concurrency ?? job.parallelConcurrency ?? 3;
  const parallelActive =
    parallel?.stage === "building" ||
    parallel?.stage === "assembling" ||
    parallelRunning > 0 ||
    running;
  const generated = set?.workflow === "image_model_v1";
  const name = (id: string) => parts.find((part) => part.id === id)?.label ?? id;
  const source = (part: ComponentSheet) => part.mirrorOf
    ? t("镜像复用「{name}」", { name: name(part.mirrorOf) })
    : part.instanceOf
      ? t("实例复用「{name}」", { name: name(part.instanceOf) })
      : generated && part.generation
        ? `${part.generation.model} · ${part.review?.accept === false ? t("已退回") : part.review ? t("已核对") : t("待核对")}`
        : sheetSource[part.source] ?? part.source;
  const previews = parts.filter((part) => part.sheetUrl);
  const index = previews.findIndex((part) => part.id === selection);
  const current = previews[index];
  const donorId = current?.mirrorOf ?? current?.instanceOf;
  const original = donorId ? parts.find(p => p.id === donorId) : current;
  const views = original?.views;
  const modelReviews = job.deliverables?.componentReviews as Record<string, { details: string[] }> | undefined;
  const modelDetails = job.stage === "completed" && original ? modelReviews?.[original.id]?.details : undefined;
  useEffect(() => {
    if (current && !dialog.current?.open) dialog.current?.showModal();
  }, [current]);
  const reference = job.input?.referenceUrl;
  const status = !set ? error ? t("读取失败") : job.componentSetId ? t("读取中…") : running ? t("规划拆件") : t("暂无组件图")
    : !generated ? t("旧版记录")
    : !running && set.stage === "generating" ? t("任务已停止")
    : set.stage === "review" && (set.missingComponents?.length || set.planChanges?.length) ? t("清单待核对")
    : set.stage === "review" && set.pendingReview
      ? set.pendingReview.length ? t("待核对 {n} 件", { n: set.pendingReview.length }) : t("已核对")
      : sheetStage[set.stage];

  return (
    <section className="m3d-components" aria-label={t("组件四视图")}>
      <header aria-live="polite">
        <strong>{parallel && parallelOrder.length > 0 ? t("组件进度") : t("组件四视图")}</strong>
        <span className="m3d-comp-head-meta">
          {parallel && parallelOrder.length > 0 ? (
            <>
              <span>{t("运行中 {running}/{limit}", { running: parallelRunning, limit: parallelLimit })}</span>
              {parallelActive && onCancel && (
                <button
                  type="button"
                  className="m3d-comp-cancel"
                  onClick={() => onCancel(job.id)}
                >
                  {t("取消全部")}
                </button>
              )}
              {!parallelActive && job.canResumeParallel && onResume && (
                <button
                  type="button"
                  className="m3d-comp-cancel"
                  onClick={() => onResume(job.id)}
                >
                  {t("续跑未完成")}
                </button>
              )}
            </>
          ) : (
            <>
              {status}
              {set && set.count > 0 && ` · ${previews.length}/${set.count}`}
            </>
          )}
        </span>
      </header>
      {decision?.reason && (
        <div className="m3d-sheet-state" aria-live="polite">
          <span>{decision.reason}</span>
        </div>
      )}
      {set && !generated && !parallel && <span>{t("只读历史记录。用整机原图新建任务，可让图像模型重新生成各件四视图。")}</span>}
      {set && generated && (
        <div className="m3d-sheet-state" aria-live="polite">
          {running && set.stage === "generating" && set.activeComponent
            ? <span>{t("{model} 正在生成「{name}」", { model: set.imageModel ?? "", name: set.activeLabel || name(set.activeComponent) })}</span>
            : <span>{t("{model} · 整机原图作为生成参考", { model: set.imageModel ?? "" })}</span>}
          {!!set.missingComponents?.length && <p>{t("尚缺 {n} 件　{list}", { n: set.missingComponents.length, list: formatList(set.missingComponents.map(id => set.inventory?.[id] || id)) })}</p>}
          {!!set.generationPlan?.independentSheets && <span>{t("独立图 {sheets} 套 · 镜像复用 {mirrors} 件 · 沿用 {reused} 套", { sheets: set.generationPlan.independentSheets, mirrors: set.generationPlan.mirrorInstances, reused: set.generationPlan.reusedSheets })}</span>}
          {set.stage === "generating" && !!set.generationPlan?.minimumModelCalls &&
            <span>{t("本轮预计至少调用模型 {n} 次，重试另计", { n: set.generationPlan.minimumModelCalls })}</span>}
          {!!set.generationPlan?.deferred?.length && <span>{t("本轮未重试　{list}", { list: formatList(set.generationPlan.deferred.map(name)) })}</span>}
          {!!set.generationUsage?.totalCalls && <span>{t("已完成 {calls} 次图像生成 · 累计约 {seconds} 秒，含重试", { calls: set.generationUsage.totalCalls, seconds: Math.round(set.generationUsage.totalSeconds) })}</span>}
          {!!set.planChanges?.length && <p role="alert">{t("原图要求已变更，需复核　{list}", { list: formatList([...new Set(set.planChanges.map(row => name(row.id)))]) })}</p>}
          {set.imageRedrawAvailable === false && set.stage !== "review"
            ? <p role="alert">{t("未配置生图扩展，请在「AI 渠道」填写 API Key 或配置生图 MCP 后重试。")}</p>
            : set.stage === "incomplete" && <p role="alert">{t("生成未完成。请让 Agent 检查失败原因，重新生成对应组件。")}</p>}
        </div>
      )}
      {error && <p role="alert">{t("组件图读取失败，刷新任务可重试。{error}", { error })}</p>}
      {set?.errors.map(({ id, message }) => <p key={id}>{name(id)} · {message}</p>)}
      {parts.map((part) => {
        const prow = parallelMap[part.id];
        return (
          <button key={part.id} type="button" disabled={!part.sheetUrl}
            aria-label={t("对照查看{label}四视图", { label: part.label })} onClick={() => select(part.id)}>
            {part.sheetUrl && <JobImage route={part.sheetUrl} alt="" />}
            <span>
              <span className="m3d-comp-row-top">
                <strong>
                  {part.label}
                  {prow && (prow.instanceCount ?? 1) > 1 && ` ×${prow.instanceCount}`}
                </strong>
                {prow && (
                  <em className={`m3d-comp-state is-${prow.state}`}>
                    {(prow.state === "modeling" || prow.state === "checking" || prow.state === "retrying") && (
                      <Loader2 size={11} className="spin" />
                    )}
                    {prow.state === "done" && <CheckCircle2 size={11} />}
                    {prow.state === "failed" && <AlertTriangle size={11} />}
                    {parallelRowState[prow.state]}
                    {prow.state === "retrying" && prow.attempts ? ` #${prow.attempts}` : ""}
                  </em>
                )}
              </span>
              <span>{source(part)}</span>
              {prow?.state === "failed" && prow.error && (
                <small className="m3d-comp-error"><AlertTriangle size={12} /> {prow.error}</small>
              )}
              {part.check?.geometryCeiling != null && <span>{t("正交轮廓一致性 {score}", { score: formatFixed(part.check.geometryCeiling, 1) })}</span>}
              {part.warnings?.map(warning => (
                <small key={warning}><AlertTriangle size={12} /> {warning}</small>
              ))}
            </span>
          </button>
        );
      })}
      {extraParallelRows.map((prow) => (
        <div key={prow.id} className="m3d-comp-row" data-state={prow.state}>
          <span className="m3d-comp-row-top">
            <strong>
              {prow.label}
              {(prow.instanceCount ?? 1) > 1 && ` ×${prow.instanceCount}`}
            </strong>
            <em className={`m3d-comp-state is-${prow.state}`}>
              {(prow.state === "modeling" || prow.state === "checking" || prow.state === "retrying") && (
                <Loader2 size={11} className="spin" />
              )}
              {prow.state === "done" && <CheckCircle2 size={11} />}
              {prow.state === "failed" && <AlertTriangle size={11} />}
              {parallelRowState[prow.state]}
              {prow.state === "retrying" && prow.attempts ? ` #${prow.attempts}` : ""}
            </em>
          </span>
          {prow.state === "failed" && prow.error && (
            <small className="m3d-comp-error"><AlertTriangle size={12} /> {prow.error}</small>
          )}
        </div>
      ))}
      {parallel?.assembly && parallel.assembly.state && parallel.assembly.state !== "pending" && (
        <div className="m3d-comp-row" data-state={parallel.assembly.state}>
          <span className="m3d-comp-row-top">
            <strong>{t("整机装配与接口检查")}</strong>
            <em className={`m3d-comp-state is-${parallel.assembly.state === "running" ? "modeling" : parallel.assembly.state}`}>
              {(parallel.assembly.state === "running" || parallel.assembly.state === "checking" || parallel.assembly.state === "retrying") && (
                <Loader2 size={11} className="spin" />
              )}
              {parallel.assembly.state === "done" && <CheckCircle2 size={11} />}
              {parallel.assembly.state === "failed" && <AlertTriangle size={11} />}
              {assemblyStateLabel[parallel.assembly.state] ?? parallel.assembly.state}
            </em>
          </span>
          {parallel.assembly.state === "failed" && parallel.assembly.error && (
            <small className="m3d-comp-error"><AlertTriangle size={12} /> {parallel.assembly.error}</small>
          )}
        </div>
      )}
      {current && (
        <dialog ref={dialog} className="m3d-sheet-compare" aria-label={t("组件四视图对照")} onClose={() => select(undefined)}
          onKeyDown={event => {
            if (event.key === "ArrowLeft" && index > 0) select(previews[index - 1].id);
            if (event.key === "ArrowRight" && index + 1 < previews.length) select(previews[index + 1].id);
          }}>
          <header>
            <strong>{current.label}</strong>
            <button type="button" aria-label={t("上一组件")} disabled={index === 0} onClick={() => select(previews[index - 1].id)}><ChevronLeft size={17} /></button>
            <span>{index + 1} / {previews.length}</span>
            <button type="button" aria-label={t("下一组件")} disabled={index + 1 === previews.length} onClick={() => select(previews[index + 1].id)}><ChevronRight size={17} /></button>
            <button type="button" aria-label={t("关闭对照")} onClick={() => dialog.current?.close()}><X size={17} /></button>
          </header>
          <div>
            {reference && <figure><figcaption>{t("整机原图")}</figcaption><JobImage route={reference} alt={t("整机原图")} /></figure>}
            <figure>
              <figcaption>{t("组件四视图 · {source}", { source: source(current) })}</figcaption>
              <JobImage route={current.sheetUrl} alt={t("{label}四视图", { label: current.label })} />
              {views && Object.keys(views).length > 0 && <dl>
                {(Object.keys(viewNames) as (keyof typeof viewNames)[]).map(view => {
                  const kind = views[view]?.source;
                  return kind && <div key={view} data-evidence={kind}>
                    <dt>{viewNames[view]}</dt><dd>{original?.review?.views?.[view] || (original?.generation?.viewNotes?.[view] && t("待核对　{note}", { note: original.generation.viewNotes[view] })) || evidenceNames[kind] || kind}</dd>
                  </div>;
                })}
              </dl>}
            </figure>
          </div>
          {original?.generation && (
            <section className="m3d-sheet-record" aria-label={t("生成与核对记录")}>
              <strong>{t("{model} · 种子 {seed}", { model: original.generation.model, seed: String(original.generation.seed) })}</strong>
              <span>{original.generation.description}</span>
              {original.generation.isolationSha256 && <span>{t("已从整图生成单件特写，再根据特写和原图生成四视图")}</span>}
              {original.generation.retryReason && <span>{t("首次生成问题　{reason}", { reason: original.generation.retryReason })}</span>}
              {original.check?.projection?.correction && <span>{t("投影核对建议　{text}", { text: original.check.projection.correction })}</span>}
              {Object.entries(original.check?.radialCounts ?? {}).map(([view, row]) => row &&
                <span key={view}>{row.count == null
                  ? t("{view}环形阵列　应有 {expected} 个，待逐个确认", { view: viewNames[view as keyof typeof viewNames], expected: row.expected })
                  : t("{view}环形阵列　应有 {expected} 个，检测到 {count} 个", { view: viewNames[view as keyof typeof viewNames], expected: row.expected, count: row.count })}</span>
              )}
              {original.check?.landmarks?.measurements.map(row =>
                <span key={row.name + "/" + row.view}>{row.count == null
                  ? t("{view} · {name}　预计 {expected} 处，需复核", { view: viewNames[row.view], name: row.name, expected: row.expected })
                  : t("{view} · {name}　预计 {expected} 处，检出近色区域 {count} 处", { view: viewNames[row.view], name: row.name, expected: row.expected, count: row.count })}</span>
              )}
              {original.generation.correction && <span>{t("本轮修订　{text}", { text: original.generation.correction })}</span>}
              {original.generation.redrawViews && <span>{t("本轮重绘　{list}", { list: formatList(original.generation.redrawViews.map(key => {
                const regions = original.generation?.redrawBoxes?.[key];
                return regions ? t("{view} {n} 处", { view: viewNames[key], n: regions.length }) : viewNames[key];
              })) })}</span>}
              {!!original.details?.length && <ul>
                {original.details.map((detail, i) => (
                  <li key={i}>
                    <b>{detail}</b>
                    <span>{t("四视图　{text}", { text: original.review?.details?.[i] ?? t("待核对") })}</span>
                    {modelDetails?.[i] && <span>{t("3D 模型　{text}", { text: modelDetails[i] })}</span>}
                  </li>
                ))}
              </ul>}
              <span>{t("发现漏件或结构偏差时，可让 Agent 参考这张图和整机原图，重新生成「{label}」。", { label: original.label })}</span>
            </section>
          )}
          {current.warnings?.map(warning => <p key={warning}><AlertTriangle size={14} /> {warning}</p>)}
        </dialog>
      )}
    </section>
  );
}

function roundIsoScore(r: AgentModelRound): number | undefined {
  const f = r.fidelity;
  return f?.isoScored ? f.perView?.iso?.overall : undefined;
}

function roundOrthoScore(r: AgentModelRound): number | undefined {
  return r.fidelity?.orthoGeometryScore ?? r.fidelity?.geometryScore;
}

function bestScores(job: AgentModelJob) {
  if (job.best?.heldOut === false || !job.best?.round) return "";
  const round = job.rounds?.find(r => r.round === job.best?.round);
  if (!round) return "";
  const iso = roundIsoScore(round);
  const ortho = roundOrthoScore(round);
  return [iso != null && t("斜视 {score}", { score: formatFixed(iso, 1) }), ortho != null && t("正交几何 {score}", { score: formatFixed(ortho, 1) })].filter(Boolean).join(" · ");
}

function ScoreTrendChart({ rounds }: { rounds: AgentModelRound[] }) {
  const t = useT();
  if (!rounds.some(r => roundIsoScore(r) != null || roundOrthoScore(r) != null)) return null;
  const w = 280;
  const h = 86;
  const padL = 26;
  const padR = 10;
  const padT = 10;
  const padB = 18;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const xAt = (idx: number) =>
    rounds.length === 1 ? padL + plotW / 2 : padL + (idx / (rounds.length - 1)) * plotW;
  const yAt = (score: number) => padT + plotH * (1 - Math.max(0, Math.min(100, score)) / 100);

  const points = (score: typeof roundIsoScore) => rounds.map((r, i) => {
    const value = score(r);
    if (value == null) return "";
    const command = i > 0 && score(rounds[i - 1]) != null ? "L" : "M";
    return `${command}${xAt(i).toFixed(1)},${yAt(value).toFixed(1)}`;
  }).join(" ");
  const passY = yAt(90);

  return (
    <div style={{ margin: "8px 0", padding: "6px 8px", borderRadius: 8, background: "rgba(15,23,42,0.45)", border: "1px solid rgba(148,163,184,0.16)" }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, opacity: 0.85, marginBottom: 4 }}>
        <span>{t("每轮评分趋势")}</span>
        <span style={{ display: "flex", gap: 10 }}>
          <span style={{ color: "#38bdf8" }}>● {t("斜视综合")}</span>
          <span style={{ color: "#a78bfa" }}>● {t("正交几何")}</span>
        </span>
      </div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} style={{ display: "block" }}>
        <line x1={padL} y1={passY} x2={w - padR} y2={passY} stroke="rgba(52,211,153,0.55)" strokeDasharray="3 3" strokeWidth="1" />
        <text x={2} y={passY + 3} fontSize="9" fill="rgba(52,211,153,0.9)">90</text>
        <text x={2} y={padT + plotH + 2} fontSize="9" fill="rgba(148,163,184,0.65)">0</text>
        {rounds.length > 1 && (
          <>
            <path fill="none" stroke="#a78bfa" strokeWidth="1.6" d={points(roundOrthoScore)} />
            <path fill="none" stroke="#38bdf8" strokeWidth="2" d={points(roundIsoScore)} />
          </>
        )}
        {rounds.map((r, i) => {
          const cx = xAt(i);
          const ortho = roundOrthoScore(r);
          const iso = roundIsoScore(r);
          return (
            <g key={r.round}>
              {ortho != null && <circle cx={cx} cy={yAt(ortho)} r="2.6" fill="#a78bfa" />}
              {iso != null && <circle cx={cx} cy={yAt(iso)} r="3.2" fill="#38bdf8" />}
              <text x={cx} y={h - 4} textAnchor="middle" fontSize="9" fill="rgba(203,213,225,0.75)">
                R{r.round}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function Master3DStudioPanel({
  visible = true,
  selectedAssetId,
  onSelectAsset,
  onSendToScene,
  onNotice,
  onError,
  onActiveJobChange,
}: Master3DStudioPanelProps) {
  const t = useT();
  const [jobs, setJobs] = useState<AgentModelJob[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [jobsError, setJobsError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [logModal, setLogModal] = useState<{ jobId: string; content: string; loading: boolean } | null>(null);
  const completedAutoLoaded = useRef<Set<string>>(new Set());
  const hydratedRef = useRef(false);

  const fetchJobs = useCallback(async () => {
    try {
      const res = await apiJson<{ jobs: AgentModelJob[] }>("/production/agent-model/jobs");
      const list = Array.isArray(res.jobs) ? res.jobs : [];
      if (!hydratedRef.current) {
        hydratedRef.current = true;
        for (const j of list) {
          if (j.stage === "completed") completedAutoLoaded.current.add(j.id);
        }
      }
      setJobs(list);
      setJobsError("");
      setActiveId((prev) => {
        const activeLauncher = list.find((j) => ACTIVE_STAGES.has(j.stage) && j.id.startsWith("am_"));
        const prevJob = prev ? list.find((j) => j.id === prev) : undefined;
        if (activeLauncher && (!prevJob || !ACTIVE_STAGES.has(prevJob.stage) || !prevJob.id.startsWith("am_"))) {
          return activeLauncher.id;
        }
        const anyActive = list.find((j) => ACTIVE_STAGES.has(j.stage));
        if (anyActive && (!prevJob || !ACTIVE_STAGES.has(prevJob.stage))) {
          return anyActive.id;
        }
        if (prevJob) return prevJob.id;
        return list[0]?.id ?? null;
      });
    } catch (err) {
      setJobsError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    setLoading(true);
    void fetchJobs().finally(() => setLoading(false));
  }, [fetchJobs]);

  useEffect(() => {
    const onUpdated = (ev: Event) => {
      const detail = (ev as CustomEvent<{ job?: AgentModelJob }>).detail;
      if (detail?.job) {
        const incoming = detail.job;
        setJobs((prev) => [incoming, ...prev.filter((j) => j.id !== incoming.id)]);
        setActiveId(incoming.id);
      } else {
        void fetchJobs();
      }
    };
    window.addEventListener("studio-agent-model-updated", onUpdated);
    window.addEventListener("studio-master3d-updated", onUpdated);
    window.addEventListener("studio-project-changed", onUpdated);
    window.addEventListener("studio-project-items-changed", onUpdated);
    return () => {
      window.removeEventListener("studio-agent-model-updated", onUpdated);
      window.removeEventListener("studio-master3d-updated", onUpdated);
      window.removeEventListener("studio-project-changed", onUpdated);
      window.removeEventListener("studio-project-items-changed", onUpdated);
    };
  }, [fetchJobs]);

  const activeJob = useMemo(
    () => jobs.find((j) => j.id === activeId) ?? jobs[0] ?? null,
    [jobs, activeId],
  );

  useEffect(() => {
    onActiveJobChange?.(activeJob ?? null);
  }, [activeJob, onActiveJobChange]);

  const hasActiveJob = useMemo(
    () => jobs.some((j) => ACTIVE_STAGES.has(j.stage)),
    [jobs],
  );

  useEffect(() => {
    if (!hasActiveJob) return;
    const timer = window.setInterval(() => {
      void fetchJobs();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasActiveJob, fetchJobs]);

  useEffect(() => {
    if (
      activeJob &&
      activeJob.stage === "completed" &&
      activeJob.assetId &&
      !completedAutoLoaded.current.has(activeJob.id)
    ) {
      completedAutoLoaded.current.add(activeJob.id);
      onSelectAsset(activeJob.assetId);
      const scores = bestScores(activeJob);
      onNotice?.(activeJob.best?.passed
        ? scores ? t("建模已完成并达标（{scores}）", { scores }) : t("建模已完成并达标")
        : scores ? t("建模已完成（{scores}）", { scores }) : t("建模已完成"));
    }
  }, [activeJob, onSelectAsset, onNotice, t]);

  async function handleCancel(jobId: string) {
    try {
      await apiJson(`/production/agent-model/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      onNotice?.(t("已取消全部组件运行"));
      setRefresh((n) => n + 1);
      void fetchJobs();
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleResume(jobId: string) {
    try {
      await apiJson(`/production/agent-model/jobs/${encodeURIComponent(jobId)}/resume`, { method: "POST" });
      onNotice?.(t("已恢复并行组件建模"));
      setRefresh((n) => n + 1);
      void fetchJobs();
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleRetry(jobId: string) {
    try {
      const res = await apiJson<{ job?: AgentModelJob }>(`/production/agent-model/jobs/${encodeURIComponent(jobId)}/retry`, { method: "POST" });
      if (res?.job) {
        setJobs((prev) => [res.job!, ...prev.filter((j) => j.id !== res.job!.id)]);
        setActiveId(res.job.id);
        window.dispatchEvent(new CustomEvent("studio-agent-model-updated", { detail: { job: res.job } }));
      } else {
        window.dispatchEvent(new Event("studio-agent-model-updated"));
      }
      onNotice?.(t("已重新启动建模任务"));
      setRefresh((n) => n + 1);
      void fetchJobs();
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleDelete(jobId: string) {
    try {
      await apiJson(`/production/agent-model/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      setJobs((prev) => prev.filter((j) => j.id !== jobId));
      if (activeId === jobId) setActiveId(null);
      onNotice?.(t("已删除建模任务"));
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleOpenLog(jobId: string) {
    setLogModal({ jobId, content: "", loading: true });
    try {
      const res = await apiJson<{ content?: string; exists?: boolean }>(
        `/production/agent-model/jobs/${encodeURIComponent(jobId)}/log?tail=300`,
      );
      setLogModal({
        jobId,
        content: res.exists ? (res.content || t("（日志为空）")) : t("（尚未生成运行日志）"),
        loading: false,
      });
    } catch (err) {
      setLogModal({
        jobId,
        content: err instanceof Error ? err.message : String(err),
        loading: false,
      });
    }
  }

  const deliverableFiles = useMemo(() => {
    const d = activeJob?.deliverables;
    if (!d || typeof d !== "object") return [];
    const files = (d as { files?: Array<{ format?: string; engine?: string; path?: string; triangles?: number; lod0Triangles?:number; lodCount?:number; passed?: boolean }> }).files;
    return Array.isArray(files) ? files : [];
  }, [activeJob]);
  const budgetWarning=activeJob?.deliverables?.overBudgetReason;
  const activeScores = activeJob && bestScores(activeJob);

  return (
    <div className="m3d-panel" style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600 }}>{t("建模任务")}</div>
          <div style={{ fontSize: 12, opacity: 0.85 }}>
            {activeJob?.componentWorkflow
              ? t("点开组件图，对照原图检查结构与补全细节。")
              : t("检查孔洞和薄件后，再确认面数与引擎回读结果。")}
          </div>
        </div>
        <button
          type="button"
          className="icon-btn"
          title={t("刷新任务列表")}
          onClick={() => { setRefresh(n => n + 1); void fetchJobs(); }}
          disabled={loading}
        >
          <RefreshCw size={14} className={loading ? "spin" : ""} />
        </button>
      </div>

      {jobsError && (
        <div role="alert" style={{ fontSize: 12, color: "#f87171", padding: "6px 10px", borderRadius: 8, background: "rgba(239,68,68,0.12)" }}>
          {jobsError}
        </div>
      )}

      {activeJob ? (
        <div
          style={{
            borderRadius: 10,
            padding: 10,
            background: "var(--bg-sunken)",
            border: "1px solid rgba(148,163,184,0.2)",
            display: "flex",
            flexDirection: "column",
            gap: 8,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <div style={{ fontSize: 13, fontWeight: 600, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {activeJob.name}
            </div>
            <span
              style={{
                fontSize: 11,
                padding: "2px 8px",
                borderRadius: 999,
                background:
                  activeJob.stage === "completed"
                    ? activeJob.best?.heldOut === false ? "var(--work-selected)" : activeJob.best?.passed
                      ? "rgba(16,185,129,0.22)"
                      : "rgba(245,158,11,0.22)"
                    : activeJob.stage === "failed"
                      ? "rgba(239,68,68,0.22)"
                      : "rgba(56,189,248,0.22)",
                color:
                  activeJob.stage === "completed"
                    ? activeJob.best?.heldOut === false ? "var(--work-accent)" : activeJob.best?.passed
                      ? "#34d399"
                      : "#fbbf24"
                    : activeJob.stage === "failed"
                      ? "#f87171"
                      : "#38bdf8",
                whiteSpace: "nowrap",
              }}
            >
              {STAGE_LABELS[activeJob.stage] ?? activeJob.stage}
            </span>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 11, opacity: 0.85 }}>
            {ACTIVE_STAGES.has(activeJob.stage) && <Loader2 size={12} className="spin" />}
            {activeJob.stage === "completed" && activeJob.best?.passed && <CheckCircle2 size={12} color="#34d399" />}
            {activeJob.stage === "failed" && <AlertTriangle size={12} color="#f87171" />}
            <span style={{ flex: 1 }}>{activeJob.message || STAGE_LABELS[activeJob.stage]}</span>
            {activeJob.agent?.cli && (
              <span style={{ display: "inline-flex", alignItems: "center", gap: 3, opacity: 0.75 }}>
                <Terminal size={11} />
                {activeJob.agent.cli}
              </span>
            )}
          </div>

          <div style={{ height: 5, borderRadius: 999, background: "rgba(148,163,184,0.18)", overflow: "hidden" }}>
            <div
              style={{
                width: `${Math.max(0, Math.min(100, activeJob.progress || 0))}%`,
                height: "100%",
                background: activeJob.stage === "failed" ? "#ef4444" : "#38bdf8",
                transition: "width 0.3s ease",
              }}
            />
          </div>

          {activeJob.input?.referenceUrl && (
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button type="button" className="m3d-reference-preview" aria-label={t("放大原始参考图")}
                onClick={() => setLightboxUrl(activeJob.input.referenceUrl!)}>
                <JobImage route={activeJob.input.referenceUrl} alt={t("原始参考图")} />
              </button>
              <div style={{ fontSize: 11, opacity: 0.85, display: "flex", flexDirection: "column", gap: 2 }}>
                <strong>{t("原始参考图")}</strong>
                {activeJob.input?.kind === "sheet" &&
                  activeJob.referenceCheck?.available &&
                  activeJob.referenceCheck.geometryCeiling != null && (
                  <span>
                    {tRich("参考图上限：<b>{ceiling}</b>（{verdict}）", {
                      ceiling: formatFixed(Number(activeJob.referenceCheck.geometryCeiling ?? 0), 1),
                      verdict: activeJob.referenceCheck.verdict ?? "",
                      b: (text) => <b>{text}</b>,
                    })}
                  </span>
                )}
                {activeScores && <span>
                  {t("最佳成绩：{scores}", { scores: activeScores })}{" "}
                  {activeJob.best?.round > 0 && (
                    <b style={{ color: activeJob.best.passed ? "#34d399" : "#fbbf24" }}>
                      {activeJob.best.passed ? t("· 已达标") : t("· 未达标")}
                    </b>
                  )}
                </span>}
                {activeJob.componentWorkflow && activeJob.assetId && (
                  <button type="button" className="m3d-component-model" onClick={() => onSelectAsset(activeJob.assetId!)}>
                    <Box size={13} />{selectedAssetId === activeJob.assetId ? t("已在视口中") : t("查看 3D 成品")}
                  </button>
                )}
              </div>
            </div>
          )}

          {visible && (activeJob.componentWorkflow || activeJob.componentSetId || activeJob.parallel) && (
            <ComponentSheets
              key={JSON.stringify([activeJob.id, activeJob.componentSetId])}
              job={activeJob}
              refresh={refresh}
              onCancel={handleCancel}
              onResume={handleResume}
            />
          )}
          {activeJob.best?.heldOut !== false && <ScoreTrendChart rounds={activeJob.rounds || []} />}

          {activeJob.rounds && activeJob.rounds.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 220, overflowY: "auto" }}>
              {activeJob.rounds.map((r) => {
                const isoS = roundIsoScore(r);
                const orthoS = roundOrthoScore(r);
                const urls = Object.entries(r.renderUrls || {});
                return (
                  <div
                    key={r.round}
                    style={{
                      padding: "6px 8px",
                      borderRadius: 8,
                      background: "rgba(30,41,59,0.55)",
                      border: "1px solid rgba(148,163,184,0.14)",
                      fontSize: 11,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <b>{t("第 {round} 轮", { round: String(r.round) })}</b>
                      {(isoS != null || orthoS != null) && (
                        <span>
                          {t("斜视")} <b style={{ color: "#38bdf8" }}>{isoS != null ? formatFixed(isoS, 1) : t("未评分")}</b> · {t("正交")}{" "}
                          <b style={{ color: "#a78bfa" }}>{orthoS != null ? formatFixed(orthoS, 1) : t("未评分")}</b>
                        </span>
                      )}
                    </div>
                    {r.note && <div style={{ opacity: 0.78, marginTop: 2 }}>{r.note}</div>}
                    {urls.length > 0 && (
                      <div style={{ display: "flex", gap: 4, marginTop: 5, flexWrap: "wrap" }}>
                        {urls.map(([vk, vurl]) => (
                          <JobImage
                            key={vk}
                            route={vurl}
                            alt={t("第 {round} 轮 {view}", { round: String(r.round), view: vk })}
                            title={t("{view}（点击放大）", { view: vk })}
                            onClick={() => setLightboxUrl(vurl)}
                            style={{ width: 46, height: 36, objectFit: "cover", borderRadius: 4, cursor: "zoom-in", border: "1px solid rgba(148,163,184,0.22)" }}
                          />
                        ))}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {deliverableFiles.length > 0 && (
            <div className="m3d-delivery-summary">
              <strong>{t("交付文件 · {n}", { n: deliverableFiles.length })}</strong>
              {typeof budgetWarning==="string" && budgetWarning && <p className="is-warning">{budgetWarning}</p>}
              {deliverableFiles.map((f, idx) => (
                <div key={idx}>
                  <div>{String(f.engine || "generic")} / {String(f.format || "").toUpperCase()}
                    <span className={f.passed===false?"is-warning":""}>{f.passed===true?t("回读通过"):f.passed===false?t("回读失败"):t("未验证")}</span>
                  </div>
                  {f.lod0Triangles!=null && <div>{t("LOD0 · {n} 三角面", { n: f.lod0Triangles })}</div>}
                  {f.triangles!=null && <div>{t("合计 · {n} 三角面", { n: f.triangles })}{f.lodCount ? " · " + t("{n} 级细节", { n: f.lodCount }) : ""}</div>}
                </div>
              ))}
            </div>
          )}

          {activeJob.error && (
            <div
              style={{
                fontSize: 11,
                color: "#fca5a5",
                background: "rgba(127,29,29,0.35)",
                border: "1px solid rgba(239,68,68,0.35)",
                borderRadius: 8,
                padding: "6px 8px",
                whiteSpace: "pre-wrap",
                maxHeight: 140,
                overflowY: "auto",
              }}
            >
              {activeJob.error}
            </div>
          )}

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {activeJob.assetId && (
              <>
                {!(activeJob.componentWorkflow && activeJob.input?.referenceUrl) && <button
                  type="button"
                  className="btn-secondary"
                  style={{ fontSize: 11, padding: "5px 10px", display: "inline-flex", alignItems: "center", gap: 4 }}
                  onClick={() => onSelectAsset(activeJob.assetId!)}
                >
                  <Box size={12} />
                  {selectedAssetId === activeJob.assetId ? t("已在视口中") : t("查看 3D 成品")}
                </button>}
                {onSendToScene && (
                  <button
                    type="button"
                    className="btn-secondary"
                    style={{ fontSize: 11, padding: "5px 10px", display: "inline-flex", alignItems: "center", gap: 4 }}
                    onClick={() => onSendToScene(activeJob.assetId!, activeJob.name)}
                  >
                    <Send size={12} />
                    {t("放入场景")}
                  </button>
                )}
              </>
            )}
            {(activeJob.hasLog ?? (activeJob.source !== "agent" || Boolean(activeJob.agent?.log))) && (
              <button
                type="button"
                className="btn-secondary"
                style={{ fontSize: 11, padding: "5px 10px", display: "inline-flex", alignItems: "center", gap: 4 }}
                onClick={() => void handleOpenLog(activeJob.id)}
              >
                <FileText size={12} />
                {t("查看日志")}
              </button>
            )}
          </div>
        </div>
      ) : (
        <div style={{ fontSize: 12, opacity: 0.7, padding: "18px 8px", textAlign: "center" }}>
          {t("暂无建模任务")}
        </div>
      )}

      {jobs.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <div style={{ fontSize: 11, fontWeight: 600, opacity: 0.75 }}>{t("任务历史（{n}）", { n: jobs.length })}</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 4, maxHeight: 180, overflowY: "auto" }}>
            {jobs.map((j) => {
              const selected = activeJob?.id === j.id;
              return (
                <div
                  key={j.id}
                  onClick={() => setActiveId(j.id)}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 6,
                    padding: "6px 8px",
                    borderRadius: 7,
                    cursor: "pointer",
                    background: selected ? "rgba(56,189,248,0.16)" : "rgba(15,23,42,0.35)",
                    border: selected ? "1px solid rgba(56,189,248,0.45)" : "1px solid rgba(148,163,184,0.12)",
                    fontSize: 11,
                  }}
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", fontWeight: 500 }}>
                      {j.name}
                    </div>
                    <div style={{ opacity: 0.7, fontSize: 10 }}>
                      {STAGE_LABELS[j.stage] ?? j.stage}
                      {bestScores(j) && ` · ${bestScores(j)}`}
                      {j.best?.passed ? " · " + t("达标") : ""}
                    </div>
                  </div>
                  {j.best?.passed && <Award size={12} color="#34d399" />}
                  {!ACTIVE_STAGES.has(j.stage) && (
                    <button
                      type="button"
                      className="icon-btn"
                      title={t("重试")}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleRetry(j.id);
                      }}
                    >
                      <RefreshCw size={12} />
                    </button>
                  )}
                  <button
                    type="button"
                    className="icon-btn"
                    title={ACTIVE_STAGES.has(j.stage) ? t("终止并删除任务") : t("删除任务")}
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleDelete(j.id);
                    }}
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {visible && lightboxUrl && <JobLightbox route={lightboxUrl} onClose={() => setLightboxUrl(null)} />}

      {logModal && (
        <div
          className="as-modal-backdrop"
          role="dialog"
          aria-label={t("Agent 运行日志")}
          onClick={() => setLogModal(null)}
        >
          <div
            className="as-modal-card"
            style={{ width: "min(720px, 92vw)", maxHeight: "80vh", display: "flex", flexDirection: "column" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="as-modal-header">
              <h3 style={{ fontSize: 14 }}>{t("Agent 运行日志（{id}）", { id: logModal.jobId })}</h3>
              <button type="button" className="icon-btn" onClick={() => setLogModal(null)}>
                <X size={15} />
              </button>
            </div>
            <pre
              style={{
                flex: 1,
                overflow: "auto",
                margin: 0,
                padding: 12,
                fontSize: 11,
                lineHeight: 1.5,
                background: "rgba(2,6,23,0.85)",
                color: "#e2e8f0",
                borderRadius: 6,
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
              }}
            >
              {logModal.loading ? t("加载日志中…") : logModal.content}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
