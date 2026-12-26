import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  Box,
  CheckCircle2,
  FileText,
  Loader2,
  RefreshCw,
  Send,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import { apiBytes, apiJson } from "./coreApi";
import { t, useT } from "./i18n";
import "./master3d.css";

export interface AgentModelRound {
  round: number;
  renderUrls?: Record<string, string>;
  note?: string;
}

/** A single-concept job (`sa_...`) or an attempt to go on with one (`am_...`). */
export interface AgentModelJob {
  id: string;
  name: string;
  createdAt: number;
  updatedAt?: number;
  hasLog: boolean;
  input: {
    referenceUrl?: string;
  };
  stage: "queued" | "launching" | "modeling" | "completed" | "failed" | "cancelled";
  progress: number;
  message: string;
  agent?: {
    cli?: string;
    startedAt?: number;
  };
  rounds?: AgentModelRound[];
  /** Its best version meets the bar for a delivery. */
  passed?: boolean;
  assetId?: string | null;
  deliverables?: { files?: { format: string; engine: string; lod0Triangles?: number | null; passed: boolean }[] };
  error?: string | null;
}

export interface Master3DStudioPanelProps {
  visible?: boolean;
  selectedAssetId?: string | null;
  onSelectAsset: (assetId: string) => void;
  onSendToScene?: (assetId: string, name: string) => void;
  onNotice?: (msg: string) => void;
  onError?: (msg: string) => void;
  onActiveJobChange?: (job: AgentModelJob | null) => void;
}

const STAGE_LABELS: Record<AgentModelJob["stage"], string> = {
  get queued() { return t("排队中"); },
  get launching() { return t("启动 Agent"); },
  get modeling() { return t("建模迭代中"); },
  get completed() { return t("已完成"); },
  get failed() { return t("失败"); },
  get cancelled() { return t("已取消"); },
};

export const ACTIVE_STAGES: ReadonlySet<AgentModelJob["stage"]> = new Set(["queued", "launching", "modeling"]);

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
      onNotice?.(activeJob.passed ? t("建模已完成并达标") : t("建模已完成"));
    }
  }, [activeJob, onSelectAsset, onNotice, t]);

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

  const deliverableFiles = activeJob?.deliverables?.files ?? [];

  return (
    <div className="m3d-panel" style={{ padding: "10px 12px", display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <div>
          <div style={{ fontSize: 13, fontWeight: 600 }}>{t("建模任务")}</div>
          <div style={{ fontSize: 12, opacity: 0.85 }}>
            {t("检查孔洞和薄件后，再确认面数与引擎回读结果。")}
          </div>
        </div>
        <button
          type="button"
          className="icon-btn"
          title={t("刷新任务列表")}
          onClick={() => void fetchJobs()}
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
                    ? "var(--work-selected)"
                    : activeJob.stage === "failed"
                      ? "rgba(239,68,68,0.22)"
                      : "rgba(56,189,248,0.22)",
                color:
                  activeJob.stage === "completed"
                    ? "var(--work-accent)"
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
            {activeJob.stage === "completed" && activeJob.passed && <CheckCircle2 size={12} color="#34d399" />}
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
              </div>
            </div>
          )}

          {activeJob.rounds && activeJob.rounds.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 220, overflowY: "auto" }}>
              {activeJob.rounds.map((r) => {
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
                    <b>{t("第 {round} 轮", { round: String(r.round) })}</b>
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
              {deliverableFiles.map((f, idx) => (
                <div key={idx}>
                  <div>{f.engine} / {f.format.toUpperCase()}
                    <span className={f.passed ? "" : "is-warning"}>{f.passed ? t("回读通过") : t("回读失败")}</span>
                  </div>
                  {f.lod0Triangles!=null && <div>{t("LOD0 · {n} 三角面", { n: f.lod0Triangles })}</div>}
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
                <button
                  type="button"
                  className="btn-secondary"
                  style={{ fontSize: 11, padding: "5px 10px", display: "inline-flex", alignItems: "center", gap: 4 }}
                  onClick={() => onSelectAsset(activeJob.assetId!)}
                >
                  <Box size={12} />
                  {selectedAssetId === activeJob.assetId ? t("已在视口中") : t("查看 3D 成品")}
                </button>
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
            {activeJob.hasLog && (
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
                      {j.passed ? " · " + t("达标") : ""}
                    </div>
                  </div>
                  {j.passed && <Award size={12} color="#34d399" />}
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
