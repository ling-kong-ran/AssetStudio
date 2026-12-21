import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { apiBytes, apiJson, post } from "../coreApi";
import { getLocale, useT } from "../i18n";
import { useProjects } from "../projects";
import "./ConceptDraftCard.css";

export interface ConceptFinding {
  ruleId: string;
  severity: "note" | "warning";
  message: string;
  fixableByRedraw?: boolean;
  source?: string;
}

export interface ConceptCheckResult {
  ok: boolean;
  width?: number;
  height?: number;
  findings: ConceptFinding[];
}

export interface ConceptCandidate {
  id: string;
  source: "image_channel" | "agent_tool" | "user_upload";
  round: number;
  createdAt?: number;
  model?: string | null;
  channelName?: string | null;
  check: ConceptCheckResult;
  imageUrl: string;
}

export interface ConceptDraft {
  id: string;
  description: string;
  assumption?: string;
  notes?: string;
  state: "generating" | "waiting" | "approved" | "declined";
  createdAt: number;
  updatedAt: number;
  currentRound: number;
  roundCandidateCount: number;
  maxCandidatesPerRound: number;
  selectedCandidateId: string | null;
  approvedCandidateId: string | null;
  singleAssetJobId: string | null;
  sourceJobId?: string | null;
  declineNote: string;
  channelAvailable: boolean;
  channelMessage?: string;
  candidates: ConceptCandidate[];
}

export interface ConceptRule {
  id: string;
  title: string;
  reason: string;
  checkedBy: string;
}

const DRAFTS_EVENT = "studio-concept-drafts-changed";

export function notifyConceptDraftsChanged() {
  window.dispatchEvent(new CustomEvent(DRAFTS_EVENT));
}

export function useConceptDrafts(enabled = true) {
  const { revision } = useProjects();
  const [drafts, setDrafts] = useState<ConceptDraft[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState("");

  const refresh = useCallback(async (signal?: AbortSignal) => {
    try {
      const res = await apiJson<{ drafts: ConceptDraft[] }>("/concept-drafts", { signal });
      if (!signal?.aborted && Array.isArray(res?.drafts)) {
        setDrafts(res.drafts);
        setError("");
        setLoaded(true);
      }
    } catch (err) {
      if (!signal?.aborted) {
        setError(err instanceof Error ? err.message : String(err));
        setLoaded(true);
      }
    }
  }, []);

  useEffect(() => {
    if (!enabled) return;
    const ctrl = new AbortController();
    let timer = 0;
    const tick = async () => {
      await refresh(ctrl.signal);
      if (!ctrl.signal.aborted) {
        timer = window.setTimeout(() => void tick(), 3000);
      }
    };
    const onChanged = () => void refresh(ctrl.signal);
    window.addEventListener(DRAFTS_EVENT, onChanged);
    void tick();
    return () => {
      ctrl.abort();
      window.clearTimeout(timer);
      window.removeEventListener(DRAFTS_EVENT, onChanged);
    };
  }, [enabled, revision, refresh]);

  const updateOne = useCallback((next: ConceptDraft) => {
    setDrafts((prev) => {
      const idx = prev.findIndex((d) => d.id === next.id);
      if (idx >= 0) {
        const copy = prev.slice();
        copy[idx] = next;
        return copy;
      }
      return [next, ...prev];
    });
  }, []);

  return { drafts, loaded, error, refresh, updateOne };
}

function useConceptRules() {
  const locale = getLocale();
  const [rules, setRules] = useState<ConceptRule[]>([]);
  const [error, setError] = useState("");
  const loadedLocale = useRef<string>("");

  const ensureLoaded = useCallback(async () => {
    if (loadedLocale.current === locale && rules.length > 0) return;
    try {
      const res = await apiJson<{ rules: ConceptRule[] }>("/concept-drafts/rules");
      if (Array.isArray(res?.rules)) {
        loadedLocale.current = locale;
        setRules(res.rules);
        setError("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [locale, rules.length]);

  useEffect(() => {
    if (loadedLocale.current && loadedLocale.current !== locale) {
      loadedLocale.current = "";
      setRules([]);
      setError("");
    }
  }, [locale]);

  return { rules, error, ensureLoaded };
}

function useCandidateBlob(imageUrl: string | null) {
  const [src, setSrc] = useState("");
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!imageUrl) {
      setSrc("");
      setFailed(false);
      return;
    }
    const ctrl = new AbortController();
    let objUrl = "";
    setFailed(false);
    apiBytes(imageUrl, { signal: ctrl.signal })
      .then((buf) => {
        if (ctrl.signal.aborted) return;
        objUrl = URL.createObjectURL(new Blob([buf], { type: "image/png" }));
        setSrc(objUrl);
      })
      .catch(() => {
        if (!ctrl.signal.aborted) setFailed(true);
      });
    return () => {
      ctrl.abort();
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [imageUrl]);

  return { src, failed };
}

export function ConceptRulesLink() {
  const t = useT();
  const { rules, error: rulesError, ensureLoaded } = useConceptRules();
  const [open, setOpen] = useState(false);
  const [pos, setPos] = useState<{ top: number; left: number }>({ top: 48, left: 24 });
  const btnRef = useRef<HTMLButtonElement>(null);
  const popRef = useRef<HTMLDivElement>(null);

  const toggle = () => {
    if (!open) {
      void ensureLoaded();
      const rect = btnRef.current?.getBoundingClientRect();
      if (rect) {
        const popW = Math.min(360, window.innerWidth - 24);
        const left = Math.max(12, Math.min(rect.left, window.innerWidth - popW - 12));
        const spaceBelow = window.innerHeight - rect.bottom - 16;
        const top = spaceBelow >= 240 ? rect.bottom + 6 : Math.max(12, rect.top - Math.min(440, window.innerHeight * 0.65));
        setPos({ top, left });
      }
    }
    setOpen((v) => !v);
  };

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    const onDown = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (
        target &&
        !popRef.current?.contains(target) &&
        !btnRef.current?.contains(target)
      ) {
        setOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    window.addEventListener("mousedown", onDown);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("mousedown", onDown);
    };
  }, [open]);

  return (
    <span className="cdc-pop-wrap">
      <button
        ref={btnRef}
        type="button"
        className="cdc-link"
        aria-expanded={open}
        aria-haspopup="dialog"
        onClick={toggle}
      >
        {t("出图建议")}
      </button>
      {open &&
        createPortal(
          <div
            ref={popRef}
            className="cdc-popover"
            role="dialog"
            aria-label={t("出图建议")}
            style={{ top: `${pos.top}px`, left: `${pos.left}px` }}
          >
            <div className="cdc-pop-head">
              <p className="cdc-pop-title">{t("出图建议")}</p>
              <button type="button" className="cdc-link" onClick={() => setOpen(false)}>
                {t("关闭")}
              </button>
            </div>
            {rulesError ? (
              <p className="cdc-error" role="alert">{rulesError}</p>
            ) : (
              <ul className="cdc-pop-list">
                {rules.map((r) => (
                  <li key={r.id} className="cdc-pop-item">
                    <span className="cdc-pop-rule-title">{r.title}</span>
                    <span className="cdc-pop-rule-reason">{r.reason}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>,
          document.body,
        )}
    </span>
  );
}

function CandidateThumb({
  candidate,
  selected,
  index,
  onSelect,
}: {
  candidate: ConceptCandidate;
  selected: boolean;
  index: number;
  onSelect: () => void;
}) {
  const t = useT();
  const { src, failed } = useCandidateBlob(candidate.imageUrl);
  return (
    <button
      type="button"
      className={"cdc-thumb" + (selected ? " is-selected" : "")}
      aria-pressed={selected}
      aria-label={t("候选图 {index}", { index: String(index + 1) })}
      onClick={onSelect}
    >
      {src ? <img src={src} alt={t("候选图 {index}", { index: String(index + 1) })} /> : failed ? <span role="alert">{t("图像读取失败")}</span> : null}
    </button>
  );
}

function Lightbox({
  src,
  alt,
  onClose,
}: {
  src: string;
  alt: string;
  onClose: () => void;
}) {
  const t = useT();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return createPortal(
    <div
      className="cdc-lightbox"
      role="dialog"
      aria-modal="true"
      aria-label={t("概念图大图预览")}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="cdc-lightbox-bar">
        <span className="cdc-desc">{alt}</span>
        <button type="button" className="cdc-btn cdc-btn-quiet" onClick={onClose}>
          {t("关闭")}
        </button>
      </div>
      <img className="cdc-lightbox-img" src={src} alt={alt} />
    </div>,
    document.body,
  );
}

export function ConceptFindingsList({ findings }: { findings: ConceptFinding[] }) {
  const t = useT();
  if (!findings || findings.length === 0) {
    return (
      <ul className="cdc-findings">
        <li className="cdc-finding">
          <span className="cdc-mark is-ok" aria-hidden="true" />
          <span>{t("符合出图建议")}</span>
        </li>
      </ul>
    );
  }
  return (
    <ul className="cdc-findings">
      {findings.map((f, idx) => (
        <li key={`${f.ruleId}-${idx}`} className="cdc-finding">
          <span className={"cdc-mark " + (f.severity === "warning" ? "is-warning" : "is-note")} aria-hidden="true" />
          <span>{f.message}</span>
        </li>
      ))}
    </ul>
  );
}

export function ConceptDraftCard({
  draft,
  onUpdated,
  onOpenJob,
  onSendFeedback,
}: {
  draft: ConceptDraft;
  onUpdated?: (next: ConceptDraft) => void;
  onOpenJob?: (jobId: string) => void;
  onSendFeedback?: (message: string) => void;
}) {
  const t = useT();
  const [pickedId, setPickedId] = useState<string | null>(
    draft.approvedCandidateId || draft.selectedCandidateId || draft.candidates[draft.candidates.length - 1]?.id || null,
  );
  const [declining, setDeclining] = useState(false);
  const [declineText, setDeclineText] = useState("");
  const [busyAction, setBusyAction] = useState<"approve" | "another" | "decline" | null>(null);
  const [error, setError] = useState("");
  const [zoomOpen, setZoomOpen] = useState(false);

  useEffect(() => {
    const preferred =
      draft.approvedCandidateId ||
      draft.selectedCandidateId ||
      draft.candidates[draft.candidates.length - 1]?.id ||
      null;
    if (preferred && (!pickedId || !draft.candidates.some((c) => c.id === pickedId))) {
      setPickedId(preferred);
    }
  }, [draft.approvedCandidateId, draft.selectedCandidateId, draft.candidates, pickedId]);

  const activeCandidate =
    draft.candidates.find((c) => c.id === pickedId) ||
    draft.candidates[draft.candidates.length - 1] ||
    null;

  const { src: mainSrc, failed: mainFailed } = useCandidateBlob(activeCandidate?.imageUrl || null);

  async function handleApprove() {
    if (!activeCandidate || busyAction) return;
    setBusyAction("approve");
    setError("");
    try {
      const res = await apiJson<{ ok: boolean; draft: ConceptDraft }>(
        `/concept-drafts/${encodeURIComponent(draft.id)}/approve`,
        post({ candidateId: activeCandidate.id }),
      );
      if (res?.draft) {
        onUpdated?.(res.draft);
        notifyConceptDraftsChanged();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("确认失败，请稍后重试"));
    } finally {
      setBusyAction(null);
    }
  }

  async function handleAnother() {
    if (busyAction) return;
    setBusyAction("another");
    setError("");
    try {
      const res = await apiJson<{ ok: boolean; draft: ConceptDraft }>(
        `/concept-drafts/${encodeURIComponent(draft.id)}/another`,
        post({}),
      );
      if (res?.draft) {
        onUpdated?.(res.draft);
        const latest = res.draft.selectedCandidateId;
        if (latest) setPickedId(latest);
        notifyConceptDraftsChanged();
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : t("未能生成新的候选图"));
    } finally {
      setBusyAction(null);
    }
  }

  async function handleDeclineSubmit(e: React.FormEvent) {
    e.preventDefault();
    const note = declineText.trim();
    if (!note || busyAction) return;
    setBusyAction("decline");
    setError("");
    try {
      const res = await apiJson<{ ok: boolean; draft: ConceptDraft }>(
        `/concept-drafts/${encodeURIComponent(draft.id)}/decline`,
        post({ note }),
      );
      if (res?.draft) {
        onUpdated?.(res.draft);
        notifyConceptDraftsChanged();
      }
      setDeclining(false);
      setDeclineText("");
      onSendFeedback?.(note);
    } catch (err) {
      setError(err instanceof Error ? err.message : t("发送失败，请稍后重试"));
    } finally {
      setBusyAction(null);
    }
  }

  if (draft.state === "generating") {
    return (
      <article className="cdc-card is-compact" aria-label={t("概念图草稿")}>
        {draft.description && <p className="cdc-desc">{draft.description}</p>}
        <p className="cdc-progress-line" role="status">{t("正在生成概念图…")}</p>
        <div className="cdc-actions">
          <span className="cdc-spacer" />
          <ConceptRulesLink />
        </div>
      </article>
    );
  }

  if (draft.state === "approved") {
    return (
      <article className="cdc-card is-compact" aria-label={t("概念图草稿")}>
        <div className="cdc-state-row">
          {mainSrc && (
            <button
              type="button"
              className="cdc-mini-thumb"
              aria-label={t("放大概念图")}
              onClick={() => setZoomOpen(true)}
            >
              <img src={mainSrc} alt={draft.description || t("已确认的概念图")} />
            </button>
          )}
          <div className="cdc-state-body">
            <p className="cdc-state-title">{t("已确认，正在建模")}</p>
            {draft.description && <p className="cdc-state-sub">{draft.description}</p>}
            {draft.singleAssetJobId && (
              onOpenJob ? (
                <button
                  type="button"
                  className="cdc-job-link"
                  onClick={() => onOpenJob(draft.singleAssetJobId!)}
                >
                  {t("查看建模任务")}
                </button>
              ) : (
                <span className="cdc-state-sub">{draft.singleAssetJobId}</span>
              )
            )}
          </div>
        </div>
        {zoomOpen && mainSrc && (
          <Lightbox
            src={mainSrc}
            alt={draft.description || t("已确认的概念图")}
            onClose={() => setZoomOpen(false)}
          />
        )}
      </article>
    );
  }

  if (draft.state === "declined") {
    return (
      <article className="cdc-card is-compact" aria-label={t("概念图草稿")}>
        <div className="cdc-state-row">
          {mainSrc && (
            <button
              type="button"
              className="cdc-mini-thumb"
              aria-label={t("放大概念图")}
              onClick={() => setZoomOpen(true)}
            >
              <img src={mainSrc} alt={draft.description || t("概念图候选")} />
            </button>
          )}
          <div className="cdc-state-body">
            <p className="cdc-state-title">{t("等待 Agent 重画")}</p>
            {draft.description && <p className="cdc-state-sub">{draft.description}</p>}
          </div>
        </div>
        {draft.declineNote && <p className="cdc-note-quote">{draft.declineNote}</p>}
        <div className="cdc-actions">
          <span className="cdc-spacer" />
          <ConceptRulesLink />
        </div>
        {zoomOpen && mainSrc && (
          <Lightbox
            src={mainSrc}
            alt={draft.description || t("概念图候选")}
            onClose={() => setZoomOpen(false)}
          />
        )}
      </article>
    );
  }

  const canAnother =
    draft.channelAvailable &&
    draft.roundCandidateCount < draft.maxCandidatesPerRound &&
    busyAction === null;

  return (
    <article className="cdc-card" aria-label={t("概念图草稿")}>
      {activeCandidate ? (
        mainSrc ? (
          <button
            type="button"
            className="cdc-stage-btn"
            aria-label={t("放大概念图")}
            onClick={() => setZoomOpen(true)}
          >
            <img className="cdc-stage-img" src={mainSrc} alt={draft.description || t("概念图候选")} />
          </button>
        ) : (
          <div className="cdc-img-placeholder">
            {mainFailed ? t("图片暂不可用") : t("载入概念图…")}
          </div>
        )
      ) : (
        <p className="cdc-progress-line">
          {draft.channelMessage || t("等待概念图…")}
        </p>
      )}

      {draft.candidates.length > 1 && (
        <div className="cdc-thumbs" role="group" aria-label={t("切换候选图")}>
          {draft.candidates.map((cand, idx) => (
            <CandidateThumb
              key={cand.id}
              candidate={cand}
              index={idx}
              selected={cand.id === activeCandidate?.id}
              onSelect={() => setPickedId(cand.id)}
            />
          ))}
        </div>
      )}

      {draft.description && <p className="cdc-desc">{draft.description}</p>}
      {draft.assumption && <p className="cdc-assumption">{draft.assumption}</p>}

      {activeCandidate && <ConceptFindingsList findings={activeCandidate.check?.findings || []} />}

      {error && <p className="cdc-error" role="alert">{error}</p>}

      {declining ? (
        <form className="cdc-decline-form" onSubmit={(e) => void handleDeclineSubmit(e)}>
          <input
            type="text"
            className="cdc-input"
            aria-label={t("哪里不对？")}
            placeholder={t("哪里不对？")}
            value={declineText}
            onChange={(e) => setDeclineText(e.target.value)}
            autoFocus
            disabled={busyAction !== null}
          />
          <button
            type="submit"
            className="cdc-btn cdc-btn-primary"
            disabled={!declineText.trim() || busyAction !== null}
          >
            {busyAction === "decline" ? t("发送中…") : t("发送")}
          </button>
          <button
            type="button"
            className="cdc-btn cdc-btn-quiet"
            disabled={busyAction !== null}
            onClick={() => {
              setDeclining(false);
              setDeclineText("");
            }}
          >
            {t("取消")}
          </button>
        </form>
      ) : (
        <div className="cdc-actions">
          {activeCandidate && (
            <>
              <button
                type="button"
                className="cdc-btn cdc-btn-primary"
                disabled={busyAction !== null}
                onClick={() => void handleApprove()}
              >
                {busyAction === "approve" ? t("启动中…") : t("用这张建模")}
              </button>
              <button
                type="button"
                className="cdc-btn cdc-btn-quiet"
                disabled={!canAnother}
                title={
                  !draft.channelAvailable
                    ? t("未配置生图渠道")
                    : draft.roundCandidateCount >= draft.maxCandidatesPerRound
                      ? t("这一轮已达到 4 张上限")
                      : undefined
                }
                onClick={() => void handleAnother()}
              >
                {busyAction === "another" ? t("生成中…") : t("再来一张")}
              </button>
              <button
                type="button"
                className="cdc-btn cdc-btn-quiet"
                disabled={busyAction !== null}
                onClick={() => setDeclining(true)}
              >
                {t("不合适…")}
              </button>
            </>
          )}
          <span className="cdc-spacer" />
          <ConceptRulesLink />
        </div>
      )}

      {zoomOpen && mainSrc && (
        <Lightbox
          src={mainSrc}
          alt={draft.description || t("概念图候选")}
          onClose={() => setZoomOpen(false)}
        />
      )}
    </article>
  );
}

/**
 * Self-contained list of open concept drafts. Mounts in one line in StudioAgentDrawer or the model empty stage.
 * Renders nothing when no drafts exist for the current project.
 */
export default function ConceptDraftList({
  variant = "drawer",
  onOpenJob,
  onSendFeedback,
}: {
  variant?: "drawer" | "stage";
  onOpenJob?: (jobId: string) => void;
  onSendFeedback?: (message: string) => void;
}) {
  const { drafts, error, updateOne } = useConceptDrafts(true);
  if (drafts.length === 0 && !error) return null;
  return (
    <div className={"cdc-list " + (variant === "stage" ? "is-stage" : "is-drawer")}>
      {error && <p className="cdc-error" role="alert">{error}</p>}
      {drafts.map((draft) => (
        <ConceptDraftCard
          key={draft.id}
          draft={draft}
          onUpdated={updateOne}
          onOpenJob={onOpenJob}
          onSendFeedback={onSendFeedback}
        />
      ))}
    </div>
  );
}

/**
 * Advisory check rows + "重画成干净的概念图" + "出图建议" for an existing uploaded reference image.
 */
export function ConceptUploadCheck({
  imageDataUrl,
  description = "",
  compact = false,
}: {
  imageDataUrl: string | null | undefined;
  description?: string;
  compact?: boolean;
}) {
  const t = useT();
  const [check, setCheck] = useState<ConceptCheckResult | null>(null);
  const [checking, setChecking] = useState(false);
  const [redrawing, setRedrawing] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (!imageDataUrl) {
      setCheck(null);
      setNotice("");
      setError("");
      return;
    }
    const ctrl = new AbortController();
    setChecking(true);
    setNotice("");
    setError("");
    apiJson<{ ok: boolean; check: ConceptCheckResult }>(
      "/concept-drafts/check",
      { ...post({ imageBase64: imageDataUrl }), signal: ctrl.signal },
    )
      .then((res) => {
        if (!ctrl.signal.aborted && res?.check) {
          setCheck(res.check);
        }
      })
      .catch((err) => {
        if (!ctrl.signal.aborted) {
          setCheck(null);
          setError(err instanceof Error ? err.message : String(err));
        }
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setChecking(false);
      });
    return () => ctrl.abort();
  }, [imageDataUrl]);

  if (!imageDataUrl) return null;

  async function handleRedraw() {
    if (!imageDataUrl || redrawing) return;
    setRedrawing(true);
    setError("");
    setNotice("");
    try {
      await apiJson<{ ok: boolean; draft: ConceptDraft }>(
        "/concept-drafts/redraw",
        post({ imageBase64: imageDataUrl, description }),
      );
      setNotice(t("已生成重画草稿，请过目确认"));
      notifyConceptDraftsChanged();
    } catch (err) {
      setError(err instanceof Error ? err.message : t("重画失败，请检查生图渠道配置"));
    } finally {
      setRedrawing(false);
    }
  }

  return (
    <div className={"cdc-upload-check" + (compact ? " is-compact" : "")}>
      {checking ? (
        <p className="cdc-progress-line">{t("正在检查概念图…")}</p>
      ) : check ? (
        <ConceptFindingsList findings={check.findings} />
      ) : null}
      {notice && <p className="cdc-progress-line">{notice}</p>}
      {error && <p className="cdc-error" role="alert">{error}</p>}
      <div className="cdc-actions">
        {check && check.findings.length > 0 && (
          <button
            type="button"
            className="cdc-btn cdc-btn-quiet"
            disabled={redrawing}
            onClick={() => void handleRedraw()}
          >
            {redrawing ? t("重画中…") : t("重画成干净的概念图")}
          </button>
        )}
        <span className="cdc-spacer" />
        <ConceptRulesLink />
      </div>
    </div>
  );
}
