import { useEffect, useState } from "react";
import { Loader2, RotateCcw, Sparkles, X } from "lucide-react";
import { apiJson } from "../coreApi";
import { formatNumber, useT } from "../i18n";
import { gameBudgets, type BudgetCategory } from "../ModelDelivery";
import { Prop } from "../shell/Plate";
import { jsonPost } from "../useProduction";

export interface ModelingBudgetPayload {
  category: BudgetCategory;
  categoryLabel: string;
  platform: "pc" | "mobile";
  maxTriangles: number;
  lodLevels: number[];
}

interface CachedBudgetEntry {
  category: BudgetCategory;
  maxTriangles: number;
  lodLevels: number[];
  source: "agent" | "fallback";
  reason: string;
  confirmed?: boolean;
  unlimited?: boolean;
}

const BUDGET_CACHE_KEY = "asset-studio.model.budget-cache.v1";

function imageFingerprint(b64: string): string {
  const s = b64.trim();
  const n = s.length;
  const mid = Math.floor(n / 2);
  return `img:${n}:${s.slice(0, 48)}:${s.slice(mid, mid + 48)}:${s.slice(-48)}`;
}

export function budgetSubjectKey(
  platform: "pc" | "mobile",
  assetId?: string | null,
  imageBase64?: string | null,
  prompt?: string,
): string {
  if (imageBase64 && imageBase64.trim()) return `${platform}|${imageFingerprint(imageBase64)}`;
  if (assetId && assetId.trim()) return `${platform}|asset:${assetId.trim()}`;
  return `${platform}|prompt:${(prompt || "").trim().toLowerCase().slice(0, 120)}`;
}

function readBudgetCache(): Record<string, CachedBudgetEntry> {
  try {
    const raw = sessionStorage.getItem(BUDGET_CACHE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, CachedBudgetEntry>) : {};
  } catch {
    return {};
  }
}

function writeBudgetCache(key: string, entry: CachedBudgetEntry) {
  try {
    const map = readBudgetCache();
    map[key] = entry;
    const keys = Object.keys(map);
    if (keys.length > 30) {
      for (const old of keys.slice(0, keys.length - 30)) delete map[old];
    }
    sessionStorage.setItem(BUDGET_CACHE_KEY, JSON.stringify(map));
  } catch {
    // private mode / quota exceeded
  }
}

/** Return a previously confirmed budget for the exact same concept image / model (skipping re-evaluation & popup). */
export function getConfirmedBudget(
  platform: "pc" | "mobile",
  assetId?: string | null,
  imageBase64?: string | null,
  prompt?: string,
): { hit: true; budget: ModelingBudgetPayload | null } | { hit: false } {
  const key = budgetSubjectKey(platform, assetId, imageBase64, prompt);
  const entry = readBudgetCache()[key];
  if (!entry || !entry.confirmed) return { hit: false };
  if (entry.unlimited) return { hit: true, budget: null };
  const cat = entry.category in gameBudgets.categories ? entry.category : "medium_prop";
  return {
    hit: true,
    budget: {
      category: cat,
      categoryLabel: gameBudgets.categories[cat].label,
      platform,
      maxTriangles: entry.maxTriangles,
      lodLevels: [...entry.lodLevels],
    },
  };
}

/**
 * Shown right before a 3D modeling/edit action starts: asks the Agent to dynamically evaluate
 * a fitting final low-poly triangle cap (high-poly first, then retopo + normal/AO bake), lets
 * the user adjust it, and auto-confirms after 10 seconds if untouched.
 */
export function BudgetConfirmDialog({
  summary,
  prompt,
  imageBase64,
  assetId,
  category,
  onCategory,
  platform,
  onPlatform,
  onConfirm,
  onConfirmUnlimited,
  onCancel,
}: {
  summary: string;
  prompt: string;
  imageBase64?: string | null;
  assetId?: string | null;
  category: BudgetCategory;
  onCategory: (c: BudgetCategory) => void;
  platform: "pc" | "mobile";
  onPlatform: (p: "pc" | "mobile") => void;
  onConfirm: (budget: ModelingBudgetPayload) => void;
  onConfirmUnlimited: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  const [estimating, setEstimating] = useState(true);
  const [estimateError, setEstimateError] = useState("");
  const [hasRealEstimate, setHasRealEstimate] = useState(false);
  const [source, setSource] = useState<"agent" | "fallback">("agent");
  const [reason, setReason] = useState("");
  const [evalCategory, setEvalCategory] = useState<BudgetCategory>(category);
  const [maxTrisInput, setMaxTrisInput] = useState("");
  const [lodLevels, setLodLevels] = useState<number[]>([1.0, 0.5, 0.25, 0.1]);
  const [secondsLeft, setSecondsLeft] = useState(10);
  const [evalNonce, setEvalNonce] = useState(0);
  const cacheKey = budgetSubjectKey(platform, assetId, imageBase64, prompt);

  useEffect(() => {
    let alive = true;
    const cached = evalNonce === 0 ? readBudgetCache()[cacheKey] : undefined;
    if (cached && cached.source === "agent" && cached.maxTriangles >= 500) {
      const cat = (cached.category in gameBudgets.categories ? cached.category : category) as BudgetCategory;
      setEvalCategory(cat);
      onCategory(cat);
      setMaxTrisInput(String(cached.maxTriangles));
      setLodLevels(cached.lodLevels.length ? cached.lodLevels : [1.0, 0.5, 0.25, 0.1]);
      setSource("agent");
      setReason(cached.reason || "");
      setEstimateError("");
      setHasRealEstimate(true);
      setSecondsLeft(10);
      setEstimating(false);
      return () => {
        alive = false;
      };
    }
    setEstimating(true);
    setEstimateError("");
    setHasRealEstimate(false);
    setReason("");
    void apiJson<{
      ok: boolean;
      source?: "agent" | "fallback";
      category?: BudgetCategory;
      maxTriangles?: number;
      lodLevels?: number[];
      reason?: string;
    }>(
      "/production/agent-model/estimate-budget",
      jsonPost({
        prompt,
        platform,
        imageBase64: imageBase64 ?? null,
        assetId: assetId ?? null,
      }),
    )
      .then((res) => {
        if (!alive) return;
        const rawTris = Number(res.maxTriangles);
        if (!res.ok || res.source === "fallback" || !Number.isFinite(rawTris) || rawTris < 500) {
          setHasRealEstimate(false);
          setEstimateError(res.reason || t("未能获取预算评估结果，请重试或手动输入三角面上限。"));
          return;
        }
        const cat = (res.category && res.category in gameBudgets.categories ? res.category : category) as BudgetCategory;
        const tris = Math.max(500, Math.min(250000, Math.round(rawTris)));
        const lods = Array.isArray(res.lodLevels) && res.lodLevels.length ? res.lodLevels : [1.0, 0.5, 0.25, 0.1];
        const rsn = res.reason || "";
        setEvalCategory(cat);
        onCategory(cat);
        setMaxTrisInput(String(tris));
        setLodLevels(lods);
        setSource("agent");
        setReason(rsn);
        setEstimateError("");
        setHasRealEstimate(true);
        setSecondsLeft(10);
        writeBudgetCache(cacheKey, { category: cat, maxTriangles: tris, lodLevels: lods, source: "agent", reason: rsn });
      })
      .catch((err) => {
        if (!alive) return;
        const detail = err instanceof Error ? err.message : String(err || "");
        setHasRealEstimate(false);
        setEstimateError(detail ? t("预算评估失败：{error}", { error: detail }) : t("未能获取预算评估结果，请重试或手动输入三角面上限。"));
      })
      .finally(() => {
        if (alive) setEstimating(false);
      });
    return () => {
      alive = false;
    };
  }, [cacheKey, evalNonce]);

  const parsedTris = Math.max(0, Math.min(250000, Math.round(Number(maxTrisInput) || 0)));

  const buildPayload = (): ModelingBudgetPayload => ({
    category: evalCategory,
    categoryLabel: gameBudgets.categories[evalCategory].label,
    platform,
    maxTriangles: Math.max(500, parsedTris),
    lodLevels: [...lodLevels],
  });

  const confirmAndRemember = () => {
    if (parsedTris < 500) return;
    const payload = buildPayload();
    if (hasRealEstimate) {
      writeBudgetCache(cacheKey, {
        category: payload.category,
        maxTriangles: payload.maxTriangles,
        lodLevels: payload.lodLevels,
        source,
        reason,
        confirmed: true,
        unlimited: false,
      });
    }
    onConfirm(payload);
  };

  const confirmUnlimitedAndRemember = () => {
    if (hasRealEstimate && parsedTris >= 500) {
      writeBudgetCache(cacheKey, {
        category: evalCategory,
        maxTriangles: parsedTris,
        lodLevels: [...lodLevels],
        source,
        reason,
        confirmed: true,
        unlimited: true,
      });
    }
    onConfirmUnlimited();
  };

  useEffect(() => {
    if (estimating || !hasRealEstimate || Boolean(estimateError) || parsedTris < 500) return;
    if (secondsLeft <= 0) {
      confirmAndRemember();
      return;
    }
    const timer = window.setTimeout(() => {
      setSecondsLeft((s) => s - 1);
    }, 1000);
    return () => window.clearTimeout(timer);
  }, [estimating, hasRealEstimate, estimateError, secondsLeft, parsedTris]);

  return (
    <div className="dr"><div className="modal-layer" role="dialog" aria-modal="true" aria-label={t("确认建模预算与拓扑烘焙目标")}>
      <div className="scrim" onClick={onCancel} />
      <div className="dialog sheet-dialog">
        <div className="d-head">
          <div className="fill">
            <div className="d-title">{t("确认最终交付预算")}</div>
          </div>
          <button type="button" className="ibtn" aria-label={t("关闭")} onClick={onCancel}><X className="i" /></button>
        </div>
        <div className="d-body">
          <p>
            {estimating
              ? t("Agent 正在根据你的需求评估合理的最终低模面数预算（先做高模，定型后再拓扑与法线/AO 烘焙）…")
              : hasRealEstimate && !estimateError
                ? t("Agent 将先完成高精度造型建模，定型后再按以下评估预算执行重拓扑与法线/AO 烘焙。若 {sec} 秒内未操作，将自动按此预算开始。", { sec: secondsLeft })
                : t("请重试评估或手动输入最终三角面上限，也可以直接选择不限面数。")}
          </p>
          {!estimating && estimateError && (
            <p className="err" role="alert" style={{ marginTop: 6 }}>{estimateError}</p>
          )}
          {summary && <p className="dim trunc" title={summary}>{t("本次任务：{text}", { text: summary })}</p>}
          <Prop label={t("目标平台")}>
            <div className="seg" role="group" aria-label={t("目标平台")}>
              {(["pc", "mobile"] as const).map((p) => (
                <button
                  key={p}
                  type="button"
                  className={platform === p ? "is-active" : undefined}
                  aria-pressed={platform === p}
                  onClick={() => onPlatform(p)}
                >
                  {p === "pc" ? "PC" : t("移动端")}
                </button>
              ))}
            </div>
          </Prop>
          <Prop label={t("Agent 评估上限")}>
            {estimating ? (
              <span className="dim" style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <Loader2 className="i sm spin" />
                {t("正在评估面数…")}
              </span>
            ) : (
              <div style={{ display: "flex", alignItems: "center", gap: 6, flex: 1, minWidth: 0 }}>
                <label className="input fill">
                  <input
                    type="number"
                    min={500}
                    max={250000}
                    step={500}
                    aria-label={t("最终三角面上限")}
                    value={maxTrisInput}
                    onChange={(e) => {
                      setMaxTrisInput(e.target.value);
                      setSecondsLeft(10);
                    }}
                  />
                  <span className="unit">{t("三角面")}</span>
                </label>
                <button
                  type="button"
                  className="ibtn"
                  title={t("重新评估面数预算")}
                  aria-label={t("重新评估面数预算")}
                  onClick={() => setEvalNonce((n) => n + 1)}
                >
                  <RotateCcw className="i sm" />
                </button>
              </div>
            )}
          </Prop>
          {!estimating && reason && (
            <p className="dim" style={{ display: "flex", alignItems: "flex-start", gap: 6, marginTop: 6 }}>
              <Sparkles className="i sm" style={{ flex: "none", marginTop: 2 }} />
              <span>{source === "agent" ? t("Agent 评估：{reason}", { reason }) : reason}</span>
            </p>
          )}
          <Prop label="LOD">
            <span className="num">{lodLevels.map((r) => formatNumber(r * 100)).join(" / ")}%</span>
          </Prop>
        </div>
        <div className="d-foot">
          <button type="button" className="btn btn-quiet" onClick={onCancel}>{t("取消")}</button>
          <button type="button" className="btn btn-secondary" onClick={confirmUnlimitedAndRemember}>{t("仅做高模（不限面数）")}</button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={estimating || parsedTris < 500}
            onClick={confirmAndRemember}
          >
            {estimating
              ? t("评估中…")
              : hasRealEstimate && !estimateError
                ? t("同意并开始 ({sec}s)", { sec: secondsLeft })
                : t("确认并开始")}
          </button>
        </div>
      </div>
    </div></div>
  );
}

/** Full-size view of an annotated viewport snip. */
export function SnipLightbox({ url, onClose }: { url: string; onClose: () => void }) {
  const t = useT();
  return (
    <div className="dr"><div className="modal-layer" role="dialog" aria-modal="true" aria-label={t("标注特写预览")}>
      <div className="scrim" onClick={onClose} />
      <figure className="snip-lightbox">
        <img src={url} alt={t("红圈标注特写")} />
        <button type="button" className="ibtn secondary snip-lightbox-x" aria-label={t("关闭标注特写预览")} onClick={onClose}>
          <X className="i" />
        </button>
      </figure>
    </div></div>
  );
}
