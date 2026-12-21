import { useEffect, useMemo, useState } from "react";
import { AlertTriangle } from "lucide-react";
import { apiJson, post } from "./coreApi";
import { useT } from "./i18n";

export interface PaidExportPreflight {
  ok: boolean;
  containsPaid: boolean;
  willCostCredits: boolean;
  cost: number;
  quota?: {
    month: string;
    used: number;
    limit: number;
    remaining: number | null;
    overageCredits: number;
  } | null;
}

/**
 * Quiet overage notice for export dialogs.
 * Renders nothing for non-paid exports or while inside the monthly quota;
 * names the credit cost before the click only when exporting will cost credits.
 */
export function PaidExportNotice({
  target,
  assetIds,
  vfxItems,
  sceneId,
  refreshKey,
  onPreflight,
  className,
}: {
  target: string;
  assetIds?: string[];
  vfxItems?: unknown[];
  sceneId?: string | null;
  refreshKey?: number | string;
  onPreflight?: (info: PaidExportPreflight | null) => void;
  className?: string;
}) {
  const t = useT();
  const [info, setInfo] = useState<PaidExportPreflight | null>(null);
  const [error, setError] = useState<string>("");
  const key = useMemo(
    () =>
      JSON.stringify({
        target,
        assetIds: (assetIds ?? []).filter(Boolean),
        vfxOrigins: (vfxItems ?? []).map((it) => {
          const obj = it as { id?: string; originPreset?: string; assetId?: string } | null;
          return obj ? `${obj.id ?? ""}:${obj.originPreset ?? ""}:${obj.assetId ?? ""}` : "";
        }),
        sceneId: sceneId ?? null,
        refreshKey: refreshKey ?? 0,
      }),
    [target, assetIds, vfxItems, sceneId, refreshKey],
  );

  useEffect(() => {
    let active = true;
    const hasInput =
      Boolean(sceneId) ||
      Boolean(assetIds && assetIds.some(Boolean)) ||
      Boolean(vfxItems && vfxItems.length > 0);
    if (!hasInput) {
      setInfo(null);
      setError("");
      onPreflight?.(null);
      return () => {
        active = false;
      };
    }
    setError("");
    void apiJson<PaidExportPreflight>(
      "/production/export/preflight",
      post({
        target,
        assetIds: (assetIds ?? []).filter(Boolean),
        vfxItems: vfxItems ?? [],
        ...(sceneId ? { sceneId } : {}),
      }),
    )
      .then((res) => {
        if (!active) return;
        setInfo(res);
        setError("");
        onPreflight?.(res);
      })
      .catch((err) => {
        if (!active) return;
        setInfo(null);
        setError(err instanceof Error ? err.message : String(err));
        onPreflight?.(null);
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  if (error) {
    return (
      <div className={"banner warn as-paid-export-overage" + (className ? " " + className : "")} role="alert">
        <AlertTriangle className="i sm" aria-hidden />
        <span>{error}</span>
      </div>
    );
  }

  if (!info || !info.willCostCredits || info.cost <= 0) return null;

  const used = info.quota?.used ?? 0;
  const limit = info.quota?.limit ?? 0;
  return (
    <div className={"banner warn as-paid-export-overage" + (className ? " " + className : "")} role="status">
      <AlertTriangle className="i sm" aria-hidden />
      <span>
        {limit > 0
          ? t("本月付费导出额度已用完（已导出 {used} / {limit}），本次导出需消耗 {cost} 点。", {
              used,
              limit,
              cost: info.cost,
            })
          : t("本次导出付费资产需消耗 {cost} 点。", { cost: info.cost })}
      </span>
    </div>
  );
}
