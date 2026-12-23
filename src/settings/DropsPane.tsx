import { useCallback, useEffect, useState } from "react";
import { Box, Footprints, Sparkles } from "lucide-react";
import { apiJson, post } from "../coreApi";
import { useT } from "../i18n";
import {
  PresetPrice,
  openPlansDialog,
  presetErrorText,
  presetName,
  presetStateHint,
  presetYourPrice,
  promptAccountLogin,
  type PresetEntry,
} from "../presets";
import { VFX_PRESETS_ROUTE, type VfxPreset } from "../vfxPresets";
import type { CommercialStatus, DropKind } from "./commercialTypes";
import {
  InlineConfirm,
  PaneHead,
  SettingsNotice,
  SettingsSection,
  type NoticeTone,
} from "./shared";

interface DropRow {
  key: string;
  kind: DropKind;
  name: string;
  price: number;
  yourPrice: number;
  owned: boolean;
  thumbUrl?: string;
  presetId?: string;
  preset?: PresetEntry;
}

/** An official drop: a preset with a `drop` block in its meta, sold for credits. */
const isPaidDrop = (p: PresetEntry) => Boolean(p.drop) && p.tier === "credits" && (p.price ?? 0) > 0;

function DropThumb({ kind, src }: { kind: DropKind; src?: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <span className="sw-drop-thumb" aria-hidden="true">
      {src && !failed ? (
        <img src={src} alt="" onError={() => setFailed(true)} />
      ) : kind === "model" ? (
        <Box className="i sm" />
      ) : kind === "motion" ? (
        <Footprints className="i sm" />
      ) : (
        <Sparkles className="i sm" />
      )}
    </span>
  );
}

export default function DropsPane({
  status,
  onStatus,
  onGoAccount: _onGoAccount,
  onOpenWorkshop,
  onClose,
}: {
  status: CommercialStatus | null;
  onStatus: (s: CommercialStatus) => void;
  onGoAccount: () => void;
  onOpenWorkshop?: (kind: DropKind, presetId?: string) => void;
  onClose: () => void;
}) {
  const t = useT();
  const signedIn = Boolean(status?.account.signedIn);
  const [modelPresets, setModelPresets] = useState<PresetEntry[]>([]);
  const [motionPresets, setMotionPresets] = useState<PresetEntry[]>([]);
  const [vfxPresets, setVfxPresets] = useState<VfxPreset[]>([]);
  const [loading, setLoading] = useState(false);
  const [confirmKey, setConfirmKey] = useState<string | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ tone: NoticeTone; text: string } | null>(null);

  const loadDrops = useCallback(async () => {
    setLoading(true);
    try {
      // The three families are cloud presets; an official drop is one that carries a `drop` block in its meta.
      const [modelsRes, motionsRes, vfxRes] = await Promise.all([
        apiJson<{ presets: PresetEntry[] }>("/production/presets?family=model"),
        apiJson<{ presets: PresetEntry[] }>("/production/presets?family=motion"),
        apiJson<{ presets: VfxPreset[] }>(VFX_PRESETS_ROUTE),
      ]);
      setModelPresets(modelsRes.presets ?? []);
      setMotionPresets(motionsRes.presets ?? []);
      setVfxPresets(vfxRes.presets ?? []);
    } catch (err) {
      setNotice({ tone: "error", text: err instanceof Error ? err.message : String(err) });
    } finally {
      setLoading(false);
    }
  }, []);

  const dropsKey = `${status?.account.accountId ?? ""}|${status?.plan ?? ""}|${(status?.unlockedDrops ?? []).join(",")}`;

  useEffect(() => {
    void loadDrops();
  }, [signedIn, dropsKey, loadDrops]);

  async function refreshStatusAndDrops() {
    const s = await apiJson<CommercialStatus>("/production/commercial/status");
    onStatus(s);
    await loadDrops();
  }

  async function confirmUnlock(row: DropRow) {
    setBusyKey(row.key);
    setNotice(null);
    try {
      if (!row.preset?.assetId) return;
      await apiJson(
        "/production/presets/" + encodeURIComponent(row.preset.assetId) + "/unlock",
        post({ expectedCredits: row.yourPrice }),
      );
      window.dispatchEvent(new CustomEvent("studio-presets-changed"));
      setConfirmKey(null);
      await refreshStatusAndDrops();
      setNotice({ tone: "success", text: t("已解锁「{name}」", { name: row.name }) });
    } catch (err) {
      setNotice({ tone: "error", text: presetErrorText(err) });
    } finally {
      setBusyKey(null);
    }
  }

  const presetRow = (kind: DropKind, p: PresetEntry): DropRow => ({
    key: p.assetId ?? `${kind}.${p.id}`,
    kind,
    name: presetName(p),
    price: p.price ?? 0,
    yourPrice: presetYourPrice(p),
    owned: p.access === "granted",
    thumbUrl: p.thumb && p.assetId ? `/__studio/api/production/presets/${encodeURIComponent(p.assetId)}/thumbnail` : undefined,
    presetId: p.id,
    preset: p,
  });

  const dropGroups: Array<{ kind: DropKind; title: string; rows: DropRow[] }> = [
    {
      kind: "model" as const,
      title: t("模型"),
      rows: modelPresets.filter(isPaidDrop).map((p) => presetRow("model", p)),
    },
    {
      kind: "motion" as const,
      title: t("动作"),
      rows: motionPresets.filter(isPaidDrop).map((p) => presetRow("motion", p)),
    },
    {
      kind: "vfx" as const,
      title: t("特效"),
      rows: vfxPresets.filter(isPaidDrop).map((p) => presetRow("vfx", p)),
    },
  ].filter((g) => g.rows.length > 0);

  return (
    <div className="sw-pane">
      <PaneHead
        title={t("官方上新")}
        state={
          !signedIn
            ? t("未登录")
            : status
              ? t("余额 {n} 点", { n: status.credits })
              : t("加载中…")
        }
      />

      <div className="sw-pane-body">
        {notice && <SettingsNotice tone={notice.tone} text={notice.text} onClose={() => setNotice(null)} />}

        {loading && dropGroups.length === 0 ? (
          <p className="sw-muted">{t("正在读取官方上新…")}</p>
        ) : dropGroups.length === 0 ? (
          <p className="sw-muted">{t("暂无点数上新资产")}</p>
        ) : (
          dropGroups.map((group) => (
            <SettingsSection key={group.kind} title={group.title} count={group.rows.length}>
              <div className="sw-list" data-drop-group={group.kind}>
                {group.rows.map((row) => {
                  const confirming = confirmKey === row.key;
                  const busy = busyKey === row.key;
                  return (
                    <div key={row.key} className="sw-list-row sw-drop-row">
                      <button
                        type="button"
                        className="btn btn-quiet"
                        style={{ padding: 0, height: "auto", gap: 10, minWidth: 0, flex: 1, justifyContent: "flex-start" }}
                        onClick={() => {
                          onClose();
                          onOpenWorkshop?.(row.kind, row.presetId);
                        }}
                      >
                        <DropThumb kind={row.kind} src={row.thumbUrl} />
                        <span className="sw-list-main">
                          <span className="trunc" title={row.name}>{row.name}</span>
                        </span>
                      </button>
                      <span className="sw-list-trail">
                        {!signedIn || row.preset?.state === "login" ? (
                          <>
                            <PresetPrice price={row.price} yourPrice={row.yourPrice} />
                            <button
                              type="button"
                              className="btn btn-quiet"
                              onClick={() => promptAccountLogin(t("解锁「{name}」需要登录账号。", { name: row.name }))}
                            >
                              {t("登录后解锁")}
                            </button>
                          </>
                        ) : row.owned && row.preset?.state !== "online_required" ? (
                          <>
                            <span className="tag ok">{t("已解锁")}</span>
                            <button
                              type="button"
                              className="btn btn-quiet"
                              onClick={() => {
                                onClose();
                                onOpenWorkshop?.(row.kind, row.presetId);
                              }}
                            >
                              {t("在工坊中打开")}
                            </button>
                          </>
                        ) : row.preset?.state === "online_required" ? (
                          <>
                            <span className="tag">{t("需要联网")}</span>
                            <button type="button" className="btn btn-quiet" onClick={() => void loadDrops()}>
                              {t("重试")}
                            </button>
                          </>
                        ) : row.preset?.state === "expired" ? (
                          <>
                            <span className="tag" title={presetStateHint(row.preset)}>{t("订阅已到期")}</span>
                            <button type="button" className="btn btn-quiet" onClick={() => openPlansDialog()}>
                              {t("续费商业授权")}
                            </button>
                          </>
                        ) : row.preset?.state === "locked" && row.preset.access === "plan" ? (
                          <>
                            <span className="tag" title={presetStateHint(row.preset)}>{t("需要商业授权")}</span>
                            <PresetPrice price={row.price} yourPrice={row.yourPrice} className="preset-price-secondary" />
                            <button type="button" className="btn btn-quiet" onClick={() => openPlansDialog()}>
                              {t("商业授权")}
                            </button>
                          </>
                        ) : confirming ? (
                          <InlineConfirm
                            message={t("消耗 {price} 点解锁", { price: row.yourPrice })}
                            confirmLabel={t("确认")}
                            danger={false}
                            busy={busy}
                            onCancel={() => setConfirmKey(null)}
                            onConfirm={() => void confirmUnlock(row)}
                          />
                        ) : (
                          <>
                            <PresetPrice price={row.price} yourPrice={row.yourPrice} />
                            <button
                              type="button"
                              className="btn btn-quiet"
                              disabled={Boolean(busyKey)}
                              onClick={() => setConfirmKey(row.key)}
                            >
                              {t("解锁")}
                            </button>
                          </>
                        )}
                      </span>
                    </div>
                  );
                })}
              </div>
            </SettingsSection>
          ))
        )}
      </div>
    </div>
  );
}
