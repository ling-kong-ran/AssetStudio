import { useState } from "react";
import { formatPercent, t, useT } from "./i18n";
import { apiJson, errorCode } from "./coreApi";
import { jsonPost } from "./useProduction";
import {
  PresetPrice,
  fetchPreset,
  openPlansDialog,
  presetBlockLabel,
  presetDiscounted,
  presetErrorText,
  presetName,
  presetSecondaryCreditPrice,
  presetStateHint,
  promptAccountLogin,
  unlockPreset,
  usePresetList,
  type PresetEntry,
} from "./presets";

// Part-split builtin presets. Default params import the packed GLB as is: no Blender, no licence, no unlock.
const SAMPLES = [
  { id: "treasure_chest", get label() { return t("宝箱"); } },
  { id: "cannon_01", get label() { return t("古炮"); } },
  { id: "large_castle_door", get label() { return t("城堡大门"); } },
];

/**
 * The three built-in samples of the empty model stage, then the account's model presets from the cloud catalogue
 * (logged out: a line and the login button; locked: plan / price; expired: lapsed subscription; online_required:
 * paid asset offline; downloading: progress; offline: free uncached). Rendered inside the Darkroom stage (.dr).
 */
export default function SampleModels({
  onOpen,
  onPreview,
  onError,
}: {
  onOpen: (assetId: string) => void;
  onPreview?: (preset: PresetEntry) => void;
  onError: (msg: string) => void;
}) {
  const t = useT();
  const [busy, setBusy] = useState("");
  const [fraction, setFraction] = useState<number | null>(null);
  const { presets, store, reload } = usePresetList<PresetEntry>("/production/models/presets");
  const catalogue = presets.filter((p) => !p.bundled);

  async function open(id: string) {
    setBusy(id);
    try {
      const res = await apiJson<{ asset?: { id: string } }>(
        "/production/models/presets/" + encodeURIComponent(id) + "/generate", jsonPost({}),
      );
      if (!res.asset?.id) throw Error(t("示例没有导入成功"));
      window.dispatchEvent(new Event("studio-assets-changed"));
      onOpen(res.asset.id);
    } catch (err) {
      const code = errorCode(err);
      if (code === "AUTH_REQUIRED" || code === "ONLINE_REQUIRED") reload();
      const msg = presetErrorText(err);
      onError(msg);
      if (code === "AUTH_REQUIRED" || code === "LICENCE_EXPIRED") promptAccountLogin(msg);
    } finally {
      setBusy("");
    }
  }

  async function openPresetAction(p: PresetEntry) {
    if (busy) return;
    if (p.state === "login") {
      promptAccountLogin(t("使用云端模型预设「{name}」需要登录账号。", { name: presetName(p) }));
      return;
    }
    try {
      if (p.state === "online_required") {
        reload(true);
        await open(p.id);
        reload(true);
        return;
      }
      if (p.state === "expired") {
        openPlansDialog();
        return;
      }
      if (p.state === "locked") {
        if (p.access === "credits" && (await unlockPreset(p))) reload();
        else if (p.access === "plan") openPlansDialog();
        return;
      }
      if (p.state === "download" && p.assetId) {
        setBusy(p.id);
        setFraction(0);
        await fetchPreset(p.assetId, setFraction);
      }
    } catch (err) {
      setBusy("");
      setFraction(null);
      onError(presetErrorText(err));
      return;
    }
    setFraction(null);
    await open(p.id);
    reload();
  }

  function openPreset(p: PresetEntry) {
    if (p.state === "login" || p.state === "locked" || p.state === "expired") {
      if (onPreview) {
        onPreview(p);
        return;
      }
    }
    void openPresetAction(p);
  }

  return (
    <div className="ms-samples" role="group" aria-label={t("内置示例")}>
      <span className="ms-samples-title">{t("或打开内置示例，拖动部件试试")}</span>
      <div className="chips">
        {SAMPLES.map((s) => (
          <button key={s.id} type="button" className="chip outline" disabled={!!busy} onClick={() => void open(s.id)}>
            {busy === s.id && <span className="spinner sm is-spinning" aria-hidden="true" />}
            {busy === s.id ? t("正在打开…") : s.label}
          </button>
        ))}
      </div>
      <small>{t("示例是随软件附带的 Poly Haven CC0 模型，不是本软件建模的结果。")}</small>
      {catalogue.length > 0 && (
        <>
          <span className="ms-samples-title">{t("模型预设")}</span>
          <div className="chips" aria-label={t("模型预设")}>
            {catalogue.map((p) => {
              const blocked = presetBlockLabel(p);
              const secondaryPrice = presetSecondaryCreditPrice(p);
              const loading = busy === p.id;
              const isCreditLocked = p.state === "locked" && p.access === "credits";
              const discounted = isCreditLocked && presetDiscounted(p);
              const hint = presetStateHint(p);
              return (
                <button
                  key={p.id}
                  type="button"
                  className="chip outline"
                  disabled={!!busy || p.state === "offline"}
                  title={
                    hint
                      ? hint
                      : discounted
                        ? t("商业授权折扣已生效")
                        : p.state === "download"
                          ? t("首次使用需要下载")
                          : undefined
                  }
                  onClick={() => void openPreset(p)}
                >
                  {loading && <span className="spinner sm is-spinning" aria-hidden="true" />}
                  {presetName(p)}
                  {loading && fraction !== null && <span className="n">{formatPercent(Math.round(fraction * 100))}</span>}
                  {!loading && isCreditLocked && <PresetPrice price={p.price} yourPrice={p.yourPrice} className="n" />}
                  {!loading && !isCreditLocked && blocked && (
                    <span className="n">
                      {blocked}
                      {secondaryPrice !== null && (
                        <>
                          {" · "}
                          <span className="preset-price-secondary">{t("{price} 点", { price: secondaryPrice })}</span>
                        </>
                      )}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </>
      )}
      {store?.loggedIn && store.online === false && (
        <div className="chips" role="status">
          <small>{t("当前离线：仅已下载的免费预设可用，付费内容需要联网。")}</small>
          <button type="button" className="chip outline" onClick={() => reload(true)}>{t("重试")}</button>
        </div>
      )}
    </div>
  );
}
