import { useCallback, useEffect, useState } from "react";
import { apiJson, errorCode, post } from "./coreApi";
import { formatPercent, t, tagLabels, tl, useT, type ContentI18n } from "./i18n";
import "./presets.css";

/**
 * Server-delivered presets as the daemon reports them (core_daemon/presets/store.py): who may use a preset, whether it
 * is on this machine, and the small UI pieces that show it. Presets need a login.
 * A paid preset takes an active Commercial subscription, a one-time unlock and the cloud's leave at each use.
 */
export type PresetState =
  | "ready"
  | "download"
  | "downloading"
  | "locked"
  | "offline"
  | "online_required"
  | "expired"
  | "login";

export interface PresetEntry {
  id: string;
  name: string;
  assetId?: string;
  i18n?: ContentI18n;
  tier?: "free" | "paid";
  /** What unlocking a paid one costs, in credits. */
  price?: number;
  unlocked?: boolean;
  subscriptionRequired?: boolean;
  subscriptionLapsed?: boolean;
  thumb?: boolean;
  /** Ships with the app: usable signed out and offline. */
  bundled?: boolean;
  /** What is missing: "login" an account, "plan" the subscription, "credits" the unlock. "per_use": charged for by use,
   * never unlocked. */
  access?: "granted" | "login" | "plan" | "credits" | "per_use";
  state?: PresetState;
  progress?: { received?: number; total?: number } | null;
  drop?: Record<string, unknown> | null;
}

export interface PresetStoreStatus {
  loggedIn: boolean;
  online: boolean | null;
  cloudConfigured: boolean;
  cacheBytes: number;
  cacheLimit: number;
  licence?: { valid: boolean; code?: string };
}

/** Name of a preset in the interface language (catalogue translation, else the bundled content catalogue). */
export function presetName(p: { name: string; i18n?: ContentI18n }): string {
  return tl(p.i18n, "name", p.name);
}

/** The tags of a preset in the interface language, parallel to `p.tags` ("" where none may be shown). */
export function presetTagLabels(p: { tags?: string[]; i18n?: ContentI18n }): string[] {
  return tagLabels(p.i18n, p.tags);
}

export function presetDescription(p: { description?: string; i18n?: ContentI18n }): string {
  return tl(p.i18n, "description", p.description ?? "");
}

/** The account dialog lives in App; anything may ask for it. */
export function openAccountDialog() {
  window.dispatchEvent(new CustomEvent("studio-open-account"));
}

/** Asks the user whether to jump to the login page when an action actually requires sign-in. */
export function promptAccountLogin(reason?: string) {
  window.dispatchEvent(new CustomEvent("studio-prompt-login", { detail: { reason } }));
}

/** Opens the Plans & Credits pane in Settings. */
export function openPlansDialog() {
  window.dispatchEvent(new CustomEvent("studio-open-plans"));
}

/** The price shown next to "需要商业授权" when somebody without a subscription views a paid asset. */
export function presetSecondaryCreditPrice(p: PresetEntry): number | null {
  return p.state === "locked" && p.access === "plan" && !p.unlocked ? p.price ?? null : null;
}

/** The price of a paid preset. */
export function PresetPrice({ price, className }: { price?: number; className?: string }) {
  const t = useT();
  return (
    <span className={className ? `preset-price ${className}` : "preset-price"}>
      <span className="num">{t("{price} 点", { price: price ?? 0 })}</span>
    </span>
  );
}

/** Short label for a preset that cannot be used right now, or "" when it can. */
export function presetBlockLabel(p: PresetEntry): string {
  if (p.access === "per_use") return t("还不能使用");  // whoever is signed in, and whatever state it is in
  if (p.state === "online_required") return t("需要联网");
  if (p.state === "expired") return t("订阅已到期");
  if (p.state === "locked") return p.access === "plan" ? t("需要商业授权") : t("{price} 点", { price: p.price ?? 0 });
  if (p.state === "offline") return t("离线未下载");
  if (p.state === "login") return t("需登录");
  return "";
}

/** One-line explanation for a preset's blocked state (used in tooltips and inline hints). */
export function presetStateHint(p: PresetEntry): string {
  if (p.access === "per_use") return t("现在还不能使用");
  if (p.state === "online_required") return t("付费内容需要联网使用，请联网后重试");
  if (p.state === "expired") {
    return p.unlocked
      ? t("订阅已到期，续费商业授权后自动恢复使用，无需再次消耗点数")
      : t("订阅已到期，续费商业授权后即可恢复使用");
  }
  if (p.state === "locked") {
    const secondary = presetSecondaryCreditPrice(p);
    if (secondary !== null) return t("需要商业授权，订阅后需 {price} 点解锁", { price: secondary });
    if (p.access === "plan") return t("需要商业授权");
    return t("需要 {price} 点解锁（商业授权有效期内使用）", { price: p.price ?? 0 });
  }
  if (p.state === "offline") return t("当前离线，这个预设还没有下载到本机");
  if (p.state === "login") return t("登录账号后使用");
  return "";
}

/** Downloads a preset (encrypted, into the local cache) and reports progress 0..1 until it is ready. */
export async function fetchPreset(assetId: string, onProgress: (fraction: number) => void): Promise<void> {
  await apiJson("/production/presets/" + encodeURIComponent(assetId) + "/download", post({}));
  for (;;) {
    const res = await apiJson<{ progress: Record<string, { state: string; received?: number; total?: number; code?: string; detail?: string }> }>(
      "/production/presets/status",
    );
    const p = res.progress[assetId];
    if (!p) return onProgress(1);
    if (p.state === "error") {
      const err = new Error(p.detail || t("预设下载失败")) as Error & { code?: string };
      err.code = p.code;
      throw err;
    }
    onProgress(p.total ? (p.received ?? 0) / p.total : 0);
    await new Promise((r) => window.setTimeout(r, 250));
  }
}

/** Spends credits on a paid preset after the user confirms (Commercial subscribers only). */
export async function unlockPreset(p: PresetEntry): Promise<boolean> {
  if (!p.assetId) return false;
  const cost = p.price ?? 0;
  if (!window.confirm(t("用 {price} 点解锁「{name}」？（商业授权有效期内可用，续费自动恢复）", { price: cost, name: presetName(p) }))) return false;
  await apiJson("/production/presets/" + encodeURIComponent(p.assetId) + "/unlock", post({ expectedCredits: cost }));
  window.dispatchEvent(new CustomEvent("studio-presets-changed"));
  return true;
}

/** A preset list from `route` ({presets, store}), reloaded on request and when the account changes. `bundledRoute`
 * lists the ones that ship with the app: those show at once, while the full list may wait for the cloud. `error`: why
 * the list is not there. `skipped` says that some of it cannot be read, or is null. */
export function usePresetList<T extends PresetEntry>(route: string, bundledRoute?: string) {
  const [presets, setPresets] = useState<T[]>([]);
  const [store, setStore] = useState<PresetStoreStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [skipped, setSkipped] = useState(0);
  const reload = useCallback((force?: unknown) => {
    const url = force === true ? (route.includes("?") ? `${route}&refresh=1` : `${route}?refresh=1`) : route;
    apiJson<{ presets: T[]; skipped: number; store?: PresetStoreStatus }>(url)
      .then((res) => {
        setPresets(res.presets || []);
        setStore(res.store ?? null);
        setSkipped(res.skipped);
        setError(null);
      })
      .catch((err) => {
        setError(presetErrorText(err));
      });
  }, [route]);
  useEffect(() => {
    if (!bundledRoute) return;
    let alive = true;
    apiJson<{ presets: T[] }>(bundledRoute)
      .then((res) => { if (alive) setPresets((now) => (now.length ? now : res.presets)); })
      .catch((err) => { if (alive) setError(presetErrorText(err)); });
    return () => { alive = false; };
  }, [bundledRoute]);
  useEffect(() => {
    reload();
    window.addEventListener("studio-presets-changed", reload);
    return () => window.removeEventListener("studio-presets-changed", reload);
  }, [reload]);
  return { presets, store, error, skipped: skipped ? t("{n} 个素材的信息不完整，没有列出", { n: skipped }) : null, reload };
}

/** Message for a preset error by its code, falling back to the daemon's message. */
export function presetErrorText(err: unknown): string {
  const code = errorCode(err);
  if (code === "ONLINE_REQUIRED") return t("付费内容需要联网使用");
  if (code === "AUTH_REQUIRED") return t("预设需要登录账号后使用");
  if (code === "OFFLINE_NOT_CACHED") return t("当前离线，这个预设还没有下载到本机");
  if (code === "LICENCE_EXPIRED") return t("账号授权已失效，请联网登录后再试");
  return err instanceof Error ? err.message : String(err);
}

/** Logged out: one line and a button that opens the account dialog. */
export function PresetLoginLine({ text }: { text: string }) {
  const t = useT();
  return (
    <p className="mo-status-line">
      <span className="dot" />
      <span>{text}</span>
      <button type="button" className="btn btn-quiet" onClick={openAccountDialog}>{t("登录")}</button>
    </p>
  );
}

/** Download progress of one preset, as the design system's meter. */
export function PresetMeter({ fraction }: { fraction: number }) {
  const t = useT();
  const pct = Math.round(Math.max(0, Math.min(1, fraction)) * 100);
  return (
    <span className="mo-status-line" role="status">
      <span className="meter" style={{ flex: 1 }} aria-label={t("下载进度 {percent}", { percent: formatPercent(pct) })}>
        <i style={{ width: pct + "%" }} />
      </span>
      <span className="num">{formatPercent(pct)}</span>
    </span>
  );
}
