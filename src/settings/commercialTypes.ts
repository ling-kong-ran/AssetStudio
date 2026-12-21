import { errorCode, nativeStudio } from "../coreApi";
import type { VfxGraph } from "../vfx";
import type { EffectKind } from "../types";
import { getLocale, t, tc } from "../i18n";
import { BUILD_SITE_CONFIG } from "../siteConfig";

export interface HostedPriceEntry {
  capability: string;
  name: string;
  nameEn?: string;
  credits: number;
  unit: string;
  unitEn?: string;
  enabled?: boolean;
  sortOrder?: number;
}

export interface CommercialStatus {
  account: {
    signedIn: boolean;
    userId: string | null;
    accountId?: string | null;
    username?: string;
    email: string;
    emailVerified?: boolean;
    displayName: string;
  };
  plan: string;
  commercial?: boolean;
  commercialPaidMonths?: number;
  commercialPerpetual?: boolean;
  planExpiresAt?: number | null;
  nextAllowanceAt?: number | null;
  nextAllowanceCredits?: number | null;
  paidExportQuota?: {
    month: string;
    used: number;
    limit: number;
    remaining: number | null;
    overageCredits: number;
    active?: boolean;
  } | null;
  cloud?: {
    configured: boolean;
    offline: boolean;
    lastSyncAt?: number | null;
    licence: {
      valid: boolean;
      commercial?: boolean;
      commercialPaidMonths?: number;
      commercialPerpetual?: boolean;
      planExpiresAt?: number | null;
      problem: string | null;
      issuedAt?: number;
      notAfter?: number;
    };
  };
  licenseKey: string | null;
  sessionEnded?: boolean;
  credits: number;
  unlockedDrops: string[];
  entitlements: {
    byokUnlimited: boolean;
    aiDrawerFree: boolean;
    agentModelingFree?: boolean;
    canUseCredits: boolean;
    commercial: boolean;
    planPresets?: boolean;
    cloudDropDiscount: number;
    isPaid: boolean;
  };
  ledger: Array<{ id: string; delta: number; reason: string; ts: number }>;
  plans: Array<{
    id: string;
    name: string;
    badge: string;
    description?: string;
    commercial?: boolean;
    priceUsd?: number;
    priceYearlyUsd?: number | null;
    price?: string;
    priceYearly?: string | null;
    priceGlobal: string;
    priceGlobalYearly?: string | null;
    billingCycle?: string;
    billing: string;
    monthlyCredits?: number;
    creditsGranted?: number;
    planPresets?: boolean;
    creditDiscount?: number;
    perpetualAfterMonths?: number;
    paidExportsPerMonth?: number;
    paidExportOverageCredits?: number;
    enabled?: boolean;
    featured?: boolean;
    ctaLabel?: string;
    highlights: string[];
    nameEn?: string;
    badgeEn?: string;
    descriptionEn?: string;
    ctaLabelEn?: string;
    featuresEn?: string[];
  }>;
  creditPacks: Array<{
    id: string;
    credits: number;
    priceUsd?: number;
    price?: string;
    priceGlobal: string;
    tag: string;
    tagEn?: string;
    enabled?: boolean;
    sortOrder?: number;
  }>;
  hostedPrices?: HostedPriceEntry[];
}

export type DropKind = "model" | "motion" | "vfx";
export type PlanEntry = CommercialStatus["plans"][number];

export interface AccountDevice {
  id: string;
  name: string;
  platform: string;
  lastSeenAt: number;
  current?: boolean;
}

/** Message for an account error, chosen by its code; unknown codes show the daemon's own text. */
export function accountErrorText(err: unknown): string {
  const payload = (err as { payload?: { retryAfter?: number } })?.payload;
  switch (errorCode(err)) {
    case "INVALID_CREDENTIALS": return t("用户名或密码不正确");
    case "USERNAME_TAKEN": return t("用户名已被占用，请换一个");
    case "RATE_LIMITED": return t("尝试次数过多，请在 {n} 秒后再试", { n: payload?.retryAfter ?? 60 });
    case "CODE_INVALID": return err instanceof Error && err.message ? err.message : t("验证码不正确");
    case "CODE_EXPIRED": return t("验证码已过期，请重新获取");
    case "EMAIL_TAKEN": return t("这个邮箱已绑定其他账号");
    case "AUTH_REQUIRED": return t("登录已失效，请重新登录");
    case "ONLINE_REQUIRED": return t("付费内容需要联网使用");
    case "NOT_ENTITLED": return err instanceof Error && err.message ? err.message : t("需要商业授权");
    case "CLOUD_UNREACHABLE": return t("无法连接账号服务，请检查网络后重试");
    case "CLOUD_NOT_CONFIGURED": return t("没有配置账号服务地址");
    case "ACCOUNT_DISABLED": return t("该账号已停用，请联系客服");
    case "PRICE_CONFIRMATION_REQUIRED": return err instanceof Error && err.message ? err.message : t("本次导出需消耗点数，请确认后继续");
    case "PRICE_CHANGED": return t("价格已变更，请刷新后重新选择");
    case "INSUFFICIENT_CREDITS": return err instanceof Error && err.message ? err.message : t("点数不足");
    default: return err instanceof Error ? err.message : String(err);
  }
}

function localizeBilingual(raw: string, enVal?: string): string {
  const loc = getLocale();
  if (loc.startsWith("zh")) return raw;
  if (loc === "en") return enVal || tc(raw);
  const translated = tc(raw);
  return translated !== raw ? translated : (enVal || raw);
}

export function planText(p: PlanEntry, field: "name" | "badge" | "description" | "ctaLabel"): string {
  const raw = p[field] ?? "";
  return localizeBilingual(raw, p[`${field}En`]);
}

export function planHighlights(p: PlanEntry): string[] {
  const loc = getLocale();
  if (loc.startsWith("zh")) return p.highlights;
  if (loc === "en" && p.featuresEn?.length) return p.featuresEn;
  return p.highlights.map((h, i) => localizeBilingual(h, p.featuresEn?.[i]));
}

export function planPrice(local?: string | null, global?: string | null): string | undefined {
  return (getLocale().startsWith("zh") ? local || global : global || local) ?? undefined;
}

export function creditPackTag(pk: CommercialStatus["creditPacks"][number]): string {
  return localizeBilingual(pk.tag, pk.tagEn);
}

export function hostedPriceText(h: HostedPriceEntry, field: "name" | "unit"): string {
  const raw = h[field] ?? "";
  return localizeBilingual(raw, field === "name" ? h.nameEn : h.unitEn);
}

export function isCommercialStatus(status: CommercialStatus | null | undefined): boolean {
  if (!status) return false;
  if (typeof status.commercial === "boolean") return status.commercial;
  if (typeof status.entitlements?.commercial === "boolean") return status.entitlements.commercial;
  return status.plan === "commercial" || status.plan === "commercial_monthly" || status.plan === "commercial_yearly";
}

export function planDisplayName(plan: string): string {
  if (plan === "commercial" || plan === "commercial_monthly" || plan === "commercial_yearly") {
    return t("商业授权");
  }
  return t("免费版");
}

export function getWebsiteUrl(): string {
  return `${BUILD_SITE_CONFIG.siteOrigin}/website/index.html`;
}

export function getLicenceTermsUrl(): string {
  if (typeof window !== "undefined" && window.location.protocol.startsWith("http")) {
    return `${window.location.origin}/__studio/api/public/licence-terms`;
  }
  return "http://127.0.0.1:4318/public/licence-terms";
}

export function openExternal(url: string): void {
  const native = nativeStudio();
  if (native?.openExternal) {
    void native.openExternal(url);
  } else {
    window.open(url, "_blank", "noopener,noreferrer");
  }
}
