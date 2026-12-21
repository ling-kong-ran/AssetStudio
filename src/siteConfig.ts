/**
 * Build-time & runtime site / brand configuration.
 *
 * - Development default: localhost (`http://localhost:5173` & local `/__studio/api`).
 * - Packaging / Production: override via `.env.production` or build-time env vars:
 *     VITE_APP_NAME="YourProduct"
 *     VITE_SITE_ORIGIN="https://your-domain.com"
 *     VITE_OPS_ORIGIN="https://ops.your-domain.com"
 *     VITE_CLOUD_API_ORIGIN="https://api.your-domain.com"
 *     VITE_GITHUB_REPO="owner/name"                     (website: source link and release downloads)
 *     VITE_DOWNLOAD_MIRRORS="https://mirror.example/"   (website: optional mirror prefix for release files)
 * - Runtime override: Ops Admin Console (`brand` field from `/public/catalog/metrics`)
 *   can also update the displayed product name & domains without rebuilding the website.
 */

export interface BrandConfig {
  productName: string;
  tagline: string;
  publicOrigin: string;
  opsOrigin: string;
  supportEmail: string;
  totpIssuer: string;
}

function cleanOrigin(raw: string | undefined, fallback: string): string {
  const s = (raw ?? "").trim().replace(/\/+$/, "");
  return s || fallback;
}

function defaultDevOrigin(): string {
  if (typeof window !== "undefined" && window.location?.origin && /^https?:\/\//i.test(window.location.origin)) {
    return window.location.origin;
  }
  return "http://localhost:5173";
}

const VITE_ENV: Record<string, string | undefined> =
  ((import.meta as unknown as { env?: Record<string, string | undefined> }).env ?? {});

export const BUILD_SITE_CONFIG = {
  appName: (VITE_ENV.VITE_APP_NAME || "AssetStudio").trim() || "AssetStudio",
  siteOrigin: cleanOrigin(VITE_ENV.VITE_SITE_ORIGIN, defaultDevOrigin()),
  opsOrigin: cleanOrigin(VITE_ENV.VITE_OPS_ORIGIN, `${defaultDevOrigin()}/admin/index.html`),
  cloudApiOrigin: (VITE_ENV.VITE_CLOUD_API_ORIGIN || "").trim().replace(/\/+$/, ""),
  /** owner/name of the public repository; the website links it and lists its latest release. */
  githubRepo: (VITE_ENV.VITE_GITHUB_REPO || "ling-kong-ran/AssetStudio").trim(),
  /** Download mirror prefixes (comma-separated); the website offers the first one to rewrite release links. */
  downloadMirrors: (VITE_ENV.VITE_DOWNLOAD_MIRRORS || "").split(",").map((s) => s.trim()).filter(Boolean),
} as const;

export function buildWebsiteUrl(path = "/website/index.html"): string {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  return `${BUILD_SITE_CONFIG.siteOrigin}${cleanPath}`;
}

export function extractHostname(originOrDomain: string): string {
  const raw = (originOrDomain || "").trim();
  if (!raw) return "";
  try {
    const withProto = /^https?:\/\//i.test(raw) ? raw : `https://${raw}`;
    return new URL(withProto).host;
  } catch {
    return raw.replace(/^https?:\/\//i, "").replace(/\/.*$/, "");
  }
}
