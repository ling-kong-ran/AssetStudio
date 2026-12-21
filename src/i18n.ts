import { createElement, Fragment, useMemo, useSyncExternalStore, type ReactNode } from "react";

// Interface language runtime. Keys are the Simplified Chinese source text (gettext style):
// t("全部复位"), t("已选 {n} 个部件", { n }), t("打开", { _: "file" }). Rules: docs/I18N.md.

// Language names are written in their own language and never translated.
export const LOCALES = [
  { id: "zh-CN", name: "简体中文" }, // i18n-ignore: language name
  { id: "zh-TW", name: "繁體中文" }, // i18n-ignore: language name
  { id: "en", name: "English" },
  { id: "ja", name: "日本語" }, // i18n-ignore: language name
  { id: "ko", name: "한국어" }, // i18n-ignore: language name
  { id: "de", name: "Deutsch" },
  { id: "fr", name: "Français" },
  { id: "es", name: "Español" },
  { id: "pt-BR", name: "Português (Brasil)" },
  { id: "ru", name: "Русский" },
  { id: "it", name: "Italiano" },
  { id: "tr", name: "Türkçe" },
  { id: "pl", name: "Polski" },
] as const;

export type Locale = (typeof LOCALES)[number]["id"];
export const SOURCE_LOCALE = "zh-CN" satisfies Locale;

/** A catalogue entry: plain text, or plural forms chosen by the `n` parameter. */
export type CatalogEntry = string | Partial<Record<Intl.LDMLPluralRule, string>>;
export type Catalog = Record<string, CatalogEntry>;
export type TParams = { _?: string } & Record<string, string | number>;

// Catalogue key of a string with context: "打开|file". The check script rejects collisions.
export const CONTEXT_SEPARATOR = "|";

/** One loader per language; a language's catalogue is fetched only when that language is used. */
export type CatalogSources = Record<Exclude<Locale, "zh-CN">, () => Promise<{ default: unknown }>>;

const LOADERS: CatalogSources = {
  "zh-TW": () => import("./locales/zh-TW.json"),
  en: () => import("./locales/en.json"),
  ja: () => import("./locales/ja.json"),
  ko: () => import("./locales/ko.json"),
  de: () => import("./locales/de.json"),
  fr: () => import("./locales/fr.json"),
  es: () => import("./locales/es.json"),
  "pt-BR": () => import("./locales/pt-BR.json"),
  ru: () => import("./locales/ru.json"),
  it: () => import("./locales/it.json"),
  tr: () => import("./locales/tr.json"),
  pl: () => import("./locales/pl.json"),
};

// Built-in content: names, descriptions, categories and tags of the presets the product ships.
// Keys are the canonical Chinese text as the data stores it; tc() looks them up (docs/I18N.md, 15).
const CONTENT_LOADERS: CatalogSources = {
  "zh-TW": () => import("./locales/content/zh-TW.json"),
  en: () => import("./locales/content/en.json"),
  ja: () => import("./locales/content/ja.json"),
  ko: () => import("./locales/content/ko.json"),
  de: () => import("./locales/content/de.json"),
  fr: () => import("./locales/content/fr.json"),
  es: () => import("./locales/content/es.json"),
  "pt-BR": () => import("./locales/content/pt-BR.json"),
  ru: () => import("./locales/content/ru.json"),
  it: () => import("./locales/content/it.json"),
  tr: () => import("./locales/content/tr.json"),
  pl: () => import("./locales/content/pl.json"),
};

// The app's catalogues unless a page brings its own (the marketing website, see initI18n).
let sources: CatalogSources = LOADERS;
let contentSources: CatalogSources | null = CONTENT_LOADERS;

const STORAGE_KEY = "assetstudio.locale";
const catalogs: Partial<Record<Locale, Catalog>> = {};
const contentCatalogs: Partial<Record<Locale, Record<string, string>>> = {};
const listeners = new Set<() => void>();
let current: Locale = SOURCE_LOCALE;
let switchSeq = 0;

export function isLocale(value: unknown): value is Locale {
  return typeof value === "string" && LOCALES.some((l) => l.id === value);
}

/** Maps a stored value or a BCP 47 system tag onto a supported locale, or null. */
export function normalizeLocale(raw: string | null | undefined): Locale | null {
  if (!raw) return null;
  if (isLocale(raw)) return raw;
  const tag = raw.trim().replace(/_/g, "-").toLowerCase();
  // Values written by the old three-language switcher.
  if (tag === "zh") return "zh-CN";
  if (tag.startsWith("zh")) return /-(tw|hk|mo|hant)\b/.test(tag) ? "zh-TW" : "zh-CN";
  if (tag.startsWith("pt")) return "pt-BR";
  const primary = tag.split("-")[0];
  return LOCALES.find((l) => l.id === primary)?.id ?? null;
}

function systemLocale(): Locale {
  const tags = typeof navigator === "undefined" ? [] : [...(navigator.languages ?? []), navigator.language];
  for (const tag of tags) {
    const hit = normalizeLocale(tag);
    if (hit) return hit;
  }
  return "en";
}

function storedLocale(): Locale | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const hit = normalizeLocale(raw);
    if (hit && hit !== raw) localStorage.setItem(STORAGE_KEY, hit);
    return hit;
  } catch {
    return null;
  }
}

function fallbackChain(locale: Locale): Locale[] {
  // A missing translation falls back to English, then to the Chinese source.
  // Traditional Chinese readers are better served by the Simplified source than by English.
  if (locale === "zh-CN") return [];
  if (locale === "en" || locale === "zh-TW") return [locale];
  return [locale, "en"];
}

async function loadCatalog(locale: Locale): Promise<void> {
  if (locale === SOURCE_LOCALE) return;
  const content = contentSources;
  await Promise.all([
    catalogs[locale]
      ? null
      : sources[locale]().then(
          (mod) => void (catalogs[locale] = mod.default as Catalog),
          // An unreadable catalogue leaves the source text visible rather than blocking the app.
          () => void (catalogs[locale] = {}),
        ),
    contentCatalogs[locale] || !content
      ? null
      : content[locale]().then(
          (mod) => void (contentCatalogs[locale] = mod.default as Record<string, string>),
          () => void (contentCatalogs[locale] = {}),
        ),
  ]);
}

function apply(locale: Locale) {
  current = locale;
  if (typeof document !== "undefined") document.documentElement.lang = locale;
  for (const fn of listeners) fn();
}

/**
 * Picks the stored or system language and loads its catalogues. Await it before the
 * first render: zh-CN resolves at once, other languages after one local chunk.
 * A page with its own copy (src/website) passes its catalogues; the app's are then never fetched.
 */
export async function initI18n(catalogSources?: CatalogSources): Promise<Locale> {
  if (catalogSources) {
    sources = catalogSources;
    contentSources = null;
  }
  const locale = storedLocale() ?? systemLocale();
  await Promise.all(fallbackChain(locale).map(loadCatalog));
  apply(locale);
  return locale;
}

export function getLocale(): Locale {
  return current;
}

/** Switches language once its catalogues are loaded, so no frame shows a half-translated UI. */
export async function setLocale(next: Locale): Promise<void> {
  const seq = ++switchSeq;
  try {
    localStorage.setItem(STORAGE_KEY, next);
  } catch {
    // Storage can be unavailable; the choice then lasts for this session.
  }
  await Promise.all(fallbackChain(next).map(loadCatalog));
  if (seq === switchSeq && next !== current) apply(next);
}

/** For plain modules that cache built strings: called after every language switch. */
export function onLocaleChange(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

if (typeof window !== "undefined") {
  // Another window of the app changed the language.
  window.addEventListener("storage", (e) => {
    const next = e.key === STORAGE_KEY ? normalizeLocale(e.newValue) : null;
    if (next) void setLocale(next);
  });
}

const intlCache = new Map<string, unknown>();
function intl<T>(kind: string, locale: string, options: object | undefined, make: () => T): T {
  const key = kind + "\u0000" + locale + "\u0000" + (options ? JSON.stringify(options) : "");
  let hit = intlCache.get(key) as T | undefined;
  if (!hit) intlCache.set(key, (hit = make()));
  return hit;
}

function pluralForm(locale: Locale, n: number): Intl.LDMLPluralRule {
  return intl("plural", locale, undefined, () => new Intl.PluralRules(locale)).select(n);
}

function interpolate(text: string, params: TParams | undefined): string {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, name: string) => {
    const value = params[name];
    if (value === undefined || name === "_") return whole;
    return typeof value === "number" ? formatNumber(value) : value;
  });
}

/**
 * Translates a source string. The first argument must be a string literal (the check
 * script extracts it). `{name}` placeholders take values from params; numbers are
 * formatted for the current language. `n` selects plural forms; `_` is the context.
 */
export function t(source: string, params?: TParams): string {
  return interpolate(template(source, params), params);
}

/** The translated text of a key, placeholders not yet filled. */
function template(source: string, params: TParams | undefined): string {
  const key = params?._ ? source + CONTEXT_SEPARATOR + params._ : source;
  for (const locale of fallbackChain(current)) {
    const entry = catalogs[locale]?.[key];
    if (entry === undefined || entry === "") continue;
    if (typeof entry === "string") return entry;
    const n = params?.n;
    const form = typeof n === "number" ? pluralForm(locale, n) : "other";
    const text = entry[form] ?? entry.other;
    if (text) return text;
  }
  return source;
}

export type Translate = typeof t;

/** Values for tRich: placeholder values as for t(), plus one function per tag. */
export type RichParams = { _?: string } & Record<string, string | number | ((content: string) => ReactNode)>;
const RICH_TAG = /<(\w+)>([\s\S]*?)<\/\1>/g;

/**
 * t() for a sentence with inline elements. The text marks them with named tags and the
 * params give one function per tag that builds the element from the tag's text:
 *
 *   tRich("检测到附近角色「<b>{actor}</b>」", { actor, b: (text) => <b>{text}</b> })
 *
 * Tags are found in the translated text before placeholders are filled, so markup inside a
 * value (an asset name) stays plain text. Tags do not nest; a tag without a function is shown
 * as written. Returns React children; nothing is parsed as HTML.
 */
export function tRich(source: string, params: RichParams): ReactNode[] {
  const values: TParams = {};
  const tags: Record<string, (content: string) => ReactNode> = {};
  for (const [name, value] of Object.entries(params)) {
    if (typeof value === "function") tags[name] = value;
    else if (value !== undefined) values[name] = value;
  }
  const text = template(source, values);
  const out: ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(RICH_TAG)) {
    const render = tags[m[1]];
    if (!render) continue;
    if (m.index > last) out.push(interpolate(text.slice(last, m.index), values));
    out.push(createElement(Fragment, { key: out.length }, render(interpolate(m[2], values))));
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(interpolate(text.slice(last), values));
  return out;
}

/**
 * Display text of built-in content: the name, description, category or tag of something the
 * product ships, passed exactly as the data stores it (canonical Chinese, "轻剑挥砍"). Anything
 * else, such as a name the user typed, comes back unchanged; null and undefined give "".
 * Display only: compare, store and send the original value (docs/I18N.md, 6a and 15).
 * Components that call it also call useT() so they re-render on a language switch.
 */
export function tc(text: string | null | undefined): string {
  if (!text) return "";
  for (const locale of fallbackChain(current)) {
    const hit = contentCatalogs[locale]?.[text];
    if (hit) return hit;
  }
  return text;
}

/** Per-locale text of a server-delivered preset (catalogue `i18n`: locale → {name, description}). */
export type ContentI18n = Partial<Record<string, { name?: string; description?: string; tags?: string[] } | undefined>>;

/**
 * Display text of a catalogue preset: its own translation for the current language with the same fallback as tc()
 * (language, English, then the Chinese source), else tc() of `source` (bundled presets are translated by the
 * content catalogues), else the source itself.
 */
export function tl(i18n: ContentI18n | null | undefined, field: "name" | "description", source?: string | null): string {
  for (const locale of fallbackChain(current)) {
    const hit = i18n?.[locale]?.[field];
    if (hit) return hit;
  }
  const shown = tc(source);
  if (shown && shown !== source) return shown;
  return i18n?.[SOURCE_LOCALE]?.[field] || source || "";
}

const HAN = /[\u3400-\u9fff]/;

/**
 * The text to show for the tags of an asset from the catalogue. `tags` are the stable values (what filtering and
 * searching compare); the display text is carried like the name and description, per language, in `i18n[locale].tags`,
 * a list parallel to `tags`. Per tag the first language that has text wins: the interface language, then English
 * (Traditional Chinese: then Simplified); then the bundled content catalogue. A Chinese interface falls back to the
 * stable tag; anywhere else a tag with no text that is not Chinese gives "" (Chinese is never shown there): leave it out.
 */
export function tagLabels(i18n: ContentI18n | null | undefined, tags: readonly string[] | null | undefined): string[] {
  const chain: string[] = [...fallbackChain(current)];
  if (current === "zh-TW") chain.push(SOURCE_LOCALE);
  const lists = chain.map((locale) => i18n?.[locale]?.tags);
  const chinese = current === "zh-CN" || current === "zh-TW";
  return (tags ?? []).map((stable, index) => {
    for (const list of lists) {
      const hit = list?.[index];
      if (hit) return hit;
    }
    if (chinese) return stable;
    const shown = tc(stable);
    return HAN.test(shown) ? "" : shown;
  });
}

const NAME_SUFFIX = /^(.*?)((?:\s*[#·]\s*\d+|\s+\d+)?(?:\.glb)?)$/i;

/**
 * tc() for a stored name copied from a preset that may carry a take number or a file extension
 * the app or the daemon appended ("轻剑挥砍 #2", "轻剑挥砍 · 3", "星环法阵 2", "写实橡木酒桶.glb"): the preset
 * part is translated, the suffix kept.
 */
export function tcName(name: string | null | undefined): string {
  if (!name) return "";
  const shown = tc(name);
  if (shown !== name) return shown;
  const m = NAME_SUFFIX.exec(name);
  if (!m || !m[2]) return name;
  const head = tc(m[1]);
  return head !== m[1] ? head + m[2] : name;
}

/** Search over built-in content: matches the stored text and its display text. `query` is lower case. */
export function contentIncludes(text: string | null | undefined, query: string): boolean {
  if (!text) return false;
  if (text.toLowerCase().includes(query)) return true;
  const shown = tc(text);
  return shown !== text && shown.toLowerCase().includes(query);
}

function subscribe(fn: () => void) {
  listeners.add(fn);
  return () => {
    listeners.delete(fn);
  };
}

/** Current language; the component re-renders when it changes. */
export function useLocale(): [Locale, (next: Locale) => void] {
  const locale = useSyncExternalStore(subscribe, getLocale, getLocale);
  return [locale, (next) => void setLocale(next)];
}

/**
 * `const t = useT()` at the top of every component that shows text. The component then
 * re-renders on a language switch, and `t` changes identity so memo deps that list it update.
 */
export function useT(): Translate {
  const locale = useSyncExternalStore(subscribe, getLocale, getLocale);
  return useMemo<Translate>(() => (source, params) => t(source, params), [locale]);
}

export function formatNumber(value: number, options?: Intl.NumberFormatOptions): string {
  return intl("number", current, options, () => new Intl.NumberFormat(current, options)).format(value);
}

/** Replaces `x.toFixed(digits)`: same digits, with the language's decimal separator. */
export function formatFixed(value: number, digits: number): string {
  return formatNumber(value, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

/** Takes 0–100 (not 0–1) and returns "12.5%", "12,5 %", "%12,5"… as the language writes it. */
export function formatPercent(percent: number, digits = 0): string {
  return formatNumber(percent / 100, { style: "percent", minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function formatDate(value: Date | number, options?: Intl.DateTimeFormatOptions): string {
  return intl("date", current, options, () => new Intl.DateTimeFormat(current, options)).format(value);
}

export function formatList(items: readonly string[], type: Intl.ListFormatType = "conjunction"): string {
  // "narrow" keeps Chinese enumerations as "A、B、C"; the long style would read "A、B和C".
  const options = { type, style: "narrow" } as const;
  return intl("list", current, options, () => new Intl.ListFormat(current, options)).format(items);
}

export function formatRelativeTime(value: number, unit: Intl.RelativeTimeFormatUnit): string {
  return intl("relative", current, undefined, () => new Intl.RelativeTimeFormat(current, { numeric: "auto" })).format(value, unit);
}
