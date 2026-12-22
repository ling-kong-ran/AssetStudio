'use strict';
// Language of the Electron shell (window titles, dialogs, start-up errors, provider progress).
// Same shape as src/i18n.ts: keys are the Simplified Chinese source text,
// t("已选 {name}", {name}), plurals by `n`, context by `_`. Catalogues: desktop/locales/<id>.json.
// The main process starts before any window, so the language comes from, in order:
// the renderer (every request carries it, see service.cjs), the value saved by the last run
// (<userData>/locale.json), the operating system, English. Rules: docs/I18N.md section 14.
const fs = require('node:fs');
const path = require('node:path');

// Keep in sync with LOCALES in src/i18n.ts (scripts/i18n-check-shell.mjs verifies it).
const LOCALES = ['zh-CN', 'zh-TW', 'en', 'ja', 'ko', 'de', 'fr', 'es', 'pt-BR', 'ru', 'it', 'tr', 'pl'];
const SOURCE_LOCALE = 'zh-CN';
const CONTEXT_SEPARATOR = '|';
const LOCALE_DIR = path.join(__dirname, 'locales');

const catalogs = new Map();
const listeners = new Set();
let current = 'en';
let saveFile = null;
// The file of the last run could not be read: write it again with the next language the renderer reports.
let rewrite = false;

function isLocale(value) {
  return typeof value === 'string' && LOCALES.includes(value);
}

// Same rules as normalizeLocale() in src/i18n.ts.
function normalizeLocale(raw) {
  if (!raw || typeof raw !== 'string') return null;
  if (isLocale(raw)) return raw;
  const tag = raw.trim().replace(/_/g, '-').toLowerCase();
  if (tag === 'zh') return 'zh-CN';
  if (tag.startsWith('zh')) return /-(tw|hk|mo|hant)\b/.test(tag) ? 'zh-TW' : 'zh-CN';
  if (tag.startsWith('pt')) return 'pt-BR';
  const primary = tag.split('-')[0];
  return LOCALES.find(id => id.toLowerCase() === primary) ?? null;
}

// Same order as the renderer's first run: system languages in preference order, then English.
function systemLocale(tags) {
  for (const tag of tags ?? []) {
    const hit = normalizeLocale(tag);
    if (hit) return hit;
  }
  return 'en';
}

function fallbackChain(locale) {
  // Missing translation: English, then the Chinese source. Traditional Chinese goes straight to the source.
  if (locale === SOURCE_LOCALE) return [];
  if (locale === 'en' || locale === 'zh-TW') return [locale];
  return [locale, 'en'];
}

function catalog(locale) {
  let hit = catalogs.get(locale);
  if (!hit) {
    hit = JSON.parse(fs.readFileSync(path.join(LOCALE_DIR, locale + '.json'), 'utf8'));
    catalogs.set(locale, hit);
  }
  return hit;
}

const formatters = new Map();
function formatter(kind, locale) {
  const key = kind + '\0' + locale;
  let hit = formatters.get(key);
  if (!hit) formatters.set(key, hit = kind === 'plural' ? new Intl.PluralRules(locale) : new Intl.NumberFormat(locale));
  return hit;
}

function interpolate(text, params) {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, name) => {
    const value = params[name];
    if (value === undefined || name === '_') return whole;
    return typeof value === 'number' ? formatter('number', current).format(value) : String(value);
  });
}

function t(source, params) {
  const key = params?._ ? source + CONTEXT_SEPARATOR + params._ : source;
  for (const locale of fallbackChain(current)) {
    const entry = catalog(locale)[key];
    if (entry === undefined || entry === '') continue;
    if (typeof entry === 'string') return interpolate(entry, params);
    const form = typeof params?.n === 'number' ? formatter('plural', locale).select(params.n) : 'other';
    const text = entry[form] ?? entry.other;
    if (text) return interpolate(text, params);
  }
  return interpolate(source, params);
}

function getLocale() {
  return current;
}

function save() {
  if (!saveFile) return;
  fs.mkdirSync(path.dirname(saveFile), {recursive: true});
  fs.writeFileSync(saveFile, JSON.stringify({locale: current}) + '\n');
  rewrite = false;
}

// Called by the renderer's requests and at start-up. Returns true when the language changed.
function setLocale(raw) {
  const next = normalizeLocale(raw);
  if (!next) return false;
  if (next === current) {
    if (rewrite) save();
    return false;
  }
  current = next;
  save();
  for (const fn of listeners) {
    try { fn(next); } catch { /* a listener must not break a request */ }
  }
  return true;
}

// userDataDir: where to keep the last language. systemLanguages: e.g. app.getPreferredSystemLanguages().
// Does not write anything until the renderer reports a language of its own.
// onDamaged(file, error): the saved language cannot be read. The system language is used; the app must still start.
function init({userDataDir, systemLanguages, onDamaged} = {}) {
  saveFile = userDataDir ? path.join(userDataDir, 'locale.json') : null;
  let saved = null;
  let damage = null;
  rewrite = false;
  if (saveFile) {
    try {
      saved = normalizeLocale(JSON.parse(fs.readFileSync(saveFile, 'utf8'))?.locale);
      if (!saved) throw new Error('no supported language in it');
    } catch (err) {
      if (err?.code !== 'ENOENT') damage = err;
    }
  }
  current = saved ?? systemLocale(systemLanguages);
  if (damage) {
    rewrite = true;
    onDamaged?.(saveFile, damage);
  }
  return current;
}

function onLocaleChange(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

module.exports = {t, init, setLocale, getLocale, onLocaleChange, normalizeLocale, LOCALES, SOURCE_LOCALE, CONTEXT_SEPARATOR};
