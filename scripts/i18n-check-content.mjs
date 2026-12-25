#!/usr/bin/env node
// Built-in content check. Built-in content is the names, descriptions, categories and tags of the
// presets the product ships (sound effects, motions, models, VFX, UI kits, plans, AI channels…).
// The data stores them in Chinese and code compares them, so they are translated only at display
// time, by tc() in src/i18n.ts, through the content catalogues src/locales/content/<locale>.json.
//
// The keys are harvested, never typed by hand:
//   - the daemon tables, by scripts/i18n_content_harvest.py (imports the modules, reads data files);
//   - src/library.ts (the built-in VFX library): every CJK string literal in it;
//   - any line in src/ marked `// i18n-content: reason` (and the line after it): its CJK literals.
// The result is the translators' source list src/locales/content/zh-CN.source.json.
//
// Finished presets, models and motions are not in the code: they are assets, the free ones that ship with the app
// (core_daemon/presets/bundled/) and those of the content pack (private/content/, delivered by the cloud), and carry their own translations in their i18n blocks, the way names and
// descriptions do. This check reads both: every asset needs Simplified Chinese and English name, description
// and tag text (the tag text parallel to meta.tags), and no language that does not write Han characters may carry
// them. The pack itself (designs, volumes, thumbnails) is checked by the pack's own scripts/seed_cloud_assets.py --dry-run, which
// this check runs as well.
//
//   node scripts/i18n-check-content.mjs             summary; exit 1 on errors
//   node scripts/i18n-check-content.mjs --verbose   every missing and stale key per language
//   --no-write  do not update the source list
//   --prune     delete the stale catalogue entries (translations of strings that are no longer harvested)
//
// Errors: a harvested string tc() cannot carry (braces, inline tags, surrounding or line-break
// whitespace); an English entry missing; a catalogue value that is not a string; Chinese left in a
// translation for a language that does not write Han characters. Other languages' missing
// entries and every language's stale entries are counted. Rules: docs/I18N.md section 15.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SRC = path.join(ROOT, "src");
const CONTENT_DIR = path.join(SRC, "locales", "content");
const SOURCE_LIST = path.join(CONTENT_DIR, "zh-CN.source.json");
const CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "scripts", "i18n-check.config.json"), "utf8"));
const SOURCE_LOCALE = "zh-CN";
const REQUIRED = ["en"];
// Languages whose writing uses Han characters: a translation may legitimately contain them.
const HAN_SCRIPTS = new Set(["zh-TW", "ja", "ko"]);
// The whole file is built-in content.
const CONTENT_FILES = ["src/library.ts"];
const CONTENT_MARK = /(\/\/|\/\*|\{\/\*)\s*i18n-content/;
const CJK = /[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯！-～]/;
const HAN = /[㐀-䶿一-鿿豈-﫿]/;

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name);
const errors = [];
const warnings = [];
const rel = (file) => path.relative(ROOT, file).split(path.sep).join("/");

/** text → Set of sources */
const keys = new Map();
function add(text, source) {
  if (!keys.has(text)) keys.set(text, new Set());
  keys.get(text).add(source);
}

// ---- daemon tables ---------------------------------------------------------------------------
function harvestDaemon() {
  const pythons = [process.env.ASSET_STUDIO_PYTHON, path.join(ROOT, ".venv", "bin", "python"), path.join(ROOT, ".venv", "Scripts", "python.exe"), "python3", "python"];
  for (const py of pythons.filter(Boolean)) {
    if (path.isAbsolute(py) && !fs.existsSync(py)) continue;
    const res = spawnSync(py, [path.join(ROOT, "scripts", "i18n_content_harvest.py")], { cwd: ROOT, env: { ...process.env, PYTHONUTF8: "1" }, encoding: "utf8", maxBuffer: 64 << 20 });
    if (res.error) continue;
    if (res.status !== 0) {
      const missingModule = /ModuleNotFoundError/.test(res.stderr || "") ? "\n(this Python lacks the daemon's packages: use .venv or set ASSET_STUDIO_PYTHON)" : "";
      errors.push(`daemon harvest failed (${py}):\n${(res.stderr || "").trim().split("\n").slice(-8).join("\n")}${missingModule}`);
      return null;
    }
    return JSON.parse(res.stdout);
  }
  return null;
}

const daemon = harvestDaemon();
let daemonNote = "";
if (daemon) {
  for (const [text, sources] of Object.entries(daemon)) for (const s of sources) add(text, `core_daemon/${s}`);
} else if (!errors.length && fs.existsSync(SOURCE_LIST)) {
  // No Python: keep the daemon part of the committed list so the catalogue check still runs.
  daemonNote = " (no Python: daemon keys taken from the committed list)";
  for (const [text, entry] of Object.entries(JSON.parse(fs.readFileSync(SOURCE_LIST, "utf8")))) {
    for (const s of entry.sources) if (s.startsWith("core_daemon/")) add(text, s);
  }
}

// ---- frontend tables -------------------------------------------------------------------------
function listFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    const r = rel(full);
    if (CONFIG.exclude.some((prefix) => r === prefix || r.startsWith(prefix))) continue;
    if (entry.isDirectory()) out.push(...listFiles(full));
    else if (/\.(ts|tsx)$/.test(entry.name) && !entry.name.endsWith(".d.ts")) out.push(full);
  }
  return out;
}

for (const file of listFiles(SRC)) {
  const r = rel(file);
  const text = fs.readFileSync(file, "utf8");
  const whole = CONTENT_FILES.includes(r);
  if (!whole && !CONTENT_MARK.test(text)) continue;
  const marked = new Set();
  text.split("\n").forEach((line, i) => {
    if (CONTENT_MARK.test(line)) marked.add(i + 1).add(i + 2);
  });
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS);
  const visit = (node) => {
    if ((ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) && CJK.test(node.text)) {
      const line = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
      const p = node.parent;
      const isKey = p && (ts.isPropertyAssignment(p) || ts.isPropertySignature(p)) && p.name === node;
      const isType = p && ts.isLiteralTypeNode(p);
      if ((whole || marked.has(line)) && !isKey && !isType) add(node.text, r);
    } else if (ts.isTemplateExpression(node) && whole) {
      const line = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
      errors.push(`${r}:${line}  template string in a content file: content must be plain literals`);
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
}

// ---- shapes tc() cannot carry ----------------------------------------------------------------
for (const [text, sources] of keys) {
  const where = [...sources].join(", ");
  if (/[{}]/.test(text)) errors.push(`"${text}" (${where}) contains a brace: tc() does not interpolate; pass the values through t() instead`);
  if (/<(\w+)>[\s\S]*?<\/\1>/.test(text)) errors.push(`"${text}" (${where}) contains inline tags: tc() returns plain text`);
  if (text !== text.trim()) errors.push(`"${text}" (${where}) has leading or trailing whitespace: the stored value and the key would differ`);
  if (/[\r\n\t]/.test(text)) errors.push(`"${text}" (${where}) contains a line break or tab`);
}

// ---- source list -----------------------------------------------------------------------------
const sourceList = {};
for (const text of [...keys.keys()].sort()) sourceList[text] = { sources: [...keys.get(text)].sort() };
const sourceJson = JSON.stringify(sourceList, null, 2) + "\n";
let sourceNote = "";
if (!flag("--no-write") && daemon) {
  const before = fs.existsSync(SOURCE_LIST) ? fs.readFileSync(SOURCE_LIST, "utf8") : "";
  if (before !== sourceJson) {
    fs.writeFileSync(SOURCE_LIST, sourceJson);
    sourceNote = " (updated)";
  }
}

// ---- catalogues ------------------------------------------------------------------------------
function readLocales() {
  const file = path.join(SRC, "i18n.ts");
  const sf = ts.createSourceFile(file, fs.readFileSync(file, "utf8"), ts.ScriptTarget.Latest, true);
  const ids = [];
  const visit = (node) => {
    if (ts.isVariableDeclaration(node) && node.name.getText(sf) === "LOCALES" && node.initializer) {
      let init = node.initializer;
      if (ts.isAsExpression(init)) init = init.expression;
      for (const el of init.elements ?? []) {
        const id = el.properties?.find((p) => p.name?.getText(sf) === "id");
        if (id && ts.isStringLiteral(id.initializer)) ids.push(id.initializer.text);
      }
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  if (!ids.includes(SOURCE_LOCALE)) throw new Error("LOCALES not found in src/i18n.ts");
  return ids;
}

const stats = [];
for (const locale of readLocales()) {
  if (locale === SOURCE_LOCALE) continue;
  const file = path.join(CONTENT_DIR, `${locale}.json`);
  const stat = { locale, translated: 0, missing: [], stale: [] };
  stats.push(stat);
  let catalog;
  try {
    catalog = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch (e) {
    errors.push(`${rel(file)}: ${fs.existsSync(file) ? "invalid JSON: " + e.message : "missing catalogue file"}`);
    continue;
  }
  for (const [key, value] of Object.entries(catalog)) {
    if (!keys.has(key)) {
      stat.stale.push(key);
      continue;
    }
    if (typeof value !== "string") {
      errors.push(`${locale}: "${key}" must be a string`);
      continue;
    }
    if (!value) continue;
    if (value !== value.trim()) errors.push(`${locale}: "${key}" translation has leading or trailing whitespace`);
    if (!HAN_SCRIPTS.has(locale) && HAN.test(value)) errors.push(`${locale}: "${key}" translation still contains Chinese: ${value}`);
    stat.translated++;
  }
  stat.missing = [...keys.keys()].filter((k) => typeof catalog[k] !== "string" || !catalog[k]);
  if (REQUIRED.includes(locale)) for (const k of stat.missing) errors.push(`${locale}: missing content translation for "${k}" (${[...keys.get(k)].join(", ")})`);
  if (flag("--prune") && stat.stale.length) {
    for (const k of stat.stale) delete catalog[k];
    fs.writeFileSync(file, JSON.stringify(catalog, null, 2) + "\n");
    stat.pruned = stat.stale.length;
    stat.stale = [];
  }
  for (const k of stat.stale) warnings.push(`${locale}: stale content entry "${k}" (no longer harvested; --prune deletes them)`);
}

// ---- content pack ----------------------------------------------------------------------------
const packStats = new Map(); // locale -> {names, tags} of assets that carry them
let packAssets = 0;
/** The assets of `dir`, <family>/<slug>/meta.json: what ships with the app and the content pack are laid out alike. */
function checkAssets(dir) {
  const locales = readLocales();
  const text = (v) => typeof v === "string" && v.trim() !== "";
  for (const family of fs.readdirSync(dir, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort()) {
    const familyDir = path.join(dir, family);
    for (const slug of fs.readdirSync(familyDir).sort()) {
      const file = path.join(familyDir, slug, "meta.json");
      if (!fs.existsSync(file)) continue;
      packAssets++;
      const at = `${family}/${slug}`;
      let doc;
      try {
        doc = JSON.parse(fs.readFileSync(file, "utf8"));
      } catch (e) {
        errors.push(`content/${at}/meta.json: invalid JSON: ${e.message}`);
        continue;
      }
      const i18n = doc.i18n ?? {};
      const stable = doc.meta?.tags ?? [];
      for (const locale of ["zh-CN", "en"]) {
        for (const field of ["name", "description"]) {
          if (!text(i18n[locale]?.[field])) errors.push(`content/${at}: i18n.${locale}.${field} is missing`);
        }
        if (stable.length && !Array.isArray(i18n[locale]?.tags)) errors.push(`content/${at}: i18n.${locale}.tags is missing (the display text of meta.tags)`);
      }
      for (const [locale, entry] of Object.entries(i18n)) {
        if (!locales.includes(locale)) {
          errors.push(`content/${at}: i18n has an unknown language ${locale}`);
          continue;
        }
        const stat = packStats.get(locale) ?? { names: 0, tags: 0 };
        packStats.set(locale, stat);
        if (text(entry.name)) stat.names++;
        if (Array.isArray(entry.tags)) {
          stat.tags++;
          if (entry.tags.length !== stable.length || !entry.tags.every(text)) {
            errors.push(`content/${at}: i18n.${locale}.tags must have ${stable.length} non-empty texts, one for each of meta.tags`);
          }
        }
        if (!HAN_SCRIPTS.has(locale) && locale !== SOURCE_LOCALE) {
          for (const [field, value] of [["name", entry.name], ["description", entry.description], ...(entry.tags ?? []).map((t) => ["tags", t])]) {
            if (typeof value === "string" && HAN.test(value)) errors.push(`content/${at}: i18n.${locale}.${field} still contains Chinese: ${value}`);
          }
        }
      }
      if (stable.length && JSON.stringify(i18n["zh-CN"]?.tags) !== JSON.stringify(stable)) errors.push(`content/${at}: i18n.zh-CN.tags must equal meta.tags`);
    }
  }
}
function checkPack() {
  checkAssets(path.join(ROOT, "core_daemon", "presets", "bundled"));
  const dir = process.env.ASSET_STUDIO_CONTENT_DIR || path.join(ROOT, "private", "content");
  if (!fs.existsSync(dir)) {
    warnings.push(`content pack not found at ${dir}: its translations were not checked`);
    return;
  }
  checkAssets(dir);
  // The pack's own rules (designs, volumes, thumbnails, tag shape) are the seed check's.
  // A workflow in the making has no price or signature yet, which is no matter of its texts.
  const pythons = [process.env.ASSET_STUDIO_PYTHON, path.join(ROOT, ".venv", "bin", "python"), path.join(ROOT, ".venv", "Scripts", "python.exe"), "python3", "python"];
  for (const py of pythons.filter(Boolean)) {
    if (path.isAbsolute(py) && !fs.existsSync(py)) continue;
    const res = spawnSync(py, [path.join(dir, "..", "scripts", "seed_cloud_assets.py"), "--source", dir, "--dry-run", "--skip-unsigned"], { cwd: ROOT, env: { ...process.env, ASSET_STUDIO_CLIENT_DIR: ROOT, PYTHONUTF8: "1" }, encoding: "utf8", maxBuffer: 64 << 20 });
    if (res.error) continue;
    if (res.status !== 0) errors.push(`content pack check (seed_cloud_assets.py --dry-run) failed: ${(res.stderr || res.stdout || "").trim().split("\n").slice(-3).join(" ")}`);
    break;
  }
}
checkPack();

// ---- report ----------------------------------------------------------------------------------
const perSource = new Map();
for (const sources of keys.values()) for (const s of sources) {
  perSource.set(s, (perSource.get(s) ?? 0) + 1);
}
console.log(`\ni18n content: ${keys.size} built-in strings → ${rel(SOURCE_LIST)}${sourceNote}${daemonNote}`);
if (flag("--verbose")) for (const [table, n] of [...perSource].sort()) console.log(`  ${String(n).padStart(5)}  ${table}`);
console.log("\nContent translations (translated / keys, stale entries):");
for (const s of stats) {
  console.log(`  ${s.locale.padEnd(6)} ${String(s.translated).padStart(5)} / ${keys.size}  missing ${s.missing.length}, stale ${s.stale.length}`);
  if (flag("--verbose")) for (const k of s.missing) console.log(`         missing: ${k}`);
}
console.log(`\nAssets: ${packAssets}; names and tag text per language (of ${packAssets}):`);
for (const [locale, st] of [...packStats].sort()) console.log(`  ${locale.padEnd(6)} names ${String(st.names).padStart(3)}, tags ${String(st.tags).padStart(3)}`);
if (stats.some((x) => x.pruned)) console.log(`\nPruned stale entries: ${stats.map((x) => `${x.locale} ${x.pruned ?? 0}`).join(", ")}`);
if (warnings.length) {
  console.log(`\nContent warnings (${warnings.length}):`);
  for (const w of flag("--verbose") ? warnings : warnings.slice(0, 20)) console.log("  " + w);
  if (!flag("--verbose") && warnings.length > 20) console.log(`  … ${warnings.length - 20} more (--verbose)`);
}
if (errors.length) {
  console.log(`\nContent errors (${errors.length}):`);
  for (const e of errors) console.log("  " + e);
}
process.exit(errors.length ? 1 : 0);
