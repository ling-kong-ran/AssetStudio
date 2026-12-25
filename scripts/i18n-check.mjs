#!/usr/bin/env node
// Interface translation check. Extracts every t("…") and tRich("…") call from src/ with the TypeScript
// parser, compares the keys with src/locales/<locale>.json, lists Chinese text that is
// still hard-coded, writes the translators' source list and then runs the daemon check.
//
//   npm run i18n:check                      summary; exit 1 on errors
//   npm run i18n:check -- --list            every hard-coded string with file:line
//   npm run i18n:check -- --file src/X.tsx  only these files; any hard-coded string in them is an error
//   npm run i18n:check -- --verbose         every missing key per language
//   --no-write  do not update src/locales/zh-CN.source.json    --no-daemon  skip core_daemon
// Rules and examples: docs/I18N.md.
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import ts from "typescript";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SRC = path.join(ROOT, "src");
const LOCALE_DIR = path.join(SRC, "locales");
const SOURCE_LIST = path.join(LOCALE_DIR, "zh-CN.source.json");
const CONFIG = JSON.parse(fs.readFileSync(path.join(ROOT, "scripts", "i18n-check.config.json"), "utf8"));
const SOURCE_LOCALE = "zh-CN";
const CONTEXT_SEPARATOR = "|";
const PLURAL_FORMS = new Set(["zero", "one", "two", "few", "many", "other"]);
// Han, kana, Hangul and full-width forms: text a non-Chinese reader cannot read.
const CJK = /[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯！-～]/;
// i18n-content marks built-in content, translated at display time by tc() (scripts/i18n-check-content.mjs).
const IGNORE_MARK = /(\/\/|\/\*|\{\/\*)\s*i18n-(ignore|content)/;

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name);
const onlyFiles = argv.flatMap((a, i) => (argv[i - 1] === "--file" ? [rel(path.resolve(a))] : []));
const errors = [];
const warnings = [];

function rel(file) {
  return path.relative(ROOT, file).split(path.sep).join("/");
}

function placeholders(text) {
  return new Set([...String(text).matchAll(/\{(\w+)\}/g)].map((m) => m[1]));
}

/** Inline element tags of a tRich() text: "<b>{name}</b>" → {b}. */
function tags(text) {
  return new Set([...String(text).matchAll(/<(\w+)>[\s\S]*?<\/\1>/g)].map((m) => m[1]));
}

// Functions that take a catalogue key as their first argument.
const TRANSLATE_CALLS = new Set(["t", "tRich"]);

function sameSet(a, b) {
  return a.size === b.size && [...a].every((x) => b.has(x));
}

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

/** Locale ids from the LOCALES array in src/i18n.ts, so the list lives in one place. */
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

function importsTranslate(sf) {
  return sf.statements.some(
    (s) =>
      ts.isImportDeclaration(s) &&
      /(^|\/)i18n$/.test(s.moduleSpecifier.text) &&
      s.importClause?.namedBindings &&
      ts.isNamedImports(s.importClause.namedBindings) &&
      s.importClause.namedBindings.elements.some((e) => ["t", "tRich", "useT"].includes((e.propertyName ?? e.name).text)),
  );
}

function isComparisonOperand(node) {
  const p = node.parent;
  if (p && ts.isBinaryExpression(p)) {
    const k = p.operatorToken.kind;
    return [
      ts.SyntaxKind.EqualsEqualsEqualsToken,
      ts.SyntaxKind.ExclamationEqualsEqualsToken,
      ts.SyntaxKind.EqualsEqualsToken,
      ts.SyntaxKind.ExclamationEqualsToken,
    ].includes(k);
  }
  return !!p && ts.isCaseClause(p) && p.expression === node;
}

function isConsoleArg(node) {
  for (let p = node.parent; p; p = p.parent) {
    if (ts.isCallExpression(p) && ts.isPropertyAccessExpression(p.expression)) {
      const target = p.expression.expression;
      if (ts.isIdentifier(target) && target.text === "console") return true;
    }
    if (ts.isBlock(p) || ts.isSourceFile(p)) return false;
  }
  return false;
}

/** Literals that are not interface text by construction: types, keys, imports, comparisons, logs. */
function skippedByPosition(node) {
  const p = node.parent;
  if (!p) return false;
  if (ts.isLiteralTypeNode(p) || ts.isImportDeclaration(p) || ts.isExportDeclaration(p)) return true;
  if ((ts.isPropertyAssignment(p) || ts.isPropertySignature(p) || ts.isEnumMember(p)) && p.name === node) return true;
  if (ts.isElementAccessExpression(p) && p.argumentExpression === node) return true;
  return isComparisonOperand(node) || isConsoleArg(node);
}

const usages = [];
const literals = [];
const allow = new Set(CONFIG.allowStrings ?? []);

for (const file of listFiles(SRC)) {
  const text = fs.readFileSync(file, "utf8");
  const r = rel(file);
  const kind = file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS;
  const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, kind);
  const usesT = importsTranslate(sf);
  const ignored = new Set();
  text.split("\n").forEach((line, i) => {
    if (IGNORE_MARK.test(line)) ignored.add(i + 1).add(i + 2);
  });
  const allowedFile = (CONFIG.allowFiles ?? []).some((prefix) => r === prefix || r.startsWith(prefix));
  const lineOf = (node) => sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
  const keyNodes = new Set();

  const visit = (node) => {
    if (usesT && ts.isCallExpression(node) && ts.isIdentifier(node.expression) && TRANSLATE_CALLS.has(node.expression.text)) {
      const [first, second] = node.arguments;
      const line = lineOf(node);
      const fn = node.expression.text;
      if (!first || !(ts.isStringLiteral(first) || ts.isNoSubstitutionTemplateLiteral(first))) {
        errors.push(`${r}:${line}  ${fn}() needs a string literal as first argument: ${node.getText(sf).slice(0, 80)}`);
      } else {
        keyNodes.add(first);
        let context = null;
        let passed = second ? null : new Set(); // null: params come from a variable and cannot be checked
        if (second && ts.isObjectLiteralExpression(second)) {
          passed = new Set();
          for (const prop of second.properties) {
            const name = prop.name && (ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name)) ? prop.name.text : null;
            if (!name) {
              passed = null; // spread or computed key: cannot verify
              break;
            }
            if (name === "_") {
              if (ts.isPropertyAssignment(prop) && ts.isStringLiteral(prop.initializer)) context = prop.initializer.text;
              else errors.push(`${r}:${line}  t() context "_" must be a string literal`);
            } else passed.add(name);
          }
        }
        usages.push({ source: first.text, context, file: r, line, passed, rich: fn === "tRich" });
      }
    }
    const isText =
      ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node) || ts.isTemplateExpression(node) || ts.isJsxText(node);
    if (isText && !keyNodes.has(node)) {
      const raw = ts.isTemplateExpression(node)
        ? [node.head.text, ...node.templateSpans.map((s) => s.literal.text)].join("…")
        : ts.isJsxText(node)
          ? node.text.trim()
          : node.text;
      if (CJK.test(raw) && !allowedFile && !allow.has(raw) && !skippedByPosition(node)) {
        const line = lineOf(node);
        if (!ignored.has(line)) literals.push({ file: r, line, text: raw.replace(/\s+/g, " ").slice(0, 70) });
      }
      if (!ts.isTemplateExpression(node)) return;
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
}

// ---- keys ------------------------------------------------------------------------------
const keys = new Map();
const contextKeys = new Set();
for (const u of usages) {
  if (u.context?.includes(CONTEXT_SEPARATOR)) errors.push(`${u.file}:${u.line}  context must not contain "${CONTEXT_SEPARATOR}"`);
  const key = u.context ? u.source + CONTEXT_SEPARATOR + u.context : u.source;
  if (u.context) contextKeys.add(key);
  const entry = keys.get(key) ?? { text: u.source, context: u.context, files: new Set(), plural: false, usages: [] };
  entry.files.add(u.file);
  entry.usages.push(u);
  if (u.passed?.has("n")) entry.plural = true;
  keys.set(key, entry);
  const fn = u.rich ? "tRich" : "t";
  const markup = tags(u.source);
  if (markup.size && !u.rich) errors.push(`${u.file}:${u.line}  t("${u.source}") has inline tags: use tRich()`);
  const need = new Set([...placeholders(u.source), ...(u.rich ? markup : [])]);
  if (u.passed) {
    const missing = [...need].filter((p) => !u.passed.has(p));
    if (missing.length) errors.push(`${u.file}:${u.line}  ${fn}("${u.source}") is not given ${missing.map((m) => (markup.has(m) ? `<${m}>` : `{${m}}`)).join(" ")}`);
    const extra = [...u.passed].filter((p) => !need.has(p) && p !== "n");
    if (extra.length) warnings.push(`${u.file}:${u.line}  ${fn}("${u.source}") gets unused params: ${extra.join(", ")}`);
  }
  if (!u.source.trim()) errors.push(`${u.file}:${u.line}  t("") has an empty key`);
}
for (const [key, entry] of keys) {
  if (!entry.context && contextKeys.has(key)) errors.push(`"${key}" is both a source string and a string with context`);
}

// ---- catalogues ------------------------------------------------------------------------
const locales = readLocales();
const perLocale = [];
for (const locale of locales) {
  if (locale === SOURCE_LOCALE) continue;
  const file = path.join(LOCALE_DIR, `${locale}.json`);
  const stat = { locale, total: keys.size, translated: 0, missing: [], unused: [], errors: 0 };
  perLocale.push(stat);
  let catalog;
  try {
    catalog = JSON.parse(fs.readFileSync(file, "utf8"));
  } catch (e) {
    errors.push(`${rel(file)}: ${fs.existsSync(file) ? "invalid JSON: " + e.message : "missing catalogue file"}`);
    continue;
  }
  const required = new Intl.PluralRules(locale).resolvedOptions().pluralCategories;
  const fail = (msg) => {
    errors.push(`${locale}: ${msg}`);
    stat.errors++;
  };
  for (const [key, value] of Object.entries(catalog)) {
    const src = keys.get(key);
    if (!src) {
      stat.unused.push(key);
      continue;
    }
    const need = placeholders(src.text);
    const markup = tags(src.text);
    const sameTags = (text) => sameSet(markup, tags(text));
    if (typeof value === "string") {
      if (!value) continue;
      const got = placeholders(value);
      if (!sameSet(need, got)) fail(`"${key}" placeholders differ: source {${[...need].join("} {")}} / translation {${[...got].join("} {")}}`);
      if (!sameTags(value)) fail(`"${key}" inline tags differ: source <${[...markup].join("> <")}> / translation <${[...tags(value)].join("> <")}>`);
    } else if (value && typeof value === "object" && !Array.isArray(value)) {
      const forms = Object.keys(value);
      const bad = forms.filter((f) => !PLURAL_FORMS.has(f) || typeof value[f] !== "string");
      if (bad.length) {
        fail(`"${key}" has invalid plural forms: ${bad.join(", ")}`);
        continue;
      }
      if (forms.every((f) => !value[f])) continue;
      const absent = required.filter((f) => !value[f]);
      if (absent.length) fail(`"${key}" lacks plural forms ${absent.join(", ")} (needs ${required.join(", ")})`);
      for (const f of forms) {
        const got = placeholders(value[f]);
        const unknown = [...got].filter((p) => !need.has(p) && p !== "n");
        const lost = [...need].filter((p) => p !== "n" && !got.has(p));
        if (unknown.length || lost.length) fail(`"${key}" form "${f}" placeholders differ from the source`);
        if (value[f] && !sameTags(value[f])) fail(`"${key}" form "${f}" inline tags differ from the source`);
      }
      for (const u of src.usages) {
        if (u.passed && !u.passed.has("n")) fail(`"${key}" is plural but ${u.file}:${u.line} does not pass n`);
      }
    } else {
      fail(`"${key}" must be a string or an object of plural forms`);
      continue;
    }
    stat.translated++;
  }
  stat.missing = [...keys.keys()].filter((k) => {
    const v = catalog[k];
    return v === undefined || v === "" || (typeof v === "object" && v && Object.values(v).every((x) => !x));
  });
  if ((CONFIG.requireLocales ?? []).includes(locale)) {
    for (const k of stat.missing) errors.push(`${locale}: missing translation for "${k}"`);
  }
}

// ---- source list for translators -------------------------------------------------------
const sourceList = {};
for (const key of [...keys.keys()].sort()) {
  const e = keys.get(key);
  const params = [...placeholders(e.text)];
  const markup = [...tags(e.text)];
  sourceList[key] = {
    text: e.text,
    ...(e.context ? { context: e.context } : {}),
    ...(params.length ? { params } : {}),
    ...(markup.length ? { tags: markup } : {}),
    ...(e.plural ? { plural: true } : {}),
    files: [...e.files].sort(),
  };
}
const sourceJson = JSON.stringify(sourceList, null, 2) + "\n";
let sourceNote = "";
if (!flag("--no-write")) {
  const before = fs.existsSync(SOURCE_LIST) ? fs.readFileSync(SOURCE_LIST, "utf8") : "";
  if (before !== sourceJson) {
    fs.writeFileSync(SOURCE_LIST, sourceJson);
    sourceNote = " (updated)";
  }
}

// ---- hard-coded text ---------------------------------------------------------------------
const complete = new Set([...(CONFIG.complete ?? []), ...onlyFiles]);
const shownLiterals = onlyFiles.length ? literals.filter((l) => onlyFiles.includes(l.file)) : literals;
for (const l of shownLiterals) {
  if (complete.has(l.file)) errors.push(`${l.file}:${l.line}  hard-coded text: ${l.text}`);
}
const perFile = new Map();
for (const l of shownLiterals) perFile.set(l.file, (perFile.get(l.file) ?? 0) + 1);
const ranked = [...perFile].sort((a, b) => b[1] - a[1]);

// ---- report ------------------------------------------------------------------------------
console.log(`i18n: ${keys.size} keys from ${usages.length} t() calls → ${rel(SOURCE_LIST)}${sourceNote}`);
console.log("\nTranslations (translated / keys, unused entries):");
for (const s of perLocale) {
  console.log(`  ${s.locale.padEnd(6)} ${String(s.translated).padStart(5)} / ${s.total}  missing ${s.missing.length}, unused ${s.unused.length}${s.errors ? `, ${s.errors} errors` : ""}`);
  if (flag("--verbose")) for (const k of s.missing) console.log(`         missing: ${k}`);
  for (const k of s.unused) warnings.push(`${s.locale}: unused entry "${k}"`);
}
console.log(`\nHard-coded CJK text in src/: ${shownLiterals.length} in ${perFile.size} files${onlyFiles.length ? " (selected files)" : ""}`);
for (const [file, n] of flag("--list") || onlyFiles.length ? ranked : ranked.slice(0, 15)) console.log(`  ${String(n).padStart(5)}  ${file}`);
if (!flag("--list") && !onlyFiles.length && ranked.length > 15) console.log(`  … ${ranked.length - 15} more files (--list shows every line)`);
if (flag("--list")) for (const l of shownLiterals) console.log(`  ${l.file}:${l.line}  ${l.text}`);
if (warnings.length) {
  console.log(`\nWarnings (${warnings.length}):`);
  for (const w of warnings) console.log("  " + w);
}
if (errors.length) {
  console.log(`\nErrors (${errors.length}):`);
  for (const e of errors) console.log("  " + e);
}

// ---- daemon ------------------------------------------------------------------------------
let daemonStatus = 0;
if (!flag("--no-daemon")) {
  const pythons = [
    process.env.ASSET_STUDIO_PYTHON,
    path.join(ROOT, ".venv", "bin", "python"),
    path.join(ROOT, ".venv", "Scripts", "python.exe"),
    "python3",
    "python",
  ].filter(Boolean);
  const args = [path.join(ROOT, "scripts", "i18n_check.py"), ...(flag("--no-write") ? ["--no-write"] : []), ...(flag("--verbose") ? ["--verbose"] : [])];
  let ran = false;
  for (const py of pythons) {
    if (path.isAbsolute(py) && !fs.existsSync(py)) continue;
    console.log("");
    const res = spawnSync(py, args, { stdio: "inherit", cwd: ROOT, env: { ...process.env, PYTHONUTF8: "1" } });
    if (res.error) continue;
    daemonStatus = res.status ?? 1;
    ran = true;
    break;
  }
  if (!ran) {
    console.log("\ndaemon check skipped: no Python found");
  }
}
process.exit(errors.length || daemonStatus ? 1 : 0);
