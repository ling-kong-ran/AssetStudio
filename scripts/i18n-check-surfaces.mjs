#!/usr/bin/env node
// Translation check for the two surfaces outside the React app: the Electron shell
// (desktop/*.cjs, catalogues in desktop/locales/) and the marketing website
// (src/website/, catalogues in src/website/locales/). The app itself is checked by
// scripts/i18n-check.mjs; this script is its sibling and `npm run i18n:check` runs both.
//
//   node scripts/i18n-check-surfaces.mjs               summary; exit 1 on errors
//   node scripts/i18n-check-surfaces.mjs --verbose     every missing key per language
//   node scripts/i18n-check-surfaces.mjs --list        every hard-coded string with file:line
//   --no-write  do not update the zh-CN.source.json lists
//
// Both surfaces are "complete": hard-coded CJK text in a scanned file is an error, a
// t() call whose first argument is not a literal is an error, and English must be
// complete. Other languages are counted as missing, never an error (translators fill them).
// Rules: docs/I18N.md (section 14 for the shell and the website).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";
import ts from "typescript";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const SOURCE_LOCALE = "zh-CN";
const CONTEXT_SEPARATOR = "|";
const PLURAL_FORMS = new Set(["zero", "one", "two", "few", "many", "other"]);
const CJK = /[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯！-～]/;
const IGNORE_MARK = /(\/\/|\/\*|\{\/\*)\s*i18n-ignore/;

// Files that hold no interface text on purpose, with the reason. Everything else under
// the surface's directory is scanned.
const SURFACES = [
  {
    name: "shell",
    dir: "desktop",
    match: /\.cjs$/,
    catalogDir: "desktop/locales",
    skip: {
      "desktop/dev-cloud.cjs": "development console logs only (excluded from packaged builds)",
      "desktop/providerBrowserUse.cjs": "text for AI agents, always written in one language",
      "desktop/providerPage.cjs": "matches Chinese labels on third-party websites (data)",
    },
  },
  {
    name: "website",
    dir: "src/website",
    match: /\.tsx?$/,
    catalogDir: "src/website/locales",
    skip: {},
  },
];

const argv = process.argv.slice(2);
const flag = (name) => argv.includes(name);
const errors = [];
const warnings = [];

const rel = (file) => path.relative(ROOT, file).split(path.sep).join("/");
const placeholders = (text) => new Set([...String(text).matchAll(/\{(\w+)\}/g)].map((m) => m[1]));
const sameSet = (a, b) => a.size === b.size && [...a].every((x) => b.has(x));

/** Locale ids from LOCALES in src/i18n.ts: the one list every surface follows. */
function readLocales() {
  const file = path.join(ROOT, "src", "i18n.ts");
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

const locales = readLocales();

// The shell keeps its own copy of the list (the main process cannot import the TypeScript module).
{
  const shellLocales = createRequire(import.meta.url)("../desktop/i18n.cjs").LOCALES;
  if (JSON.stringify(shellLocales) !== JSON.stringify(locales)) {
    errors.push(`desktop/i18n.cjs LOCALES [${shellLocales}] differs from src/i18n.ts LOCALES [${locales}]`);
  }
}

function importsTranslate(sf) {
  for (const s of sf.statements) {
    // import { t, useT } from "../i18n"
    if (
      ts.isImportDeclaration(s) &&
      /(^|\/)i18n$/.test(s.moduleSpecifier.text) &&
      s.importClause?.namedBindings &&
      ts.isNamedImports(s.importClause.namedBindings) &&
      s.importClause.namedBindings.elements.some((e) => ["t", "useT"].includes((e.propertyName ?? e.name).text))
    ) {
      return true;
    }
    // const {t} = require('./i18n.cjs'), or const i18n = require(...); const {t} = i18n;
    if (ts.isVariableStatement(s) && /require\(['"]\.\/i18n\.cjs['"]\)/.test(s.getText(sf))) return true;
  }
  return false;
}

function isComparisonOperand(node) {
  const p = node.parent;
  if (p && ts.isBinaryExpression(p)) {
    return [
      ts.SyntaxKind.EqualsEqualsEqualsToken,
      ts.SyntaxKind.ExclamationEqualsEqualsToken,
      ts.SyntaxKind.EqualsEqualsToken,
      ts.SyntaxKind.ExclamationEqualsToken,
    ].includes(p.operatorToken.kind);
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

function skippedByPosition(node) {
  const p = node.parent;
  if (!p) return false;
  if (ts.isLiteralTypeNode(p) || ts.isImportDeclaration(p) || ts.isExportDeclaration(p)) return true;
  if ((ts.isPropertyAssignment(p) || ts.isPropertySignature(p) || ts.isEnumMember(p)) && p.name === node) return true;
  if (ts.isElementAccessExpression(p) && p.argumentExpression === node) return true;
  return isComparisonOperand(node) || isConsoleArg(node);
}

function listFiles(dir, match) {
  const out = [];
  for (const entry of fs.readdirSync(path.join(ROOT, dir), { withFileTypes: true })) {
    const full = path.join(ROOT, dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "locales" || entry.name === "node_modules") continue;
      out.push(...listFiles(rel(full), match));
    } else if (match.test(entry.name) && !entry.name.endsWith(".d.ts")) out.push(full);
  }
  return out;
}

function scan(surface) {
  const usages = [];
  const literals = [];
  for (const file of listFiles(surface.dir, surface.match)) {
    const r = rel(file);
    if (surface.skip[r]) continue;
    const text = fs.readFileSync(file, "utf8");
    const kind = file.endsWith(".tsx") ? ts.ScriptKind.TSX : file.endsWith(".cjs") ? ts.ScriptKind.JS : ts.ScriptKind.TS;
    const sf = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, kind);
    const usesT = importsTranslate(sf);
    const ignored = new Set();
    text.split("\n").forEach((line, i) => {
      if (IGNORE_MARK.test(line)) ignored.add(i + 1).add(i + 2);
    });
    const lineOf = (node) => sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
    const keyNodes = new Set();
    const visit = (node) => {
      if (usesT && ts.isCallExpression(node) && ts.isIdentifier(node.expression) && node.expression.text === "t") {
        const [first, second] = node.arguments;
        const line = lineOf(node);
        if (!first || !(ts.isStringLiteral(first) || ts.isNoSubstitutionTemplateLiteral(first))) {
          errors.push(`${r}:${line}  t() needs a string literal as first argument: ${node.getText(sf).slice(0, 80)}`);
        } else {
          keyNodes.add(first);
          let context = null;
          let passed = second ? null : new Set();
          if (second && ts.isObjectLiteralExpression(second)) {
            passed = new Set();
            for (const prop of second.properties) {
              const name = prop.name && (ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name)) ? prop.name.text : null;
              if (!name) {
                passed = null;
                break;
              }
              if (name === "_") {
                if (ts.isPropertyAssignment(prop) && ts.isStringLiteral(prop.initializer)) context = prop.initializer.text;
                else errors.push(`${r}:${line}  t() context "_" must be a string literal`);
              } else passed.add(name);
            }
          }
          usages.push({ source: first.text, context, file: r, line, passed });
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
        if (CJK.test(raw) && !skippedByPosition(node)) {
          const line = lineOf(node);
          if (!ignored.has(line)) literals.push({ file: r, line, text: raw.replace(/\s+/g, " ").slice(0, 70) });
        }
        if (!ts.isTemplateExpression(node)) return;
      }
      ts.forEachChild(node, visit);
    };
    visit(sf);
  }
  return { usages, literals };
}

function checkSurface(surface) {
  const { usages, literals } = scan(surface);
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
    const need = placeholders(u.source);
    if (u.passed) {
      const missing = [...need].filter((p) => !u.passed.has(p));
      if (missing.length) errors.push(`${u.file}:${u.line}  t("${u.source}") is not given ${missing.map((m) => `{${m}}`).join(" ")}`);
      const extra = [...u.passed].filter((p) => !need.has(p) && p !== "n");
      if (extra.length) warnings.push(`${u.file}:${u.line}  t("${u.source}") gets unused params: ${extra.join(", ")}`);
    }
    if (!u.source.trim()) errors.push(`${u.file}:${u.line}  t("") has an empty key`);
  }
  for (const [key, entry] of keys) {
    if (!entry.context && contextKeys.has(key)) errors.push(`"${key}" is both a source string and a string with context`);
  }

  const perLocale = [];
  for (const locale of locales) {
    if (locale === SOURCE_LOCALE) continue;
    const file = path.join(ROOT, surface.catalogDir, `${locale}.json`);
    const stat = { locale, total: keys.size, translated: 0, missing: [], unused: [] };
    perLocale.push(stat);
    let catalog;
    try {
      catalog = JSON.parse(fs.readFileSync(file, "utf8"));
    } catch (e) {
      errors.push(`${rel(file)}: ${fs.existsSync(file) ? "invalid JSON: " + e.message : "missing catalogue file"}`);
      continue;
    }
    const required = new Intl.PluralRules(locale).resolvedOptions().pluralCategories;
    const fail = (msg) => errors.push(`${surface.name}/${locale}: ${msg}`);
    for (const [key, value] of Object.entries(catalog)) {
      const src = keys.get(key);
      if (!src) {
        stat.unused.push(key);
        continue;
      }
      const need = placeholders(src.text);
      if (typeof value === "string") {
        if (!value) continue;
        if (!sameSet(need, placeholders(value))) fail(`"${key}" placeholders differ from the source`);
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
        }
        for (const u of src.usages) if (u.passed && !u.passed.has("n")) fail(`"${key}" is plural but ${u.file}:${u.line} does not pass n`);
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
    // English is the fallback of every other language: it must be complete.
    if (locale === "en") for (const k of stat.missing) errors.push(`${surface.name}/en: missing translation for "${k}"`);
  }

  const sourceList = {};
  for (const key of [...keys.keys()].sort()) {
    const e = keys.get(key);
    const params = [...placeholders(e.text)];
    sourceList[key] = {
      text: e.text,
      ...(e.context ? { context: e.context } : {}),
      ...(params.length ? { params } : {}),
      ...(e.plural ? { plural: true } : {}),
      files: [...e.files].sort(),
    };
  }
  const sourcePath = path.join(ROOT, surface.catalogDir, "zh-CN.source.json");
  const json = JSON.stringify(sourceList, null, 2) + "\n";
  let note = "";
  if (!flag("--no-write")) {
    const before = fs.existsSync(sourcePath) ? fs.readFileSync(sourcePath, "utf8") : "";
    if (before !== json) {
      fs.writeFileSync(sourcePath, json);
      note = " (updated)";
    }
  }

  for (const l of literals) errors.push(`${l.file}:${l.line}  hard-coded text: ${l.text}`);

  console.log(`\n${surface.name}: ${keys.size} keys from ${usages.length} t() calls → ${rel(sourcePath)}${note}`);
  for (const s of perLocale) {
    console.log(`  ${s.locale.padEnd(6)} ${String(s.translated).padStart(5)} / ${s.total}  missing ${s.missing.length}, unused ${s.unused.length}`);
    if (flag("--verbose")) for (const k of s.missing) console.log(`         missing: ${k}`);
    for (const k of s.unused) warnings.push(`${surface.name}/${s.locale}: unused entry "${k}"`);
  }
  if (flag("--list")) for (const l of literals) console.log(`  ${l.file}:${l.line}  ${l.text}`);
}

for (const surface of SURFACES) if (fs.existsSync(path.join(ROOT, surface.dir))) checkSurface(surface);

if (warnings.length) {
  console.log(`\nWarnings (${warnings.length}):`);
  for (const w of warnings) console.log("  " + w);
}
if (errors.length) {
  console.log(`\nErrors (${errors.length}):`);
  for (const e of errors) console.log("  " + e);
}
process.exit(errors.length ? 1 : 0);
