"""Daemon translation check: the Python side of scripts/i18n-check.mjs.

Finds every tr("…") call in core_daemon/ with the ast module, compares the keys with
core_daemon/locales/<locale>.json and writes core_daemon/locales/zh-CN.source.json.
Errors (exit 1): tr() without a literal first argument, placeholders that differ from
the source, plural entries missing a form, calls that do not pass a placeholder.

    python scripts/i18n_check.py [--no-write] [--verbose] [--literals]

--literals also counts CJK string literals per file (docstrings excluded). Which of
them are user-facing is decided case by case; MCP text, prompts and logs stay as is.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core_daemon.i18n import CONTEXT_SEPARATOR, LOCALE_DIR, LOCALES, SOURCE_LOCALE, plural_categories  # noqa: E402

DAEMON = ROOT / "core_daemon"
SOURCE_LIST = LOCALE_DIR / "zh-CN.source.json"
PLURAL_FORMS = {"zero", "one", "two", "few", "many", "other"}
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯！-～]")
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def placeholders(text: str) -> set[str]:
    return set(PLACEHOLDER.findall(text))


def is_tr(call: ast.Call) -> bool:
    f = call.func
    return (isinstance(f, ast.Name) and f.id == "tr") or (isinstance(f, ast.Attribute) and f.attr == "tr")


def docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                ids.add(id(first.value))
    return ids


def main() -> int:
    args = set(sys.argv[1:])
    errors: list[str] = []
    warnings: list[str] = []
    keys: dict[str, dict] = {}
    literal_counts: dict[str, int] = {}

    for path in sorted(DAEMON.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}: {exc}")
            continue
        key_nodes: set[int] = set()
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and is_tr(node)):
                continue
            where = f"{rel}:{node.lineno}"
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                errors.append(f"{where}  tr() needs a string literal as first argument")
                continue
            key_nodes.add(id(first))
            source = first.value
            context = None
            passed: set[str] | None = set()
            for kw in node.keywords:
                if kw.arg is None:
                    passed = None  # **params: cannot verify
                elif kw.arg == "_":
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                        context = kw.value.value
                    else:
                        errors.append(f"{where}  tr() context _ must be a string literal")
                elif passed is not None:
                    passed.add(kw.arg)
            need = placeholders(source)
            if passed is not None:
                missing = need - passed
                if missing:
                    errors.append(f"{where}  tr(\"{source}\") is not given " + " ".join(f"{{{m}}}" for m in sorted(missing)))
                extra = passed - need - {"n"}
                if extra:
                    warnings.append(f"{where}  tr(\"{source}\") gets unused params: {', '.join(sorted(extra))}")
            if context and CONTEXT_SEPARATOR in context:
                errors.append(f"{where}  context must not contain \"{CONTEXT_SEPARATOR}\"")
            key = source + CONTEXT_SEPARATOR + context if context else source
            entry = keys.setdefault(key, {"text": source, "context": context, "files": set(), "plural": False, "uses": []})
            entry["files"].add(rel)
            entry["uses"].append((where, passed))
            if passed and "n" in passed:
                entry["plural"] = True
        if "--literals" in args:
            docs = docstring_nodes(tree)
            n = sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and CJK.search(node.value)
                and id(node) not in docs and id(node) not in key_nodes
            )
            if n:
                literal_counts[rel] = n

    print(f"daemon i18n: {len(keys)} keys from {sum(len(e['uses']) for e in keys.values())} tr() calls → {SOURCE_LIST.relative_to(ROOT).as_posix()}")
    print("Translations (translated / keys, unused entries):")
    for locale in LOCALES:
        if locale == SOURCE_LOCALE:
            continue
        path = LOCALE_DIR / f"{locale}.json"
        try:
            catalog = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            errors.append(f"{path.relative_to(ROOT).as_posix()}: {exc}")
            continue
        required = plural_categories(locale)
        translated, unused = 0, []
        for key, value in catalog.items():
            src = keys.get(key)
            if src is None:
                unused.append(key)
                continue
            need = placeholders(src["text"])
            if isinstance(value, str):
                if not value:
                    continue
                if placeholders(value) != need:
                    errors.append(f"{locale}: \"{key}\" placeholders differ from the source")
            elif isinstance(value, dict):
                if set(value) - PLURAL_FORMS or not all(isinstance(v, str) for v in value.values()):
                    errors.append(f"{locale}: \"{key}\" has invalid plural forms")
                    continue
                if not any(value.values()):
                    continue
                absent = [f for f in required if not value.get(f)]
                if absent:
                    errors.append(f"{locale}: \"{key}\" lacks plural forms {', '.join(absent)}")
                for form, text in value.items():
                    got = placeholders(text)
                    if got - need - {"n"} or (need - {"n"}) - got:
                        errors.append(f"{locale}: \"{key}\" form \"{form}\" placeholders differ from the source")
                for where, passed in src["uses"]:
                    if passed is not None and "n" not in passed:
                        errors.append(f"{locale}: \"{key}\" is plural but {where} does not pass n")
            else:
                errors.append(f"{locale}: \"{key}\" must be a string or an object of plural forms")
                continue
            translated += 1
        missing = [k for k in keys if not catalog.get(k) or (isinstance(catalog[k], dict) and not any(catalog[k].values()))]
        print(f"  {locale:<6} {translated:>5} / {len(keys)}  missing {len(missing)}, unused {len(unused)}")
        if "--verbose" in args:
            for k in missing:
                print(f"         missing: {k}")
        warnings.extend(f"{locale}: unused entry \"{k}\"" for k in unused)

    source_list = {}
    for key in sorted(keys):
        e = keys[key]
        params = sorted(placeholders(e["text"]))
        source_list[key] = {
            "text": e["text"],
            **({"context": e["context"]} if e["context"] else {}),
            **({"params": params} if params else {}),
            **({"plural": True} if e["plural"] else {}),
            "files": sorted(e["files"]),
        }
    text = json.dumps(source_list, ensure_ascii=False, indent=2) + "\n"
    if "--no-write" not in args:
        before = SOURCE_LIST.read_text(encoding="utf-8") if SOURCE_LIST.exists() else ""
        if before != text:
            SOURCE_LIST.write_text(text, encoding="utf-8")
            print("  source list updated")

    if literal_counts:
        total = sum(literal_counts.values())
        print(f"CJK string literals in core_daemon/ (not all user-facing): {total} in {len(literal_counts)} files")
        for rel, n in sorted(literal_counts.items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {n:>5}  {rel}")
    for label, items in (("Warnings", warnings), ("Errors", errors)):
        if items:
            print(f"{label} ({len(items)}):")
            for item in items:
                print("  " + item)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
