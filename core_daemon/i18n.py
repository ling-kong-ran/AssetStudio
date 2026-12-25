"""User-facing daemon text in the desktop app's interface language.

Same scheme as src/i18n.ts: the key is the Simplified Chinese source text and
core_daemon/locales/<locale>.json holds the translations.

    tr("模型未入库")
    tr("已删除 {n} 个资产", n=3)        # plural forms are chosen by n
    tr("打开", _="file")                # context for the same text with another meaning

The desktop app sends its language in the X-Studio-Locale header of every request;
LocaleMiddleware makes it the current language while the request runs. Work that
outlives the request (job threads) captures current_locale() and runs under
use_locale(...). Text for AI agents over MCP, prompts and log lines stay untranslated.
Rules: docs/I18N.md. Check: scripts/i18n_check.py.
"""

from __future__ import annotations

import contextvars
import json
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator

LOCALES = ("zh-CN", "zh-TW", "en", "ja", "ko", "de", "fr", "es", "pt-BR", "ru", "it", "tr", "pl")
SOURCE_LOCALE = "zh-CN"
CONTEXT_SEPARATOR = "|"
LOCALE_HEADER = b"x-studio-locale"
LOCALE_DIR = Path(__file__).with_name("locales")
CONTENT_DIR = Path(__file__).resolve().parents[1] / "src" / "locales" / "content"  # of the app, and the same place in the installed one

_current: contextvars.ContextVar[str] = contextvars.ContextVar("assetstudio_locale", default=SOURCE_LOCALE)
_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def normalize_locale(raw: str | None) -> str | None:
    """Maps a BCP 47 tag (or the old "zh"/"en"/"ja") onto a supported locale, or None."""
    if not raw:
        return None
    if raw in LOCALES:
        return raw
    tag = raw.strip().replace("_", "-").lower()
    if tag == "zh":
        return "zh-CN"
    if tag.startswith("zh"):
        return "zh-TW" if re.search(r"-(tw|hk|mo|hant)\b", tag) else "zh-CN"
    if tag.startswith("pt"):
        return "pt-BR"
    primary = tag.split("-")[0]
    return primary if primary in LOCALES else None


def current_locale() -> str:
    return _current.get()


@contextmanager
def use_locale(locale: str | None) -> Iterator[None]:
    token = _current.set(normalize_locale(locale) or SOURCE_LOCALE)
    try:
        yield
    finally:
        _current.reset(token)


@lru_cache(maxsize=None)
def _catalog(locale: str) -> dict:
    data = json.loads((LOCALE_DIR / f"{locale}.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Locale catalog {locale}.json must be a JSON object")
    return data


def _chain(locale: str) -> tuple[str, ...]:
    # A missing translation falls back to English, then to the Chinese source;
    # Traditional Chinese falls back straight to the source.
    if locale == SOURCE_LOCALE:
        return ()
    if locale in ("en", "zh-TW"):
        return (locale,)
    return (locale, "en")


def display_tags(i18n: dict | None, tags: list[str] | tuple[str, ...], locale: str | None = None) -> list[str]:
    """The text to show for an asset's tags in `locale` (default: the request's language).

    `tags` are the stable values (the asset's `meta.tags`, what filtering and searching compare); the display text is
    carried like the name and description, per language, in the asset's `i18n[locale].tags`: a list parallel to `tags`
    (same order, same length). Per tag the first language that has text wins: the interface language, then English;
    a Chinese interface falls back to the stable tag (Simplified) or Simplified Chinese (Traditional). A tag with no
    text a non-Chinese interface may show gives "" (Chinese is never shown there): callers leave it out."""
    locale = normalize_locale(locale) or current_locale()
    chain: list[str] = [] if locale == SOURCE_LOCALE else [locale]
    if locale not in ("zh-CN", "zh-TW") and "en" not in chain:
        chain.append("en")
    if locale == "zh-TW":
        chain.append(SOURCE_LOCALE)
    lists = [((i18n or {}).get(loc) or {}).get("tags") for loc in chain]
    out: list[str] = []
    for index, stable in enumerate(tags):
        text = ""
        for lst in lists:
            if isinstance(lst, list) and index < len(lst) and isinstance(lst[index], str) and lst[index].strip():
                text = lst[index].strip()
                break
        if not text and locale in ("zh-CN", "zh-TW"):
            text = stable
        out.append(text)
    return out


def plural_categories(locale: str) -> tuple[str, ...]:
    """The forms a plural entry needs, matching Intl.PluralRules (CLDR)."""
    if locale in ("zh-CN", "zh-TW", "ja", "ko"):
        return ("other",)
    if locale in ("ru", "pl"):
        return ("one", "few", "many", "other")
    if locale in ("fr", "es", "it", "pt-BR"):
        return ("one", "many", "other")
    return ("one", "other")


def plural_form(locale: str, n: float) -> str:
    """CLDR cardinal rules for the supported locales (no compact exponent forms)."""
    if locale in ("zh-CN", "zh-TW", "ja", "ko"):
        return "other"
    whole = float(n).is_integer()
    i = int(abs(n))
    if locale in ("ru", "pl"):
        if not whole:
            return "other"
        if locale == "pl" and i == 1:
            return "one"
        if locale == "ru" and i % 10 == 1 and i % 100 != 11:
            return "one"
        if 2 <= i % 10 <= 4 and not 12 <= i % 100 <= 14:
            return "few"
        return "many"
    if locale in ("fr", "es", "it", "pt-BR") and whole and i != 0 and i % 1_000_000 == 0:
        return "many"
    if locale in ("fr", "pt-BR"):
        return "one" if i in (0, 1) else "other"
    if locale in ("es", "tr"):
        return "one" if n == 1 else "other"
    return "one" if i == 1 and whole else "other"


def _interpolate(text: str, params: dict) -> str:
    def value(match: re.Match) -> str:
        name = match.group(1)
        return str(params[name]) if name in params else match.group(0)

    return _PLACEHOLDER.sub(value, text) if params else text


def tr(text: str, /, _: str | None = None, **params) -> str:
    """Translates source text into the current request's language. `text` must be a literal."""
    key = text + CONTEXT_SEPARATOR + _ if _ else text
    for locale in _chain(current_locale()):
        entry = _catalog(locale).get(key)
        if not entry:
            continue
        if isinstance(entry, str):
            return _interpolate(entry, params)
        n = params.get("n")
        form = plural_form(locale, n) if isinstance(n, (int, float)) else "other"
        chosen = entry.get(form) or entry.get("other")
        if chosen:
            return _interpolate(chosen, params)
    return _interpolate(text, params)


def retranslate(text: str) -> str:
    """A text `tr` made while the source language was current, such as a constant of a module, in the language of the
    request. Only texts without parameters."""
    for locale in _chain(current_locale()):
        entry = _catalog(locale).get(text)
        if isinstance(entry, str) and entry:
            return entry
    return text


def tc(text: str) -> str:
    """The display text of built-in content (docs/I18N.md, 15), for a message that names some. Everything else sends it as it is."""
    for locale in _chain(current_locale()):
        if text in (found := _content(locale)):
            return found[text]
    return text


@lru_cache(maxsize=None)
def _content(locale: str) -> dict[str, str]:
    return json.loads((CONTENT_DIR / f"{locale}.json").read_text(encoding="utf-8"))


class LocaleMiddleware:
    """ASGI middleware: the X-Studio-Locale header sets the language for the request."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        raw = next((v for k, v in scope.get("headers", []) if k == LOCALE_HEADER), b"")
        with use_locale(raw.decode("latin1")):
            await self.app(scope, receive, send)
