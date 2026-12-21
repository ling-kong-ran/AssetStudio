"""Version parsing, comparison and supported-range classification for the external editors (pure functions, no I/O)."""
from __future__ import annotations

import re
from typing import Any

# Release stage ranks: a pre-release of X.Y.Z sorts before the final X.Y.Z, a Unity "p" patch release after it.
_STAGE_RANK = {
    "dev": 0,
    "alpha": 1, "a": 1,
    "beta": 2, "b": 2,
    "rc": 3, "candidate": 3,
    "stable": 4, "final": 4, "f": 4,
    "patch": 5, "p": 5,
}
STAGE_FINAL = 4

VersionKey = tuple[int, int, int, int, int]

# Unity: 6000.3.27f1 / 2022.3.62f1 / 6000.7.0b11 (a trailing cN is Unity's own build counter and is ignored).
_UNITY_RE = re.compile(r"(?<![\d.])(\d{4})\.(\d+)\.(\d+)([abfp])(\d+)(?:c\d+)?(?![\w.])")
# Everything else: 5.2.2 / 4.8 / 4.7.2.stable.official.abc123 / 5.3.0 Release Candidate
_GENERIC_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")
_STAGE_WORD_RE = re.compile(r"(alpha|beta|candidate|rc|dev|stable)[\s._-]*(\d+)?", re.IGNORECASE)


def parse_version(text: Any, kind: str | None = None) -> VersionKey | None:
    """Return a comparable (major, minor, patch, stage, stage_n) tuple, or None when text has no version."""
    if not isinstance(text, str) or not text.strip():
        return None
    raw = text.strip()
    m = _UNITY_RE.search(raw)
    if m and (kind in (None, "unity")):
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), _STAGE_RANK[m.group(4)], int(m.group(5)))
    g = _GENERIC_RE.search(raw)  # also covers partial specs such as "6000.3" or "2022.3"
    if not g:
        return None
    major, minor, patch = int(g.group(1)), int(g.group(2)), int(g.group(3) or 0)
    tail = raw[g.end():]
    stage, stage_n = STAGE_FINAL, 0
    sw = _STAGE_WORD_RE.search(tail[:48])
    if sw:
        stage = _STAGE_RANK[sw.group(1).lower()]
        stage_n = int(sw.group(2) or 0)
    return (major, minor, patch, stage, stage_n)


def normalize_version(text: Any, kind: str | None = None) -> str | None:
    """Canonical short text: '5.2.2', '4.8', '6000.3.27f1', or '4.8-beta1' for pre-releases."""
    key = parse_version(text, kind)
    if key is None:
        return None
    raw = str(text).strip()
    um = _UNITY_RE.search(raw) if kind in (None, "unity") else None
    if um:
        return f"{um.group(1)}.{um.group(2)}.{um.group(3)}{um.group(4)}{um.group(5)}"
    g = _GENERIC_RE.search(raw)
    assert g is not None
    base = f"{g.group(1)}.{g.group(2)}" + (f".{g.group(3)}" if g.group(3) is not None else "")
    if key[3] < STAGE_FINAL:
        name = next(n for n in ("dev", "alpha", "beta", "rc") if _STAGE_RANK[n] == key[3])
        base += f"-{name}{key[4] or ''}"
    return base


def compare_versions(a: Any, b: Any, kind: str | None = None) -> int | None:
    """-1 / 0 / 1, or None if either side cannot be parsed."""
    ka, kb = parse_version(a, kind), parse_version(b, kind)
    if ka is None or kb is None:
        return None
    return (ka > kb) - (ka < kb)


def series_of(text: Any, kind: str | None = None) -> tuple[int, int] | None:
    key = parse_version(text, kind)
    return (key[0], key[1]) if key else None


def is_prerelease(text: Any, kind: str | None = None) -> bool:
    key = parse_version(text, kind)
    return bool(key and key[3] < STAGE_FINAL)


def pick_newest(versions: list[str], kind: str | None = None, *, series: tuple[int, int] | None = None) -> str | None:
    """Highest stable version in the list, optionally limited to one major.minor series."""
    best: tuple[VersionKey, str] | None = None
    for v in versions:
        key = parse_version(v, kind)
        if key is None or key[3] < STAGE_FINAL:
            continue
        if series is not None and (key[0], key[1]) != series:
            continue
        if best is None or key > best[0]:
            best = (key, v)
    return best[1] if best else None


def support_summary(support: dict[str, Any] | None, installed: Any, kind: str | None = None) -> dict[str, Any]:
    """Classify an installed version against the product's own minimum / tested series.

    state: below_minimum | older_than_tested | tested | newer_than_tested | unknown
    """
    support = support or {}
    out: dict[str, Any] = {
        "min": support.get("min"),
        "tested": support.get("tested"),
        "note": support.get("note"),
        "state": "unknown",
    }
    inst = parse_version(installed, kind)
    if inst is None:
        return out
    inst_series = (inst[0], inst[1])
    min_key = parse_version(support.get("min"), kind) if support.get("min") else None
    tested = parse_version(support.get("tested"), kind) if support.get("tested") else None
    if min_key is not None and inst[:2] < min_key[:2]:
        out["state"] = "below_minimum"
    elif tested is not None and inst_series < (tested[0], tested[1]):
        out["state"] = "older_than_tested"
    elif tested is not None and inst_series > (tested[0], tested[1]):
        out["state"] = "newer_than_tested"
    elif tested is not None:
        out["state"] = "tested"
    return out
