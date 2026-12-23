"""The checks an asset has to pass before it is published to the cloud, in one place: the seed script
(scripts/seed_cloud_assets.py) and the operator console's upload (cloud_assets.py) both call these, so one door cannot
let through what the other refuses. Every function raises ValueError with a message that names what is wrong; the callers
add where (a file path, an upload).

Tags: `meta.tags` are the stable values (filtering and searching compare them); the text a person reads is carried like
the name and description, per language, in `i18n[locale].tags`, a list parallel to `meta.tags` (docs/PRESET_DELIVERY.md).
"""
from __future__ import annotations

import re
from typing import Any

from .. import vfx_library

_HAN = re.compile(r"[㐀-鿿]")


def check_tags(meta: dict[str, Any], i18n: dict[str, dict[str, Any]]) -> None:
    """Simplified Chinese (the stable values) and English tag text are required, like the name; any other language that
    gives tags gives all of them (same order and length as `meta.tags`); English text has no Chinese characters."""
    tags = meta.get("tags")
    if not tags:
        return
    if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
        raise ValueError("meta.tags must be a list of non-empty texts")
    for locale in ("zh-CN", "en"):
        if (i18n.get(locale) or {}).get("tags") is None:
            raise ValueError(f"i18n[{locale!r}] needs tags (the display text of meta.tags, same order)")
    for locale, row in i18n.items():
        shown = (row or {}).get("tags")
        if shown is None:
            continue
        if not isinstance(shown, list) or len(shown) != len(tags) or not all(isinstance(t, str) and t.strip() for t in shown):
            raise ValueError(f"i18n[{locale!r}].tags must have {len(tags)} non-empty texts, one for each of meta.tags")
    if i18n["zh-CN"]["tags"] != tags:
        raise ValueError("i18n['zh-CN'].tags must equal meta.tags")
    for text in i18n["en"]["tags"]:
        if _HAN.search(text):
            raise ValueError(f"i18n['en'].tags must be English, found {text!r}")


def check_listed(family: str, meta: dict[str, Any]) -> None:
    """A model or a motion says everything that its row in the app's list needs: without it the app leaves the asset out."""
    from . import library

    if missing := [name for name in library.FAMILIES[family].load().META_KEYS if meta.get(name) is None]:
        raise ValueError(f"{family} meta needs {', '.join(missing)}")


def check_vfx_design(payload: bytes) -> dict[str, Any]:
    """A vfx payload is a design (JSON, or a zip with design.json and its pictures): it follows the format and
    compiles. Returns the design."""
    graph = vfx_library.parse_payload(payload)
    vfx_library.check_design(graph)
    return graph


def check_vfx_asset(payload: bytes, meta: dict[str, Any], i18n: dict[str, dict[str, Any]], *,
                    thumbnail: bool | None = None) -> None:
    """A finished effect, as it is published: the design, `meta` (exactly the keys of vfx_library.META_KEYS; the facts
    derived from the design must match; category and tags in range), Simplified Chinese and English name,
    description and tag text, and a thumbnail (`thumbnail=None` leaves the thumbnail unchecked: a draft that has not got
    one yet)."""
    from ..vfx.item import facts as facts_of

    graph = check_vfx_design(payload)
    facts = facts_of(graph)
    if "drop" in meta:
        vfx_library.check_drop(meta["drop"])
    fixed = {k: v for k, v in meta.items() if k != "drop"}
    if set(fixed) != set(vfx_library.META_KEYS):
        raise ValueError(f"vfx meta needs exactly {list(vfx_library.META_KEYS)} (and optionally drop) "
                         f"(missing {sorted(set(vfx_library.META_KEYS) - set(fixed))}, unexpected {sorted(set(fixed) - set(vfx_library.META_KEYS))})")
    for key, value in facts.items():
        if fixed[key] != value:
            raise ValueError(f"meta.{key} is {meta[key]!r} but the design says {value!r}")
    if meta["category"] not in vfx_library.CATEGORIES:
        raise ValueError(f"category must be one of {list(vfx_library.CATEGORIES)}")
    tags = meta["tags"]
    if not isinstance(tags, list) or len(tags) > 8 or not all(isinstance(t, str) and 0 < len(t) <= 20 for t in tags):
        raise ValueError("tags must be a list of up to 8 short texts")
    for locale in ("zh-CN", "en"):
        if not (i18n.get(locale) or {}).get("name") or not i18n[locale].get("description"):
            raise ValueError(f"i18n[{locale!r}] needs a name and a description")
    check_tags(meta, i18n)
    if thumbnail is False:
        raise ValueError("a vfx preset needs thumb.png")


def check_workflow_pack(payload: bytes, meta: dict | None) -> dict:
    """A paid workflow (core_daemon/workflow/packs.py): its format, that its steps exist here and can run in that order,
    and that the catalogue entry's `meta` says the same as the payload. `meta` None: a draft without it yet. Returns
    the checked payload."""
    from ..store import Problem
    from ..workflow import packs, registry

    registry.load_builtin()
    try:
        doc = packs.parse(payload)
    except Problem as exc:
        raise ValueError(str(exc)) from None
    wanted = packs.meta_of(doc)
    if meta is not None and {key: meta.get(key) for key in wanted} != wanted:
        raise ValueError(f"meta must hold {wanted}")
    return doc
