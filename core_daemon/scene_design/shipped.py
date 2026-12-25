"""The sets that ship with the app (presets/bundled/set). Each is the values of a `set`, for a person or a model to take and to change."""

from __future__ import annotations

import json
from typing import Any

from ..i18n import tr
from ..presets import store as preset_store
from ..store import Problem

FAMILY = "set"


def values(slug: str) -> dict[str, Any]:
    known = [entry["slug"] for entry in preset_store.bundled(FAMILY).values()]
    if slug not in known:
        raise Problem(404, tr("没有自带的布景 {name}；可用 {known}", name=slug, known=", ".join(known)), code="SCENE_SET")
    return json.loads(preset_store.open(f"{FAMILY}.{slug}"))


def own_fields(entry: dict[str, Any]) -> dict[str, Any]:
    """What only a set has in the list of finished assets (presets/library.py)."""
    return {"set": values(entry["slug"])}


def catalogue() -> dict[str, str]:
    """What a model has to know to choose one."""
    return {entry["slug"]: entry["i18n"]["en"]["description"] for entry in preset_store.bundled(FAMILY).values()}
