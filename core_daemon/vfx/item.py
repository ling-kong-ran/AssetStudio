"""One effect outside a scene: the fields a saved, packaged or published effect carries, and what its design says."""

from __future__ import annotations

import copy
from typing import Any

from .. import planner, scenes
from ..i18n import tr
from ..store import Problem
from .api import checked
from .schema import HEX, phase_of

SOURCE = ("name", "category", "color", "tags", "description", "graph")
# Where it came from, which decides whether it may leave the app.
ORIGIN = ("id", "assetId", "originPreset", "previewOnly", "previewWatermarked", "vfxProtected")


def source(raw: Any, where: str = "") -> dict[str, Any]:
    """The portable fields of an effect, each checked. Nothing is filled in: what is missing is named."""
    at = where + "." if where else ""
    if not isinstance(raw, dict):
        raise Problem(422, tr("{where} 需要是对象。", where=where or tr("特效")), code="VFX_FORMAT")
    scenes.check_fields(raw, {*SOURCE, *ORIGIN}, where or tr("特效"))
    name, category, color = raw.get("name"), raw.get("category"), raw.get("color")
    if not isinstance(name, str) or not name.strip():
        raise Problem(422, tr("{where} 缺少 {field}。", where=where or tr("特效"), field="name"), code="VFX_FORMAT")
    if category not in planner.VFX_PRIMARY_CATEGORIES:
        raise Problem(422, tr("不支持的特效类别 {value}，可用 {names}", value=category, names="、".join(planner.VFX_PRIMARY_CATEGORIES)), code="VFX_FORMAT")
    if not isinstance(color, str) or not HEX.fullmatch(color):
        raise Problem(422, tr("{where} 需要六位 RGB（#RRGGBB）", where=at + "color"), code="VFX_FORMAT")
    if raw.get("previewOnly") or raw.get("previewWatermarked"):
        raise Problem(402, tr("请先解锁正式特效"), code="NOT_ENTITLED")
    out = {"name": planner.sanitize_name(name, "VFX", max_len=60), "category": category, "color": color, "graph": checked(raw.get("graph"))}
    tags, description = raw.get("tags"), raw.get("description")
    if tags is not None:
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            raise Problem(422, tr("{where} 需要是列表。", where=at + "tags"), code="VFX_FORMAT")
        out["tags"] = list(tags)
    if description is not None:
        if not isinstance(description, str):
            raise Problem(422, tr("{where} 需要文字。", where=at + "description"), code="VFX_FORMAT")
        out["description"] = description.strip()[:300]
    return copy.deepcopy(out)


def gases(graph: dict[str, Any]) -> list[str]:
    """The gas recordings a design plays."""
    return sorted({layer["field"]["name"] for layer in graph["layers"]
                   if layer["kind"] == "volume" and layer["field"]["type"] == "recorded" and layer.get("visible", True)})


def points(graph: dict[str, Any]) -> list[str]:
    """The outside places a game has to provide before the effect can play."""
    return sorted({name for layer in graph["layers"] if layer.get("visible", True) for name in layer.get("heldBy") or ()})


def facts(graph: dict[str, Any]) -> dict[str, Any]:
    """What a catalogue says about a design without opening it."""
    design = graph["design"]
    return {"color": design["color"], "phases": [{k: p[k] for k in ("id", "frames", "loop")} for p in design["phases"]],
            "markers": sorted(design["markers"]), "points": points(graph), "volumes": gases(graph)}


def marker_frame(design: dict[str, Any], name: str) -> int:
    """Frames from the start of the preview to a named moment."""
    if name not in design["markers"]:
        raise Problem(422, tr("特效没有触发点 {name}，可用 {names}", name=name, names="、".join(design["markers"]) or tr("无")), code="VFX_MARKER")
    marker = design["markers"][name]
    before = design["phases"][:design["phases"].index(phase_of(design, marker["phase"]))]
    return sum(p["frames"] * p["repeats"] for p in before) + marker["frame"]
