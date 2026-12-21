"""Local edits to a checkpoint. Never call a planner or a media provider here."""
from __future__ import annotations

import copy
from typing import Any

from ... import vfx_design, vfx_materials
from ...i18n import tr
from ...store import Problem


def controls(layer: dict, design: dict) -> dict:
    """Bind only parameters this renderer uses and this layer owns."""
    if layer.get("locked") or not layer.get("visible"):
        return {}
    node = layer["nodes"][0]
    params, keys = node["params"], node.get("keys") or {}
    m = layer.get("medium") or {}
    procedural = m.get("mode") in ("fault", "seal")
    gate = bool(m and not design.get("loop") and keys.get("opacity") ==
                vfx_materials.opacity_gate(m["start"], m["end"], params.get("opacity")))
    slots = {}
    for key, bounds in vfx_design.LIMITS.items():
        if procedural and key in ("count", "speed", "spin"):
            continue
        if key in params and (not keys.get(key) or (key == "opacity" and gate)):
            slots[key] = (params, bounds)
    if not m:
        return slots
    # An authored curve is never collapsed to a rectangular gate. Retiming is
    # only available on the generated envelope, with no dependent key tracks.
    if gate and not any(track for key, track in keys.items() if key != "opacity"):
        if "event" not in design.get("locks", []) or m["start"] != design.get("event"):
            slots["start"] = (m, (0, design["frames"] - 2))
        # With impact locked, start is hidden from the client. Expose the
        # actual earliest end so the editor can reject an invalid interval.
        earliest = 2 if "start" in slots else m["start"] + 2
        slots["end"] = (m, (earliest, design["frames"]))
    for key in ("heading", "reach", "width", "height"):
        if key not in m or (key == "heading" and m["mode"] in ("light", "spall")):
            continue
        slots[key] = (m, vfx_materials.BOUNDS[key])
    if m.get("front"):
        for key, bounds in vfx_materials.FRONT.items():
            slots[key] = (m["front"], bounds)
    return slots


def describe(layer, design):
    slots = controls(layer, design)
    return {
        "editableFields": {key: owner[key] for key, (owner, _) in slots.items()},
        "meta": {"locked": bool(layer.get("locked")),
                 "ranges": {key: list(bounds) for key, (_, bounds) in slots.items()}},
    }


def slot_status(graph: dict) -> dict[str, dict[str, Any]]:
    """Read-only per-slot lock & consumer metadata for materialAtlas graphs. Never calls media."""
    from . import atlas

    consumers = atlas.slot_consumers(graph)
    locked = {layer["id"] for layer in graph.get("layers") or [] if layer.get("visible") and layer.get("locked")}
    return {
        slot: {"locked": bool(locked.intersection(layer_ids)), "consumers": layer_ids}
        for slot, layer_ids in consumers.items()
    }


def _bad(layer_id: str, key: str) -> Problem:
    return Problem(422, tr("参数 {param} 不能这样调整", param=f"{layer_id}.{key}"), code="WORKFLOW_BAD_TUNING")


def apply(graph: dict, values: dict[str, Any]) -> dict:
    result = copy.deepcopy(graph)
    layers = {layer["id"]: layer for layer in result["layers"]}
    edits = values.get("layers") if isinstance(values, dict) else None
    if not isinstance(edits, dict) or not edits:
        raise _bad("layers", "")
    for layer_id, changes in edits.items():
        layer = layers.get(layer_id)
        if not layer or not isinstance(changes, dict) or not changes or layer.get("locked"):
            raise Problem(422, tr("不能调整这一层：{layer}", layer=layer_id), code="WORKFLOW_BAD_TUNING")
        slots = controls(layer, result["design"])
        for key, value in changes.items():
            if key not in slots or type(value) not in (int, float):
                raise _bad(layer_id, key)
            owner, (lo, hi) = slots[key]
            if not lo <= value <= hi or (key in ("count", "start", "end") and type(value) is not int):
                raise _bad(layer_id, key)
            owner[key] = value
        node = layer["nodes"][0]
        if node.get("keys", {}).get("opacity") and changes.keys() & {"opacity", "start", "end"}:
            m = layer["medium"]
            if m["end"] < m["start"] + 2:
                raise _bad(layer_id, "end")
            node["keys"]["opacity"] = vfx_materials.opacity_gate(m["start"], m["end"], node["params"]["opacity"])
    return result
