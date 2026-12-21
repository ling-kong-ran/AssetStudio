"""Small, restartable production records for the existing VFX graph."""
from __future__ import annotations

import json

from ...i18n import tr
from ...store import Problem
from .. import gates


def _record(name, values):
    target = gates.context().new_dir() / (name + ".json")
    target.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**values, "path": str(target)}


def intake(state):
    supplied = state.get("graph")
    source = {
        "prompt": state["prompt"], "existing": bool(supplied), "frameRate": 30,
        "references": len(state.get("references") or []), "engines": state.get("engines", []),
    }
    if supplied:
        source["design"] = supplied["design"]
    return {"brief": _record("brief", source)}


def cues(graph):
    d = graph["design"]
    rows = []
    active = [0] * d["frames"]
    emitters = [0] * d["frames"]
    for layer in graph["layers"]:
        if not layer["visible"]:
            continue
        m = layer.get("medium") or {}
        start, end = m.get("start",0), m.get("end",d["frames"])
        n = layer["nodes"][0]
        cap = max(n["params"].get("count",1), *(k["value"] for k in n.get("keys",{}).get("count",[])), 1)
        row = {
            "id":layer["id"], "name":layer["name"], "operator":m.get("mode",layer.get("motion")),
            "rig":m.get("rig"), "start":start, "stopExclusive":end, "count":cap,
            "bind": m.get("bind"), "heading":m.get("heading"), "origin":[m.get("x",0),m.get("z",0)],
            "reach":m.get("reach"), "height":m.get("height"), "width":m.get("width"),
            "params":dict(n["params"]), "front":m.get("front"),
            "locked":bool(layer.get("locked")),
        }
        rows.append(row)
        for i in range(max(0,start),min(end,d["frames"])):
            active[i] += 1
            emitters[i] += cap
    if not rows:
        raise Problem(422, tr("预演前需要至少一个可见图层"), code="VFX_NO_VISIBLE")
    return {"layers":rows, "frames":d["frames"], "loop":d["loop"], "event":d.get("event"),
            "radius":d["radius"], "maxActiveLayers":max(active), "maxActiveCount":max(emitters),
            "peakFrame":emitters.index(max(emitters)), "gapFrames":[f for f,n in enumerate(active) if not n]}


def budget(state):
    sheet = cues(state["graph"])
    sheet["intent"] = state.get("intent") or {}
    sheet["skill"] = state.get("plan", {}).get("skill")
    sheet["materials"] = state.get("plan", {}).get("materials")
    sheet["newAtlas"] = bool(should_block(state))
    gates.context().log(tr("预估最多同时激活 {n} 层 · 发射数量上限合计 {k}",
                           n=sheet["maxActiveLayers"], k=sheet["maxActiveCount"]))
    return {"schedule": _record("layers", sheet)}


def should_block(state):
    graph = state["graph"]
    # A supplied graph may have artist-authored curves that must never be replaced.
    return (state.get("plan",{}).get("planner") != "given"
            and not graph.get("materialAtlas") and not state.get("reviewRound")
            and state.get("mediaChannel") in {"codex_image","google_flow","image_channel"}
            and state.get("textureLayers") is None
            and any(l.get("medium") and l["visible"] for l in graph["layers"]))


def materials(state):
    """Resolve the actual dependency of each visible layer before the viewport may sample it."""
    from . import atlas as atlas_mod

    graph = state["graph"]
    atlas = graph.get("materialAtlas")
    source = (state.get("textures") or {}).get("atlas", {})
    layers = []
    for layer in graph["layers"]:
        if not layer["visible"]:
            continue
        if layer.get("medium") and not atlas:
            raise Problem(422, tr("空间图层缺少材质，请恢复贴图步骤"), code="VFX_MATERIAL_MISSING")
        texture = layer.get("texture") or {}
        layers.append({"id": layer["id"], "name":layer["name"], "locked":bool(layer.get("locked")),
                       "mode": (layer.get("medium") or {}).get("mode", layer.get("motion")),
                       "source":atlas["id"] if layer.get("medium") else texture.get("textureId")})
    if atlas and source.get("textureId") and str(source["textureId"]) != atlas["id"][:16]:
        raise Problem(422, tr("图层与材质版本不一致，请恢复贴图步骤"), code="VFX_MATERIAL_MISMATCH")
    slot_ids = None
    slot_consumers = None
    if atlas:
        slot_consumers = atlas_mod.slot_consumers(graph)
        if source.get("slotIds"):
            actual_slots = atlas_mod.slot_hashes_from_url(atlas["url"])
            if actual_slots != source["slotIds"]:
                raise Problem(422, tr("图层与材质版本不一致，请恢复贴图步骤"), code="VFX_MATERIAL_MISMATCH")
            slot_ids = actual_slots
    invalidated = list(state.get("invalidatedSlots") or [])
    info = {"layers": layers, "coverage":source.get("coverage"), "atlas":(atlas or {}).get("id"),
            "sectionMap":bool((atlas or {}).get("thickness")), "origin":source.get("source"),
            "slotIds": slot_ids, "slotConsumers": slot_consumers, "invalidatedSlots": invalidated}
    gates.context().log(tr("已核对 {n} 层材质依赖", n=len(layers)))
    return {"materialReport": _record("materials", info)}


def combine(state):
    """Commit the timeline actually consumed by geometry and rendering, including manual changes."""
    from . import atlas as atlas_mod

    graph = state["graph"]
    d = graph["design"]
    schedule = cues(graph)
    # Compare a local adjustment with the most recent committed composition,
    # including the timing that was already approved in the blockout.
    last = (state.get("history") or [{}])[-1]
    previous = state.get("composition") if last.get("node") == "confirm" and not last.get("redesign") else None
    old = (previous or state.get("schedule") or {}).get("layers", [])
    prior = {item["id"]:item for item in old}
    changes = [item["id"] for item in schedule["layers"] if prior.get(item["id"]) != item]
    invalidated = list(state.get("invalidatedSlots") or [])
    if invalidated and graph.get("materialAtlas"):
        consumers = atlas_mod.slot_consumers(graph)
        affected = {lid for slot in invalidated for lid in consumers.get(slot, [])}
        seen = set(changes)
        for item in schedule["layers"]:
            if item["id"] in affected and item["id"] not in seen:
                changes.append(item["id"])
                seen.add(item["id"])
    cue = d.get("event")
    if cue is not None and not d["loop"] and cue in schedule["gapFrames"]:
        gates.context().log(tr("命中帧没有可见图层，请核对触发时序"))
    result = {**schedule, "fps":30, "seed":d["seed"], "modifiedLayers":changes, "intent":state.get("intent") or {},
              "locks":d.get("locks", []), "atlas":(graph.get("materialAtlas") or {}).get("id"),
              "invalidatedSlots": invalidated}
    return {"composition":_record("composition", result), "invalidatedSlots": []}
