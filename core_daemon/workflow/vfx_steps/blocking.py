"""Playable motion layout before any art request. Changes are checkpointed before recapture."""
from __future__ import annotations

import copy
import math
from pathlib import Path

from PIL import ImageDraw

from ... import vfx_design, vfx_materials
from ...i18n import tr
from ...store import Problem
from .. import gates
from . import render

VIEWS = ("layout", "layoutTop")


def _sample_indices(length, event):
    shots = set(round(i*(length-1)/min(length-1, 30)) for i in range(min(length,31)))
    if event is not None:
        shots.update(t for t in range(event-2, event+3) if 0 <= t < length)
    return sorted(shots)


def _save(directory: Path, graph, color, *, software=False):
    ctx = gates.context()
    d = graph["design"]
    event = None if d.get("loop") else d.get("event")
    count = d["frames"]
    indices = _sample_indices(count, event)
    # Relative frame spacing must survive the higher sample rate near contact.
    stamps = [round(f * 1000 / 30) for f in [*indices,count]]
    durations = [b-a for a,b in zip(stamps, stamps[1:])]
    result = {}
    with render.stage(graph, color, ctx, software=software) as capture:
        for view in VIEWS:
            images = []
            for frame in indices:
                img, _ = capture(frame, view, 352)
                draw = ImageDraw.Draw(img)
                draw.rounded_rectangle((10,10,81,31), radius=5, fill=(23,25,31))
                draw.text((17,14), f"F{frame:03} / {count:03}", fill=(233,229,222))
                draw.rectangle((16,335,335,338), fill=(61,68,74))
                cursor = lambda value: 16+round(319*value/(count-1))
                draw.rectangle((16,335,cursor(frame),338), fill=(212,209,197))
                if event is not None:
                    x = cursor(event)
                    draw.rectangle((x-1,330,x+1,342), fill=(252,157,64))
                images.append(img)
            path = directory / ("motion.webp" if view=="layout" else "overhead.webp")
            images[0].save(path, "WEBP", save_all=True, append_images=images[1:], duration=durations,
                           loop=0, method=2, quality=89)
            result[view] = str(path)
    return {**result, "frames": indices, "event": event, "durationMs": stamps[-1]}


def capture(state):
    ctx = gates.context()
    out = ctx.new_dir()
    try:
        result = _save(out, state["graph"], state["color"])
    except Problem as exc:
        if exc.code != "VFX_RENDER" or not any(code in str(exc) for code in (
            "CONTEXT_LOST", " GL_", "Target crashed", "RENDER_TIMEOUT", "Error creating WebGL context"
        )):
            raise
        ctx.check_cancelled()
        result = _save(out, state["graph"], state["color"], software=True)
    ctx.log(tr("已生成游戏视角与俯视动态预演 · {n} 帧采样 · 还未请求贴图", n=len(result["frames"])))
    return {"blocking": result}


def editable(graph):
    d = graph["design"]
    controls = []
    frozen = d.get("locks", [])
    locked = any(l.get("locked") for l in graph["layers"])
    if (not locked and not d.get("loop") and "event" not in frozen and d.get("event")
            and all(l.get("medium") for l in graph["layers"])):
        controls.append({"id":"event", "type":"number", "label":tr("命中帧"), "value":d["event"],
                         "min":1, "max":d["frames"]-1, "step":1, "unit":tr("帧")})
    if not locked and "radius" not in frozen:
        controls.append({"id":"radius", "type":"number", "label":tr("作用半径"), "value":d["radius"],
                         "min":.1, "max":50, "step":.01, "unit":tr("米")})
    # The agent orders the reference layer first. Rotate all
    # layer origins and travel vectors together, preserving relative offsets.
    if not locked and all(l.get("medium") for l in graph["layers"]):
        hero = next((l["medium"] for l in graph["layers"] if l["visible"]), None)
        if hero:
            controls.append({"id":"heading", "type":"number", "label":tr("推进方向"), "value":hero["heading"],
                             "min":-360, "max":360, "step":.1, "unit":"°"})
    return controls


def review(state):
    graph = state["graph"]
    rows = []
    for layer in graph["layers"]:
        if layer.get("visible") and (m := layer.get("medium")):
            rows.append({"id":layer["id"], "label":layer["name"],
                         "meta":{"tag":tr("第 {start}–{end} 帧", start=m["start"], end=m["end"]-1)}})
    return {
        "kind":"form_confirm", "title":tr("动态预演"),
        "summary":tr("先看范围和节奏。修改数值后会重新预演，确认后再生成贴图。"),
        "items":rows, "assetId":None,
        "options":[{"action":"approve", "label":tr("确认预演"), "style":"primary"},
                   {"action":"abort", "label":tr("停止制作"), "style":"danger"}],
        "data":{"referenceUrl":state["blocking"]["layout"], "referenceFit":"contain",
                "alternateUrl":state["blocking"]["layoutTop"],
                "itemsLabel":tr("图层时序"), "fields":editable(graph)},
    }


def retime(graph, values):
    if not isinstance(values, dict):
        raise Problem(422, tr("预演参数无效"), code="VFX_TIMING")
    controls = {f["id"]:f for f in editable(graph)}
    changed = {}
    for k, value in values.items():
        if (k not in controls or type(value) not in (float,int) or not math.isfinite(value)
                or not controls[k]["min"] <= value <= controls[k]["max"]
                or (k == "event" and value != int(value))):
            raise Problem(422, tr("预演参数无效"), code="VFX_TIMING")
        if value != controls[k]["value"]:
            changed[k] = value
    if not changed:
        return graph
    result = copy.deepcopy(graph)
    d = result["design"]
    if "radius" in changed:
        d["radius"] = float(changed["radius"])
    if "heading" in changed:
        delta = changed["heading"] - controls["heading"]["value"]
        a = math.radians(delta)
        for layer in result["layers"]:
            m = layer["medium"]
            heading = m["heading"] + delta
            m["heading"] = round(math.fmod(heading, 360), 6) if abs(heading) > 360 else round(heading, 6)
            x, z = m["x"], m["z"]
            m["x"] = round(x*math.cos(a) - z*math.sin(a), 6)
            m["z"] = round(x*math.sin(a) + z*math.cos(a), 6)
            if max(abs(m["x"]), abs(m["z"])) > 1.2:
                # Keep both coordinates on the same ray in the permitted emitter box.
                scale = 1.2/max(abs(m["x"]), abs(m["z"]))
                m["x"], m["z"] = round(m["x"]*scale, 6), round(m["z"]*scale, 6)
    if "event" in changed:
        old, new, end = d["event"], int(changed["event"]), d["frames"]
        d["event"] = new

        def remap(t):
            if t <= old:
                return round(t*new/old)
            return new + round((t-old)*(end-new)/(end-old))

        for layer in result["layers"]:
            m = layer["medium"]
            a = max(0, min(end-2, remap(m["start"])))
            b = min(end, max(a+2, remap(m["end"])))
            m.update(start=a, end=b)
            for node in layer["nodes"]:
                tracks = node.get("keys") or {}
                for name, keys in tracks.items():
                    if not keys:
                        continue
                    if name == "opacity":
                        # Fresh material plans own a rectangular layer gate.
                        # The entry router excludes supplied animation curves.
                        gain = node["params"]["opacity"]
                        tracks[name] = vfx_materials.opacity_gate(a, b, gain)
                        continue
                    mapped = {remap(k["frame"]):k["value"] for k in keys}
                    tracks[name] = [{"frame":f, "value":v} for f,v in sorted(mapped.items())]
    return vfx_design.validate(result)


def apply(state, decision):
    source = state["graph"]
    values = decision.get("formValues", {})
    base = state.get("layoutBase") or source
    # Re-time from the first plan so moving a marker back restores the exact
    # original intervals. Do not accumulate frame rounding on every edit.
    previous = state.get("timingEdits") or {}
    if not isinstance(values, dict):
        raise Problem(422, tr("预演参数无效"), code="VFX_TIMING")
    target = retime(base, {**previous, **values})
    changed = source != target
    update = {"history":[{"node":"blockout", "decision":"revise" if changed else "approve"}]}
    if changed:
        update.update(graph=target, layoutBase=base, timingEdits={
            f["id"]:target_val for f in editable(base)
            if (target_val := {**previous, **values}.get(f["id"], f["value"])) != f["value"]
        })
    elif previous:
        graph = copy.deepcopy(source)
        d = graph["design"]
        d["locks"] = list(dict.fromkeys([*d.get("locks", []), *(k for k in previous if k in {"radius", "event"})]))
        update.update(graph=graph, layoutBase={}, timingEdits={})
    return update
