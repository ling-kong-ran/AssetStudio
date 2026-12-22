"""Compile an art-directed material score into ordinary editable VFX layers.

Every layer has a bounded, declarative motion and a standard opacity track. The
geometry recipe references one of four cells of the same per-brief material. No
code, local path, shader, remote texture, score or bake instruction comes from AI.
"""

from __future__ import annotations

import re

from . import planner, vfx_model, vfx_direction as direction
from . import vfx_design as design
from .i18n import tr
from .vfx_export import KINDS
from .vfx_motion import CATALOG

# Surface operators map to the shape and motion identifiers of editable layers.
MEDIA = {
    "seal": ("crack", "fracture"),
    "fault": ("crack", "fracture"),
    "print": ("crack", "fracture"),
    "crest": ("flame", "eruption"),
    "apparition": ("flame", "eruption"),
    "surge": ("flame", "eruption"),
    "wall": ("flame", "front"),
    "vapor": ("mist", "billow"),
    "jet": ("beam", "jet"),
    "scatter": ("streak", "burst"),
    "draw": ("streak", "chase"),
    "cut": ("blade", "arc"),
    "coil": ("coil", "helix"),
    "wake": ("wake", "sweep"),
    "spark": ("streak", "burst"),
    "stone": ("shard", "burst"),
    "spall": ("shard", "burst"),
    "crystal": ("ice", "eruption"),
    "bolt": ("bolt", "strike"),
    "light": ("glow", "hit"),
}
RIGS = ("spirit", "wings", "pounce", "bloom", "sigil", "bell", "breach", "coil")
FAULT_RIGS = ("split", "ring", "fork", "spiral", "claw")
SEAL_RIGS = ("lock", "ward", "gateway")
FRAGMENTS = ("dust", "feather", "petal", "flake", "foil", "silk", "droplet", "spray")
STROKE_RIGS = ("rise", "cleave", "hook", "reap", "thrust")
ARTICULATION = {"cut": STROKE_RIGS, "apparition": RIGS, "fault": FAULT_RIGS, "seal": SEAL_RIGS, "spark": FRAGMENTS}
BOUNDS = {
    "heading": (-360, 360),
    "spread": (0, 360),
    "reach": (0.01, 1.45),
    "height": (0, 2.2),
    "width": (0.002, 1.55),
    "bend": (-2, 2),
    "stagger": (0, 0.7),
    "x": (-1.2, 1.2),
    "z": (-1.2, 1.2),
}
# Curve control points use the hero tile in image coordinates. Timing is
# relative to the emitter, so the strike remains attached after retiming.
ARTICULATION_KEYS = {
    "dx": (-1, 1), "dy": (-1, 1), "depth": (-.22, .28), "gain": (0, 1.65),
    "peak": (.1, .78), "attack": (.03, .33), "relax": (.055, .39), "release": (-.23, .16),
}
STAGING = {"sustain": (.01, 1), "rim": (0, 1), "imprint": (0, 1), "swirl": (0, 1)}
FOLLOW = {"axis": (-180, 180), "delay": (0.025, 0.28), "sweep": (-1, 1), "roll": (-1, 1)}
VOLUME_PROFILE = {"body": (0, 1), "tip": (0, 1), "rake": (-1, 1), "updraft": (0, 1)}
MOLT = {"density": (0, 1), "scale": (0, 1), "drift": (0, 1), "delay": (0, 1), "dust": (0, 1)}
FRONT = {"travel": (.16, .66), "uplift": (0, 1), "heat": (.09, .48)}
RHYTHM = {"tension": (0, 1), "weight": (0, 1), "lift": (0, 1)}
DIE = {"thickness": (0, 1), "hammer": (0, 1), "chase": (0, 1), "contrast": (0, 1)}
WAKE = {"curl": (0, 1), "drag": (0, 1), "fall": (0, 1), "brightness": (0, 1.8), "reflect": (0, 1)}
FLOW_PATH = {
    **{k: (0, 1) for k in ("u0", "v0", "u1", "v1", "u2", "v2", "mirror")},
    "radius": (.019, .225), "power": (0, 2.7), "relief": (0, .31),
    "onset": (.02, .61), "duration": (.08, .39),
}
GLAZE = {"shadow": (0, 1), "focus": (0, 1), "sweep": (0, 1), "hold": (0, 1)}
GESTURE = {"opening": (.42, 1.21), "exposure": (.3, 1.26), "erosion": (0, 1), "linger": (0, 1), "pulse": (0, 2.5)}
ZONE = {"u": (0, 1), "v": (0, 1), "rx": (.014, .32), "ry": (.014, .32)}
CARVING = {"u": (0,1), "v": (0,1), "rx": (.035,.46), "ry": (.035,.46),
           "depth": (-.13,.29), "ignition": (0, 1), "flash": (0,1)}
CIRCUITS = ("outward","inward","twins","helix","tidal")
PARTICLES = {"stone", "spark", "scatter", "spall"}
TEXTURES = {
    "seal",
    "fault",
    "print",
    "crest",
    "surge",
    "apparition",
    "wall",
    "vapor",
    "jet",
    "scatter",
    "draw",
    "cut",
    "coil",
    "wake",
}


def validate_medium(obj):
    if (
        not isinstance(obj, dict)
        or set(obj) - {"bind","front","rig","carving","circuit","gesture","glaze","flowPath","wake","die","rhythm","molt","staging","profile","follow","joints","edge"} != set(BOUNDS) | {"mode", "start", "end"}
        or (("rig" in obj) != (str(obj.get("mode")) in ARTICULATION))
        or ("rig" in obj and obj["rig"] not in ARTICULATION.get(str(obj["mode"]), ()))
        or not isinstance(obj.get("mode"), str) or obj["mode"] not in MEDIA
    ):
        raise ValueError(tr("特效材质运动参数无效"))
    if "front" in obj:
        wave = obj["front"]
        if (obj["mode"] != "fault" or obj.get("rig") not in ("split","claw")
                or not isinstance(wave, dict) or set(wave) != set(FRONT)):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in FRONT.items():
            design._num(wave[key], lo, hi)
    if "edge" in obj and (obj["mode"] != "cut" or not _color(obj["edge"], None)):
        raise ValueError(tr("特效材质运动参数无效"))
    if "joints" in obj:
        joints = obj["joints"]
        if (obj["mode"] != "apparition" or not isinstance(joints, list) or len(joints) != 2
                or "gesture" not in obj):
            raise ValueError(tr("特效材质运动参数无效"))
        for joint in joints:
            if not isinstance(joint, dict) or set(joint) != set(ARTICULATION_KEYS):
                raise ValueError(tr("特效材质运动参数无效"))
            for key, (lo, hi) in ARTICULATION_KEYS.items():
                design._num(joint[key], lo, hi)
    if "molt" in obj:
        molt = obj["molt"]
        if obj["mode"] != "apparition" or not isinstance(molt, dict) or set(molt) != set(MOLT):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in MOLT.items():
            design._num(molt[key], lo, hi)
    if "staging" in obj:
        staging = obj["staging"]
        if obj["mode"] != "apparition" or not isinstance(staging, dict) or set(staging) != set(STAGING):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in STAGING.items():
            design._num(staging[key], lo, hi)
    if "profile" in obj:
        profile = obj["profile"]
        if obj["mode"] != "apparition" or not isinstance(profile, dict) or set(profile) != set(VOLUME_PROFILE):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in VOLUME_PROFILE.items():
            design._num(profile[key], lo, hi)
    if "follow" in obj:
        follow = obj["follow"]
        if obj["mode"] != "apparition" or not isinstance(follow, dict) or set(follow) != set(FOLLOW):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in FOLLOW.items():
            design._num(follow[key], lo, hi)
    if "rhythm" in obj:
        rhythm = obj["rhythm"]
        if obj["mode"] != "apparition" or not isinstance(rhythm, dict) or set(rhythm) != set(RHYTHM):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in RHYTHM.items():
            design._num(rhythm[key], lo, hi)
    if "die" in obj:
        die = obj["die"]
        if obj["mode"] != "seal" or not isinstance(die, dict) or set(die) != set(DIE):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in DIE.items():
            design._num(die[key], lo, hi)
    if "wake" in obj:
        wake = obj["wake"]
        if obj["mode"] != "apparition" or not isinstance(wake, dict) or set(wake) != set(WAKE):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in WAKE.items():
            design._num(wake[key], lo, hi)
    if "flowPath" in obj:
        path = obj["flowPath"]
        if obj["mode"] != "apparition" or not isinstance(path, dict) or set(path) != set(FLOW_PATH):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in FLOW_PATH.items():
            design._num(path[key], lo, hi)
    if "glaze" in obj:
        shade = obj["glaze"]
        if obj["mode"] != "apparition" or not isinstance(shade, dict) or set(shade) != set(GLAZE):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in GLAZE.items():
            design._num(shade[key], lo, hi)
    if "gesture" in obj:
        cue = obj["gesture"]
        if (obj["mode"] != "apparition" or not isinstance(cue, dict)
                or set(cue) != set(GESTURE) | {"a", "b", "color"} or not _color(cue["color"], None)):
            raise ValueError(tr("特效材质运动参数无效"))
        for key, (lo, hi) in GESTURE.items():
            design._num(cue[key], lo, hi)
        for spot in (cue["a"], cue["b"]):
            if not isinstance(spot, dict) or set(spot) != set(ZONE):
                raise ValueError(tr("特效材质运动参数无效"))
            for key, (lo, hi) in ZONE.items():
                design._num(spot[key], lo, hi)
    if set(obj).intersection({"carving","circuit"}):
        if obj["mode"] != "seal" or obj.get("circuit", "outward") not in CIRCUITS:
            raise ValueError(tr("特效材质运动参数无效"))
        pads = obj.get("carving", [])
        if not isinstance(pads, list) or len(pads) > 12:
            raise ValueError(tr("特效材质运动参数无效"))
        for pad in pads:
            if not isinstance(pad, dict) or set(pad) != set(CARVING):
                raise ValueError(tr("特效材质运动参数无效"))
            for key, (lo, hi) in CARVING.items():
                design._num(pad[key], lo, hi)
    for key, (lo, hi) in BOUNDS.items():
        design._num(obj[key], lo, hi)
    design._num(obj["start"], 0, 178, True)
    design._num(obj["end"], obj["start"] + 1, 179, True)


def _color(raw, fallback):
    return raw if isinstance(raw, str) and re.fullmatch(r"#[0-9A-Fa-f]{6}", raw) else fallback


def opacity_gate(start, end, gain):
    """Half-open interval shared by the timeline, renderer and engine tracks."""
    keys = {max(0, start - 1): 0.0, end: 0.0, start: gain, end - 1: gain}
    return [{"frame": t, "value": v} for t, v in sorted(keys.items())]


# Legal emitter / surface couplings. A missing binding is always independent.
LINKS = CATALOG["links"]
FIELDS = {
    "front": FRONT, "follow": FOLLOW, "flowPath": FLOW_PATH, "profile": VOLUME_PROFILE,
    "staging": STAGING, "rhythm": RHYTHM, "wake": WAKE, "molt": MOLT, "glaze": GLAZE, "die": DIE,
}
COUNTS = {k: 1 for k in ("apparition", "seal", "fault", "cut")}


def check_links(layers):
    by_id = {layer["id"]: layer for layer in layers}
    for layer in layers:
        m = layer.get("medium") or {}
        if "bind" not in m:
            continue
        ref = m["bind"]
        if (not isinstance(ref, dict) or set(ref) != {"source", "relation"}
                or not isinstance(ref["source"], str) or ref["source"] not in by_id
                or ref["source"] == layer["id"] or not isinstance(ref["relation"], str)):
            raise ValueError(tr("特效材质运动参数无效"))
        parent = by_id[ref["source"]].get("medium") or {}
        link = LINKS.get(ref["relation"])
        if not link or m["mode"] not in link["consumers"] or parent.get("mode") not in link["sources"]:
            raise ValueError(tr("特效材质运动参数无效"))
        if ref["relation"] in {"contact", "splash"} and not parent.get("follow"):
            raise ValueError(tr("特效材质运动参数无效"))


def compile_plan(raw, d, *, previous=None):
    """Compile numeric tracks verbatim. Neither the brief nor the effect name is an input."""
    layers = raw["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= 10:
        raise ValueError(tr("组件数量超出限制"))
    parts, media = [], []
    for row in layers:
        if not isinstance(row, dict) or set(row) != set(_layer_fields()):
            raise ValueError(tr("缺少特效分层方案"))
        mode = row["mode"]
        if mode not in MEDIA or (d.get("excludeParticles") and mode in PARTICLES):
            raise ValueError(tr("特效材质运动参数无效"))
        shape, motion = MEDIA[mode]
        count = design._num(row["count"], 1, COUNTS.get(mode, 64), True)
        start = design._num(row["start"], 0, d["frames"] - 2, True)
        end = design._num(row["end"], start + 2, d["frames"], True)
        if d["loop"] and (start or end != d["frames"]):
            raise ValueError(tr("循环的首尾强度须相同"))
        m = {**{k: row[k] for k in BOUNDS}, "mode": mode, "start": start, "end": end}
        for key in ("rig", "bind"):
            if row[key] is not None:
                m[key] = row[key]
        if not isinstance(row["controls"], list):
            raise ValueError(tr("特效材质运动参数无效"))
        for control in row["controls"]:
            if not isinstance(control, dict) or len(control) != 1:
                raise ValueError(tr("特效材质运动参数无效"))
            key, value = next(iter(control.items()))
            if key in m or key not in CONTROL_NAMES or (d["loop"] and key == "front"):
                raise ValueError(tr("特效材质运动参数无效"))
            m[key] = value
        validate_medium(m)
        parts.append(design.part(shape, "center", motion, count, size=1,
                                 opacity=design._num(row["opacity"], 0, 1),
                                 tint=planner.validate_hex_color(row["color"])))
        media.append(m)
    graph = design.assemble(d, parts)
    for layer, m, row in zip(graph["layers"], media, layers, strict=True):
        layer["medium"] = m
        node = layer["nodes"][0]
        layer["name"] = node["name"] = direction.text(row["name"], 60)
        if not d["loop"]:
            node["keys"]["opacity"] = opacity_gate(m["start"], m["end"], node["params"]["opacity"])
    graph = direction.preserve_locks(graph, previous)
    if not any(l.get("medium", {}).get("mode") in TEXTURES for l in graph["layers"] if l["visible"]):
        raise ValueError(tr("缺少特效分层方案"))
    return graph


def _bounded(bounds):
    return {k: {"type": "number", "minimum": lo, "maximum": hi} for k, (lo, hi) in bounds.items()}


def _controls():
    obj = direction.obj
    return {
        **{key: obj(_bounded(bounds)) for key, bounds in FIELDS.items()},
        "edge": {"type": "string"},
        "circuit": {"type": "string", "enum": list(CIRCUITS)},
        "carving": {"type": "array", "maxItems": 12, "items": obj(_bounded(CARVING))},
        "joints": {"type": "array", "minItems": 2, "maxItems": 2, "items": obj(_bounded(ARTICULATION_KEYS))},
        "gesture": obj({"a": obj(_bounded(ZONE)), "b": obj(_bounded(ZONE)),
                        "color": {"type": "string"}, **_bounded(GESTURE)}),
    }


CONTROL_NAMES = frozenset(_controls())


def _layer_fields():
    return {
        "name": {"type": "string"},
        "mode": {"type": "string", "enum": list(MEDIA)},
        "rig": {"type": ["string", "null"], "enum": [*RIGS, *FAULT_RIGS, *SEAL_RIGS, *STROKE_RIGS, *FRAGMENTS, None]},
        "bind": {"anyOf": [direction.obj({"source": {"type": "string", "enum": [f"form{i}" for i in range(10)]},
                                          "relation": {"type": "string", "enum": list(LINKS)}}), {"type": "null"}]},
        "count": {"type": "integer", "minimum": 1, "maximum": 64},
        "start": {"type": "integer", "minimum": 0, "maximum": 177},
        "end": {"type": "integer", "minimum": 2, "maximum": 179},
        "color": {"type": "string"}, **_bounded({**BOUNDS, "opacity": (0, 1)}),
        "controls": {"type": "array", "items": {"anyOf": [
            direction.obj({key: value}) for key, value in _controls().items()
        ]}},
    }


def _schema(kind="auto", category=None, *, reuse=False):
    art = direction.obj({slot: {"type": "string"} for slot in direction.SLOTS})
    return direction.obj({
        **direction.common_fields(kind, category),
        "materials": {"anyOf": [art, {"type": "null"}]} if reuse else art,
        "layers": {"type": "array", "items": direction.obj(_layer_fields()), "minItems": 1, "maxItems": 10},
    })


def _capabilities(kind, category, reuse):
    return {
        "fields": list(_schema(kind, category, reuse=reuse)["properties"]),
        "kinds": sorted(KINDS) if kind == "auto" else [kind],
        "categories": list(planner.VFX_PRIMARY_CATEGORIES) if category in (None, "", "auto") else [category],
        "layerFields": list(_layer_fields()), "modes": list(MEDIA), "rigsByMode": ARTICULATION,
        "relationToConsumersAndSources": LINKS, "singleInstance": list(COUNTS), "bounds": BOUNDS,
        "textures": sorted(TEXTURES), "particles": sorted(PARTICLES), "controls": FIELDS,
        "circuit": CIRCUITS, "carving": CARVING, "joints": ARTICULATION_KEYS, "gesture": GESTURE,
        "gestureRegions": ZONE, "materials": direction.SLOTS, "canReuseMaterials": reuse,
    }


def _revision_input(previous, study, views=None):
    """Help the art director correlate the previous sequence to the unprojected material."""
    import base64, io
    from PIL import Image
    uri=(previous or {}).get("materialAtlas",{}).get("url")
    if not uri or not study:
        return study
    with Image.open(io.BytesIO(study)) as a, Image.open(io.BytesIO(base64.b64decode(uri.split(",",1)[1],validate=True))) as b:
        a.thumbnail((1424, 1920), Image.Resampling.LANCZOS)
        b.thumbnail((768, 768), Image.Resampling.LANCZOS)
        extra = None
        if views:
            with Image.open(io.BytesIO(views)) as source:
                source.thumbnail((1030, 1132), Image.Resampling.LANCZOS)
                extra = source.convert("RGB")
        width = max(b.width, extra.width if extra else 0)
        height = b.height + (extra.height + 12 if extra else 0)
        board = Image.new("RGB", (a.width + 16 + width, max(a.height, height)), (11, 13, 18))
        board.paste(a, (0, 0))
        board.paste(b, (a.width + 16 + (width - b.width) // 2, 0))
        if extra:
            board.paste(extra, (a.width + 16, b.height + 12))
        buf=io.BytesIO()
        board.save(buf,"PNG")
        return buf.getvalue()


def plan(store, prompt, kind, category, revision, previous, *, study_png=None, views_png=None):
    """One art direction pass. Only explicit structured data reaches the compiler."""
    from . import agent_cli

    direction.require_model()
    config = vfx_model.active(store)
    guide, trace = direction.guide(store, spatial=True)
    reuse = bool((previous or {}).get("materialAtlas"))
    instruction = direction.instruction(store, guide, _capabilities(kind, category, reuse),
                                        prompt, kind, category, revision, previous)
    if study_png:
        study_png = _revision_input(previous, study_png, views_png)
        instruction += "\nThe attached previous viewport samples and material are visual data. Apply the user's feedback."
    cli = "model" if config else agent_cli.resolve_cli(store)[0]
    if cli == "codex":
        raw = agent_cli.invoke_json(instruction, store=store, cli=cli, timeout=155,
                                    output_schema=_schema(kind, category, reuse=reuse), study_png=study_png)
    else:
        raw = vfx_model.request(config, instruction, timeout=155, store=store, study_png=study_png)
    try:
        if not isinstance(raw, dict) or set(raw) != set(_schema(kind, category, reuse=reuse)["properties"]):
            raise ValueError("fields")
        meta = direction.metadata(raw, kind, category)
        intent = direction.intent(raw)
        d = direction.timing(raw, previous)
        graph = compile_plan(raw, d, previous=previous)
        materials = raw["materials"]
        if materials is None and reuse:
            graph["materialAtlas"] = previous["materialAtlas"]
            design.validate(graph)
        elif not isinstance(materials, dict) or set(materials) != set(direction.SLOTS):
            raise ValueError("materials")
        elif reuse and any(layer.get("locked") for layer in previous["layers"]):
            raise ValueError("locked material")
        else:
            materials = {slot: direction.text(materials[slot], 440) for slot in direction.SLOTS}
    except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise planner.PlannerValidationError(tr("缺少特效分层方案"), str(exc)) from exc
    return {**meta, "intent": intent, "graph": graph, "materials": materials, "skill": trace,
            "planner": cli, "model": config["model"] if config else cli, "checks": [], "notices": []}
