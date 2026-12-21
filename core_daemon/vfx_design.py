"""A composable bounded source format. Never execute text returned by a planner."""

import base64
import copy
import functools
import json
import math
import re
from pathlib import Path

from . import vfx_advection, vfx_flow
from .i18n import tr
from . import vfx_motion as moving

SHAPES = {
    "glow": "柔光",
    "ring": "刻度环",
    "wake": "弧形拖尾",
    "koi": "锦鲤",
    "cell": "六边形",
    "petal": "花瓣",
    "star": "星尘",
    "shard": "晶片",
    **moving.CATALOG["shapes"],
}


LAYOUTS = ("center", "radial", "grid", "scatter")
MOTIONS = (
    "pulse",
    "open",
    "chase",
    "rise",
    "burst",
    "sweep",
    *moving.CATALOG["motions"],
)
BEHAVIORS = moving.CATALOG["behaviors"]
ORDERS = ("all", "sequence", "left", "right", "out", "in")
TONES = ("base", "light", "gold", "deep", "neutral", "char")
# Fixed colours of the tones that do not take the item colour (linear RGB). Neutral is a
# grey that stays grey in a smoke volume (its cool base mixes 54% with the tint).
GOLD = [0.99, 0.64, 0.22]
NEUTRAL = [0.52, 0.49, 0.42]
# Char: a near-black soot (scorch marks on the ground, the darkest smoke), darker than any
# ground it lands on, also fixed.
CHAR = [0.014, 0.012, 0.011]


# Optional structure of a bolt layer (layer["bolt"]; vfx_forms.bolt): branch count,
# branch length as a fraction of the channel, extra channel above the quad's top (design
# radii; the bottom stays) and a width factor.
BOLT = {"branches": (0, 8, True), "reach": (0.05, 0.9), "top": (0, 6), "width": (0.1, 2)}


# Optional placement of a layer (layer["place"]): everything the layer draws is turned by
# Ry(yaw) Rx(pitch) Rz(roll) (degrees, about the design origin) and lifted by `lift` radii.
# Not for layers that touch the scene (fall, splash, stream).
PLACE = {"pitch": (-90, 90), "yaw": (-180, 180), "roll": (-90, 90), "lift": (0, 3)}


def place_quaternion(place):
    """(x, y, z, w) of Ry(yaw) Rx(pitch) Rz(roll); three.js Euler order YXZ."""
    def axis(i, degrees):
        h = math.radians(degrees) / 2
        q = [0.0, 0.0, 0.0, math.cos(h)]
        q[i] = math.sin(h)
        return q

    def mul(a, b):
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]

    return mul(mul(axis(1, place.get("yaw", 0)), axis(0, place.get("pitch", 0))), axis(2, place.get("roll", 0)))


def place_point(place, point):
    """A design-space point moved by the layer's placement (rotation, then lift)."""
    x, y, z = point
    qx, qy, qz, qw = place_quaternion(place)
    # v' = v + 2w (q x v) + 2 q x (q x v)
    cx, cy, cz = qy * z - qz * y, qz * x - qx * z, qx * y - qy * x
    dx, dy, dz = qy * cz - qz * cy, qz * cx - qx * cz, qx * cy - qy * cx
    return (x + 2 * (qw * cx + dx), y + 2 * (qw * cy + dy) + place.get("lift", 0), z + 2 * (qw * cz + dz))


def tone_color(tone, color):
    """Linear colour of a layer of this tone for the linear item colour."""
    if isinstance(color, str):
        # Graph tints are sRGB hex. Renderer and export tracks consume linear light.
        color = [(c / 3294.6 if c < 11 else ((c / 255 + 0.055) / 1.055) ** 2.4)
                 for c in bytes.fromhex(color.removeprefix("#"))]
    if tone == "gold":
        return list(GOLD)
    if tone == "neutral":
        return list(NEUTRAL)
    if tone == "char":
        return list(CHAR)
    return [0.48 + 0.52 * c if tone == "light" else c * 0.46 if tone == "deep" else c for c in color]
LIMITS = {
    "size": (0.05, 4),
    "opacity": (0, 1),
    "spin": (-3, 3),
    "speed": (0, 5),
    "count": (0, 64),
}
@functools.lru_cache(maxsize=1)
def textures():
    return json.loads(
        Path(__file__)
        .with_name("data")
        .joinpath("vfx_forms.json")
        .read_text(encoding="utf8")
    )


def _num(x, lo, hi, integer=False):
    if (
        type(x) not in (int, float)
        or not lo <= x <= hi
        or (integer and type(x) is not int)
    ):
        raise ValueError(tr("参数需要在 {lo} 到 {hi} 之间", lo=lo, hi=hi))
    return int(x) if integer else x


def validate(graph):
    d = graph["design"]
    if "materialAtlas" in graph:
        from .vfx_textures import PNG_DATA_URL, decode_image_base64, read_texture_image
        import hashlib
        atlas = graph["materialAtlas"]
        if (not isinstance(atlas, dict) or set(atlas) - {"features", "thickness"} != {"url","layout","id"}
                or atlas["layout"] != "material-grid-v1" or not isinstance(atlas["url"],str)
                or not atlas["url"].startswith(PNG_DATA_URL) or len(atlas["url"])>1_500_000):
            raise ValueError(tr("材质图格式无效"))
        if "thickness" in atlas:
            field = atlas["thickness"]
            if (not isinstance(field, str) or len(field) != 21848
                    or re.fullmatch(r"[a-zA-Z0-9+/]{21846}==", field) is None
                    or len(base64.b64decode(field, validate=True)) != 128*128):
                raise ValueError(tr("材质图格式无效"))
        if "features" in atlas:
            info=atlas["features"]
            if not isinstance(info,dict) or set(info)!={"angle","elongation","mouth"}:
                raise ValueError(tr("材质图格式无效"))
            _num(info["angle"], -1.571, 1.571)
            _num(info["elongation"], 0, 1)
            _num(info["mouth"], 0, 1)
        raw = decode_image_base64(atlas["url"])
        if hashlib.sha256(raw).hexdigest() != atlas["id"]:
            raise ValueError(tr("材质图校验失败"))
        with read_texture_image(raw,formats=("PNG",)) as sheet:
            if sheet.size != (1024,1024):
                raise ValueError(tr("材质图尺寸无效"))
    if d.get("surface", "classic") not in ("classic", "flow"):
        raise ValueError(tr("未知材质模式"))
    if type(d.get("spatial", False)) is not bool:
        raise ValueError(tr("空间效果开关无效"))
    if set(d) - {
        "event",
        "roof",
        "locks",
        "excludeParticles",
        "surface",
        "spatial",
    } != {
        "version",
        "radius",
        "frames",
        "loop",
        "seed",
    }:
        raise ValueError(tr("未知的设计参数"))
    if d["version"] != 1 or type(d["loop"]) is not bool or graph["version"] != 1:
        raise ValueError(tr("未知的特效设计版本"))
    _num(d["frames"], 6, 179, True)
    _num(d["radius"], 0.1, 50)
    _num(d["seed"], 0, 65535, True)
    if "event" in d:
        _num(d["event"], 1, d["frames"] - 1, True)
    if "roof" in d:
        roof = d["roof"]
        if not isinstance(roof, dict) or set(roof) != {"width", "height", "depth"}:
            raise ValueError(tr("遮挡范围无效"))
        for k, v in roof.items():
            _num(v, 0.01, 1.6 if k == "height" else 1)
    locks = d.get("locks", [])
    if (
        not isinstance(locks, list)
        or any(k not in ("frames", "radius", "loop", "event", "style") for k in locks)
        or type(d.get("excludeParticles", False)) is not bool
    ):
        raise ValueError(tr("约束无效"))
    layers = graph["layers"]
    if not isinstance(layers, list) or not 1 <= len(layers) <= 10:
        raise ValueError(tr("设计应包含 1 到 10 个组件"))
    if any(isinstance(layer, dict) and layer.get("medium") for layer in layers):
        from .vfx_materials import check_links
        check_links(layers)
    total = 0
    for index, layer in enumerate(layers):
        if (
            layer["id"] != f"form{index}"
            or type(layer["visible"]) is not bool
            or len(layer["nodes"]) != 1
        ):
            raise ValueError(tr("组件 ID 或节点无效"))
        for field, choices in (
            ("shape", SHAPES),
            ("layout", LAYOUTS),
            ("motion", MOTIONS),
            ("order", ORDERS),
            ("tone", TONES),
        ):
            if layer[field] not in choices:
                raise ValueError(tr("未知组件参数 {field}", field=field))
        node = layer["nodes"][0]
        if "tint" in layer and (not isinstance(layer["tint"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", layer["tint"])):
            raise ValueError(tr("图层颜色无效"))
        if "medium" in layer:
            from .vfx_materials import validate_medium
            validate_medium(layer["medium"])
            if layer["medium"]["end"] > d["frames"]:
                raise ValueError(tr("时间曲线无效"))
        if "emitter" in layer:
            vfx_advection.validate(layer["emitter"])
            follow = layer["emitter"].get("followStream")
            if follow and (layer["motion"] != "advect" or not any(
                    source["id"] == follow and source["motion"] == "stream" for source in layers)):
                raise ValueError(tr("图层参数无效"))
        if "impactResponse" in layer and (layer["motion"] != "stream" or layer["impactResponse"] != "burst"):
            raise ValueError(tr("图层参数无效"))
        if not all(
            isinstance(obj.get("name"), str) and 0 < len(obj["name"]) <= 60
            for obj in (layer, node)
        ):
            raise ValueError(tr("组件名称无效"))
        if "texture" in layer:
            from .vfx_textures import (
                PNG_DATA_URL,
                decode_image_base64,
                read_texture_image,
            )

            url = layer["texture"]["url"]
            if (
                not isinstance(url, str)
                or not url.startswith(PNG_DATA_URL)
                or len(url) > 420000
            ):
                raise ValueError(tr("需要内嵌 PNG 贴图"))
            with read_texture_image(decode_image_base64(url), formats=("PNG",)) as img:
                if max(img.size) > 1024:
                    raise ValueError(tr("特效贴图最大边长为 1024"))
        if type(layer.get("locked", False)) is not bool:
            raise ValueError(tr("图层锁定值无效"))
        if "volume" in layer:
            from .vfx_volume import check_layer

            check_layer(layer)
        passes = {"solid", "volume", "art", "atmosphere"}.intersection(layer)
        if (len(passes) > 1 or (passes and (not d.get("spatial") or d.get("surface") != "flow"))
                or (passes and layer["motion"] in ("fall", "splash", "stream"))
                or any(layer[key] not in allowed for key, allowed in moving.CATALOG["renderers"].items() if key in layer)):
            raise ValueError(tr("图层参数无效"))
        for key in ("ignition", "smokeCover"):
            if key in layer:
                if "volume" not in layer:
                    raise ValueError(tr("图层参数无效"))
                _num(layer[key], 0, 1)
        if "solid" in layer and (layer["solid"] not in ("rock", "blade")
                                 or layer["motion"] in ("fall", "splash", "stream")):
            raise ValueError(tr("实体只能是岩块或刀剑"))
        if "place" in layer:
            place = layer["place"]
            if (not isinstance(place, dict) or not place or set(place) - set(PLACE)
                    or layer["motion"] in ("fall", "splash", "stream")):
                raise ValueError(tr("图层摆放无效"))
            for key, value in place.items():
                _num(value, *PLACE[key])
        if "bolt" in layer:
            bolt = layer["bolt"]
            if layer["shape"] != "bolt" or not isinstance(bolt, dict) or not bolt or set(bolt) - set(BOLT):
                raise ValueError(tr("闪电结构只用于闪电图层"))
            for key, value in bolt.items():
                _num(value, *BOLT[key])
        if (
            node["id"] != layer["id"]
            or node["kind"] != "form"
            or set(node["params"]) != set(LIMITS)
        ):
            raise ValueError(tr("特效节点格式错误"))
        for field, bounds in LIMITS.items():
            _num(node["params"][field], *bounds, field == "count")
        for field, keys in node["keys"].items():
            if field not in LIMITS or not isinstance(keys, list) or len(keys) > 180:
                raise ValueError(tr("组件关键帧无效"))
            prev = -1
            for key in keys:
                prev = _num(key["frame"], prev + 1, 179, True)
                _num(key["value"], *LIMITS[field], field == "count")
        total += max(
            [node["params"]["count"]]
            + [k["value"] for k in node["keys"].get("count", [])]
        )
    if total > 192:
        raise ValueError(tr("单个设计最多同时使用 192 个实例"))
    return graph


def part(
    shape,
    layout="center",
    motion="pulse",
    count=1,
    size=1,
    spin=0,
    opacity=1,
    order="all",
    tone="base",
    speed=1,
    emitter=None,
    impactResponse=None,
    volume=None,
    bolt=None,
    place=None,
    solid=None,
    art=None,
    atmosphere=None,
    ignition=None,
    smokeCover=None,
    tint=None,
):
    return dict(
        **({"tint": tint} if tint else {}),
        shape=shape,
        layout=layout,
        motion=motion,
        count=count,
        size=size,
        spin=spin,
        opacity=opacity,
        order=order,
        tone=tone,
        speed=speed,
        **({"emitter": copy.deepcopy(emitter)} if emitter is not None else {}),
        **({"volume": volume} if volume is not None else {}),
        **({"bolt": dict(bolt)} if bolt is not None else {}),
        **({"place": dict(place)} if place is not None else {}),
        **({"solid": solid} if solid is not None else {}),
        **({"impactResponse": impactResponse} if impactResponse is not None else {}),
        **({"art": art} if art is not None else {}),
        **({"atmosphere": atmosphere} if atmosphere is not None else {}),
        **({"ignition": ignition} if ignition is not None else {}),
        **({"smokeCover": smokeCover} if smokeCover is not None else {}),
    )


def assemble(design, parts):
    layers = []
    for i, spec in enumerate(parts):
        p = part(**spec)
        params = {key: p.pop(key) for key in LIMITS}
        ident = f"form{i}"
        node = dict(
            id=ident, kind="form", name=SHAPES[p["shape"]], keys={}, params=params
        )
        layers.append(
            dict(id=ident, name=SHAPES[p["shape"]], visible=True, nodes=[node], **p)
        )
    return validate(dict(version=1, design=design, layers=layers))


def particle(layer):
    return (
        layer["motion"] == "advect"
        or layer["layout"] == "scatter"
        and layer["motion"]
        not in (
            "plume",
            "fall",
            "splash",
        )
    )


def compile_parts(parts, design, *, previous=None):
    """Turn explicit parts into editable layers. Missing creative decisions are not inferred."""
    if not isinstance(parts, list) or not 1 <= len(parts) <= 10:
        raise ValueError(tr("组件数量超出限制"))
    mandatory = {"shape", "motion", "layout", "order", "tone", *LIMITS}
    optional = {"impactResponse", "art", "atmosphere", "ignition", "smokeCover", "emitter", "volume", "bolt", "place", "solid", "tint", "envelope", "name", "keys"}
    specs = []
    for raw in parts:
        if not isinstance(raw, dict) or not mandatory <= raw.keys() or raw.keys() - mandatory - optional:
            raise ValueError(tr("缺少特效分层方案"))
        specs.append({k: v for k, v in raw.items() if k not in {"name", "envelope", "keys"}})
    graph = assemble(design, specs)
    end = design["frames"]
    for layer, row in zip(graph["layers"], parts, strict=True):
        node = layer["nodes"][0]
        if "name" in row:
            layer["name"] = node["name"] = row["name"]
        if design.get("excludeParticles") and particle(layer):
            raise ValueError(tr("禁止粒子"))
        if "keys" in row:
            if not isinstance(row["keys"], dict):
                raise ValueError(tr("组件关键帧无效"))
            node["keys"] = copy.deepcopy(row["keys"])
        timing = row.get("envelope")
        if timing is None:
            continue
        if "opacity" in node["keys"] or not isinstance(timing, list) or not 2 <= len(timing) <= 8:
            raise ValueError(tr("时间曲线无效"))
        curve = []
        for t, a in timing:
            frame = round(_num(t, 0, 1) * end)
            if curve and frame <= curve[-1]["frame"]:
                raise ValueError(tr("关键帧必须递增"))
            curve.append({"frame": frame, "value": round(_num(a, 0, 1) * node["params"]["opacity"], 6)})
        if design["loop"] and curve[0]["value"] != curve[-1]["value"]:
            raise ValueError(tr("循环的首尾强度须相同"))
        node["keys"]["opacity"] = curve
    from . import vfx_direction
    return vfx_direction.preserve_locks(graph, previous)


def explicit_plan(spec):
    """Compile an agent's complete tool arguments without another model or any text interpretation."""
    from . import vfx_direction

    try:
        meta = vfx_direction.metadata(spec, "auto", None)
        timeline = spec["design"]
        graph = compile_parts(spec["parts"], timeline)
        return {**meta, "graph": graph, "planner": "given", "checks": [], "notices": []}
    except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        from .planner import PlannerValidationError
        raise PlannerValidationError(tr("缺少特效分层方案"), str(exc)) from exc


def compose_ai(prompt, kind, category, invoke, *, revision="", previous=None, store=None):
    """The same director handles requests and revisions without a separate image provider."""
    from . import vfx_direction as direction, planner
    from .vfx_export import KINDS

    guidance, trace = direction.guide(store, spatial=False)
    fields = {*direction.common_fields(), "surface", "spatial", "roof", "parts"}
    limits = {
        "rootFields": sorted(fields), "shapes": list(SHAPES), "layouts": LAYOUTS, "motions": MOTIONS,
        "orders": ORDERS, "tones": TONES, "ranges": LIMITS, "behaviors": BEHAVIORS,
        "kinds": sorted(KINDS) if kind == "auto" else [kind],
        "categories": list(planner.VFX_PRIMARY_CATEGORIES) if category in ("", None, "auto") else [category],
        "vertical": sorted(moving.VERTICAL), "emitter": vfx_advection.LIMITS,
        "placement": PLACE, "bolt": BOLT, "solids": ["rock", "blade"],
        "renderers": moving.CATALOG["renderers"],
    }
    raw = invoke(direction.instruction(guidance, limits, prompt, kind, category, revision, previous))
    if not isinstance(raw, dict) or set(raw) != fields:
        raise ValueError(tr("缺少特效分层方案"))
    meta = direction.metadata(raw, kind, category)
    intent = direction.intent(raw)
    d = direction.timing(raw, previous, spatial=False)
    if not d.get("locks") or "style" not in d["locks"]:
        d["spatial"] = raw["spatial"]
    graph = compile_parts(raw["parts"], d, previous=previous)
    return {**meta, "intent": intent, "graph": graph, "skill": trace, "description": prompt,
            "checks": [], "notices": []}


def _smooth(a, b, t):
    u = max(0, min(1, (t - a) / (b - a)))
    return u * u * (3 - 2 * u)


@functools.lru_cache(maxsize=64)
def grid(n):
    # Pointy top hexagons. The first N include the nearest complete rings.
    points = [
        (math.sqrt(3) * (r + q * 0.5), 1.5 * q)
        for q in range(-6, 7)
        for r in range(-6, 7)
    ]
    nearest = sorted(points, key=lambda p: round(math.hypot(*p), 5))[:n]
    return nearest, 1 / (max(math.hypot(*p) for p in nearest) + 1.1)


def pose(
    layer,
    seed,
    i,
    n,
    t,
    elapsed,
    spin,
    size,
    height,
    loop,
    design=None,
    event_phase=None,
    headings=None,
):
    """x,y,z,heading,width,length in radius units. Top of texture points toward -Z."""
    tau = math.tau
    f = i / n
    angle = f * tau
    x, z, width, length = 0.0, 0.0, 2.0, 2.0
    motion = layer["motion"]
    if motion == "advect":
        if event_phase is None:
            event = design.get("event", 0)
            event_phase = elapsed * event / (t * design["frames"]) if t else 0
        sample = vfx_advection.pose(
            layer, design, i, n, t, elapsed, spin, size, height, event_phase
        )
        if headings is not None:
            headings.append(sample[6])
        return sample[:6]
    layout = layer["layout"]
    phase = ((seed + 31 * i) * 0.61803398875) % 1
    if layout == "grid":
        cells, scale = grid(n)
        x, z = (v * scale for v in cells[i])
        width = length = scale * 2.10
        angle = 0.0
    elif layout == "radial":
        x, z = math.sin(angle) * 0.62, -math.cos(angle) * 0.62
        width, length = min(0.65, 4 / n), 0.66
    elif layout == "scatter":
        angle = tau * phase
        dist = 0.16 + 0.74 * math.sqrt((f + 0.33) % 1)
        x, z = math.sin(angle) * dist, -math.cos(angle) * dist
        width = length = 1.0
    delay = {
        "left": (x + 1) / 2,
        "right": (1 - x) / 2,
        "out": math.hypot(x, z),
        "in": 1 - math.hypot(x, z),
        "sequence": f,
    }.get(layer["order"], 0)
    if motion in moving.CATALOG["motions"]:
        return moving.move(
            layer,
            f,
            phase,
            i,
            n,
            t,
            elapsed,
            spin,
            size,
            height,
            loop,
            x,
            z,
            width,
            length,
            delay,
            design,
        )
    if loop:
        k = 0.89 + 0.11 * math.cos(tau * (elapsed - delay))

    else:
        k = _smooth(0, 0.23, elapsed - 0.44 * delay) * (1 - _smooth(0.76, 1.0, t))
    if motion == "open":
        k = k**0.68
        length, width = 0.94, min(0.66, 4.4 / n)
        x, z = math.sin(angle) * 0.453 * k * size, -math.cos(angle) * 0.453 * k * size
        height += 0.052 * k
    elif motion == "chase":
        dist = 0.67 * (1 if loop else 1 - 0.91 * _smooth(0.52, 0.94, t))
        x, z = math.sin(angle) * dist, -math.cos(angle) * dist
        angle += math.pi / 2 - 0.14 * math.sin(5 * tau * elapsed + i)
        width, length = 0.84, 1.32
        height += 0.045 + 0.025 * math.sin(3 * tau * elapsed + i)
    elif motion == "rise":
        age = (phase + elapsed) % 1
        height += 0.51 * age
        k *= math.sin(math.pi * age) ** 1.4
    elif motion == "burst":
        age = elapsed % 1 if loop else t
        dist = 0.84 * (1 - (1 - (age if loop else min(1, elapsed))) ** 3)
        if loop:
            k *= _smooth(0, 0.10, age)
        x, z = math.sin(angle) * dist, -math.cos(angle) * dist
        width, length = 0.14, 0.45
        k *= 1 - _smooth(0.23, 0.78, age)
    elif motion == "sweep":
        x = 0.84 * math.sin(tau * elapsed + angle)
    if layer["shape"] == "ring":
        width = length = 2 / 0.92
    cs, sn = math.cos(spin), math.sin(spin)
    return (
        cs * x - sn * z,
        height,
        sn * x + cs * z,
        -angle - spin,
        width * k * size,
        length * k * size,
    )


def sample(graph, color):
    from . import vfx_art, vfx_atmosphere, vfx_forms
    from .vfx_export import curve, integrated_rate

    d = validate(graph)["design"]
    end = d["frames"]
    times = [f / 30 for f in range(end + 1)]
    for index, layer in enumerate(graph["layers"]):
        if not layer["visible"]:
            continue
        node = layer["nodes"][0]
        values = {key: curve(node, key, 1, 0)[: end + 1] for key in LIMITS}
        count = max(values["count"])
        power = max(values["opacity"])
        if not count or not power:
            continue
        elapsed = integrated_rate(times, values["speed"])
        spins = integrated_rate(times, values["spin"])
        event = d.get("event", 0)
        event_phase = elapsed[event] * 30 / end
        rows = []
        animated = d.get("surface") == "flow"
        cells, alpha = [], []
        headings = [] if layer["motion"] == "advect" else None
        burst = (
            layer["motion"] == "advect"
            and layer.get("emitter", {}).get("mode") == "burst"
        )

        def clock(j):
            spin = spins[j]
            phase = elapsed[j] * 30 / end
            if d["loop"] and not burst:
                correction = j / end - math.sin(math.tau * j / end) / math.tau
                # Match JS Math.round, including negative half-turns, and avoid floating-point
                # drift on rates such as 0.5 that sum to just below half a cycle.
                turns = elapsed[-1] * 30 / end
                if layer["motion"] == "chase" and abs(spins[-1]) > 0.0001:
                    spin *= (
                        max(1, math.floor(abs(spins[-1]) / math.tau + 0.5))
                        * math.tau
                        / abs(spins[-1])
                    )
                else:
                    spin += (
                        math.floor(spins[-1] / math.tau + 0.5) * math.tau - spins[-1]
                    ) * correction
                phase += (math.floor(turns + 0.5 + 1e-10) - turns) * correction
            return (j / end, phase, spin, values["size"][j])

        clocks = [clock(j) for j in range(end + 1)]
        # Art meshes (vfx_art) need the layer clock per frame for their material.
        art = (
            vfx_art.role(layer, graph)
            if d.get("spatial") and d.get("surface") == "flow"
            else None
        )
        # Ambient particles of fire and smoke (vfx_atmosphere): the clock, time since the
        # hit, size and count the formula needs per frame (vfxAtmosphere.update).
        atmo = (
            vfx_atmosphere.role(layer, graph)
            if d.get("spatial") and d.get("surface") == "flow"
            else None
        )
        if atmo:
            frame = [0 if d["loop"] and f == end else f for f in range(end + 1)]
            atmo = {
                "atmosphere": atmo,
                "atmoSeed": d["seed"] % 4096 + 315 * index,
                "atmoClock": [clocks[j][1] for j in frame],
                "atmoAge": [(elapsed[j] - elapsed[event]) * 30 / (end - event) for j in frame],
                "atmoSize": [values["size"][j] / vfx_atmosphere.SIZE[atmo] for j in frame],
                "atmoCount": [int(values["count"][j]) for j in frame],
            }
        form = vfx_forms.layer_form(layer)
        path = form.get("path") if form.get("path") != "straight" else None
        lines = [] if path else None
        owners = []
        for f in range(end + 1):
            j = 0 if d["loop"] and f == end else f
            n = values["count"][j]
            _, phase, spin, _ = clocks[j]
            if animated:
                alpha.append(values["opacity"][j])
                if vfx_flow.available(layer):
                    cells.append(vfx_flow.tile(phase, index))
            row = []
            for i in range(count):
                if i >= n:
                    row.append((0,) * 6)
                    if headings is not None:
                        headings.append(0)
                    continue
                p = pose(
                    layer,
                    d["seed"],
                    i,
                    n,
                    j / end,
                    phase,
                    spin,
                    values["size"][j],
                    0.015 + 0.009 * index,
                    d["loop"],
                    d,
                    event_phase,
                    headings,
                )
                gain = 1 if animated else math.sqrt(values["opacity"][j] / power)
                row.append((*p[:4], p[4] * gain, p[5] * gain))
            if path:
                # The workshop's ribbon polylines (src/vfxDesign.ts ribbonLines).
                def at(i, c, n=n):
                    return pose(
                        layer, d["seed"], i, n, c[0], c[1], c[2], c[3],
                        0.015 + 0.009 * index, d["loop"], d, event_phase, None,
                    )

                make = vfx_forms.ribbon_lines(path, d, layer, n, j, at, clocks.__getitem__)
                made = [(i, line) for i in range(n) for line in make(i, row[i])]
                lines.append([line for _, line in made])
                owners.append([i for i, _ in made])
            rows.append(row)
        rgb = tone_color(layer["tone"], layer.get("tint", color))
        yield dict(
            id=layer["id"],
            shape=layer["shape"],
            color=rgb,
            opacity=power,
            layout=layer["layout"],
            vertical=layer["motion"] in moving.VERTICAL,
            texture=layer.get("texture", {}).get("url"),
            frames=rows,
            kind=form["kind"],
            facing=vfx_forms.facing(form),
            face=vfx_forms.faces(layer, form),
            **({"path": path, "lines": lines, "owners": owners} if path else {}),
            **(
                {"art": art, "phases": [clocks[0 if d["loop"] and f == end else f][1] for f in range(end + 1)]}
                if art in vfx_art.MESH_ROLES
                else {}
            ),
            **(atmo or {}),
            **({"alpha": alpha} if alpha else {}),
            **({"cells": cells} if cells else {}),
            **({"azimuth": headings} if headings is not None else {}),
            **(vfx_flow.orientations(layer, index, count) if animated else {}),
        )


def _crossed_strips(lines, radius, gain):
    """Ribbon polylines as two strips crossed along each segment (glTF has no camera-facing
    ribbon): offsets across the tangent in two perpendicular directions. UV: u across,
    v along with the head at the image top (v = 0)."""
    points, uvs = [], []
    for line, width in lines:
        n = len(line)
        if n < 2:
            continue
        rows = []
        for k in range(n):
            a, b = line[max(0, k - 1)], line[min(n - 1, k + 1)]
            t = [a[i] - b[i] for i in range(3)]
            length = math.sqrt(sum(v * v for v in t)) or 1
            t = [v / length for v in t]
            # First side: horizontal across the tangent (or X for a vertical tangent).
            side = (t[2], 0.0, -t[0]) if abs(t[1]) < 0.95 else (1.0, 0.0, 0.0)
            norm = math.sqrt(sum(v * v for v in side)) or 1
            side = [v / norm for v in side]
            other = [t[1] * side[2] - t[2] * side[1], t[2] * side[0] - t[0] * side[2], t[0] * side[1] - t[1] * side[0]]
            hw = width[k] / 2 * gain
            v = k / (n - 1)
            rows.append(([c * radius for c in line[k]], side, other, hw * radius, v))
        for axis in (1, 2):
            for k in range(n - 1):
                (p0, *a0, h0, v0), (p1, *a1, h1, v1) = rows[k], rows[k + 1]
                o0, o1 = a0[axis - 1], a1[axis - 1]
                quad = [
                    ([p0[i] - o0[i] * h0 for i in range(3)], (0, v0)),
                    ([p0[i] + o0[i] * h0 for i in range(3)], (1, v0)),
                    ([p1[i] + o1[i] * h1 for i in range(3)], (1, v1)),
                    ([p1[i] - o1[i] * h1 for i in range(3)], (0, v1)),
                ]
                for j in (0, 1, 2, 0, 2, 3):
                    points.append(tuple(quad[j][0]))
                    uvs.append(quad[j][1])
    return points, uvs


def _ribbon_glb(doc, root, layer, mat, indices, radius, gains):
    """One crossed-strip mesh per design frame, shown only on its frames (stepped scale)."""
    nodes = []
    for frame in sorted(set(indices)):
        points, uvs = _crossed_strips(layer["lines"][frame], radius, gains[frame])
        if not points:
            continue
        mesh = doc.geometry_mesh(f"{layer['id']}_ribbon_{frame}", mat, points, uvs)
        node = doc.node(f"{layer['id']}_ribbon_{frame}", root, mesh=mesh)
        doc.track(node, "scale", [[1 if f == frame else 0] * 3 for f in indices], interpolation="STEP")
        nodes.append(node)
    return nodes


TRAIL_STATIONS = 9


def _resample(line, width, count):
    """`count` points at even arc length along a polyline, with their widths."""
    along = [0.0]
    for a, b in zip(line, line[1:]):
        along.append(along[-1] + math.dist(a, b))
    total = along[-1]
    out = []
    k = 0
    for j in range(count):
        target = total * j / (count - 1)
        while k < len(line) - 2 and along[k + 1] < target:
            k += 1
        span = along[k + 1] - along[k] if len(line) > 1 else 0
        s = (target - along[k]) / span if span > 0 else 0
        b = min(k + 1, len(line) - 1)
        out.append(
            (
                [line[k][i] + (line[b][i] - line[k][i]) * s for i in range(3)],
                width[k] + (width[b] - width[k]) * s,
            )
        )
    return out


def _trail_glb(doc, root, layer, mat, indices, radius, gains):
    """Trails as skinned strips: per instance a chain of stations at even arc length along
    its trail, each a joint that follows the trail every frame and is scaled by the width.
    Three strips offset along X, Y and Z cross along the chain, so it never goes edge-on
    (glTF has no camera-facing ribbon). Fixed topology keeps the file small."""
    count = max((max(o) + 1 for o in layer["owners"] if o), default=0)
    if not count:
        return
    n = TRAIL_STATIONS
    tracks = []
    for i in range(count):
        rows = []
        for f in indices:
            if i in layer["owners"][f]:
                line, width = layer["lines"][f][layer["owners"][f].index(i)]
                rows.append(_resample(line, width, n) if len(line) > 1 else [(line[0], 0.0)] * n)
            else:
                rows.append([([0.0, 0.0, 0.0], 0.0)] * n)
        tracks.append(rows)
    per_skin = 64 // n
    for start in range(0, count, per_skin):
        joints, points, uvs, bones = [], [], [], []
        for slot, i in enumerate(range(start, min(start + per_skin, count))):
            for k in range(n):
                joint = doc.node(f"{layer['id']}_trail_{i}_{k}", root)
                joints.append(joint)
                doc.track(joint, "translation", [[c * radius for c in row[k][0]] for row in tracks[i]])
                doc.track(
                    joint, "scale",
                    [[row[k][1] * gains[f] * radius] * 3 for row, f in zip(tracks[i], indices)],
                )
            for axis in range(3):
                offset = [0.0, 0.0, 0.0]
                offset[axis] = 0.5
                for k in range(n - 1):
                    a, b = slot * n + k, slot * n + k + 1
                    v0, v1 = k / (n - 1), (k + 1) / (n - 1)
                    corners = [
                        ([-c for c in offset], a, (0, v0)),
                        (offset, a, (1, v0)),
                        (offset, b, (1, v1)),
                        ([-c for c in offset], b, (0, v1)),
                    ]
                    for j in (0, 1, 2, 0, 2, 3):
                        points.append(tuple(corners[j][0]))
                        bones.append(corners[j][1])
                        uvs.append(corners[j][2])
        identity = tuple(float(i % 5 == 0) for i in range(16))
        attrs = {
            "POSITION": doc.access(points, bounds=True),
            "JOINTS_0": doc.access([(b, 0, 0, 0) for b in bones], joints=True),
            "WEIGHTS_0": doc.access([(1, 0, 0, 0)] * len(points)),
            "TEXCOORD_0": doc.access(uvs),
        }
        mesh = doc.add("meshes", {"name": f"{layer['id']}_trail", "primitives": [{"attributes": attrs, "material": mat}]})
        skin = doc.add("skins", {"joints": joints, "skeleton": root, "inverseBindMatrices": doc.access([identity] * len(joints))})
        doc.node(f"{layer['id']}_trail_{start}", mesh=mesh, skin=skin)


def _art_glb(doc, root, graph, layer, color, indices, intensity):
    """Art layers (docs/VFX_EFFECT_MATERIAL.md) as their real meshes in glTF: one node per
    piece with keyframed translation, rotation and scale (the workshop's transforms). glTF
    has no custom shaders, so the effect material is baked into the nearest standard one:
    per-vertex colour and coverage (a texture for flat passes) from vfx_material, averaged
    over views at clock 0, unlit (KHR_materials_unlit; players without it light the base
    colour and add the average as emissive). The view-dependent part (rim, highlights,
    scrolling bands and noise, hit waves, the throat's opening) is lost."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    from . import vfx_art, vfx_material
    from .vfx_export import curve

    design = graph["design"]
    radius = design["radius"]
    source = next(l for l in graph["layers"] if l["id"] == layer["id"])
    sizes = curve(source["nodes"][0], "size", 1, 0)
    vertical = layer.get("vertical", False) and layer.get("kind") != "sprite"
    paint = np.array(layer["color"], dtype=float)
    if source.get("tone") == "light":
        paint = paint + (np.array(color, dtype=float) - paint) * 0.66
    light = paint + (1 - paint) * 0.55
    deep = paint * (np.array([0.59, 0.46, 0.43]) + (np.array([0.23, 0.32, 1.0]) - np.array([0.59, 0.46, 0.43]))
                    * min(1.0, max(0.0, paint[2] * 2)))
    count = len(layer["frames"][0])
    opacity = min(1, intensity * layer["opacity"])
    used = doc.doc.setdefault("extensionsUsed", [])
    if "KHR_materials_unlit" not in used:
        used.append("KHR_materials_unlit")
    for name in vfx_art.MESH_ROLES[layer["art"]][0]:
        geometry = name
        pieces = count
        if name == "plates":
            geometry = f"plates{max(1, math.floor(math.sqrt(count * 0.5) + 0.5))}"
            pieces = 1
        surface = vfx_art.GEOMETRY[geometry]()
        flat = len(surface.position) <= 6
        if flat:
            f = vfx_material.plane_factors(name)
            rgb = np.clip(f[..., 0:1] * deep + f[..., 1:2] * paint + f[..., 2:3] * light, 0, 1)
            rgba = np.concatenate([rgb ** (1 / 2.2), np.clip(f[..., 3:4], 0, 1)], -1)
            png = io.BytesIO()
            Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").save(png, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(png.getvalue()).decode()
            texture = doc.layer_texture({"url": url, "label": f"{layer['id']}_{name}"}, 1)
            average = (rgb * f[..., 3:4]).sum((0, 1)) / max(1e-6, f[..., 3].sum())
            mat = doc.material(f"{layer['shape']}_{name}", [round(float(v), 5) for v in average], opacity, texture)
            colours = None
        else:
            f = vfx_material.vertex_factors(name, geometry)
            rgb = np.clip(f[:, 0:1] * deep + f[:, 1:2] * paint + f[:, 2:3] * light, 0, 1)
            colours = [tuple(round(float(v), 5) for v in (*c, a)) for c, a in zip(rgb, np.clip(f[:, 3], 0, 1))]
            average = (rgb * f[:, 3:4]).sum(0) / max(1e-6, f[:, 3].sum())
            mat = doc.material(f"{layer['shape']}_{name}", [round(float(v), 5) for v in average], opacity)
        material = doc.doc["materials"][mat]
        material["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, opacity]
        material["extensions"] = {"KHR_materials_unlit": {}}
        attrs = {"POSITION": doc.access([tuple(p) for p in surface.position], bounds=True),
                 "TEXCOORD_0": doc.access([tuple(t) for t in surface.uv])}
        if colours:
            attrs["COLOR_0"] = doc.access(colours)
        mesh = doc.add("meshes", {"name": f"{layer['id']}_{name}", "primitives": [{"attributes": attrs, "material": mat}]})
        for i in range(pieces):
            node = doc.node(f"{layer['id']}_{name}_{i}", root, mesh=mesh)
            poses = [
                vfx_art.instance(name, design, i, layer["frames"][f][i], vertical, size=sizes[min(f, len(sizes) - 1)],
                                 phase=layer["phases"][f],
                                 direction=vfx_art.direction_of(layer, f, i, count))
                for f in indices
            ]
            # Invisible frames of the authored opacity curve collapse the piece.
            shown = [1.0 if "alpha" not in layer or layer["alpha"][f] > 0.02 else 0.0 for f in indices]
            doc.track(node, "translation", [[v * radius for v in position] for position, _q, _s in poses])
            doc.track(node, "rotation", [list(q) for _p, q, _s in poses])
            doc.track(node, "scale", [[v * radius * on for v in scale] for (_p, _q, scale), on in zip(poses, shown)])


def build(doc, root, graph, color, start, intensity):
    from . import vfx_art, vfx_forms
    from .vfx_export import FRAMES, yaw

    d = graph["design"]
    radius = d["radius"]
    uv = [(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)]
    quad = [(u - 0.5, 0, v - 0.5) for u, v in uv]
    # Sprites (camera-facing in the workshop and the engines): three orthogonal quads.
    upright = [(u - 0.5, 0.5 - v, 0) for u, v in uv]
    side = [(0, 0.5 - v, u - 0.5) for u, v in uv]
    places = {l["id"]: l["place"] for l in graph["layers"] if "place" in l}
    for layer in sample(graph, color):
        parent = root
        if layer["id"] in places:
            # Layer placement (PLACE): one node turns and lifts everything the layer draws.
            place = places[layer["id"]]
            parent = doc.node(f"{layer['id']}_place", root, rotation=[round(v, 6) for v in place_quaternion(place)],
                              translation=[0, place.get("lift", 0) * radius, 0])
        sprite = layer["shape"]
        url = (
            vfx_flow.poster(layer)
            if "cells" in layer
            else layer["texture"] or textures()[sprite]
        )
        texture = doc.layer_texture({"url": url, "label": sprite}, 1)
        # Trilinear filtering keeps the thin ink strokes stable at gameplay distances.
        sampler = doc.doc["textures"][texture]["sampler"]
        doc.doc["samplers"][sampler]["minFilter"] = 9987
        mat = doc.material(
            sprite,
            [1, 1, 1] if "cells" in layer else layer["color"],
            min(1, intensity * layer["opacity"]),
            texture,
        )
        tracks = layer["frames"]
        if "alpha" in layer:
            # Preserve the visibility track in ordinary glTF players that lack material animation.
            tracks = [
                [(*p[:4], p[4] * gain, p[5] * gain) for p in row]
                for row, gain in zip(
                    tracks, (math.sqrt(a / layer["opacity"]) for a in layer["alpha"])
                )
            ]
        nodes = []
        simulated = len(layer.get("azimuth", [])) > len(tracks[0])
        indices = [
            f % d["frames"] if d["loop"] else min(f, d["frames"])
            for f in (max(0, frame - start) for frame in range(FRAMES))
        ]
        if layer.get("art") and vfx_art.MESH_ROLES[layer["art"]][0]:
            _art_glb(doc, parent, graph, layer, color, indices, intensity)
            continue
        if "lines" in layer:
            # Bolt, slash and trail ribbons (same polylines as the workshop and engines).
            strip = vfx_forms.strip_name({"shape": layer["shape"], "texture": {"url": layer["texture"]}}, layer["path"])
            picture = (
                "data:image/png;base64," + base64.b64encode(vfx_forms.strip_png(strip[6:])).decode()
                if strip
                else layer["texture"]
            )
            strip_tex = doc.layer_texture({"url": picture, "label": strip or sprite}, 1)
            strip_mat = doc.material(f"{sprite}_ribbon", layer["color"], min(1, intensity * layer["opacity"]), strip_tex)
            gains = (
                [math.sqrt(a / layer["opacity"]) for a in layer["alpha"]]
                if "alpha" in layer
                else [1] * len(layer["lines"])
            )
            (_trail_glb if layer["path"] == "trail" else _ribbon_glb)(
                doc, parent, layer, strip_mat, indices, radius, gains
            )
            continue
        sprite_form = layer["kind"] == "sprite"
        # Two-point ribbons (beams, streaks, drops) face the camera along their axis in the
        # workshop: crossed quads here, like simulated particles.
        axial = layer["facing"] == 1 and not simulated
        shells = layer["kind"] == "upright"
        for i in range(len(tracks[0])):
            inst = doc.node(f"{layer['id']}_{sprite}_{i}", parent)
            nodes.append(inst)
            rows = [tracks[f][i] for f in indices]
            doc.track(inst, "translation", [[v * radius for v in p[:3]] for p in rows])
            if layer["vertical"] and not sprite_form:

                def up(a, f):
                    c, s = (
                        math.cos(a / 2) / math.sqrt(2),
                        math.sin(a / 2) / math.sqrt(2),
                    )
                    if "azimuth" in layer:
                        offset = f * len(tracks[0]) if simulated else 0
                        angle = layer["azimuth"][offset + i] / 2
                        q, p = math.cos(angle), math.sin(angle)
                        return [
                            c * q + s * p,
                            s * q + c * p,
                            s * q - c * p,
                            c * q - s * p,
                        ]
                    return [c, s, s, c]

                doc.track(
                    inst, "rotation", [up(p[3], f) for p, f in zip(rows, indices)]
                )
            else:
                doc.track(inst, "rotation", [yaw(p[3]) for p in rows])
            doc.track(
                inst,
                "scale",
                [
                    (
                        p[4] * radius,
                        p[4] * radius
                        if simulated or axial
                        else p[5] * radius
                        if sprite_form
                        # Standing surfaces: local Y spaces the depth shells.
                        else vfx_forms.SHELL_STEP * max(p[4], p[5]) * radius
                        if shells
                        else 1,
                        p[5] * radius,
                    )
                    for p in rows
                ],
            )
        if shells:
            # Depth shells either side of the quad (fading outward) and a centre glow of
            # three orthogonal quads, as in the workshop and the engines.
            for k, fade in vfx_forms.SHELLS:
                shell_mat = doc.material(
                    f"{sprite}_shell", [1, 1, 1] if "cells" in layer else layer["color"],
                    min(1, intensity * layer["opacity"]) * fade, texture,
                )
                doc.rigid_batch(sprite, parent, shell_mat, [(x, k, z) for x, _, z in quad], uv, nodes)
            glow_tex = doc.layer_texture({"url": textures()["glow"], "label": "glow"}, 1)
            glow_mat = doc.material(
                f"{sprite}_glow", layer["color"], min(1, intensity * layer["opacity"]) * vfx_forms.GLOW_OPACITY, glow_tex,
            )
            glows = []
            for i in range(len(tracks[0])):
                rows = [tracks[f][i] for f in indices]
                node = doc.node(f"{layer['id']}_glow_{i}", parent)
                glows.append(node)
                doc.track(node, "translation", [[v * radius for v in p[:3]] for p in rows])
                doc.track(node, "scale", [[vfx_forms.GLOW_SCALE * max(p[4], p[5]) * radius] * 3 for p in rows])
            doc.rigid_batch(f"{sprite}_glow", parent, glow_mat, quad + upright + side, uv * 3, glows)
        if sprite_form:
            doc.rigid_batch(sprite, parent, mat, quad + upright + side, uv * 3, nodes)
        elif simulated or axial:
            # glTF has no camera-facing particle primitive. Two crossed planes
            # plus a cap retain the core when seen straight along the motion.
            crossed = (
                quad + [(0, x, z) for x, _, z in quad] + [(x, z, 0) for x, _, z in quad]
            )
            doc.rigid_batch(sprite, parent, mat, crossed, uv * 3, nodes)
        else:
            doc.rigid_batch(sprite, parent, mat, quad, uv, nodes)
