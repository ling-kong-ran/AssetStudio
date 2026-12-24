"""Pictures and measurements of one effect, for the person who confirms it and for the model that revises it.

The measurements only say what can be measured on any effect: whether something shows, whether every layer does, how
long the picture is blown out, whether a finished effect really ends and what it costs. Whether it looks right is
judged by looking at the pictures.
"""

from __future__ import annotations

import io
import math
import time

import numpy as np
from PIL import Image

from ..i18n import tr
from . import gas, measure, stage
from ..designing import Picture, sheet
from .schema import FPS

WIDE = (640, 360)
SMALL = (320, 180)
TINY = (160, 90)
KEYS = 12
TIME_FOR_MOTION = 90  # seconds; a computer without a graphics card gets fewer pictures of the movement
SIDES = 0.08  # of the sides of its box: gas on more than that shows them as straight cuts
SEEN = 6  # of 255: a smaller difference to the empty stage is not visible
OUTERMOST = 0.02  # of what an effect changes may lie outside the picture
READS = 8192  # READS of src/vfx/shaders.ts
# Milliseconds a middling graphics card (RTX 3060) needs for one read of a texture and what goes with it. In Unity an RTX
# 5090 D took 1.2 to 1.8 picoseconds whatever the gas was; the other card reads textures at an eighth of its rate.
READ = 1.2e-8
GAME = 1920 * 1080
ALLOWED = 8.0  # milliseconds: half of what a game has for a picture at 60 per second


def starts(header) -> dict[str, int]:
    """First preview frame of every phase."""
    out, at = {}, 0
    for phase in header["phases"]:
        out[phase["id"]] = at
        at += phase["frames"] * phase["repeats"]
    return out


def travelled(header, frame) -> tuple[float, float, float]:
    """Where the player has the effect at a preview frame, see travelAt in src/vfx/effect.ts."""
    begin, at = starts(header), np.zeros(3)
    for phase in header["phases"]:
        lasts = phase["frames"] * phase["repeats"]
        at -= np.multiply(phase["travel"], min(lasts, max(0, begin[phase["id"]] + lasts - frame)) / FPS)
    return tuple(float(x) for x in at)


def key_frames(header, beats=()) -> list[int]:
    """Moments that tell the story: named ones first, then the middle of the longest gaps."""
    begin, last = starts(header), header["total"] - 1
    chosen = {0, last}
    chosen |= {begin[m["phase"]] + m["frame"] for m in [*header["markers"].values(), *beats]}
    chosen = set(sorted(min(last, f) for f in chosen)[:KEYS])
    while len(chosen) < min(KEYS, header["total"]):
        order = sorted(chosen)
        a, b = max(zip(order, order[1:]), key=lambda pair: pair[1] - pair[0])
        if b - a < 2:
            break
        chosen.add((a + b) // 2)
    return sorted(chosen)


def _pixels(png):
    with Image.open(io.BytesIO(png)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def _layer_frames(header, draws):
    """Three moments at which a layer has something to draw."""
    begin = starts(header)
    first = min(begin[phase] + d["first"] for phase, d in draws)
    last = max(begin[phase] + d["first"] + d["frames"] - 1 for phase, d in draws)
    return [round(first + (last - first) * share) for share in (0.5, 0.2, 0.8)]


def room(change, extent) -> tuple[float, float]:
    """How far around and above its origin an effect shows, from what it changes in a picture taken from
    `stage.framing(extent)`. The extent itself counts all that is there, however faint. What changes a place more counts
    for more, and the outermost hundredths do not count."""
    weight = np.where(change > SEEN, change, 0).astype(float) ** 2
    if not weight.any():
        return tuple(extent)
    eye, target = stage.framing(extent)
    rows, columns = weight.shape
    away = math.dist(eye, target)
    half = away * math.tan(math.radians(stage.FOV / 2))
    across = np.abs((np.arange(columns) + 0.5) * 2 / columns - 1) * half * columns / rows
    up = target[1] + (1 - (np.arange(rows) + 0.5) * 2 / rows) * half * away / math.hypot(eye[0] - target[0], eye[2] - target[2])

    def most(places, weights):
        order = np.argsort(places)
        return float(places[order][np.searchsorted(np.cumsum(weights[order]), (1 - OUTERMOST) * weights.sum())])

    return min(extent[0], most(across, weight.sum(0))), min(extent[1], max(0.0, most(up, weight.sum(1))))


def spending(ms) -> str:
    return tr("1080p 下 RTX 3060 级显卡约需 {ms} 毫秒一帧（按检查画面的远近）", ms=f"{max(ms, 0.1):.1f}")


def cost(header) -> dict[str, int]:
    """What the busiest phase asks of a graphics card."""
    rows = []
    for phase in header["phases"]:
        kinds = {k: [d for d in phase["draws"] if d["type"] == k] for k in ("instances", "strips", "volume", "light")}
        rows.append({"drawCalls": len(kinds["instances"]) + len(kinds["strips"]) + sum(d["count"] for d in kinds["volume"]),
                     "pieces": sum(d["count"] for d in kinds["instances"]),
                     "volumes": sum(d["count"] for d in kinds["volume"]), "lights": sum(d["count"] for d in kinds["light"])})
    return max(rows, key=lambda r: (r["volumes"], r["drawCalls"]))


def milliseconds(counted) -> float:
    """What a middling graphics card needs for a picture of a game, from one that shows the reads behind every pixel.
    Lamps, shadows and bodies lit by the scene are not in it."""
    level = _pixels(counted)[..., 0] / 255
    return float(np.where(level <= 0.04045, level / 12.92, ((level + 0.055) / 1.055) ** 2.4).mean()) * READS * READ * GAME


def wanted(path, view) -> Image.Image:
    """The part of a reference picture that shows the effect, all of it while nobody has said which."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        left, top, right, bottom = view["part"] if view else (0, 0, 1, 1)
        return im.crop((round(left * im.width), round(top * im.height), round(right * im.width), round(bottom * im.height)))


def beside(above, png) -> bytes:
    """A moment of the reference above the same moment of the effect."""
    with Image.open(io.BytesIO(png)) as below:
        below = below.convert("RGB")
        above = above.resize((below.width, max(1, round(above.height * below.width / above.width))), Image.Resampling.LANCZOS)
        both = Image.new("RGB", (below.width, above.height + 4 + below.height), (255, 255, 0))
        both.paste(above, (0, 0))
        both.paste(below, (0, above.height + 4))
    data = io.BytesIO()
    both.save(data, "PNG")
    return data.getvalue()


def _as_filmed(view, reference) -> tuple[tuple[int, int], dict]:
    """Size and camera of a shot that shows the effect as a reference picture was filmed."""
    aspect = reference.width / reference.height
    size = tuple(max(2, round(side * WIDE[0] / max(aspect, 1))) for side in (aspect, 1))
    away = view["width"] / 2 / (math.tan(math.radians(stage.FOV / 2)) * aspect)
    down = math.radians(view["down"])
    return size, dict(eye=(0.0, view["aim"] + away * math.sin(down), max(0.01, away * math.cos(down))), target=(0.0, view["aim"], 0.0))


def _beside(extent) -> tuple[tuple[float, float], ...]:
    """Where the two people stand who show how large an effect is."""
    side = 0.75 * max(extent[0], 1.2) + 0.6
    return (side, 0.4), (-side, -0.4)


def capture(compiled, folder, *, layers, beats=(), references=(), view=None, check_cancelled=lambda: None, log=lambda text: None) -> dict:
    """`layers` are the visible layers of the design, `references` moments of a reference video as (seconds, path),
    `view` how it was filmed (design.VIEW) if that is known.
    Writes the pictures into `folder` and returns their paths, the frames they show and the checks."""
    header = compiled.header
    total, extent = header["total"], header["extent"]
    far = stage.framing(extent)
    issues, keys = [], key_frames(header, beats)
    with stage.stage(effects=[stage.Effect(compiled.pack())], eye=far[0], target=far[1],
                     figures=_beside(extent), check_cancelled=check_cancelled) as shot:
        stages, shown, change = {}, {}, {}

        def film(frame, size, *, eye, target, empty=False, **options):
            """The camera goes along with an effect that travels. `empty` leaves the effect out."""
            at = travelled(header, frame)
            eye, target = (tuple(np.add(point, at).tolist()) for point in (eye, target))
            return shot(-1 if empty else frame, *size, eye=eye, target=target, **options)

        def nothing(frame, size, **options):
            key = travelled(header, frame), size, *(options[name] for name in sorted(options))
            if key not in stages:
                stages[key] = _pixels(film(frame, size, empty=True, **options))
            return stages[key]

        def changed(frame, picture, size, **options):
            return np.abs(_pixels(picture) - nothing(frame, size, **options)).max(-1)

        away = dict(eye=far[0], target=far[1])
        extent = room(np.max([changed(f, film(f, TINY, **away), TINY, **away) for f in keys], 0), extent)
        eye, target = stage.framing(extent)
        front = dict(eye=eye, target=target, figures=_beside(extent))
        views = {
            "SIDE": {**front, "eye": (eye[2], eye[1], 0.0)},
            "TOP": {**front, "eye": (0.0, math.hypot(eye[1], eye[2]), 0.01), "target": (0.0, 0.0, 0.0)},
            "DAY": {**front, "daylight": 1.0},
        }

        def look(frame):
            shown[frame] = film(frame, WIDE, **front)
            change[frame] = changed(frame, shown[frame], WIDE, **front)

        begun = time.monotonic()
        for frame in keys:
            look(frame)
        pace = (time.monotonic() - begun) / len(keys)
        # After the effect has ended there is nothing left of it to compare: the empty stage.
        at = {seconds: round(seconds * FPS) for seconds, _ in references}
        pairs = []
        for seconds, path in references:
            frame, over, reference = at[seconds], at[seconds] >= total, wanted(path, view)
            if view:
                size, camera = _as_filmed(view, reference)
                picture = shot(-1 if over else frame, *size, figures=front["figures"], **camera)
            else:
                picture = film(frame, WIDE, empty=over, **front)
            pairs.append((seconds, beside(reference, picture), {"reference": measure.picture(reference), "current": measure.picture(Image.open(io.BytesIO(picture)))}))
        count = int(min(total, 60, max(len(keys), TIME_FOR_MOTION / pace)))
        moving = sorted({*keys, *(round(i * (total - 1) / max(1, count - 1)) for i in range(count))})
        for frame in moving:
            if frame not in shown:
                look(frame)
        peak = max(moving, key=lambda f: int(change[f].sum()))
        poses = sorted({peak, *(min(keys, key=lambda f, w=wanted: abs(f - w)) for wanted in (total * 0.25, total * 0.75))})
        angles = [Picture(f"{name} F{frame:03}", film(frame, WIDE, **view)) for name, view in views.items() for frame in poses]
        hero = film(peak, (1280, 720), **front)
        spent = {frame: milliseconds(film(frame, TINY, counting=True, **front)) for frame in {*keys, peak}}
        dearest = max(spent, key=lambda frame: (spent[frame], -frame))
        if spent[dearest] > ALLOWED:
            shares = sorted(((milliseconds(film(dearest, TINY, counting=True, only=layer["id"], **front)), layer) for layer in layers
                             if layer["kind"] not in ("light", "shake")), key=lambda row: -row[0])[:3]
            issues.append({"code": "COSTLY", "layerId": shares[0][1]["id"], "what": tr(
                "第 {seconds} 秒最重：{spent}，超过 60 帧每秒时一帧时间的一半。最重的图层：{layers}。让这些图层少重叠一些、体积小一些，或在游戏里调低播放画质",
                seconds=round(dearest / FPS, 1), spent=spending(spent[dearest]),
                layers="、".join(tr("「{name}」{ms} 毫秒", name=layer["name"], ms=f"{ms:.1f}") for ms, layer in shares))})

        def shows(layer, draws, frame, daylight):
            """A layer that bends what is behind it changes nothing on an empty stage: it is compared with the rest."""
            bends = any((d.get("look") or {}).get("blend") == "refract" for _, d in draws)
            by = {**front, "daylight": daylight}
            alone = film(frame, SMALL, **by, **({} if bends else {"only": layer["id"]}))
            rest = _pixels(film(frame, SMALL, **by, without=layer["id"])) if bends else nothing(frame, SMALL, **by)
            return bool((np.abs(_pixels(alone) - rest) > SEEN).any())

        for layer in layers:
            draws = [(phase["id"], d) for phase in header["phases"] for d in phase["draws"] if d["layer"] == layer["id"]]
            if draws and draws[0][1]["type"] == "shake":
                continue
            # A dark layer, such as a stain on the ground, only stands out by day.
            if not draws or not any(shows(layer, draws, f, light) for light in (0.0, 1.0) for f in _layer_frames(header, draws)):
                issues.append({"code": "LAYER_UNSEEN", "layerId": layer["id"],
                               "what": tr("图层「{name}」在采样的时刻看不见", name=layer["name"])})
        for layer in layers:
            if layer["kind"] == "volume" and layer["field"]["type"] == "simulated":
                name, _ = gas.remember(layer["size"], layer["field"])
                share = gas.at_sides(name)
                if share > SIDES:
                    issues.append({"code": "GAS_AT_SIDES", "layerId": layer["id"], "what": tr(
                        "图层「{name}」的气体顶到了盒子侧面，{share}% 的侧壁上还有气体，会看出直边。把盒子加宽，或缩小气源、减小向外的速度",
                        name=layer["name"], share=round(100 * share))})
    if count < min(total, 60):
        log(tr("这台电脑渲染一帧需要 {seconds} 秒，动态预览只取 {n} 帧", seconds=round(pace, 1), n=len(moving)))

    visible = {f: float((change[f] > SEEN).mean()) for f in moving}
    blown = {f: float((_pixels(shown[f]).min(-1) >= 250).mean()) for f in moving}
    blocked = max(visible.values()) == 0
    if blocked:
        issues.append({"code": "NOTHING_SEEN", "layerId": "", "what": tr("整段预览里什么都看不见")})
    long_blown = [f for f in moving if blown[f] > 0.12]
    if len(long_blown) > max(1, 0.2 * len(moving)):
        issues.append({"code": "BLOWN_OUT", "layerId": "", "what": tr(
            "有 {n} 个采样时刻超过八分之一的画面是纯白，看不出形状", n=len(long_blown))})
    if not header["phases"][-1]["loop"] and visible[moving[-1]] > 0.02:
        issues.append({"code": "CUT_OFF", "layerId": "", "what": tr(
            "最后一帧还有 {share}% 的画面没有消失，结束时会突然断掉", share=round(100 * visible[moving[-1]], 1))})

    def save(name, data):
        (folder / name).write_bytes(data)
        return str(folder / name)

    frames = [Image.open(io.BytesIO(shown[f])).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS) for f in moving]
    gaps = [b - a for a, b in zip(moving, moving[1:])] + [1]
    motion = io.BytesIO()
    frames[0].save(motion, "WEBP", save_all=True, append_images=frames[1:], duration=[round(1000 * g / FPS) for g in gaps],
                   loop=0, quality=88, method=2)
    compared = [Picture(f"{seconds:g} s", pair) for seconds, pair, _ in pairs]
    return {
        "moments": [{"seconds": round(f / FPS, 2), "path": save(f"moment-{f:04}.png", shown[f])} for f in keys],
        "pairs": [{"seconds": seconds, "path": save(f"pair-{i:02}.png", pair), "measured": measured} for i, (seconds, pair, measured) in enumerate(pairs)],
        "comparePath": save("compare.png", sheet(compared, columns=6, across=2304)) if compared else None,
        "heroPath": save("stage.png", hero), "motionPath": save("sequence.webp", motion.getvalue()),
        "sheetPath": save("moments.png", sheet([Picture(f"{f / FPS:.2f} s  F{f}", shown[f]) for f in keys])),
        "anglesPath": save("angles.png", sheet(angles)),
        "keyFrames": keys, "peakFrame": peak, "totalFrames": total, "blocked": blocked, "issues": issues,
        "notes": list(header["notes"]), "cost": {**cost(header), "milliseconds": round(spent[dearest], 2)},
    }
