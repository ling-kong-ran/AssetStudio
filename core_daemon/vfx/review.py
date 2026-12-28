"""Pictures and measurements of one effect, for the person who confirms it and for the model that revises it.

The measurements only say what can be measured on any effect: whether something shows, whether every layer does, how
long the picture is blown out, whether a finished effect really ends and what it costs. Whether it looks right is
judged by looking at the pictures.
"""

from __future__ import annotations

import io
import json
import math
import time
from bisect import bisect_left
from contextlib import contextmanager

import numpy as np
from PIL import Image

from ..const import const
from ..i18n import tr
from . import against, gas, measure, stage
from ..designing import ON_SHEET, Picture, sheet
from .schema import FPS

WIDE = (640, 360)
SMALL = (320, 180)
TINY = (160, 90)
OVERVIEW = 12  # evenly spread samples in addition to requested moments and short intervals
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
    begin, at = 0, np.zeros(3)
    for phase in header["phases"]:
        lasts = phase["frames"] * phase["repeats"]
        begin += lasts
        at -= np.multiply(phase["travel"], min(lasts, max(0, begin - frame)) / FPS)
    return tuple(float(x) for x in at)


def key_frames(header, beats=(), *, at=()) -> list[int]:
    """Absolute frames of the preview. Include a frame on either side of each stated time, and look
    inside every draw interval of the first turn that these and the evenly spaced pictures miss."""
    begin, last = starts(header), header["total"] - 1
    named = {*begin.values(), *at, *(begin[m["phase"]] + m["frame"] for m in [*header["markers"].values(), *beats])}
    chosen = {f + step for f in named for step in (-1, 0, 1) if 0 <= f + step <= last}
    chosen.update(against.evenly(header["total"], OVERVIEW))
    order = sorted(chosen)
    for phase in header["phases"]:
        for draw in phase["draws"]:
            for a, b in draw.get("intervals", [(draw["first"], draw["first"] + draw["frames"] - 1)]):
                first, end = begin[phase["id"]] + a, min(last, begin[phase["id"]] + b)
                if first > end:
                    continue
                if end - first <= 1:
                    chosen.update((first, end))
                elif order[bisect_left(order, first + 1)] >= end:
                    chosen.add((first + end) // 2)
    return sorted(chosen)


def _pixels(png):
    with Image.open(io.BytesIO(png)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.int16)


def _layer_frames(header, draws):
    """Sample each populated interval separately, including isolated frames and loop repeats."""
    begin = starts(header)
    phases = {p["id"]: p for p in header["phases"]}
    result = set()
    for phase, draw in draws:
        for n in range(phases[phase]["repeats"]):
            offset = begin[phase] + n * phases[phase]["frames"]
            for first, last in draw.get("intervals", [(draw["first"], draw["first"] + draw["frames"] - 1)]):
                result.update(offset + round(first + (last - first) * share) for share in (0.5, 0.2, 0.8))
    return sorted(f for f in result if f < header["total"])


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


def _compared(held, save, private) -> dict:
    """What came out against the reference videos, as `capture` returns it."""
    telling = [Picture(f"{m.seconds:g} s", against.pair(m)) for one in held for m in one.moments if m.telling]
    close = [Picture(f"{m.seconds:g} s", against.pair(m)) for one in held for m in one.moments if not m.telling]
    marked, alone = [picture for one in held for picture in one.shown], [picture for one in held for picture in one.alone]
    layers = [row for one in held for row in one.layers]
    return {
        "pairs": [{"seconds": m.seconds, "reference": measure.picture(m.reference), "current": measure.picture(m.current)}
                  for one in held for m in one.moments if m.telling],
        "filmed": [{"film": i, "seconds": m.seconds, "path": save(f"film-{i}-{m.frame:04}.png", against.encoded(m.current))}
                   for i, one in enumerate(held) for m in one.moments if m.telling],
        "comparePath": save("compare.png", sheet(telling, columns=6, across=2304)) if telling else None,
        "closePath": save("close.png", sheet(close)) if close else None,
        "differencePath": save("differences.png", sheet(marked, columns=1)) if marked else None,
        "differences": [row for one in held for row in one.told],
        "motion": [one.moved for one in held if one.moved],
        "alonePath": private("alone.png", sheet(alone)) if alone else None,
        "layersPath": private("layers.json", json.dumps(layers).encode("ascii")) if layers else None,
    }


class _Standing:
    """An effect on its stage, photographed as large as it shows. `front` is the camera for it once `fit` has looked how far it reaches."""

    def __init__(self, shot, header):
        self.shot, self.header, self.front, self._stages = shot, header, {}, {}

    def film(self, frame, size, *, eye, target, empty=False, **options):
        """The camera goes along with an effect that travels. `empty` leaves the effect out."""
        at = travelled(self.header, frame)
        eye, target = (tuple(np.add(point, at).tolist()) for point in (eye, target))
        return self.shot(-1 if empty else frame, *size, eye=eye, target=target, **options)

    def nothing(self, frame, size, **options):
        at = travelled(self.header, frame)
        key = size, tuple(sorted(options.items()))
        if key not in self._stages or self._stages[key][0] != at:
            # Cache the current position per camera. A travelling shot must not retain a full empty
            # image for every frame it has passed through.
            self._stages[key] = at, _pixels(self.film(frame, size, empty=True, **options))
        return self._stages[key][1]

    def changed(self, frame, picture, size, **options):
        return np.abs(_pixels(picture) - self.nothing(frame, size, **options)).max(-1)

    def fit(self, keys, matching=()) -> None:
        """Looks how far the effect reaches in the pictures of these frames; the camera goes as near as that allows."""
        (eye, target), extent = stage.framing(self.header["extent"]), self.header["extent"]
        away = dict(eye=eye, target=target, coverage=True)
        change = np.zeros(TINY[::-1], np.int16)
        for frame in keys:
            np.maximum(change, self.changed(frame, self.film(frame, TINY, **away), TINY, **away), out=change)
        # A light, a shadow or a bend in the background may be the whole effect. Include
        # their contribution in that case. Otherwise a pool of light on the stage reaching
        # the bottom of the frame would keep pushing the subject away from the viewer.
        isolated = bool((change > SEEN).any())
        if not isolated:
            away.pop("coverage")
            change.fill(0)
            for frame in keys:
                np.maximum(change, self.changed(frame, self.film(frame, TINY, **away), TINY, **away), out=change)
        self.extent = room(change, extent)
        eye, target = stage.framing(self.extent)
        # Brightness-weighted bounds can miss a thin end, a fold near the lens or a whole
        # section below the ground. Check the result at the actual projection. Stop at the
        # sphere enclosing the compiled bounds, even for a screen-wide change of lighting.
        far = math.hypot(extent[0], max(abs(self.header.get("low", 0) - target[1]), abs(extent[1] - target[1])))
        far /= math.sin(math.radians(stage.FOV / 2))
        distance = math.dist(eye, target)
        direction = np.subtract(eye, target) / distance
        while distance < far:
            options = dict(eye=eye, target=target, coverage=isolated)
            for frame in keys:
                delta = self.changed(frame, self.film(frame, TINY, **options), TINY, **options)
                if np.any(delta[[0, -1], :] > SEEN) or np.any(delta[:, [0, -1]] > SEEN):
                    break
            else:
                break
            distance = min(far, distance * 1.2)
            eye = tuple((target + distance * direction).tolist())
        travelling = any(any(p["travel"]) for p in self.header["phases"])
        phases = [{k: p[k] for k in ("frames", "repeats", "travel")} for p in self.header["phases"]] if travelling else []
        self.fitted = dict(eye=list(eye), target=list(target), phases=phases)
        self.camera = common_camera(self.fitted, matching)
        self.front = {key: tuple(self.camera[key]) for key in ("eye", "target")}


def common_camera(current, matching):
    """Use the current camera path. Back away just enough to contain the other viewing cones.
    Travel is piecewise linear, so the largest displacement occurs at a phase boundary."""
    def knots(camera):
        yield 0
        at = 0
        for phase in camera["phases"]:
            at += phase["frames"] * phase["repeats"]
            yield at

    def aim(camera, frame):
        return np.add(camera["target"], travelled(camera, frame))

    base = distance = math.dist(current["eye"], current["target"])
    for other in matching:
        shift = max(math.dist(aim(current, f), aim(other, f)) for f in {*knots(current), *knots(other)})
        distance = max(distance, math.dist(other["eye"], other["target"]) + shift / math.sin(math.radians(stage.FOV / 2)))
    if distance == base:
        return current
    eye = current["target"] + np.subtract(current["eye"], current["target"]) * (distance / base)
    return {**current, "eye": eye.tolist()}


def retakes(compiled, camera, frames, check_cancelled, record=None):
    """Same world camera for an earlier version. Beyond its end show the empty stage, never its last pose."""
    total = compiled.header["total"]
    front = {key: tuple(camera[key]) for key in ("eye", "target")}
    with _on_stage(compiled, check_cancelled) as standing:
        standing.header = camera
        def one(frame):
            check_cancelled()
            return standing.film(frame, WIDE, **front, empty=frame >= total)

        kept = {f: one(f) for f in sorted(frames)}
        if record is not None:
            record((against.opened(kept[f] if f in kept else one(f)) for f in range(total)), total, FPS)
        return kept


@contextmanager
def _on_stage(compiled, check_cancelled):
    extent = compiled.header["extent"]
    eye, target = stage.framing(extent)
    with stage.stage(effects=[stage.Effect(compiled.pack())], eye=eye, target=target, check_cancelled=check_cancelled) as shot:
        yield _Standing(shot, compiled.header)


def samples(compiled, keys, check_cancelled, *, view=None):
    """One player for the whole sequence, in frame order and then camera order. Camera coordinates are absolute."""
    with _on_stage(compiled, check_cancelled) as standing:
        if view is None:
            standing.fit(keys)
        cameras = view if isinstance(view, list) else [view]
        for frame in keys:
            for camera in cameras:
                check_cancelled()
                if camera is None:
                    yield frame, standing.film(frame, WIDE, **standing.front)
                else:
                    options = dict(camera)
                    size = options.pop("size", WIDE)
                    yield frame, standing.shot(frame, *size, **options)


def moments(compiled, check_cancelled=lambda: None) -> list[tuple[float, bytes]]:
    """How a design looks now, for a model that is about to change it: (second, picture) of its key frames, seen as `capture` sees them."""
    keys = key_frames(compiled.header)
    return [(round(f / FPS, 2), image) for f, image in samples(compiled, keys, check_cancelled)]


def detail_size():
    """Use the same 1080p frame as the GPU estimate, within the configured preview budget.
    If another draw cannot add any resolution, keep the recorded full-size image."""
    limit = min(GAME, const("size.effect_preview_pixels"))
    factor = math.isqrt(limit // math.prod(WIDE))
    return tuple(side * max(1, factor) for side in WIDE)


def detail_frame(standing, frame, recorded, save):
    """One complete still at the same instant and projection, plus the pixel rectangle for inspection.
    Object coverage excludes the ground. An effect made only of light or refraction can instead be
    visible in the difference from an empty scene. No change means there is no close-up to show."""
    camera = standing.front
    coverage = standing.film(frame, WIDE, coverage=True, **camera)
    delta = standing.changed(frame, coverage, WIDE, coverage=True, **camera)
    bounds = Image.fromarray(delta > SEEN).getbbox()
    if bounds is None:
        bounds = Image.fromarray(standing.changed(frame, recorded, WIDE, **camera) > SEEN).getbbox()
    if bounds is None:
        return None
    size = detail_size()
    factor = size[0] // WIDE[0]
    picture = standing.film(frame, size, **camera) if factor > 1 else recorded
    return {"frame": frame, "path": save(f"detail-{frame:04}.png", picture),
            "bounds": [n * factor for n in bounds], "size": list(size)}


def detail_sheets(rows):
    """Label each independent crop. Coordinates are part of the evidence, never a judgement of scale."""
    for start in range(0, len(rows), ON_SHEET):
        pictures = []
        for row in rows[start:start + ON_SHEET]:
            frame = row["frame"]
            x, y, right, bottom = row["bounds"]
            w, h = row["size"]
            with Image.open(row["path"]) as original:
                image = original.crop((x, y, right, bottom))
            pictures.append(Picture(f"F{frame} {frame / FPS:.3f} s | ({x},{y}) {right-x}x{bottom-y} / {w}x{h}",
                                    against.encoded(image)))
        yield sheet(pictures, columns=min(2, len(pictures)))


def capture(compiled, folder, *, layers, beats=(), at=(), films=(), view=None, closer=(), private=None, check_cancelled=lambda: None, matching=(),
            log=lambda text: None, record=None, checks=(), stills=None) -> dict:
    """`layers` are the visible layers of the design, `at` absolute preview frames requested even if past the end,
    `films` the reference videos (against.Film), `view` how they were filmed (design.VIEW)
    if that is known, `closer` the stretches of them that whoever designs wants to see closely. `private(name, data)` keeps in place of a
    plain file what shows single layers, and returns where.
    Writes the pictures into `folder` and returns their paths, the frames they show and the checks."""
    header = compiled.header
    total = header["total"]
    details, marked = [], set(at)
    requested = {*marked, *(row["frame"] for row in checks if row["type"] == "match")}
    issues, keys = [], key_frames(header, beats, at=requested)
    gallery = sorted({*keys, *requested})
    samples, volumes = [], []

    def save(name, data):
        (folder / name).write_bytes(data)
        return str(folder / name)

    with _on_stage(compiled, check_cancelled) as standing:
        shown, strength, visible, blown = {}, {}, {}, {}
        shot, film, changed = standing.shot, standing.film, standing.changed
        standing.fit(keys, matching)
        front, eye = standing.front, standing.front["eye"]
        views = {
            "SIDE": {**front, "eye": (eye[2], eye[1], 0.0)},
            "TOP": {**front, "eye": (0.0, math.hypot(eye[1], eye[2]), 0.01), "target": (0.0, 0.0, 0.0)},
            "DAY": {**front, "daylight": 1.0},
        }

        def look(frame):
            shown[frame] = film(frame, WIDE, **front)
            delta = changed(frame, shown[frame], WIDE, **front)
            strength[frame] = int(delta.sum())
            visible[frame] = float((delta > SEEN).mean())
            blown[frame] = float((_pixels(shown[frame]).min(-1) >= 250).mean())

        begun = time.monotonic()
        for frame in keys:
            look(frame)
        pace = (time.monotonic() - begun) / len(keys)
        for frame in requested.difference(keys):
            shown[frame] = film(frame, WIDE, empty=True, **front)

        def shoot(frame, size, camera, **options):
            """After the effect has ended there is nothing left of it to compare: the empty stage."""
            over = frame >= total
            if camera is None:
                return against.opened(film(frame, WIDE, empty=over, **front, **options))
            return against.opened(shot(-1 if over else frame, *size, **camera, **options))

        def comparison(i, data):
            keep = private if private and checks[i]["target"]["type"] == "layer" else save
            return keep(f"check-{i}.png", data)

        checked = against.snapshots(checks, stills, shot, comparison)
        held = [against.hold(one, view, header, shoot, asked=closer, share=1 / len(films), check_cancelled=check_cancelled, log=log) for one in films]
        count = int(min(total, 60, max(len(keys), TIME_FOR_MOTION / pace)))
        moving = sorted({*keys, *(round(i * (total - 1) / max(1, count - 1)) for i in range(count))})
        for frame in moving:
            if frame not in shown:
                look(frame)
        if record is not None:
            # Reuse the shots already rendered for the gallery. Keep only one extra full-size frame at a time.
            record((against.opened(shown[f] if f in shown else film(f, WIDE, **front)) for f in range(total)), total, FPS)
        peak = max(moving, key=strength.__getitem__)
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

        for layer in layers:
            ident = layer["id"]
            draws = [(phase["id"], d) for phase in header["phases"] for d in phase["draws"] if d["layer"] == ident]
            if layer["kind"] == "shake":
                continue
            bends = any((d.get("look") or {}).get("blend") == "refract" for _, d in draws)
            contributions = []
            for f in _layer_frames(header, draws):
                check_cancelled()
                # Screen at low resolution, then measure at preview resolution with identical camera and seed.
                # In the light it is judged in first; what does not show there may at night or in daylight.
                for light in (None, 0.0, 1.0):
                    by = {**front, "daylight": light, **({"ruled": True} if bends else {})}
                    if not bends and light != 1.0 and changed(f, film(f, SMALL, **by, only=ident), SMALL, **by).max() <= SEEN:
                        continue
                    full = _pixels(shown[f] if light is None and f in shown and not bends else film(f, WIDE, **by))
                    less = _pixels(film(f, WIDE, **by, without=ident))
                    coverage = float((np.abs(full - less).max(-1) > SEEN).mean())
                    alone = None if bends else float((changed(f, film(f, WIDE, **by, only=ident), WIDE, **by) > SEEN).mean())
                    contributions.append(dict(frame=f, daylight=light, alone=alone, composite=coverage))
                    if coverage:
                        break
            if any(row["composite"] for row in contributions):
                status = "visible"
            elif any(row["alone"] for row in contributions):
                status = "noChange"
                issues.append({"code": "LAYER_NO_CHANGE", "layerId": ident, "what": tr(
                    "图层「{name}」单独可见，合成后在采样时刻移除它没有可见变化", name=layer["name"])})
            elif contributions:
                status = "unseen"
                issues.append({"code": "LAYER_UNSEEN", "layerId": ident,
                               "what": tr("图层「{name}」在采样的时刻看不见", name=layer["name"])})
            else:
                status = "unverified"
                issues.append({"code": "LAYER_UNVERIFIED", "layerId": ident,
                               "what": tr("图层「{name}」没有可检查的绘制时刻", name=layer["name"])})
            samples.append(dict(layer=ident, samples=contributions, status=status))
        for layer in layers:
            if layer["kind"] == "volume" and layer["field"]["type"] == "simulated":
                name, entry = gas.remember(layer["size"], layer["field"])
                share = gas.at_sides(name)
                volumes.append(dict(layer=layer["id"], method="simulated", cache=name, grid=entry["size"],
                                    frames=entry["frames"], sideFraction=share, bytes=len(gas.png(name)),
                                    voxels=math.prod(entry["size"]) * entry["frames"]))
                if share > SIDES:
                    issues.append({"code": "GAS_AT_SIDES", "layerId": layer["id"], "what": tr(
                        "图层「{name}」的气体顶到了盒子侧面，{share}% 的侧壁上还有气体，会看出直边。把盒子加宽，或缩小源头、减小向外的速度",
                        name=layer["name"], share=round(100 * share))})
            elif layer["kind"] == "volume":
                volumes.append(dict(layer=layer["id"], method=layer["field"]["type"]))
        # Keep the original recording, timing, exposure and framing for comparisons between versions.
        for frame in sorted(marked.intersection(keys)):
            check_cancelled()
            if row := detail_frame(standing, frame, shown[frame], save):
                details.append(row)
    if count < min(total, 60):
        log(tr("这台电脑渲染一帧需要 {seconds} 秒，动态预览只取 {n} 帧", seconds=round(pace, 1), n=len(moving)))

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

    frames = [Image.open(io.BytesIO(shown[f])).convert("RGB").resize((480, 270), Image.Resampling.LANCZOS) for f in moving]
    gaps = [b - a for a, b in zip(moving, moving[1:])] + [1]
    motion = io.BytesIO()
    frames[0].save(motion, "WEBP", save_all=True, append_images=frames[1:], duration=[round(1000 * g / FPS) for g in gaps],
                   loop=0, quality=88, method=2)
    pages = [save(f"moments-{i + 1}.png", sheet([Picture(f"{f / FPS:.2f} s  F{f}", shown[f]) for f in gallery[start:start + ON_SHEET]]))
             for i, start in enumerate(range(0, len(gallery), ON_SHEET))]
    return {
        "checks": checked, "contributions": samples, "volumes": volumes,
        "contactsPath": (private or save)("contacts.json", json.dumps(compiled.contacts).encode()) if compiled.contacts else None,
        "extent": list(standing.extent), "camera": standing.camera, "fitted": standing.fitted, "details": details,
        "moments": [{"seconds": round(f / FPS, 2), "path": save(f"moment-{f:04}.png", shown[f])} for f in gallery],
        **_compared(held, save, private or save),
        "heroPath": save("stage.png", hero), "motionPath": save("sequence.webp", motion.getvalue()),
        "sheetPath": pages[0], "moreSheets": pages[1:],
        "anglesPath": save("angles.png", sheet(angles)),
        "keyFrames": keys, "peakFrame": peak, "totalFrames": total, "blocked": blocked, "issues": issues,
        "notes": list(header["notes"]), "cost": {**cost(header), "milliseconds": round(spent[dearest], 2)},
    }


def profile(compiled, frames, request, check_cancelled):
    """Synchronized co-located instances. The browser reports unavailable counters as null."""
    from .particles import fits
    eye, target = stage.framing(compiled.header["extent"])
    packed, tests = compiled.pack(), []
    for item in request["counts"]:
        check_cancelled()
        n = item["instances"]
        fits("profile.counts", (n, math.ceil(len(packed) / 4)))
        with stage.stage(effects=[stage.Effect(packed)] * n, eye=eye, target=target, check_cancelled=check_cancelled) as shot:
            measured = shot.profile(frames, WIDE)
        if [sample["frame"] for sample in measured["samples"]] != frames:
            raise ValueError("profile.frames")
        times = [sample["gpuMs"] for sample in measured["samples"]]
        complete = all(t is not None and t > 0 and math.isfinite(t) for t in times)
        p95 = float(np.percentile(times, 95)) if complete else None
        tests.append({**item, **measured, "gpuP50Ms": float(np.median(times)) if complete else None, "gpuP95Ms": p95,
                      "overBudget": p95 > request["budgetMs"] if complete and "budgetMs" in request else None})
    return {"frameSize": WIDE, "eye": eye, "target": target, "budgetMs": request.get("budgetMs"), "runs": tests}
