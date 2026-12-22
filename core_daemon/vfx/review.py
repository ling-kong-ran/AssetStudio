"""Pictures and measurements of one effect, for the person who confirms it and for the model that revises it.

The measurements only say what can be measured on any effect: whether something shows, whether every layer does, how
long the picture is blown out, whether a finished effect really ends and what it costs. Whether it looks right is
judged by looking at the pictures.
"""

from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image

from ..i18n import tr
from . import stage
from .design import Picture, sheet
from .schema import FPS

WIDE = (640, 360)
SMALL = (320, 180)
KEYS = 12
TIME_FOR_MOTION = 90  # seconds; a computer without a graphics card gets fewer pictures of the movement
SEEN = 6  # of 255: a smaller difference to the empty stage is not visible


def starts(header) -> dict[str, int]:
    """First preview frame of every phase."""
    out, at = {}, 0
    for phase in header["phases"]:
        out[phase["id"]] = at
        at += phase["frames"] * phase["repeats"]
    return out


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


def cost(header) -> dict[str, int]:
    """What the busiest phase asks of a graphics card."""
    rows = []
    for phase in header["phases"]:
        kinds = {k: [d for d in phase["draws"] if d["type"] == k] for k in ("instances", "strips", "volume", "light")}
        rows.append({"drawCalls": len(kinds["instances"]) + len(kinds["strips"]) + sum(d["count"] for d in kinds["volume"]),
                     "pieces": sum(d["count"] for d in kinds["instances"]),
                     "volumes": sum(d["count"] for d in kinds["volume"]), "lights": sum(d["count"] for d in kinds["light"])})
    return max(rows, key=lambda r: (r["volumes"], r["drawCalls"]))


def capture(compiled, folder, *, layers, beats=(), check_cancelled=lambda: None, log=lambda text: None) -> dict:
    """`layers` are the visible layers of the design. Writes the pictures into `folder` and returns their paths, the
    frames they show and the checks."""
    header = compiled.header
    total, extent = header["total"], header["extent"]
    eye, target = stage.framing(extent)
    away = (eye[2] ** 2 + eye[1] ** 2) ** 0.5
    side = 0.75 * max(extent[0], 1.2) + 0.6
    views = {
        "SIDE": dict(eye=(eye[2], eye[1], 0.0), target=target),
        "TOP": dict(eye=(0.0, away, 0.01), target=(0.0, 0.0, 0.0)),
        "DAY": dict(eye=eye, target=target, daylight=1.0),
    }
    issues, keys = [], key_frames(header, beats)
    with stage.stage(effects=[stage.Effect(compiled.pack())], eye=eye, target=target,
                     figures=[(side, 0.4), (-side, -0.4)], check_cancelled=check_cancelled) as shot:
        empty = _pixels(shot(-1, *WIDE))
        begun = time.monotonic()
        shown = {frame: shot(frame, *WIDE) for frame in keys}
        pace = (time.monotonic() - begun) / len(keys)
        count = int(min(total, 60, max(len(keys), TIME_FOR_MOTION / pace)))
        moving = sorted({*keys, *(round(i * (total - 1) / max(1, count - 1)) for i in range(count))})
        for frame in moving:
            if frame not in shown:
                shown[frame] = shot(frame, *WIDE)
        change = {f: np.abs(_pixels(png) - empty).max(-1) for f, png in shown.items()}
        peak = max(moving, key=lambda f: int(change[f].sum()))
        poses = sorted({peak, *(min(keys, key=lambda f, w=wanted: abs(f - w)) for wanted in (total * 0.25, total * 0.75))})
        angles = [Picture(f"{name} F{frame:03}", shot(frame, *WIDE, **view)) for name, view in views.items() for frame in poses]
        hero = shot(peak, 1280, 720)

        nothing = _pixels(shot(-1, *SMALL))

        def shows(layer, draws, frame):
            """A layer that bends what is behind it changes nothing on an empty stage: it is compared with the rest."""
            bends = any((d.get("look") or {}).get("blend") == "refract" for _, d in draws)
            alone = shot(frame, *SMALL, **({} if bends else {"only": layer["id"]}))
            rest = _pixels(shot(frame, *SMALL, without=layer["id"])) if bends else nothing
            return bool((np.abs(_pixels(alone) - rest) > SEEN).any())

        for layer in layers:
            draws = [(phase["id"], d) for phase in header["phases"] for d in phase["draws"] if d["layer"] == layer["id"]]
            if draws and draws[0][1]["type"] == "shake":
                continue
            if not draws or not any(shows(layer, draws, f) for f in _layer_frames(header, draws)):
                issues.append({"code": "LAYER_UNSEEN", "layerId": layer["id"],
                               "what": tr("图层「{name}」在采样的时刻看不见", name=layer["name"])})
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
    return {
        "heroPath": save("stage.png", hero), "motionPath": save("sequence.webp", motion.getvalue()),
        "sheetPath": save("moments.png", sheet([Picture(f"{f / FPS:.2f} s  F{f}", shown[f]) for f in keys])),
        "anglesPath": save("angles.png", sheet(angles)),
        "keyFrames": keys, "peakFrame": peak, "totalFrames": total, "blocked": blocked, "issues": issues,
        "notes": list(header["notes"]), "cost": cost(header),
    }
