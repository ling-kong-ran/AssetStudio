"""Evidence and technical measurements from the production viewport."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...i18n import tr
from .render import stage


TECHNICAL_AXES = {
    "coverage": tr("画面占比"), "framing": tr("边界裁切"), "motion": tr("有效动态"),
    "contrast": tr("多场景对比度"), "lifecycle": tr("生命周期"), "budget": tr("绘制预算"),
}


def pick_frames(frames: int, event: int | None = None) -> list[int]:
    """Include the wind-up, adjacent impact frames, recoil, tail and both endpoints."""
    stop = frames - 1
    picked = {0, stop}
    if event is not None:
        picked.update(max(0, min(stop, event + k)) for k in (-2, 0, 1, 4, 9))
    while len(picked) < min(16, frames):
        values = sorted(picked)
        lo, hi = max(zip(values, values[1:]), key=lambda x: x[1] - x[0])
        picked.add((lo + hi) // 2)
    return sorted(picked)


def _measure(im, meta):
    rgb = np.asarray(im, dtype=np.int16)
    bg = meta["background"]
    delta = np.abs(rgb - np.array([bg >> 16, (bg >> 8) & 255, bg & 255], dtype=np.int16)).max(axis=2)
    mask = delta > 18
    border = mask.copy()
    border[2:-2, 2:-2] = False
    visible = int(mask.sum())
    return {
        "area": round(float(mask.mean()), 5),
        "border": int(border.sum()),
        "hot": round(float((rgb.min(axis=2) >= 249).sum()) / max(visible, 1), 5),
        "energy": round(float(delta.mean()), 4),
        "calls": int(meta["calls"]),
        "triangles": int(meta["triangles"]),
    }


def technical(images, measures, extra, design, frames):
    """Check six measurable properties of the playback."""
    from ...i18n import tr

    diffs = []
    previous = None
    for image in images:
        arr = np.asarray(image, dtype=np.int16)
        if previous is not None:
            diffs.append(float((np.abs(arr - previous).max(axis=2) > 12).mean()))
        previous = arr
    all_stats = measures + extra
    peak = max(m["area"] for m in measures)
    peak_energy = max(m["energy"] for m in measures)
    motion = sum(d > max(0.00025, peak * 0.012) for d in diffs)
    active = sum(m["area"] > max(peak * 0.04, 0.0009) for m in measures)
    clipping = max(m["border"] for m in measures)
    side_area = max(m["area"] for m in extra[:2])
    daytime = max(m["area"] for m in extra[2:])
    visible = [m for m in all_stats if m["area"] > max(peak * 0.1, 0.001)]
    burn = max((m["hot"] for m in visible), default=1)
    calls = max(m["calls"] for m in measures)
    triangles = max(m["triangles"] for m in measures)
    residual = measures[-1]["energy"] / max(peak_energy, 0.01)
    if design["loop"]:
        seam = np.abs(np.asarray(images[-1], dtype=np.int16) - np.asarray(images[0], dtype=np.int16))
        residual = float((seam.max(axis=2) > 12).mean()) / max(0.001, max(diffs))
    issues = []
    scores = {}

    def grade(key, good, usable, reason):
        scores[key] = 5 if good else 3 if usable else 0
        if not good:
            issues.append(reason)

    grade("coverage", 0.032 <= peak <= 0.57, 0.009 <= peak <= 0.7, tr("主视角可见面积过小或占满画面"))
    grade("framing", clipping <= 5, clipping <= 28, tr("主视角有明显的画面裁切"))
    grade(
        "motion",
        motion >= len(diffs) * 0.62 and active >= 4,
        motion >= 3 and active >= 3,
        tr("起势、命中或余韵的有效动态不足"),
    )
    grade(
        "contrast",
        burn <= 0.10 and daytime > peak * 0.17 and side_area > peak * 0.08,
        burn <= 0.28 and daytime > peak * 0.04 and side_area > peak * 0.025,
        tr("高光过曝，或换视角、换底色后轮廓丢失"),
    )
    grade(
        "lifecycle",
        residual <= (0.82 if design["loop"] else 0.07),
        residual <= (1.25 if design["loop"] else 0.23),
        tr("循环接缝或尾帧残留过强"),
    )
    grade(
        "budget",
        calls <= 64 and triangles <= 110000,
        calls <= 96 and triangles <= 180000,
        tr("绘制调用或三角面数量偏高"),
    )
    return {
        "axes": scores,
        "points": sum(scores.values()),
        "blocked": min(scores.values()) == 0,
        "issues": issues,
        "peakArea": peak,
        "peakEnergy": peak_energy,
        "activeFrames": active,
        "movingPairs": motion,
        "maxBorder": clipping,
        "hotFraction": burn,
        "calls": calls,
        "triangles": triangles,
        "residual": round(residual, 4),
        "samples": dict(zip(map(str, frames), measures)),
    }


def _panel(tiles, labels, columns, size, title):
    gap, bar, header = 5, 30, 50
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * (size + gap) + gap, header + rows * (size + gap + bar)), "#090d12")
    pen = ImageDraw.Draw(sheet)
    pen.text((14, header // 2), title, fill="#bdc4cd", font=ImageFont.load_default(size=20), anchor="lm")
    for i, image in enumerate(tiles):
        x, y = gap + (i % columns) * (size + gap), header + (i // columns) * (size + bar + gap)
        sheet.paste(image, (x, y))
        pen.text(
            (x + 6, y + size + bar // 2),
            labels[i],
            fill="#b7c5d1",
            font=ImageFont.load_default(size=17),
            anchor="lm",
        )
    return sheet


def frame_durations(count: int) -> list[int]:
    """Quantize absolute timestamps so playback drifts by at most half a millisecond."""
    return [round(1000 * (i + 1) / 30) - round(1000 * i / 30) for i in range(count)]


def representative_frames(count: int, event: int | None, peak: int) -> list[int]:
    frames = pick_frames(count, event)
    if peak in frames:
        return frames
    fixed = {0, count - 1, event, (event or 0) + 1}
    nearest = min((f for f in frames if f not in fixed), key=lambda f: abs(f - peak))
    return sorted([f for f in frames if f != nearest] + [peak])


def motion_frames(images, event: int | None, peak: int) -> list[int]:
    """Keep the regular clock and add brief changes that fall between samples.

    The extra frames are determined by the error of a linear interpolation
    between photographed neighbours. This also exposes one-frame glitches
    or a discontinuity otherwise hidden by the sampling interval.
    """
    count = len(images)
    selected = representative_frames(count, event, peak)
    if len(selected) == count:
        return selected
    strip = np.array([np.asarray(im.resize((60, 60), Image.Resampling.BOX)) for im in images], dtype=np.float32)
    while len(selected) < min(20, count):
        candidates = []
        for left, right in zip(selected, selected[1:]):
            if right == left + 1:
                continue
            for frame in range(left+1, right):
                t = (frame-left)/(right-left)
                predicted = strip[left]*(1.-t) + strip[right]*t
                delta = np.abs(strip[frame] - predicted).max(axis=2)
                error = float(np.sqrt(np.mean(delta*delta)))
                candidates.append((error, frame))
        selected.append(max(candidates)[1])
        selected.sort()
    return selected


def study_poses(count: int, event: int | None, peak: int) -> list[int]:
    """Choose four distinct poses without dropping contact or peak exposure."""
    last = count - 1
    hit = peak if event is None else max(0, min(last, event))
    poses = {hit, peak, round(hit*.56), round(hit+.49*(last-hit))}
    if len(poses) < min(4, count):
        # Event and peak often coincide. Prefer the recovery over another
        # nearly identical flash. Preserve all available poses in tiny clips.
        poses.add(min(last, hit + max(1, round((last-hit)*.195))))
    while len(poses) < min(4, count):
        poses.add(max(range(count), key=lambda f: min(abs(k-f) for k in poses)))
    return sorted(poses)


def capture(ctx, graph: dict[str, Any], color: str, *, software=False):
    d = graph["design"]
    frames = list(range(d["frames"]))
    directory = ctx.new_dir()
    images, measures, alt, extra, alt_names = [], [], [], [], []
    with stage(graph, color, ctx, software=software) as render:
        for f in frames:
            im, meta = render(f, "play", 360)
            images.append(im)
            measures.append(_measure(im, meta))
        peak = max(range(len(frames)), key=lambda i: measures[i]["energy"])
        a = peak if d.get("event") is None else min(len(frames)-1, max(0, d["event"]))
        poses = study_poses(len(frames), a, peak)
        by_view = {}
        for f in poses:
            for view in ("side", "top", "day", "stage"):
                im, meta = render(f, view, 448)
                alt.append(im)
                alt_names.append(f"{view.upper()}   F{f:03}")
                if view != "stage":
                    by_view[view, f] = _measure(im, meta)
        # Contrast checks retain their original side and top slots. Include
        # the entire daylight sequence in highlight and readability checks.
        extra.extend((by_view["side", a], by_view["top", peak]))
        extra.extend(by_view["day", f] for f in poses)
        hero, _ = render(frames[peak], "stage", 768)
    score = technical(images, measures, extra, d, frames)
    selected = motion_frames(images, d.get("event"), peak)
    sheet = _panel(
        [images[i] for i in selected],
        [f"F{f:03}   {f / 30:.2f}s" for f in selected],
        4,
        360,
        f"{d['frames']} FRAMES   /   30 FPS   /   {'LOOP' if d['loop'] else 'ONE SHOT'}",
    )
    angles = _panel(alt, alt_names, 4, 448, "SIDE   /   OVERHEAD   /   LIGHT BACKGROUND   /   STAGE")
    paths = {
        k: directory / v
        for k, v in (
            ("sheetPath", "contact_sheet.png"),
            ("anglesPath", "angles.png"),
            ("heroPath", "stage.png"),
            ("motionPath", "sequence.webp"),
        )
    }
    for name, img in (("sheetPath", sheet), ("anglesPath", angles), ("heroPath", hero)):
        img.save(paths[name], compress_level=3)
    durations = frame_durations(len(frames))
    images[0].save(
        paths["motionPath"],
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        format="WEBP",
        method=2,
        quality=93,
    )
    return {
        **{k: str(v) for k, v in paths.items()},
        "frames": frames,
        "sheetFrames": selected,
        "poseFrames": poses,
        "fps": 30,
        "peakFrame": frames[peak],
        "technical": score,
        "render": "studio-webgl",
        "device": "software" if software else "default",
    }
