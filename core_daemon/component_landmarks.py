"""Advisory counts of explicitly requested colour details within foreground regions."""

from __future__ import annotations

import math
import re

import numpy as np
from scipy import ndimage as ndi

_LABELS = {"iso": "斜视图", "top": "俯视图", "front": "正视图", "right": "右视图"}


def validate_landmarks(value):
    """Validate the JSON contract. An empty list explicitly clears the checks."""
    if not isinstance(value, list) or len(value) > 32:
        raise ValueError("请提供最多 32 项的列表")
    names = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"name", "color", "views"}:
            raise ValueError("每项只需 name、color 和 views")
        name, color, views = item["name"], item["color"], item["views"]
        if not isinstance(name, str) or not name.strip() or len(name) > 160:
            raise ValueError("name 需要 1 至 160 字的细节名称")
        key = name.strip().casefold()
        if key in names:
            raise ValueError("细节名称不能重复")
        names.add(key)
        if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("color 需要 #RRGGBB 十六进制颜色")
        if not isinstance(views, dict) or not views or views.keys() - _LABELS.keys():
            raise ValueError("views 仅填写应当可见的视角，可选 iso、top、front、right")
        for region in views.values():
            if not isinstance(region, list) or len(region) != 5:
                raise ValueError("每个视角需要 [左, 上, 右, 下, 数量]")
            left, top, right, bottom, count = region
            if (
                any(type(v) not in (int, float) or not 0 <= v <= 1 for v in region[:4])
                or left >= right
                or top >= bottom
            ):
                raise ValueError("区域需在主体的 0 至 1 范围内，左小于右，上小于下")
            if type(count) is not int or not 1 <= count <= 32:
                raise ValueError("数量需为 1 至 32 的整数，遮挡视角请省略")


def _near_colour(rgb, color):
    """Compare chromatic direction separately from brightness under lighting changes."""
    target = np.array(list(bytes.fromhex(color[1:])), dtype=np.float32)
    pixels = rgb.astype(np.float32)
    tint = target - target.mean()
    strength = np.linalg.norm(tint)
    if strength < 24:
        # Hue is unstable close to grey. Use channel distance instead.
        return np.max(np.abs(pixels - target), axis=2) <= 32
    chroma = pixels - pixels.mean(axis=2, keepdims=True)
    length = np.linalg.norm(chroma, axis=2)
    return (
        ((chroma @ tint) >= math.cos(math.radians(14)) * strength * length)
        & (length >= max(14, 0.32 * strength))
        & (length <= 1.7 * strength + 10)
        & (np.abs(pixels.max(axis=2) - target.max()) <= max(35, 0.55 * target.max()))
    )


def _measure(view, color, region):
    if view is None:
        return None
    rgb, mask = view
    y, x = np.nonzero(mask)
    if len(x) < 16:
        return None
    x0, y0 = int(x.min()), int(y.min())
    width, height = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    left, top, right, bottom = (
        math.ceil(v * size - 0.5) for v, size in zip(region, (width, height) * 2)
    )
    if min(right - left, bottom - top) < 3:
        return None
    box = np.s_[y0 + top : y0 + bottom, x0 + left : x0 + right]
    hits = _near_colour(rgb[box], color) & mask[box].astype(bool, copy=False)

    # Close narrow breaks caused by specular highlights. Count only actual
    # matching pixels as evidence, never the pixels introduced by closing.
    radius = max(1, min(6, round(0.01 * min(width, height))))
    kernel = np.ones((2 * radius + 1,) * 2, dtype=bool)
    closed = ndi.binary_closing(np.pad(hits, radius), structure=kernel)
    labels, _ = ndi.label(closed[radius:-radius, radius:-radius], np.ones((3, 3)))
    sizes = np.bincount(labels[hits])
    min_pixels = max(6, round(width * height * 0.0003))
    matches = []
    for label, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        if sizes[label] < min_pixels or min(xs.stop - xs.start, ys.stop - ys.start) < 2:
            continue
        matches.append(
            {
                "bboxPx": [
                    x0 + left + xs.start,
                    y0 + top + ys.start,
                    xs.stop - xs.start,
                    ys.stop - ys.start,
                ],
                "pixelCount": int(sizes[label]),
            }
        )
    return matches


def landmark_report(views, landmarks):
    """Count visible details only in requested subject-relative xyxy regions."""
    validate_landmarks(landmarks)
    measurements, issues = [], []
    for item in landmarks:
        name, color = item["name"].strip(), item["color"]
        for key, spec in item["views"].items():
            region, expected = spec[:4], spec[4]
            matches = _measure(views.get(key), color, region)
            count = None if matches is None else len(matches)
            measurements.append(
                {
                    "name": name,
                    "color": color,
                    "view": key,
                    "region": region,
                    "expected": expected,
                    "count": count,
                    "status": "consistent" if count == expected else "advisory",
                    "matches": matches or [],
                }
            )
            if count != expected:
                evidence = "区域不足，无法计数" if count is None else f"检测到 {count} 处近色轮廓"
                issues.append(
                    {
                        "view": key,
                        "name": name,
                        "message": (
                            f"{_LABELS[key]}「{name}」在主体区域 {region} 预计有 {expected} 处"
                            f" {color} 细节，{evidence}。请核对遮挡、反光和实际数量。"
                        ),
                    }
                )
    return {
        "status": "advisory" if issues else "consistent",
        "measurements": measurements,
        "issues": issues,
    }
