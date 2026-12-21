"""Compare a preview mesh with its turnaround drawings, view by view.

The drawings built the mesh, so these numbers show how faithfully the script
followed them. They are not an independent score.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .quality_render import PAD, SIZE, load_scene, orbit_frame, render

# Drawing name, renderer view name, glTF axes of the drawing's u and v.
_VIEWS = (("front", "front", 0, 1), ("side", "right", 2, 1), ("back", "back", 0, 1), ("top", "top", 0, 2))
TILE = 448
# Pixels of slack on each side when judging missing and extra areas, about 0.7% of the frame.
TOLERANCE = 3


def _drawing_in_frame(mask, rgb, extent, u_axis, v_axis, sign, center, scale, size):
    """Resample a drawing into the pixel frame of the matching render."""
    h, w = mask.shape
    left, right, bottom, top = extent
    px = np.arange(size, dtype=np.float64)
    coord_u = (px - (size - 1) / 2) / scale * sign[0] + center[u_axis]
    coord_v = (px - (size - 1) / 2) / scale * sign[1] + center[v_axis]
    # Sheet frame is Blender Z-up: glTF z is -Y there, and top view v runs to the rear.
    if u_axis == 2:
        coord_u = -coord_u
    if v_axis == 2:
        coord_v = -coord_v
    column = np.floor((coord_u - left) / (right - left) * w).astype(int)
    row = np.floor((top - coord_v) / (top - bottom) * h).astype(int)
    ok = ((column >= 0) & (column < w))[None, :] & ((row >= 0) & (row < h))[:, None]
    column, row = np.clip(column, 0, w - 1), np.clip(row, 0, h - 1)
    out_mask = mask[row[:, None], column[None, :]] & ok
    out_rgb = np.where(out_mask[:, :, None], rgb[row[:, None], column[None, :]], 246).astype(np.uint8)
    return out_mask, out_rgb, (coord_u, coord_v)


def _regions(error, label, size, world):
    """Largest connected error areas as boxes in the view's own metres, ready to
    pass as a box to the modelling script."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(error.astype(np.uint8), connectivity=8)
    rows = sorted(((int(s[cv2.CC_STAT_AREA]), s) for s in stats[1:]), key=lambda item: -item[0])[:2]
    u, v = world
    out = []
    for area, s in rows:
        if area < size * size * 0.0008:
            continue
        us = (float(u[s[0]]), float(u[min(size - 1, s[0] + s[2])]))
        vs = (float(v[s[1]]), float(v[min(size - 1, s[1] + s[3])]))
        out.append({"kind": label, "areaPx": area,
                    "box": [round(min(us), 3), round(min(vs), 3), round(max(us), 3), round(max(vs), 3)]})
    return out


# A trusted view below this is worth another preview before delivery.
READY = 90.0


def compare(glb, views_dir, out_dir, concept=None, trusted=("front", "side", "back", "top")):
    views_dir, out_dir = Path(views_dir), Path(out_dir)
    data = np.load(views_dir / "views.npz")
    scene = load_scene(glb)[0]
    extents = {name: data["extent_" + name] for name, *_ in _VIEWS}
    low_b = np.array([min(extents["front"][0], extents["top"][0]), extents["side"][0], 0.0])
    high_b = np.array([max(extents["front"][1], extents["top"][1]), extents["side"][1],
                       max(extents["front"][3], extents["side"][3])])
    # Blender (x, y, z) is glTF (x, z, -y).
    low = np.array([low_b[0], low_b[2], -high_b[1]])
    high = np.array([high_b[0], high_b[2], -low_b[1]])
    for prim, _ in scene:
        used = prim.points[np.unique(prim.indices)]
        low, high = np.minimum(low, used.min(0)), np.maximum(high, used.max(0))
    # One cube for every view keeps the scale identical across tiles.
    middle, half = (low + high) / 2, (high - low).max() / 2
    low, high = middle - half, middle + half
    scale = TILE * (1 - 2 * PAD / SIZE) / (2 * half)
    font = ImageFont.load_default(size=15)
    sheet = Image.new("RGB", (TILE * 3, TILE * 5), (246, 246, 248))
    draw = ImageDraw.Draw(sheet)
    report, hints = {}, []
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * TOLERANCE + 1, 2 * TOLERANCE + 1))
    for index, (name, view, u_axis, v_axis) in enumerate(_VIEWS):
        frame = render(scene, low, high, view, "x_horiz", (False, False), size=TILE)
        from .quality_render import _camera

        _, sign = _camera(view, "x_horiz", (False, False))
        made = frame.rgba[:, :, 3] > 0
        drawn, drawn_rgb, world = _drawing_in_frame(data["mask_" + name], data["rgb_" + name], extents[name],
                                             u_axis, v_axis, sign, middle, scale, TILE)
        union = (made | drawn).sum()
        iou = float((made & drawn).sum() / union) if union else 0.0
        # A tube drawn two pixels to one side is not an error worth a rebuild.
        # Only what lies beyond a small band counts as missing or extra.
        missing = drawn & ~cv2.dilate(made.astype(np.uint8), band).astype(bool)
        extra = made & ~cv2.dilate(drawn.astype(np.uint8), band).astype(bool)
        report[name] = {
            "match": round(100 * (1 - float(missing.sum() + extra.sum()) / max(1, int(union))), 1),
            "iou": round(100 * iou, 1),
            "missingPct": round(100 * float(missing.sum()) / max(1, drawn.sum()), 1),
            "extraPct": round(100 * float(extra.sum()) / max(1, drawn.sum()), 1),
        }
        hints += [{"view": name, **r} for r in _regions(missing, "missing", TILE, world) + _regions(extra, "extra", TILE, world)]
        overlay = np.full((TILE, TILE, 3), 246, np.uint8)
        overlay[made | drawn] = (190, 190, 196)
        overlay[missing] = (220, 40, 40)
        overlay[extra] = (0, 170, 200)
        flat = np.where(frame.rgba[:, :, 3:] > 0, frame.rgba[:, :, :3], 246).astype(np.uint8)
        y = index * TILE
        for column, tile in enumerate((drawn_rgb, flat, overlay)):
            sheet.paste(Image.fromarray(tile), (column * TILE, y))
        draw.text((8, y + 6), f"{name}: drawing", fill=(10, 10, 10), font=font)
        draw.text((TILE + 8, y + 6), "model", fill=(10, 10, 10), font=font)
        draw.text((2 * TILE + 8, y + 6), f"match {report[name]['match']}  red = missing, cyan = extra", fill=(10, 10, 10), font=font)
    y = 4 * TILE
    if concept is not None:
        with Image.open(concept) as image:
            image = image.convert("RGB")
            image.thumbnail((TILE, TILE))
            sheet.paste(image, ((TILE - image.width) // 2, y + (TILE - image.height) // 2))
        draw.text((8, y + 6), "concept (the only observed view)", fill=(10, 10, 10), font=font)
    for column, (label, azimuth, elevation) in enumerate((("three-quarter", 35, 22), ("rear three-quarter", 215, 25)), 1):
        frame = orbit_frame(scene, azimuth, elevation, size=TILE)
        flat = np.where(frame.rgba[:, :, 3:] > 0, frame.rgba[:, :, :3], 246).astype(np.uint8)
        sheet.paste(Image.fromarray(flat), (column * TILE, y))
        draw.text((column * TILE + 8, y + 6), f"model, {label}", fill=(10, 10, 10), font=font)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "check.jpg"
    sheet.save(path, quality=88)
    hints.sort(key=lambda r: (r["view"] not in trusted, -r["areaPx"]))
    weakest = min(trusted, key=lambda k: report[k]["match"])
    ready = report[weakest]["match"] >= READY
    return {
        "ready": ready,
        "verdict": f"Every trusted view matches at {READY:.0f} or better." if ready
        else f"The {weakest} view matches at {report[weakest]['match']}, below {READY:.0f}. Fix its hints and preview again.",
        "trustedViews": list(trusted),
        "views": report,
        "worstView": min(report, key=lambda k: report[k]["match"]),
        "meanMatch": round(sum(v["match"] for v in report.values()) / len(report), 1),
        "scale": f"match ignores offsets under {TOLERANCE} px of the {TILE} px tile; iou is the strict overlap.",
        "hints": hints[:6],
        "sheetPath": str(path),
        "provenance": "The drawings were used to build this model. Agreement with them is not independent validation.",
    }


def contact(glb, out_dir, concept):
    """Without drawings there is nothing to measure against: show the concept
    beside the model from five directions and leave the judgement to the reader."""
    scene = load_scene(glb)[0]
    font = ImageFont.load_default(size=15)
    sheet = Image.new("RGB", (TILE * 3, TILE * 2), (246, 246, 248))
    draw = ImageDraw.Draw(sheet)
    with Image.open(concept) as image:
        image = image.convert("RGB")
        image.thumbnail((TILE, TILE))
        sheet.paste(image, ((TILE - image.width) // 2, (TILE - image.height) // 2))
    draw.text((8, 6), "concept (the only observed view)", fill=(10, 10, 10), font=font)
    shots = (("three-quarter", 35, 22), ("front", 0, 0), ("right side", 90, 0), ("rear three-quarter", 215, 25), ("top", 0, 89))
    for index, (label, azimuth, elevation) in enumerate(shots, 1):
        frame = orbit_frame(scene, azimuth, elevation, size=TILE)
        flat = np.where(frame.rgba[:, :, 3:] > 0, frame.rgba[:, :, :3], 246).astype(np.uint8)
        x, y = index % 3 * TILE, index // 3 * TILE
        sheet.paste(Image.fromarray(flat), (x, y))
        draw.text((x + 8, y + 6), f"model, {label}", fill=(10, 10, 10), font=font)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "check.jpg"
    sheet.save(path, quality=88)
    return {"sheetPath": str(path), "provenance": "Unmeasured renders for visual comparison with the concept."}
