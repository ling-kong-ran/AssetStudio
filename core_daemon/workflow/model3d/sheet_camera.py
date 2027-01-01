"""Projection references for a drawing. Never a source of accepted art or a substitute for inspecting the real mesh."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ... import blueprint_vision, component_inspection, component_sheets, quality_render, turnaround_agree
from ...draft_views import _Primitive
from ...i18n import tr
from ...store import Problem
from .. import procs

AXES = ("+X", "+Y", "+Z")
ORTHO = ("top", "front", "right")
INK = ("#c82747", "#168256", "#215fc9")
HEADINGS = {"iso": "OBLIQUE", "top": "TOP   +Y", "front": "FRONT   +Z", "right": "RIGHT   +X"}
# The remaining axis-aligned cameras in quality_render._camera, in the same local frame as the board.
EXTRA = {"back": (180, 0), "left": (-90, 0), "bottom": (0, -90),
         **{k: v for k, v in component_inspection._ANGLES.items() if k not in component_sheets.VIEWS}}
EXTRA_HELP = ", ".join(f"{key} (azimuth {az}°, elevation {el}°)" for key, (az, el) in EXTRA.items())
REDRAW_HELP = (
    'A retry can name additional views for otherwise occluded features in the optional list "extraViews": '
    + EXTRA_HELP + '. These supplement the four required views and are checked on the finished mesh. '
    'For drawingMethod="picture", each extra camera costs one picture. For "projection", the assigned drawing '
    'operations can be projected locally or revised without image generation. A requested extra view preserves '
    'the four existing panels and draws only the requested extra views. This requires verified direction, isolation, '
    'projection and counts for all four panels, with no conflicting visible detail. '
    'Set "keepPanels":false to also change that board. A change of geometry always requires new projections. '
    'If only specific camera checks or copy counts fail, the verified panels can stay in place while those cameras '
    'are corrected. Unseen detail may also require an additional camera. The complete set is reviewed again.'
)


def extra_angles(keys):
    """Extra cameras supplement the four fixed panels. Only an explicit, unique request can add one."""
    if not isinstance(keys, list) or not all(isinstance(k, str) and k in EXTRA for k in keys) or len(set(keys)) != len(keys):
        raise ValueError(f"extraViews must be a list of distinct camera names from: {EXTRA_HELP}.")
    return tuple(keys)


def can_keep(verdict):
    return (all((verdict.get(k) or {}).get("status") == "yes" for k in ("direction", "isolated"))
            and all((verdict.get("copies") or {}).get(k) == 1
                    and ((verdict.get("cameras") or {}).get(k) or {}).get("status") == "yes" for k in component_sheets.VIEWS)
            and all(row["status"] != "no" for row in verdict.get("details", [])))


def retry_choice(raw, verdict):
    """Only explicit review instructions can request another camera or reuse incomplete work as a candidate."""
    from .state import drawing_method

    if not isinstance(raw, dict):
        raise ValueError("Give a JSON object with the drawingMethod.")
    choice = {}
    if "drawingMethod" in raw:
        choice["drawingMethod"] = drawing_method(raw["drawingMethod"])
    if "extraViews" in raw:
        choice["extraViews"] = list(extra_angles(raw["extraViews"]))
    if "keepPanels" in raw:
        if not isinstance(raw["keepPanels"], bool):
            raise ValueError("keepPanels must be a boolean.")
        choice["keepPanels"] = raw["keepPanels"]
        if raw["keepPanels"]:
            if not choice.get("drawingMethod") or not choice.get("extraViews") or not can_keep(verdict):
                raise ValueError(REDRAW_HELP)
    return choice


def attach(files, sheet, owner=""):
    """Assign each supplementary picture to the same exact drawing and member as its four-panel board."""
    names = {}
    for key, record in sheet.get("extraViews", {}).items():
        name = f"projection_{key}{'_' + owner if owner else ''}.png"
        names[key] = name
        files[name] = Path(record["path"])
    return names


def projected(sheet):
    """The main board and supplementary views can have different explicit sources."""
    data = ["sheet"] if sheet.get("drawingMethod") == "projection" else []
    data.extend(key for key, row in sheet.get("extraViews", {}).items() if row.get("drawingMethod") == "projection")
    return data


def from_draft(sheet, digest):
    return bool(digest) and any(item.get("draftSha256") == digest
                                for item in [sheet, *sheet.get("extraViews", {}).values()])


def surface_reference(sheet):
    if targets := projected(sheet):
        text = (f"Independent projection for {', '.join(targets)} shows geometry, proportions and surface colour "
                "regions under neutral light. Painted and optical details come from the brief, concept and assigned finishes.")
        if rows := [row for row in (sheet.get("verdict") or {}).get("details", []) if row["status"] != "yes"]:
            text += (" The projection does not settle these required details. The brief, the concept and the description of the "
                     "part do: " + json.dumps({row["detail"]: row["note"] for row in rows}, ensure_ascii=False))
        return text
    return ""


def evidence(sheet):
    """What each reference can establish, independent of how the final geometry is constructed."""
    lines = []
    if text := surface_reference(sheet):
        lines.append(text)
    if names := attach({}, sheet):
        lines.append("Additional orthographic references (azimuth from +Z towards +X, elevation, degrees): "
                     + ", ".join(f"{name} {EXTRA[key]}" for key, name in names.items()) + ".")
    return "\n".join(lines)


def camera_description(key):
    if key in component_inspection._ANGLES:
        azimuth, elevation = component_inspection._ANGLES[key]
        return f"azimuth {azimuth}° from +Z towards +X, elevation {elevation}°"
    axes, signs = quality_render._camera(key, "x_horiz", (False, False))
    directions = [("+" if sign > 0 else "-") + "XYZ"[axis] for axis, sign in zip(axes, signs)]
    return f"camera {directions[2]}, screen right {directions[0]}, down {directions[1]}"


def _screen(key):
    """Columns map XYZ to horizontal and downward pixel coordinates and depth toward the camera."""
    if key in component_inspection._ANGLES:
        return quality_render.orbit_axes(*component_inspection._ANGLES[key]) * [1, -1, 1]
    axes, signs = quality_render._camera(key, "x_horiz", (False, False))
    return np.eye(3)[:, axes] * signs


def _axes(draw, camera, center, font):
    for axis, (dx, dy, depth) in enumerate(camera):
        if abs(depth) == 1:
            continue
        direction = np.array([dx, dy])
        end = center + 38 * direction
        draw.line([tuple(center), tuple(end)], fill=INK[axis], width=3)
        draw.circle(tuple(end), 3, fill=INK[axis])
        draw.text(tuple(center + 56 * direction), AXES[axis], anchor="mm", fill=INK[axis], font=font)


def projection_bounds(size, extra=()):
    """A single metre-to-pixel scale that fits the complete declared envelope in every camera."""
    bounds = np.asarray(list(product((-.5, .5), repeat=3))) * np.asarray(size)
    frames = {key: _screen(key) for key in (*component_sheets.VIEWS, *extra)}
    span = max(np.ptp(bounds @ axis[:, :2], axis=0).max() for axis in frames.values())
    return bounds, frames, span


@procs.span("render")
def frame(size, path: Path, *, draft: Path | None = None, sources=ORTHO):
    """The same physical extent and the same unit scale in all quadrants. No assumed component shape."""
    cell = 500
    bounds, frames, span = projection_bounds(size)
    canvas = Image.new("RGB", (cell * 2, cell * 2), "#dde2ec")
    draw = ImageDraw.Draw(canvas)
    head, font = ImageFont.load_default(size=21), ImageFont.load_default(size=16)
    scale = (cell - 154) / span
    illustrations = _projections(draft, size, sources) if draft else {}
    for i, (key, camera) in enumerate(frames.items()):
        left, top = i % 2 * cell, i // 2 * cell
        draw.rectangle((left + 1, top + 1, left + cell - 2, top + cell - 2), fill="#fcfdff")
        draw.text((left + 24, top + 20), HEADINGS[key], font=head, fill="#163144")
        if key == "iso":
            azimuth, elevation = component_inspection._ANGLES[key]
            draw.text((left + cell - 24, top + 25), f"AZ {azimuth:g}°   EL {elevation:g}°", anchor="ra", font=font, fill="#526577")
        elif key in illustrations and key not in sources:
            draw.text((left + cell - 24, top + 25), "OUTER BOUND", anchor="ra", font=font, fill="#824b15")
        center = np.array([left + cell / 2, top + cell / 2 - 10])
        positions = center + scale * bounds @ camera[:, :2]
        for axis in range(3):
            if abs(camera[axis, 2]) == 1:
                continue
            delta = 1 << (2 - axis)
            for j, start in enumerate(positions):
                if not j & delta:
                    draw.line([tuple(start), tuple(positions[j | delta])], fill="#9facc1", width=2)
        if key in illustrations:
            tile, extent = illustrations[key]
            dims = np.maximum(1, np.rint(extent * scale).astype(int))
            rendered = tile.resize(tuple(dims), Image.Resampling.LANCZOS)
            canvas.paste(rendered, tuple((center - dims / 2).astype(int)), rendered)
        else:
            for axis in range(3):
                if abs(camera[axis, 2]) == 1:
                    continue
                direction = camera[axis, :2] * scale * size[axis] / 2
                draw.line([tuple(center), tuple(center + direction)], fill=INK[axis], width=3)
                draw.circle(tuple(center + direction), 4, fill=INK[axis])
        _axes(draw, camera, np.array([left + 78, top + cell - 79]), font)
    canvas.save(path)


def sources(sheet):
    """Only single, correctly oriented orthographic panels supply the camera guide."""
    verdict = sheet.get("verdict") or {}
    if (not sheet.get("feedback") or (sheet.get("check") or {}).get("ok") is not True
            or any((verdict.get(k) or {}).get("status") != "yes" for k in ("direction", "isolated"))):
        return ()
    return tuple(k for k in ORTHO if (verdict.get("copies") or {}).get(k) == 1
                 and ((verdict.get("cameras") or {}).get(k) or {}).get("status") == "yes")


def corrections(sheet, *, requested=None):
    """Partial regeneration requires evidence that no unlocalized defect or semantic change needs a new sheet."""
    verdict = sheet.get("verdict") or {}
    extra = set(sheet.get("extraViews", {}))
    views = {*component_sheets.VIEWS, *extra}
    supplement = set(verdict.get("extraViews", []) if requested is None else requested) - extra
    if (sheet.get("given") or (sheet.get("check") or {}).get("ok") is not True
            or set(verdict.get("cameras") or {}) != views
            or set(verdict.get("copies") or {}) != views
            or any((verdict.get(k) or {}).get("status") != "yes" for k in ("direction", "isolated"))
            or any(d.get("status") != "yes" and not (supplement and d.get("status") == "unsure")
                   for d in verdict.get("details", []))):
        return []
    return [key for key in component_sheets.VIEWS if verdict["copies"][key] != 1
            or verdict["cameras"][key].get("status") != "yes"]


def _tile(view):
    rgb, mask = view
    y, x = np.where(mask)
    area = np.s_[y.min():y.max() + 1, x.min():x.max() + 1]
    return rgb[area], mask[area]


def _envelope(tiles, size):
    """Two silhouette extrusions intersect. Project the largest compatible volume onto the missing axis."""
    # Turnaround axes are right, back, up. Our local axes are right, up, front.
    x, y, z = np.asarray(size) / 2
    extents = {"front": (-x, x, -y, y), "side": (-z, z, -y, y), "top": (-x, x, -z, z)}
    masks = {"side" if k == "right" else k: pair[1] for k, pair in tiles.items()}
    grids, _ = turnaround_agree.grids(masks, {k: extents[k] for k in masks})
    # Boolean matrix products compute the union along the shared axis without a dense 3D allocation.
    if "top" not in grids:
        missing, outer = "top", grids["front"] @ grids["side"].T
    elif "front" not in grids:
        missing, outer = "front", grids["top"] @ grids["side"]
    else:
        missing, outer = "right", grids["top"].T @ grids["front"]
    margin = turnaround_agree.SLACK + 1
    mask = outer[margin:-margin, margin:-margin].T[::-1]
    if not mask.any():
        raise ValueError(tr("两个正交视图没有共同的立体外形"))
    return missing, (np.full((*mask.shape, 3), (225, 175, 101), np.uint8), mask)


def _projections(draft: Path, size, sources):
    """Use only the previous top, front and right drawings. Their registered hull is a guide to projection, not detail."""
    from . import drawing_hull, part_views

    try:
        views = component_sheets.fixed_views(draft)
        tiles = {k: _tile(views["side" if k == "right" else k]) for k in sources}
        if len(tiles) == 2:
            missing, bound = _envelope(tiles, size)
            tiles[missing] = bound
        result = {k: (Image.fromarray(np.dstack((rgb, mask.astype(np.uint8) * 255))),
                      np.asarray(size) @ np.abs(_screen(k)[:, :2])) for k, (rgb, mask) in tiles.items()}
        if len(sources) == 2:
            return result
        if set(sources) != set(ORTHO):
            raise ValueError(tr("推算相机轮廓需要两个不同方向的正交视图"))
        vertices, faces = drawing_hull.surface(views, guide=True)
        points = vertices * np.asarray(size)
        a, b, c = points[faces].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        normal = np.zeros_like(points)
        for column in faces.T:
            np.add.at(normal, column, cross)
        for _ in range(3):
            neighbors = normal[faces].sum(axis=1)
            normal.fill(0)
            for column in faces.T:
                np.add.at(normal, column, neighbors)
            normal = quality_render._unit(normal)
        weights = np.abs(normal) ** 4
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), np.finfo(float).eps)
        colors = np.zeros_like(points)
        for axis, key in enumerate(("right", "top", "front")):
            uv = .5 + vertices @ _screen(key)[:, :2]
            rgb, mask = tiles[key]
            texture = blueprint_vision._dilate_rgba_edge_bleed(rgb, mask, iters=2)
            x, y = np.rint(uv * (np.array(mask.shape[::-1]) - 1)).astype(int).T
            colors += texture[y, x] / 255 * weights[:, axis, None]
        colors = np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055) ** 2.4)
        scene = [(_Primitive(points, faces, np.ones(4), colors, None, None, {}, "OPAQUE", .5), None)]
        rendered = component_inspection._camera(scene, points.min(0), points.max(0), "iso",
                                                top_orientation="x_horiz", size=part_views.SIDE)
        rgba = rendered.rgba
        if not rgba[..., 3].any():
            raise ValueError(tr("视角缺少可见表面"))
        tile = Image.fromarray(rgba)
        result["iso"] = tile.crop(tile.getbbox()), np.ptp(points @ _screen("iso")[:, :2], axis=0)
        return result
    except (KeyError, ValueError, ArithmeticError, OSError, IndexError, RuntimeError, cv2.error) as exc:
        raise Problem(422, tr("根据正交视图推算相机轮廓失败。{why}", why=str(exc)), code="WORKFLOW_HULL_UNAVAILABLE") from exc
