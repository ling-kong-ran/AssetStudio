"""Registered contours of a drawing and one mesh panel. No cross-view matching or depth inference."""

from __future__ import annotations

import json

import cv2
import numpy as np

from ...storage import need_room
from ...store import file_digest

COORDINATES = (
    "One square per panel, pixel centres from [0,0] at upper left, +x right, +y down. "
    "reference and model are independently fitted masks, with no pairing between loop indices. "
    "Each closed chain traces foreground boundary pixels. parent is a zero-based index within that mask "
    "or null for an exterior. Enclosed background loops border gaps, nested foreground loops border islands. "
    "The image cannot distinguish a through-hole from a segmentation error or occlusion. "
    "plane.origin + x*plane.stepX + y*plane.stepY maps a panel sample onto the current mesh camera's centre "
    "plane in GLB coordinates. This maps reference pixels to the mesh framing, not absolute reference dimensions. "
    "Depth along camera.eye is unknown."
)


def _loops(mask):
    """Use the full nesting tree, including disjoint and one-pixel regions. Preserve straight runs by endpoints."""
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        raise ValueError("No visible contour in this camera.")
    result = []
    for contour, parent in zip(contours, hierarchy[0, :, 3], strict=True):
        parent = int(parent) if parent >= 0 else None
        inside = parent is None or result[parent]["inside"] == "background"
        x, y, w, h = cv2.boundingRect(contour)
        result.append({"parent": parent, "inside": "foreground" if inside else "background",
                       "boundsXYWH": [x, y, w, h], "points": contour[:, 0].tolist()})
    return result


def _raster(fit):
    """Source pixels per fitted pixel, using the same integer extents as fidelity._fit_canvas."""
    x0, y0, x1, y1 = fit["bbox"]
    src = np.array([x1 - x0, y1 - y0])
    dst = np.maximum(1, np.rint(src * fit["scale"]))
    return np.array([x0, y0]), src / dst, np.array(fit["offset"])


def panel_pixels(x, y, fit):
    """Panel pixels containing the original camera rays through the supplied sample centres."""
    corner, step, offset = _raster(fit)
    return np.floor((np.column_stack((x, y)) + .5 - corner) / step + offset).astype(int).T


def _plane(camera, fit, size):
    corner, step, offset = _raster(fit)
    px = corner + (.5 - offset) * step - size / 2
    up = np.array(camera["up"])
    basis = np.stack([np.cross(up, camera["eye"]), -up]) * (camera["span"] / size)
    return {"origin": (camera["center"] + px @ basis).tolist(),
            "stepX": (step[0] * basis[0]).tolist(), "stepY": (step[1] * basis[1]).tolist()}


def measure(reference, model, registration):
    if model.shape != reference.shape or model.shape[0] != model.shape[1]:
        raise ValueError("Contours require matching square panels.")
    camera = registration["camera"]
    size = model.shape[0]
    return {"side": size, "camera": camera, "plane": _plane(camera, registration["fit"], size),
            "reference": _loops(reference), "model": _loops(model)}


def save(ctx, dest, comparison, views):
    """One file per camera. The MCP return carries receipts, not every point of every image."""
    result = {}
    binding = {k: comparison[k] for k in ("comparisonSha256", "modelSha256", "sheetSha256",
                                         "extraSha256", "componentId")}
    for index, (view, row) in enumerate(comparison["rows"].items()):
        ctx.check_cancelled()
        path = dest.with_suffix(f".{index}.json")
        data = {**binding, "view": view, "row": row, "coordinates": COORDINATES, **views[view]}
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        need_room(path.parent, len(raw))
        with path.open("xb") as output:
            output.write(raw)
        result[view] = {"file": path.name, "sha256": file_digest(path)}
    return result
