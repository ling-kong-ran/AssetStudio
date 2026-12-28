"""Locate explicitly assigned surfaces in the same camera as their studio render.

The raster is the viewer's frontmost surface ID pass, with cutouts. It never proves
how much of the surface a viewer can see through a refractive or translucent layer.
"""
from __future__ import annotations

import colorsys
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ... import quality_render
from ...store import file_digest
from . import surface, view_contours


class Locator:
    def __init__(self, items):
        self.rows = {}
        self.frames = {}
        self.owner_ids = []
        self.base_owners = {}
        for item in items:
            if "surface" not in item:
                continue
            index = len(self.rows) + 1
            # Index colours are diagnostic labels. They never alter the GLB or its materials.
            rgb = colorsys.hsv_to_rgb((index * .61803398875) % 1, .73, 1)
            self.rows[item["id"]] = {"surface": item["surface"], "index": index,
                                     "rgb": [round(channel * 255) for channel in rgb], "pixels": {}}

    def load(self, path):
        sources, nodes, materials = [], [], []
        scene, low, high, *_ = quality_render.load_scene(path, sources=sources, source_nodes=nodes, materials=materials)
        slots, seen = {}, {}
        for source, (slot, _) in zip(sources, materials, strict=True):
            slots.setdefault(source.node_index, set()).add(slot)
        lookup = {entry["surface"]: entry for entry in self.rows.values()}
        self.owner_ids = []
        for source, node, (slot, mat) in zip(sources, nodes, materials, strict=True):
            node_index = source.node_index
            key, _ = surface.surface_key(node.get("name"), len(slots[node_index]), mat,
                                         f"nodes[{node_index}] → materials[{slot}]")
            if key in seen and seen[key] != (node_index, slot):
                raise surface._binding_error(key)
            seen[key] = (node_index, slot)
            self.owner_ids.append(lookup[key]["index"] if key in lookup else 0)
            if key in lookup:
                entry = lookup[key]
                entry["node"] = node_index
                entry["material"] = slot
                entry["optical"] = surface.optical(mat)
        if missing := set(lookup) - set(seen):
            raise surface._binding_error(str(sorted(missing)))
        return scene, low, high

    def readings(self, view, fit, viewer, base, reference):
        """Only compare actual camera samples whose two independent passes identify the same opaque surface."""
        rgb, solid, _ = viewer
        colour, visible = base
        ref, foreground = reference
        ids = self.frames[view]
        y, x = np.nonzero((ids > 0) & solid & visible & (ids == self.base_owners[view]))
        px, py = view_contours.panel_pixels(x, y, fit)
        if np.any((px < 0) | (px >= ref.shape[1]) | (py < 0) | (py >= ref.shape[0])):
            raise ValueError("Surface samples leave the registered panel.")
        indices = ids[y, x]
        ordered = np.argsort(indices, kind="stable")
        ends = np.cumsum(np.bincount(indices, minlength=len(self.rows) + 1))
        summary = {}
        for key, entry in self.rows.items():
            index = entry["index"]
            chosen = ordered[ends[index-1]:ends[index]]
            if not len(chosen) or entry["optical"]:
                continue
            # The reference can depict another surface at these coordinates. It has no authored IDs.
            a, b = y[chosen], x[chosen]
            rx, ry = px[chosen], py[chosen]
            shared = foreground[ry, rx]
            data = {"registeredPixels": len(chosen), "base": _rgb(colour[a, b]), "viewer": _rgb(rgb[a, b]),
                    "commonPixels": int(shared.sum())}
            if shared.any():
                data["commonViewer"] = _rgb(rgb[a[shared], b[shared]])
                data["referenceRegion"] = _rgb(ref[ry[shared], rx[shared]])
            summary[key] = data
        return summary

    def mark(self, view, owners):
        if owners.min() < 0 or owners.max() > len(self.rows):
            raise ValueError("unexpected viewer surface ID")
        self.frames[view] = owners
        counts = np.bincount(owners.ravel(), minlength=len(self.rows) + 1)
        for entry in self.rows.values():
            entry["pixels"][view] = int(counts[entry["index"]])

    def panel(self, view):
        from scipy import ndimage as ndi

        palette = np.asarray([[28, 31, 40], *(r["rgb"] for r in self.rows.values())], np.uint8)
        frame = self.frames[view]
        image = Image.fromarray(palette[frame])
        draw = ImageDraw.Draw(image)
        visible = [entry["index"] for entry in self.rows.values() if entry["pixels"][view]]
        if not visible:
            return np.asarray(image)
        # Ring and crescent centroids can lie outside the surface. A single distance field for all
        # labelled regions identifies a point furthest from each boundary, even on disconnected islands.
        interior = frame > 0
        for axis in (0, 1):
            edge = np.diff(frame, axis=axis) != 0
            safe = interior.swapaxes(0, axis)
            safe[:-1][edge.swapaxes(0, axis)] = False
            safe[1:][edge.swapaxes(0, axis)] = False
        distance = ndi.distance_transform_edt(interior)
        for index, (y, x) in zip(visible, ndi.maximum_position(distance, frame, visible), strict=True):
            pos = int(x), int(y)
            label = str(index)
            l, t, r, b = draw.textbbox(pos, label, anchor="mm")
            if l >= 0 and t >= 0 and r <= image.width and b <= image.height and np.all(frame[t:b, l:r] == index):
                draw.text(pos, label, anchor="mm", fill="black")
        return np.asarray(image)


def _rgb(pixels):
    """Code values on the viewer's display scale, never scene-linear light measurements."""
    luma = pixels @ np.array([.2126, .7152, .0722])
    return {"medianRGB": np.median(pixels, axis=0).tolist(),
            "lumaP10P50P90": np.percentile(luma, [10, 50, 90]).round(1).tolist()}


def _source(report):
    return {"component": report["componentId"], "mesh": report["modelSha256"],
            "sheet": report["sheetSha256"], "extras": report.get("extraSha256", {}),
            "board": report["comparisonSha256"], "cameras": report["studio"]["cameras"],
            "surfaces": {key: entry["surface"] for key, entry in report["studio"]["surfaceMap"].items()}}


def save_readings(folder: Path, report: dict, readings: dict):
    path = folder / "surface_readings.json"
    data = {"source": _source(report), "views": readings}
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return {"path": str(path), "sha256": file_digest(path)}


def checked_readings(report):
    if "surfaceReadings" not in report:
        return None
    record = report["surfaceReadings"]
    path = Path(record["path"])
    raw = path.read_bytes()
    if (hashlib.sha256(raw).hexdigest() != record["sha256"] or json.loads(raw)["source"] != _source(report)):
        raise ValueError("Changed surface observations")
    return path


READINGS = (
    "contains previous per-view, per-surface samples on the 0..255 sRGB display scale. "
    "base is the unlit GLB colour, viewer includes the studio light, environment and tone mapping. "
    "medianRGB is by channel. lumaP10P50P90 uses weights 0.2126, 0.7152, 0.0722 on those display values. "
    "Only frontmost samples with matching opaque IDs in both passes are measured. Missing entries are "
    "unmeasured, including optical materials. commonViewer and referenceRegion restrict the two panels "
    "to corresponding foreground positions after fitting the silhouettes. The same screen region need "
    "not depict the same surface. Lighting and viewpoint may differ. No colour target is implied."
)


def verify(item, view, rows, *, shot=None):
    """An explicit verdict is required. Even one cannot verify a surface outside the chosen view."""
    if "surface" not in item:
        return
    key = item["id"]
    row = rows.get(key)
    if not row or row["surface"] != item["surface"]:
        raise ValueError(f"{key}: missing registered surface ID {item['surface']!r}")
    if not isinstance(view, str):
        raise ValueError(f"{key}: specify a view for the surface observation")
    pixels = row["pixels"].get(view)
    if shot and pixels != shot.get("projectedPixels"):
        raise ValueError(f"{key}: the locator and detail camera disagree")
    if type(pixels) is not int or pixels <= 0:
        raise ValueError(f"{key}: no projected samples from that surface in {view}. "
                         "Use a view that shows it, or request another angle if it is unclear.")
