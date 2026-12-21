"""Rasterize component selections in one view, at the original pixel resolution."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy import ndimage


def _coords(values, size: int, name: str) -> tuple:
    if not isinstance(values, (list, tuple)) or len(values) != size or any(
        isinstance(v, bool) or not isinstance(v, Real) or not 0 <= v <= 1 for v in values
    ):
        raise ValueError(f"{name} requires {size} finite numbers in [0, 1]")
    return tuple(map(float, values))


def _sequence(values, name: str) -> list | tuple:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be an array")
    return values


def _polygon(shape: tuple[int, int], points) -> np.ndarray:
    """Even-odd scan conversion at pixel centers. Keep vertices fractional until crossing."""
    h, w = shape
    vertices = [(x * w, y * h) for x, y in (
        _coords(p, 2, "polygon point") for p in _sequence(points, "polygon")
    )]
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    if len(vertices) < 3 or not sum(x * v - y * u for (x, y), (u, v) in edges):
        raise ValueError("polygon needs at least three points enclosing nonzero area")
    changes = np.zeros((h, w + 1), dtype=bool)
    for a, b in edges:
        (x, y), (u, v) = sorted((a, b), key=lambda point: point[1])
        if v == y:
            continue
        rows = np.arange(int(np.ceil(y - 0.5)), int(np.ceil(v - 0.5)))
        crossing = x + (rows + 0.5 - y) / (v - y) * (u - x)
        changes[rows, np.ceil(crossing - 0.5).astype(int)] ^= True
    return np.logical_xor.accumulate(changes[:, :w], axis=1)


def _color_distance(rgb: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    distance = np.full(seeds.shape, np.inf, dtype=np.float32)
    for color in np.unique(rgb[seeds], axis=0):
        delta = rgb - color
        np.minimum(distance, np.einsum("ijk,ijk->ij", delta, delta), out=distance)
    return distance


def _seeded(rgb: np.ndarray, area: np.ndarray, include: np.ndarray, exclude: np.ndarray) -> np.ndarray:
    # Only grow through foreground pixels of similar color. An unseeded island
    # across a gap or a contrasting outline cannot join the selection.
    rgb = rgb.astype(np.float32, copy=False)
    positive = _color_distance(rgb, include)
    allowed = area & (positive <= 56**2)
    selected = ndimage.binary_propagation(include, mask=allowed)
    exclude &= selected
    if not exclude.any():
        return selected
    negative = _color_distance(rgb, exclude)
    keep = positive < negative
    ties = selected & (positive == negative)
    if ties.any():
        # Equal paint on adjacent pieces carries no color cue. Split ties by proximity.
        nearer = ndimage.distance_transform_edt(~include) < ndimage.distance_transform_edt(~exclude)
        keep[ties] = nearer[ties]
    return ndimage.binary_propagation(include, mask=selected & keep)


def _box(rgb: np.ndarray, foreground: np.ndarray, region: dict) -> tuple[np.ndarray, dict]:
    h, w = foreground.shape
    left, top, right, bottom = _coords(region["box"], 4, "box")
    if left >= right or top >= bottom:
        raise ValueError("box must have positive width and height")
    x0, y0, x1, y1 = np.ceil(np.array([left * w, top * h, right * w, bottom * h]) - 0.5).astype(int)
    area = foreground[y0:y1, x0:x1]
    mask = np.zeros_like(foreground)
    info = {"method": "box"}
    if "include" in region or "exclude" in region:
        def seeds(name: str) -> np.ndarray:
            result = np.zeros_like(area)
            for point in _sequence(region.get(name, []), name):
                u, v = _coords(point, 2, name)
                x, y = min(int(u * w), w - 1), min(int(v * h), h - 1)
                if not (left <= u <= right and top <= v <= bottom and x0 <= x < x1 and y0 <= y < y1):
                    raise ValueError(f"{name} point lies outside box")
                if name == "include" and not foreground[y, x]:
                    raise ValueError("include point lies outside foreground")
                result[y - y0, x - x0] = True
            return result

        include, exclude = seeds("include"), seeds("exclude")
        if not include.any() or (include & exclude).any():
            raise ValueError("seeded box requires include points distinct from exclude points")
        info = {"method": "seeded", "includePixels": int(include.sum()), "excludePixels": int(exclude.sum())}
        area = _seeded(rgb[y0:y1, x0:x1], area, include, exclude)
    mask[y0:y1, x0:x1] = area
    return mask, info


def _evidence(mask: np.ndarray, info: dict) -> dict:
    pixels = int(mask.sum())
    if not pixels:
        raise ValueError("selection has an empty foreground mask")
    x = np.flatnonzero(mask.any(axis=0))
    y = np.flatnonzero(mask.any(axis=1))
    bounds = [int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1]
    return {**info, "pixels": pixels, "bboxPx": bounds}


def extract_mask(rgb: np.ndarray, foreground: np.ndarray, region: dict) -> tuple[np.ndarray, dict]:
    """Return a boolean mask and JSON evidence. All points use normalized view xy.

    Choose polygon with optional holes, or box with optional include/exclude clicks.
    A list of additional independent selections can be supplied under unions.
    Box and evidence bounds are xyxy with exclusive right and bottom edges.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size
            or not isinstance(foreground, np.ndarray) or foreground.shape != rgb.shape[:2]):
        raise ValueError("expected an HxWx3 RGB image and matching HxW foreground")
    if rgb.dtype.kind not in "uif" or (rgb.dtype != np.uint8 and not (rgb.min() >= 0 and rgb.max() <= 255)):
        raise ValueError("RGB channels must be finite numbers in [0, 255]")
    if foreground.dtype.kind not in "buif" or not np.isfinite(foreground).all():
        raise ValueError("foreground must be a finite numeric or boolean mask")
    foreground = foreground.astype(bool, copy=False)
    if not isinstance(region, dict):
        raise ValueError("region must be an object")
    primary = {key: value for key, value in region.items() if key != "unions"}
    parts = [primary] if primary else []
    if "unions" in region:
        parts.extend(_sequence(region["unions"], "unions"))
    if not parts:
        raise ValueError("region requires a polygon, box or non-empty unions")

    result = np.zeros_like(foreground)
    evidence = []
    for part in parts:
        if isinstance(part, dict) and "polygon" in part and set(part) <= {"polygon", "holes"}:
            mask = _polygon(foreground.shape, part["polygon"])
            holes = _sequence(part.get("holes", []), "holes")
            for hole in holes:
                mask &= ~_polygon(foreground.shape, hole)
            mask &= foreground
            info = {"method": "polygon", "vertices": len(part["polygon"]), "holes": len(holes)}
        elif isinstance(part, dict) and "box" in part and set(part) <= {"box", "include", "exclude"}:
            mask, info = _box(rgb, foreground, part)
        else:
            raise ValueError("expected polygon with optional holes or box with optional include and exclude")
        evidence.append(_evidence(mask, info))
        result |= mask
    if len(evidence) == 1:
        return result, evidence[0]
    return result, _evidence(result, {"method": "union", "regions": evidence})
