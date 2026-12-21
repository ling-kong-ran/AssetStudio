"""Recover constant-colour solids from aligned orthographic technical drawings.

A colour bounds a proposal, never a cut. Require corroborating silhouettes,
connected geometry and a successful visible-surface check in every camera.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .multiview_glb import _VIEWS


def _palette(images, samples):
    # Quantise only for matching. Shaded photographs, gradients and busy
    # low-colour textures should use the contour-based detectors.
    maps = {}
    axes = {}
    for view, mask in samples.items():
        r, g, b = (images[view].astype(np.int32) >> 3).transpose(2, 0, 1)
        label = (r << 10) + (g << 5) + b
        hist = np.bincount(label[mask], minlength=32768)
        common = set(np.flatnonzero(hist >= max(6, 0.009 * mask.sum())))
        if not 1 <= len(common) <= 12 or hist[list(common)].sum() < 0.95 * mask.sum():
            return {}, []
        for color in common:
            axes.setdefault(color, set()).add(_VIEWS[view][0])
        maps[view] = np.where(mask, label, -1)
    keys = sorted(key for key, visible in axes.items() if len(visible) >= 2)
    return maps, keys if len(keys) <= 12 else []


def _round_end(face):
    pts = np.argwhere(face)
    extent = np.ptp(pts, axis=0) + 1
    if min(extent) < 7 or max(extent) > 1.12 * min(extent):
        return None
    center = (pts.max(0) + pts.min(0)) / 2
    radius = float(np.sqrt(len(pts) / np.pi))
    u, v = np.ogrid[: face.shape[0], : face.shape[1]]
    disk = np.hypot(u - center[0], v - center[1]) <= radius
    iou = float((disk & face).sum() / (disk | face).sum())
    if iou < 0.91 or face.sum() > 0.88 * extent.prod():
        return None
    # Keep edge samples that round outwards on the orthographic raster.
    return disk | face, dict(center=center.tolist(), radius=radius, boreRadius=0.0, rimCoverage=iou)


def _solid(volume, maps, color):
    lo = np.full(3, max(volume.shape))
    hi = np.zeros(3, int)
    circle = None
    observed = []
    for view, labels in maps.items():
        axis = _VIEWS[view][0]
        dims = [i for i in range(3) if i != axis]
        face = labels == color
        points = np.argwhere(face)
        if len(points) < 6:
            continue
        observed.append(view)
        lower, upper = points.min(0), points.max(0)
        for j, d in enumerate(dims):
            if lo[d] != max(volume.shape) and (upper[j] < lo[d] - 1 or lower[j] > hi[d] + 1):
                return None
        lo[dims] = np.minimum(lo[dims], lower)
        hi[dims] = np.maximum(hi[dims], upper)
        end = _round_end(face)
        if end:
            circle = axis, end
    size = hi - lo + 1
    if min(size) < 3:
        return None
    mask = np.zeros_like(volume)
    box = tuple(slice(a, b + 1) for a, b in zip(lo, hi))
    mask[box] = volume[box]
    item = dict(mask=mask, kind="block", axis=None, evidence={}, confidence=0.9)
    if circle:
        axis, (disk, evidence) = circle
        mask &= np.expand_dims(disk, axis)
        item.update(kind="radial", axis=axis, evidence=evidence)
    elif mask.sum() < 0.91 * size.prod():
        return None
    item["evidence"]["observedViews"] = observed
    return item


def _visible(parts, maps, keys):
    labels = np.zeros_like(parts[0]["mask"], np.uint8)
    for i, part in enumerate(parts, 1):
        labels[part["mask"]] = i
    agree = []
    for view, expected in maps.items():
        axis, sign, *_ = _VIEWS[view]
        rays = np.flip(labels, axis) if sign > 0 else labels
        nearest = np.argmax(rays > 0, axis=axis, keepdims=True)
        hit = np.take_along_axis(rays, nearest, axis=axis).squeeze(axis)
        predicted = np.array([-1, *keys])[hit]
        valid = expected >= 0
        match = float((predicted[valid] == expected[valid]).mean())
        if match < 0.91:
            return None
        agree.append(match)
        for key, part in zip(keys, parts):
            if view not in part["evidence"]["observedViews"]:
                # A hidden component needs a verified occluder in this view.
                if np.count_nonzero(predicted == key) > max(2, 0.03 * part["mask"].any(axis=axis).sum()):
                    return None
            elif (predicted[expected == key] == key).mean() < 0.65:
                return None
    return min(agree)


def fit_solids(volume, images, samples):
    """Match orthographic technical views with distinct, constant material colours."""
    if len({_VIEWS[v][0] for v in samples}) < 3:
        return None
    maps, keys = _palette(images, samples)
    if len(keys) < 3:
        return None
    parts = []
    for key in keys:
        part = _solid(volume, maps, key)
        if not part:
            return None
        parts.append(part)
    order = sorted(range(len(parts)), key=lambda i: (parts[i]["kind"] == "radial", -parts[i]["mask"].sum()))
    parts = [parts[i] for i in order]
    keys = [keys[i] for i in order]
    whole = np.zeros_like(volume)
    connected_edges = 0
    for i, piece in enumerate(parts):
        mask = piece["mask"]
        exposed = 0
        for d in range(3):
            projected = volume.any(d)
            if (mask.any(d) & ~ndi.binary_erosion(projected)).sum() >= 3:
                exposed += 1
        if exposed >= 2:
            connected_edges += 1
        if piece["kind"] == "block":
            overlap = mask & whole
            if overlap.sum() > 0.18 * mask.sum():
                return None
            mask[overlap] = False
        elif any((mask & other["mask"]).any() for other in parts[:i] if other["kind"] == "radial"):
            return None
        if mask.sum() < max(18, 0.002 * volume.sum()) or ndi.label(mask)[1] != 1:
            return None
        whole |= mask
    if connected_edges < 2 or whole.sum() < 0.55 * volume.sum():
        return None
    # Reject painted bands on a continuous solid. A visible colour break
    # must coincide with a change in the occupied cross section.
    structural = 0
    for piece in parts:
        mask = piece["mask"]
        if piece["kind"] == "radial":
            structural += 1
            continue
        for axis in range(3):
            plane = np.moveaxis(volume, axis, 0)
            start, end = np.flatnonzero(mask.any(axis=tuple(d for d in range(3) if d != axis)))[[0, -1]]
            if any(
                0 < i < len(plane)
                and plane[i - 1].any()
                and plane[i].any()
                and (plane[i - 1] ^ plane[i]).sum() > 0.22 * max(plane[i - 1].sum(), plane[i].sum())
                for i in (start, end + 1)
            ):
                structural += 1
                break
    if structural < len(parts) - 1:
        return None
    # Subpixel mask sampling can add one cell just outside a fitted rim.
    # Restore only lost rays, against an observed matching material.
    for view, colors in maps.items():
        d = _VIEWS[view][0]
        missing = volume.any(d) & ~whole.any(d)
        if not missing.any():
            continue
        for piece, key in zip(parts, keys):
            mask = piece["mask"]
            hits = missing & (colors == key)
            if not hits.any():
                continue
            edge = ndi.binary_dilation(mask) & volume & ~whole & np.expand_dims(hits, d)
            mask |= edge
            whole |= edge
    # No uncovered silhouette rays, even at subpixel boundaries.
    if any(not np.array_equal(whole.any(d), volume.any(d)) for d in range(3)):
        return None
    agreement = _visible(parts, maps, keys)
    if agreement is None:
        return None
    for piece in parts:
        piece["evidence"]["minVisibleAgreement"] = round(agreement, 4)
    blocks = [p for p in parts if p["kind"] == "block"]
    if not blocks:
        return None
    root = min(blocks, key=lambda p: (np.argwhere(p["mask"])[:, 2].min(), -p["mask"].sum()))
    root["kind"] = "body"
    for piece in blocks:
        if piece is root:
            continue
        # A long member pierced by a single round part can rotate about its
        # line. Two distinct points on that line are valid local origins.
        lo, hi = np.array([f(np.argwhere(piece["mask"]), axis=0) for f in (np.min, np.max)])
        extent = hi - lo + 1
        if extent.max() < 2.5 * np.median(extent):
            continue
        joints = []
        for p in parts:
            if p["kind"] != "radial":
                continue
            axis = p["axis"]
            center = p["evidence"]["center"]
            if axis == extent.argmax() or not (piece["mask"] & p["mask"]).any():
                continue
            pivot = np.insert(center, axis, (hi[axis] + lo[axis]) / 2)
            along = extent.argmax()
            if (
                np.all((lo <= pivot) & (pivot <= hi))
                and min(pivot[along] - lo[along], hi[along] - pivot[along]) > 0.15 * extent[along]
            ):
                joints.append((axis, pivot))
        if len(joints) == 1:
            piece["axis"], piece["joint"] = joints[0]
            piece["evidence"]["crossingAxis"] = True
    return whole, [root] + [p for p in parts if p is not root]
