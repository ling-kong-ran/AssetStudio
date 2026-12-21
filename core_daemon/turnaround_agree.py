"""Whether registered turnaround drawings can all be outlines of one solid.

Each drawing is a silhouette. Extruded along its viewing direction and
intersected with the others it leaves the largest solid that every view
allows. Where a drawing shows something this solid does not project back
onto, the other views have nothing behind it, and a model that covers it shows
up in them as extra.

The test is one-sided. Drawings that pass can still disagree about what sits
where, a knob at two depths for example, as long as each outline has something
standing there.
"""

from __future__ import annotations

import cv2
import numpy as np

# Voxels along the longest dimension of the frame.
CELLS = 224
# Cells of slack on each side, about the offset turnaround_check forgives.
SLACK = 2
# A view explained less than this is unlikely to reach turnaround_check.READY together
# with the others. The sheets measured so far split cleanly: contradictory ones explain
# under 88, usable ones over 95.
FLOOR = 92.0
# World axes (x, y, z as 0, 1, 2) of each drawing's u and v.
_PLANE = {"front": (0, 2), "side": (1, 2), "back": (0, 2), "top": (0, 1)}
_BAND = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SLACK + 1, 2 * SLACK + 1))


def _grow(grid):
    return cv2.dilate(grid.astype(np.uint8), _BAND).astype(bool)


def _resample(mask, extent, us, vs):
    """Drawing on a world grid, indexed [u, v]. An extent may run right to left."""
    h, w = mask.shape
    left, right, bottom, top = extent
    column = np.floor((us - left) / (right - left) * w).astype(int)
    row = np.floor((top - vs) / (top - bottom) * h).astype(int)
    inside = ((column >= 0) & (column < w))[:, None] & ((row >= 0) & (row < h))[None, :]
    return mask[np.clip(row, 0, h - 1)[None, :], np.clip(column, 0, w - 1)[:, None]] & inside


def grids(masks, extents):
    """Every drawing on one isotropic grid. Returns ({view: grid}, three axis arrays)."""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for view, extent in extents.items():
        for axis, ends in zip(_PLANE[view], (extent[:2], extent[2:])):
            low[axis], high[axis] = min(low[axis], *ends), max(high[axis], *ends)
    cell = float((high - low).max()) / CELLS
    axes = [low[i] + (np.arange(int(np.ceil((high[i] - low[i]) / cell)) + 2 * SLACK + 2) - SLACK - .5) * cell
            for i in range(3)]
    return {view: _resample(masks[view], extents[view], axes[_PLANE[view][0]], axes[_PLANE[view][1]])
            for view in masks}, axes


def explained(drawn, use):
    """Percent of each drawing in `use` that the solid allowed by all of `use`
    projects back onto, and the part of each that it leaves out."""
    profile = np.ones_like(drawn["front"])
    for view in ("front", "back"):
        if view in use:
            profile &= _grow(drawn[view])
    solid = profile[:, None, :] & _grow(drawn["side"])[None, :, :]
    if "top" in use:
        solid &= _grow(drawn["top"])[:, :, None]
    seen = {"front": solid.any(axis=1), "side": solid.any(axis=0), "top": solid.any(axis=2)}
    seen["back"] = seen["front"]
    share, left_out = {}, {}
    for view in use:
        left_out[view] = drawn[view] & ~_grow(seen[view])
        share[view] = round(100 * (1 - float(left_out[view].sum()) / max(1, int(drawn[view].sum()))), 1)
    return share, left_out


def largest_box(region, view, axes):
    """Bounding box of the largest connected area, (u0, v0, u1, v1) in the view's metres."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    # Grids are indexed [u, v], so OpenCV's x runs along v.
    v0, u0, dv, du = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), :4]
    us, vs = axes[_PLANE[view][0]], axes[_PLANE[view][1]]
    return [round(float(x), 3) for x in (us[u0], vs[v0], us[u0 + du - 1], vs[v0 + dv - 1])]
