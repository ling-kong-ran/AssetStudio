"""Optional frame hypothesis for a fully occluded, thin visual-hull intersection."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label


# From negative and positive ends of each world axis, respectively. The sampled
# masks have already been flipped and aligned to the voxel grid by the carver.
_VIEWS = (("left", "right"), ("front", "back"), ("bottom", "top"))


def _bridges(profile, observations):
    """Find short filled runs between two matching sets of separated supports."""
    # Measure the thickness in *each* elevation, before intersecting the runs.
    # Two offset thick slabs could have an arbitrarily thin overlap.
    starts = profile[:, 0].astype(int) + (~profile[:, :-1] & profile[:, 1:]).sum(axis=1)
    bounds = np.flatnonzero(np.diff(np.r_[False, starts == 1, False]))
    for lo, hi in bounds.reshape(-1, 2):
        thickness = hi - lo
        flank = max(2, thickness)
        if lo < flank or hi + flank > len(profile):
            continue
        neighbors = np.vstack((profile[lo-flank:lo], profile[hi:hi+flank]))
        stable, extent = neighbors.all(axis=0), neighbors.any(axis=0)
        if not stable.any() or stable.sum() < .75 * extent.sum():
            continue
        if label(stable)[1] != label(extent)[1]:
            continue
        first, last = np.flatnonzero(stable)[[0, -1]]
        if last - first + 1 < 6 * thickness:
            continue
        gap = ~extent
        gap[:first] = gap[last:] = False
        if gap.sum() < (last - first + 1) / 2 or not profile[lo:hi, first:last+1].all():
            continue
        # A support lost through intersection with another view is insufficient
        # evidence for a gap. Check the actual observations on both flanks.
        if any(m[lo-flank:lo, gap].any() or m[hi:hi+flank, gap].any()
               or not m[lo:hi, first:last+1].all() for m in observations):
            continue
        yield lo, hi, gap, stable


def _hidden(sections, start, end, axis, samples, views, cut):
    for key in views:
        nearer = sections[:start] if key == _VIEWS[axis][0] else sections[end:]
        if not samples[key][cut].all() or not nearer.any(axis=0)[cut].all():
            return False
    return True


def _same_profiles(before, after):
    """Compare hits from both ends, including rays with no hits at all."""
    for dim in (1, 2):
        if not np.array_equal(before.any(axis=dim), after.any(axis=dim)):
            return False
        for a, b in ((before, after), (np.flip(before, dim), np.flip(after, dim))):
            if not np.array_equal(a.argmax(axis=dim), b.argmax(axis=dim)):
                return False
    return True


def refine_supports(volume: np.ndarray, samples: dict) -> tuple[np.ndarray, dict]:
    """Offer a subtractive alternative, without claiming to resolve hidden depth.

    All supplied viewing rays keep their first hit. The input is never mutated.
    Region intervals are half-open voxel indices along the stated world axis.
    """
    regions = []
    report = {
        "applied": False,
        "removedVoxels": 0,
        "regions": regions,
        "assumption": "Thin crossings continue along the separated supports as a frame.",
        "uncertainty": "An occluded frame and a solid sheet can produce identical silhouettes.",
    }
    cameras = [[k for k in names if k in samples] for names in _VIEWS]
    if not all(cameras) or not volume.size:
        return volume, report

    result = volume.copy()
    for axis, views in enumerate(cameras):
        sections = np.moveaxis(result, axis, 0)
        bridges = []
        for normal in range(3):
            if normal == axis:
                continue
            # Dropping the camera normal leaves the other two axes in world order.
            depth = axis - int(normal < axis)
            profile = np.moveaxis(result.any(axis=normal), depth, 0)
            observed = [np.moveaxis(samples[k], depth, 0) for k in cameras[normal]]
            bridges.append(list(_bridges(profile, observed)))

        # The first elevation drops the first in-plane axis, so it describes
        # the second coordinate of a section, and vice versa.
        for a, b, cols, col_support in bridges[0]:
            for c, d, rows, row_support in bridges[1]:
                lo, hi = max(a, c), min(b, d)
                if lo >= hi:
                    continue
                cut = rows[:, None] & cols
                anchors = row_support[:, None] & col_support
                start, end = min(a, c), max(b, d)
                if not sections[start-1:end+1, anchors].all():
                    continue
                layer = sections[lo:hi]
                # Avoid partial plates, and never detach an out-of-plane contact.
                if (not layer[:, cut].all() or sections[lo-1][cut].any()
                        or sections[hi][cut].any()):
                    continue
                if not _hidden(sections, start, end, axis, samples, views, cut):
                    continue
                # Check both visible outlines and in-plane connectivity. Together
                # with the empty contacts above/below this preserves all paths.
                frame = layer & ~cut
                if any(label(s)[1] != 1 for s in frame) or not _same_profiles(layer, frame):
                    continue
                layer[:] = frame
                removed = int(cut.sum() * (hi - lo))
                regions.append({"axis": "xyz"[axis], "start": int(lo), "stop": int(hi),
                                "occludedBy": views, "removedVoxels": removed})
                report["removedVoxels"] += removed
    report["applied"] = bool(regions)
    return result, report
