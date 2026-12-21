"""Conservative component and section analysis on an orthographic visual hull.

A run follows face-adjacent regions until their topology changes. Only one
family of parallel cuts is selected, so independent views cannot slice the
same part into smaller fragments. Coordinates remain in the carver's XYZ grid.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_fill_holes, find_objects, label


_CAMERAS = (("left", "right"), ("front", "back"), ("bottom", "top"))


def _runs(sections):
    """Give consecutive components the same ID only for one-to-one contacts."""
    ids = np.zeros(sections.shape, np.int32)
    previous = np.zeros(sections.shape[1:], np.int32)
    mapping = np.zeros(1, np.int32)
    last = 0
    branched = []
    for z, plane in enumerate(sections):
        current, n = label(plane)
        if n > 128:  # Ambiguous speckle or very repetitive geometry.
            return
        table = np.zeros((len(mapping), n + 1), bool)
        table[previous, current] = True
        table[0] = table[:, 0] = False
        src, dst = np.nonzero(table)
        single = (table.sum(0)[dst] == 1) & (table.sum(1)[src] == 1)
        new = np.zeros(n + 1, np.int32)
        new[dst[single]] = mapping[src[single]]
        starts = np.flatnonzero(new[1:] == 0) + 1
        new[starts] = last + np.arange(1, len(starts) + 1)
        last += len(starts)
        ids[z] = new[current]
        previous, mapping = current, new
        branched.append(n > 1)
    if not any(branched):
        return
    for i, region in enumerate(find_objects(ids), 1):
        span = region[0]
        if sum(branched[span]) >= .09 * max(sections.shape):
            yield span.start, span.stop, ids[span] == i


def _trim_flare(run, sections, start, end, reverse):
    """Test a narrow exposed end against an overextended hidden footprint.

    Adjacent bodies can fill depth behind a protrusion in the visual hull.
    Require a persistent end, a single abrupt widening and redundant rays
    along *every* axis before proposing any subtraction.
    """
    tip = run[::-1] if reverse else run
    areas = tip.sum(axis=(1, 2))
    span = int(np.argmax(np.diff(areas))) + 1
    if min(span, len(run) - span) < max(2, .22 * len(run)):
        return None
    if areas[span] < 2.8 * areas[:span].max():
        return None
    footprint = tip[span-1]
    if (tip[:span] & footprint).sum() < .7 * tip[:span].sum():
        return None
    clipped = tip.copy()
    clipped[span:] &= footprint
    if not clipped[span:].all(axis=0)[footprint].all():
        return None
    clipped = clipped[::-1] if reverse else clipped
    remove = np.zeros_like(sections)
    remove[start:end] = run & ~clipped
    after = sections & ~remove
    if all(np.array_equal(after.any(i), sections.any(i)) for i in range(3)):
        return clipped, remove
    return None


def _branches(volume, axis):
    planes = np.moveaxis(volume, axis, 0)
    scale = max(planes.shape)
    mass = volume.sum()
    candidates = []
    for lo, hi, run in _runs(planes):
        length = hi - lo
        if length < max(3, .105 * scale) or run.sum() < .0009 * mass:
            continue
        before = lo > 0 and np.any(planes[lo-1] & run[0])
        after = hi < len(planes) and np.any(planes[hi] & run[-1])
        if not (before or after):
            continue
        remove = None
        if before != after and length >= 4:
            correction = _trim_flare(run, planes, lo, hi, before)
            if correction is not None:
                run, remove = correction
        aspect = float(length / np.sqrt(run.sum() / length))
        if aspect < 1.25 or run.sum() > .33 * mass:
            continue
        common = run.all(axis=0)
        stable = float(common.sum() * length / run.sum())
        # A branch reconnecting at both ends is more often a hole boundary.
        # Only straight, repeatable slender members can pass this test.
        if before and after and (stable < .72 or aspect < 1.75):
            continue
        candidates.append((lo, hi, run, before, after, remove, aspect, stable))
        if len(candidates) > 16:
            return []

    parts = []
    used = np.zeros_like(planes)
    for lo, hi, run, before, after, remove, aspect, stable in candidates:
        peers = sum(
            min(hi, b) - max(lo, a) >= .75 * max(hi-lo, b-a)
            and .35 <= other.sum() / run.sum() <= 2.85
            for a, b, other, *_ in candidates
        )
        if peers < 2 and (before and after or aspect < 1.5 and remove is None):
            continue
        part = np.zeros_like(planes)
        part[lo:hi] = run
        if peers >= 2 and before != after:
            # A side attachment may still be visible past the junction.
            # Only follow it if its entire footprint terminates soon after.
            beyond = planes[hi:] if after else planes[:lo][::-1]
            end = run[-1] if after else run[0]
            gaps = np.flatnonzero(~beyond[:, end].any(axis=1))
            if len(gaps) and 1 < gaps[0] < .65 * (hi - lo) and beyond[gaps[0]].any():
                extra = beyond[:gaps[0]] & end
                if extra.sum() >= .65 * end.sum() * len(extra) and label(extra)[1] == 1:
                    tail = part[hi:] if after else part[:lo][::-1]
                    tail[:len(extra)] = extra
        if stable > .65:
            # Continue a post through a short crossing if the same footprint
            # reappears beyond it. Never extrapolate through a broad slab.
            for a, b, other, *_ in candidates:
                if not 0 < a - hi <= .8 * min(hi-lo, b-a):
                    continue
                overlap = run[-1] & other[0]
                if (overlap.sum() >= .9 * (run[-1] | other[0]).sum()
                        and planes[hi:a, overlap].all()):
                    part[hi:a] = overlap
                    part[a:b] = other
                    break
        if np.any(used & part) or label(part)[1] != 1:
            continue
        used |= part
        kind = "support" if stable > .65 and peers >= 2 else "branch"
        proposal = dict(mask=np.moveaxis(part, 0, axis), axis=axis, kind=kind,
                        confidence=.92 if peers >= 2 else .80,
                        evidence=dict(length=int(part.any(axis=(1, 2)).sum()),
                                      aspect=aspect, persistence=stable,
                                      parallelCount=int(peers)))
        if remove is not None:
            proposal["remove"] = np.moveaxis(remove, 0, axis)
        parts.append(proposal)
    return parts


def _edge_votes(images, samples, axis, seam):
    """Strength of a common foreground colour break in independent cameras."""
    votes = []
    for normal, names in enumerate(_CAMERAS):
        if normal == axis:
            continue
        dim = axis - int(normal < axis)
        strongest = 0.
        for key in names:
            if key not in images or key not in samples:
                continue
            rgb = np.moveaxis(images[key], dim, 0)
            fg = np.moveaxis(samples[key], dim, 0)
            for cut in range(max(1, seam-1), min(len(fg), seam+2)):
                common = fg[cut] & fg[cut-1]
                if common.sum() < 3:
                    continue
                diff = rgb[cut, common].astype(float) - rgb[cut-1, common]
                strength = np.linalg.norm(diff, axis=1)
                strongest = max(strongest, float((strength > 32).mean()))
        votes.append(strongest)
    return sorted(votes, reverse=True)


def _layers(volume, images, samples, axis):
    """Find persistent steps or constrictions, never colour-only seams."""
    planes = np.moveaxis(volume, axis, 0)
    areas = planes.sum(axis=(1, 2))
    lo, last = np.flatnonzero(areas)[[0, -1]]
    flank = max(2, round(max(volume.shape) * .045))
    choices = []
    for seam in range(lo + flank, last + 2 - flank):
        left = areas[seam-flank:seam]
        right = areas[seam:seam+flank]
        if min(left.min(), right.min()) == 0:
            continue
        if max(left[-1], right[0]) < .05 * areas.max():
            continue
        small, large = (left, right) if left[-1] < right[0] else (right, left)
        step = 1 - float(min(left[-1], right[0]) / max(left[-1], right[0]))
        persistent = 1 - float(np.median(small) / np.median(large))
        if step < .065 or persistent < max(.065, .55 * step):
            continue
        change = max(np.median(abs(np.diff(left))), np.median(abs(np.diff(right))))
        if abs(right[0] - left[-1]) < 2.4 * change:
            continue
        if label(planes[seam-1])[1] > 1 and label(planes[seam])[1] > 1:
            continue
        first, second = _edge_votes(images, samples, axis, seam)
        widths = []
        for dim in (0, 1):
            a, b = (np.ptp(np.flatnonzero(p.any(axis=dim))) + 1 for p in planes[seam-1:seam+1])
            widths.append(1 - float(min(a, b) / max(a, b)))
        if min(widths) < .022 and max(widths) < .35:
            continue
        strong_step = step >= .32 and min(widths) >= .12 and persistent > .85 * step
        if not (strong_step or first >= .48 and (second >= .26 or min(widths) >= .04)):
            continue
        score = .55 * step + .30 * first + .15 * second
        choices.append((score, seam, step, first, second))
    cuts = {}
    for _, seam, step, first, second in sorted(choices, reverse=True):
        if any(abs(seam-other) < flank for other in cuts):
            continue
        cuts[seam] = dict(step=step, edgeCoverage=first, secondCoverage=second)
        if len(cuts) == 4:
            break
    bounds = [lo, *sorted(cuts), last+1]
    intervals = list(zip(bounds, bounds[1:]))
    # Prefer a long central section when the two largest masses are similar.
    trunk = max(intervals, key=lambda ab: areas[slice(*ab)].sum() * np.sqrt(ab[1] - ab[0]))
    parts = []
    for a, b in intervals:
        if (a, b) == trunk or label(planes[a:b])[1] != 1:
            continue
        piece = np.zeros_like(planes)
        piece[a:b] = planes[a:b]
        evidence = cuts[b if b <= trunk[0] else a]
        parts.append(dict(mask=np.moveaxis(piece, 0, axis), kind="layer", axis=axis,
                          confidence=.78 + .12 * evidence["edgeCoverage"], evidence=evidence))
    return parts


def branch_parts(volume, images, samples) -> list[dict]:
    """Return disjoint occupied masks, leaving the main body for the caller."""
    if not volume.any():
        return []
    for sample in samples.values():
        holes = binary_fill_holes(sample) & ~sample
        regions = find_objects(label(holes)[0])
        significant = [r for r in regions if holes[r].size >= .003 * sample.size]
        compact = [r for r in significant if min(holes[r].shape) >= .6 * max(holes[r].shape)]
        # Small round apertures can rasterize to perfect squares. Check the
        # filled outline too, to distinguish curved plates from boxy grids.
        filled = sample | holes
        bounds = find_objects(filled, max_label=1)[0]
        curved = bounds is not None and filled[bounds].mean() < .85
        if (any(holes[r].mean() < .86 for r in significant)
                or sum(holes[r].mean() < .94 for r in compact) >= 2
                or curved and len(compact) >= 2):
            # Curved through-holes produce long false branches in section.
            return []
    groups = [_branches(volume, axis) for axis in (2, 1, 0)]
    parts = max(groups, key=lambda group: sum(p["mask"].sum() for p in group))
    remainder = volume.copy()
    for part in parts:
        if "remove" in part:
            remainder[part["remove"]] = False
    # Two individually redundant regions might jointly erase a ray.
    if any("remove" in p for p in parts):
        if (any(not remainder[p["mask"]].all() for p in parts)
                or any(not np.array_equal(volume.any(i), remainder.any(i)) for i in range(3))):
            return []
    for part in parts:
        remainder[part["mask"]] = False
    if remainder.sum() < .18 * volume.sum():
        return []
    components, _ = label(remainder)
    body = components == (np.bincount(components.ravel())[1:].argmax() + 1)
    axes = (parts[0]["axis"],) if parts else (2, 1, 0)
    choices = [_layers(body, images, samples, axis) for axis in axes]
    return parts + max(choices, key=lambda group: sum(p["confidence"] for p in group))
