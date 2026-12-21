"""Conservative bilateral part proposals from three aligned orthographic views.

A paint patch only supplies an anchor. A proposal needs two mirrored top
components, a compatible side component and exposed geometry on both front
profiles. Endpoints and pivots are inferred, never mechanical annotations.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import nlargest
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import fidelity as _fid


@dataclass(eq=False)
class _Patch:
    mask: np.ndarray
    color: np.ndarray
    hue: np.ndarray
    u: tuple[float, float]
    v: tuple[float, float]
    fill: float


def _crop(view, *, vertical_flip=False, horizontal_flip=False):
    """Unit crop per view. In array order the axes are XY, ZY and ZX."""
    rgb, fg = view
    left, r, b, t = map(int, _fid._bbox(fg))
    rgb, fg = rgb[b:t, left:r], fg[b:t, left:r]
    if vertical_flip:
        rgb, fg = rgb[::-1], fg[::-1]
    if horizontal_flip:
        rgb, fg = rgb[:, ::-1], fg[:, ::-1]
    # Keep connected component labelling inexpensive on large sheets and in
    # deployments where the optional scipy.ndimage accelerator is unavailable.
    limit = 512 if _fid._ndi is not None else 160
    if max(fg.shape) > limit:
        dims = tuple(max(1, round(limit * n / max(fg.shape))) for n in fg.shape[::-1])
        fg = np.asarray(Image.fromarray(fg).resize(dims, Image.Resampling.NEAREST))
        rgb = np.asarray(Image.fromarray(rgb).resize(dims, Image.Resampling.BILINEAR))
    return rgb, fg


def _chroma(rgb):
    # Project away luminance so a lit and a shaded instance can still match.
    a = rgb.astype(np.float32)
    a -= a.mean(axis=-1, keepdims=True)
    return a / np.maximum(1e-6, np.linalg.norm(a, axis=-1, keepdims=True))


def _patches(rgb, fg, *, side=False):
    h = fg.shape[0]
    min_area = max(10, round(0.0025 * int(fg.sum())))
    chromatic = (np.ptp(rgb, axis=2) >= 23) & fg
    hue = _chroma(rgb)
    # Partition saturated foreground by dominant hue directions, then by
    # spatial connectivity. Two pieces of matching paint never form one blob
    # merely because their colours agree.
    remaining = chromatic.copy()
    if int(remaining.sum()) >= min_area:
        r, g, b = np.moveaxis(hue, -1, 0)
        angle = np.arctan2(np.sqrt(3.0) * (g - b), 2 * r - g - b)
        bins = np.floor((angle + np.pi) * (24 / (2 * np.pi))).astype(int) % 24
        for _ in range(8):
            counts = np.bincount(bins[remaining], minlength=24)
            mode = int(counts.argmax())
            if counts[mode] < min_area / 4:
                break
            centre = hue[remaining & (bins == mode)].mean(axis=0)
            band = remaining & ((hue @ centre) > 0.9)
            remaining &= ~band
            if side:
                # Paint can be interrupted by narrow seams in side view.
                # Grow only along Z, never across gaps between pieces along Y.
                padded = np.pad(band, ((1, 1), (0, 0)))
                band |= padded[2:] & padded[:-2] & fg
            for mask in _fid._components(band, min_area):
                yield _patch(mask, rgb, chromatic=True)
    # Also cover physically isolated achromatic objects. Never split a
    # connected monochrome silhouette down its arbitrary centre line.
    for mask in _fid._components(fg, min_area):
        if not side and mask[: h // 2].any() and mask[h // 2 :].any():
            continue
        if int((mask & chromatic).sum()) < 0.2 * int(mask.sum()):
            yield _patch(mask, rgb, chromatic=False)


def _patch(mask, rgb, *, chromatic):
    left, r, b, t = _fid._bbox(mask)
    h, w = mask.shape
    color = np.median(rgb[mask], axis=0)
    direction = _chroma(color) if chromatic else np.zeros(3)
    return _Patch(
        mask, color, direction, (left / w, r / w), (b / h, t / h), float(mask.sum() / ((r - left) * (t - b)))
    )


def _same_paint(a, b):
    if not np.any(a.hue) or not np.any(b.hue):
        return bool(not np.any(a.hue) and not np.any(b.hue) and abs(a.color.mean() - b.color.mean()) < 36)
    return a.hue @ b.hue > 0.9


def _span(bounds):
    return bounds[1] - bounds[0]


def _along_length(a, b):
    """Allow small registration or occlusion offsets but reject distant hits."""
    left, right = max(a[0], b[0]), min(a[1], b[1])
    small, large = sorted((_span(a), _span(b)))
    if right - left < 0.38 * small or small < 0.45 * large:
        return 0.0
    return 0.65 * (right - left) / small + 0.35 * small / large


def _runs(line):
    ends = np.flatnonzero(np.diff(np.r_[False, line, False]))
    return ends.reshape(-1, 2)


def _expand_length(top, patch):
    """Follow continuous foreground past the paint to a visible end cap.

    Skip long runs through the body. Never extend to the far end of a
    different same-coloured object merely because it shares an X coordinate.
    """
    h, w = top.shape
    a, b = patch.u
    left, right = [], []
    for i in np.flatnonzero(patch.mask.any(axis=1)):
        for lo, hi in _runs(top[i]):
            if not patch.mask[i, lo:hi].any():
                continue
            if 0 <= a - lo / w <= 1.2 * (b - a):
                left.append(lo / w)
            if 0 <= hi / w - b <= 1.2 * (b - a):
                right.append(hi / w)
    minimum = max(3, 0.13 * h * _span(patch.v))
    return (
        float(np.quantile(left, 0.12)) if len(left) >= minimum else a,
        float(np.quantile(right, 0.88)) if len(right) >= minimum else b,
    )


def _gap_fraction(mask, x, other_axis):
    """Rows with a break between the proposed attachment and the centreline."""
    h, w = mask.shape
    col0, col1 = int(x[0] * w), int(np.ceil(x[1] * w))
    row0, row1 = int(other_axis[0] * h), int(np.ceil(other_axis[1] * h))
    gap_rows = 0
    for line in mask[row0:row1, : w // 2]:
        for lo, hi in _runs(line):
            if hi <= col0 or lo >= col1:
                continue
            if hi < w // 2 - max(1, 0.02 * w) and not line[hi : hi + max(2, int(0.012 * w))].any():
                gap_rows += 1
                break
    return gap_rows / max(1, row1 - row0)


def _front_profile(front, x, z):
    """Return foreground support, exposed edges, and a narrow slanted branch."""
    h, w = front.shape
    x0, x1 = x
    z0, z1 = z
    col0, col1 = int(x0 * w), int(np.ceil(x1 * w))
    row0, row1 = int(z0 * h), int(np.ceil(z1 * h))
    region = front[row0:row1, col0:col1]
    fill = float(region.mean()) if region.size else 0.0
    gap = _gap_fraction(front, x, z)
    profile = []
    start, stop = max(0, x0 - 0.35 * _span(x)), min(0.48, x1 + 0.55 * _span(x))
    for c in range(int(start * w), int(stop * w)):
        for lo, hi in _runs(front[:, c]):
            mid = 0.5 * (lo + hi) / h
            if z0 - 0.2 * _span(z) <= mid <= z1 + 0.2 * _span(z) and 0.035 * _span(z) < (
                hi - lo
            ) / h < 0.62 * _span(z):
                profile.append((c, lo / h, hi / h))
                break
    if len(profile) > 0.65 * (col1 - col0):
        p = np.array(profile, dtype=float)
        segments = np.split(p, np.flatnonzero(np.diff(p[:, 0]) > max(2, 0.008 * w)) + 1)
        p = max(segments, key=lambda s: np.sum((s[:, 0] >= col0) & (s[:, 0] < col1)))
        mid = p[:, 1:].mean(axis=1)
        if (
            len(p) > 0.65 * (col1 - col0)
            and np.ptp(mid) >= 0.32 * _span(z)
            and abs(np.corrcoef(mid, p[:, 0])[0, 1]) > 0.88
        ):
            return fill, gap, (p[0, 0] / w, (p[-1, 0] + 1) / w, p[:, 1].min(), p[:, 2].max(), mid[-1])
    return fill, gap, None


def _candidate(t1, t2, s, top, front, dims, mirror, longitudinal, outline):
    x = min(t1.v[0], 1 - t2.v[1]), max(t1.v[1], 1 - t2.v[0])
    z = s.v
    projections = [_front_profile(f, x, z) for f in (front, front[:, ::-1])]
    support = min(p[0] for p in projections)
    gap = min(p[1] for p in projections)
    if support < 0.1:
        return None
    # Require an actual break between a candidate and the main body, in at
    # least one view and on both sides. This excludes decals on a solid box.
    gap_top = min(_gap_fraction(f.T, x, t.u) for f, t in ((top, t1), (top[::-1], t2)))
    if max(gap, gap_top) < 0.08:
        return None

    e1, e2 = _expand_length(top, t1), _expand_length(top, t2)
    y = (
        min(0.5 * (e1[0] + e2[0]), s.u[0], t1.u[0], t2.u[0]),
        max(0.5 * (e1[1] + e2[1]), s.u[1], t1.u[1], t2.u[1]),
    )
    px, py, pz = [(lo + hi) / 2 for lo, hi in (x, y, z)]
    shape = "unknown"
    if all(p[2] is not None for p in projections):
        shape = "tapered"
        branch = np.mean([p[2] for p in projections], axis=0)
        x = min(x[0], branch[0]), max(x[1], branch[1])
        z = min(z[0], branch[2]), max(z[1], branch[3])
        px, pz = x[1], branch[4]
        # The inboard end is typically hidden in the top silhouette. A
        # foreground run there includes the body, not the tapered extension.
        y = min(t1.u[0], t2.u[0], s.u[0]), max(t1.u[1], t2.u[1], s.u[1])
        py = sum(y) / 2
    elif (
        0.55 <= _span(x) * dims[0] / (_span(z) * dims[2]) <= 1.8
        and 0.46 <= min(t1.fill, t2.fill, s.fill) < 0.95
    ):
        shape = "rounded"
    rgb = np.median([t1.color, t2.color, s.color], axis=0)
    confidence = (
        0.4 * mirror
        + 0.25 * longitudinal
        + 0.2 * min(1.0, support / 0.4)
        + 0.15 * min(1.0, max(gap, gap_top) / 0.35)
    )
    neg = {"x": x, "y": y, "z": z}
    pos = {**neg, "x": (1 - x[1], 1 - x[0])}
    members = []
    for label, box, pivot, patch in [("negX", neg, [px, py, pz], t1), ("posX", pos, [1 - px, py, pz], t2)]:
        member = {
            "side": label,
            "bbox01": {k: [round(float(q), 5) for q in values] for k, values in box.items()},
            "bbox": {
                k: [round(float(q - origin) * size, 5) for q in values]
                for (k, values), origin, size in zip(box.items(), (0.5, 0.5, 0.0), dims)
            },
            "pivot01": [round(float(q), 5) for q in pivot],
            "pivot": [
                round(float(q - origin) * size, 5) for q, origin, size in zip(pivot, (0.5, 0.5, 0.0), dims)
            ],
            "outline01": outline(patch.mask, True),
        }
        members.append(member)
    return {
        "confidence": round(float(confidence), 3),
        "shape": shape,
        "color": "#" + "".join(f"{int(round(q)):02x}" for q in rgb),
        "members": members,
        "sideOutline01": outline(s.mask, False),
        "evidence": {
            "mirrorIoU": round(mirror, 3),
            "lengthAgreement": round(longitudinal, 3),
            "frontSupport": round(support, 3),
            "frontGap": round(gap, 3),
            "topGap": round(gap_top, 3),
        },
    }


def _same_envelope(a, b):
    """Different paint islands can still expand to the very same attachment."""
    box_a, box_b = (pair["members"][0]["bbox01"] for pair in (a, b))
    for k in "xyz":
        first, second = box_a[k], box_b[k]
        common = min(first[1], second[1]) - max(first[0], second[0])
        if common < 0.7 * min(_span(first), _span(second)):
            return False
    return True


def paired_candidates(views, frame, *, max_parts: int, outline: Callable) -> list[dict[str, Any]]:
    """Find non-overlapping bilateral proposals, never claiming semantic labels."""
    if max_parts < 2:
        return []
    rgb, top = _crop(views["top"], vertical_flip=frame.flip_w, horizontal_flip=frame.flip_l)
    patches = nlargest(48, _patches(rgb, top), key=lambda t: t.mask.sum())
    twins = []
    for a in patches:
        if a.v[1] > 0.48:
            continue
        for b in patches:
            if b.v[0] < 0.52 or not _same_paint(a, b) or not _along_length(a.u, b.u):
                continue
            overlap = _fid._iou(a.mask, b.mask[::-1])
            if overlap >= 0.6:
                twins.append((overlap, a, b))
    if not twins:
        return []
    rgb, side = _crop(views["side"], vertical_flip=True)
    _, front = _crop(views["front"], vertical_flip=True)
    sides = nlargest(48, _patches(rgb, side, side=True), key=lambda t: t.mask.sum())
    proposals = []
    for mirror, a, b in twins:
        scores = []
        for s in sides:
            if _same_paint(a, s) and _same_paint(b, s):
                agreement = min(_along_length(a.u, s.u), _along_length(b.u, s.u))
                if agreement:
                    scores.append((agreement, s))
        scores.sort(key=lambda p: p[0], reverse=True)
        if not scores:
            continue
        agreement, s = scores[0]
        # Do not guess which of two equally likely same-coloured side
        # regions belongs to this pair. A shared Y interval is not an ID.
        if len(scores) > 1 and scores[1][0] > agreement - 0.07:
            continue
        proposal = _candidate(a, b, s, top, front, (frame.W, frame.L, frame.H), mirror, agreement, outline)
        if proposal is not None and proposal["confidence"] >= 0.72:
            proposals.append((proposal, (a, b, s)))
    proposals.sort(key=lambda p: p[0]["confidence"], reverse=True)
    accepted = []
    used = set()
    for pair, anchors in proposals:
        if used.intersection(anchors) or any(_same_envelope(pair, p) for p in accepted):
            continue
        used.update(anchors)
        pair["id"] = f"pair{len(accepted) + 1:02d}"
        for member in pair["members"]:
            member["id"] = pair["id"] + "_" + member["side"]
        accepted.append(pair)
        if len(accepted) >= max_parts // 2:
            break
    return accepted
