"""Recover visible area missed by an exterior outline, using editable placements.

A repeated, rooted shape can be in front of another object for its entire
length. Its exterior silhouette gives no scale constraint. Learn a local
colour likelihood only if two disjoint sets of image tiles agree, then test
bounded size changes by ray casting. No reference pixels enter a material.
"""

from __future__ import annotations

import time

import cv2
import numpy as np
from scipy import ndimage

from . import reference_fit as rf


def _likelihood(rgb, foreground, visible, subject):
    """Distinctive local appearance, or None for weak or one-sided evidence."""
    shape = foreground.shape
    kernel = np.ones((5, 5), np.uint8)
    inside = foreground & visible
    positive = cv2.erode((inside & subject).astype(np.uint8), kernel).astype(bool)
    negative = cv2.erode((inside & ~subject).astype(np.uint8), kernel).astype(bool)
    if min(positive.sum(), negative.sum()) < max(100, 0.002 * foreground.sum()):
        return None
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    bins = np.rint(lab / [12., 6., 6.]).astype(np.int32)
    dims = (22, 44, 44)
    codes = np.ravel_multi_index(bins.transpose(2, 0, 1), dims)

    def estimate(pos, neg):
        def density(mask):
            hist = np.bincount(codes[mask], minlength=np.prod(dims)).reshape(dims)
            return ndimage.gaussian_filter(hist.astype(float), (1., 1.2, 1.2)).ravel() / mask.sum()

        a, b = density(pos), density(neg)
        return (a + 1.e-6) / (a + b + 2.e-6)

    y, x = np.ogrid[:shape[0], :shape[1]]
    side = max(8, min(shape) // 13)
    fold = ((x // side + y // side) % 2).astype(bool)
    for part in (fold, ~fold):
        if min(np.count_nonzero(m & s) for m in (positive, negative) for s in (part, ~part)) < 40:
            return None
        pred = estimate(positive & part, negative & part)
        if (np.mean(pred[codes[positive & ~part]] > 0.55) < 0.60
                or np.mean(pred[codes[negative & ~part]] < 0.45) < 0.60):
            return None

    p = estimate(positive, negative)[codes]
    scale = min(shape)
    sigma = max(1., scale / 230)
    weight = cv2.GaussianBlur(foreground.astype(float), (0, 0), sigma)
    score = cv2.GaussianBlur(p * foreground, (0, 0), sigma) / np.maximum(weight, 1.e-5)
    distance = cv2.distanceTransform((~(subject & inside)).astype(np.uint8), cv2.DIST_L2, 3)
    return np.where(foreground, np.clip(score - 1.8 * distance / scale, 0., 1.), 0.)


def _layers(view, transforms, target, pose, size, rays, check, end):
    """Two nearest *different placements*, so a moving front can see its background."""
    front = np.full(size[0] * size[1], np.inf, np.float32)
    back = front.copy()
    who = np.full(len(front), -1, np.int32)
    other = who.copy()
    for i, transform in enumerate(transforms):
        check()
        if time.monotonic() >= end:
            return None
        sample = view.sample(i, transform, target, pose, size, rays)
        if sample is None:
            continue
        pixels, _, hit = sample
        valid = hit["primID"] >= 0
        px, depth = pixels[valid], hit["tfar"][valid]
        nearer = depth < front[px]
        behind = ~nearer & (depth < back[px])
        back[px[behind]], other[px[behind]] = depth[behind], i
        q = px[nearer]
        back[q], other[q] = front[q], who[q]
        front[q], who[q] = depth[nearer], i
    return who, front, other, back


def groups(fit, parts, report):
    """Use independent foreground instances only, never a pivot, through-span or mount."""
    index = {name: i for i, name in enumerate(fit.geo.owners)}
    seated = {name for pair in report.get("seats", ()) for name in pair}
    locked = {item.get(key) for item in report["joints"]["joints"] for key in ("name", "parent")}
    result = []
    for component in parts.values():
        if component.get("joint") or component.get("mountOn"):
            continue
        group = [
            index[p["id"]] for p in component["placements"]
            if p["id"] in seated and p["id"] not in locked
            and p.get("imageBox") and not p.get("pivotYUp") and not p.get("spanSeat")
            and fit.foot[index[p["id"]]] and fit.limit[index[p["id"]], 3] > 0
        ]
        if len(group) >= 2:
            result.append(group)
    return result


def _choices(fit, i, current):
    """Keep the original footprint origin and ground plane, without changing orientation."""
    from .contour_fit import _matrices

    span = fit.spans[i, 0]
    hull = fit.hulls[i]
    limit = fit.limit[i, 3:6]
    scales = [[w, h, w] for h in (0., .09, .18, .28) for w in (0., .1, .2, .3, .4)]
    variants = np.repeat(current[None, :], len(scales), axis=0)
    variants[:, 3:6] += scales
    variants[:, 3:6] = np.minimum(variants[:, 3:6], limit)
    variants = np.unique(variants, axis=0)
    one = slice(i, i + 1)
    transforms = _matrices(variants, fit.centres[one], fit.angles[one], fit.spans[one])
    low = hull[:, 1].min()
    for dz, matrix in zip(variants, transforms, strict=True):
        offset = low - (hull @ matrix[1, :3] + matrix[1, 3]).min()
        matrix[1, 3] += offset
        dz[1] += offset / span
        yield dz, matrix


def _outline_error(mask):
    """A large base must not buy extra area by pushing a narrow end beyond the reference."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5).ravel()


def _score(sample, behind, depth, member, foreground, prob, outside_error):
    """Measure recovered area and the worst error separately, including tips just a pixel wide."""
    if sample is None:
        return -np.inf, -np.inf, np.inf
    px, _, hit = sample
    q = px[(hit["primID"] >= 0) & (hit["tfar"] < depth[px])]
    q = q[~member[behind[q]]]
    outside = behind[q] < 0
    rim = q[outside]
    area = 2 * np.count_nonzero(foreground.ravel()[rim]) - len(rim)
    interior = np.sum(prob.ravel()[q[~outside]] - 0.5)
    return area, area + interior, outside_error[rim].max(initial=0.)


def propose(fit, z, camera, ref, candidates, check, *, seconds=4.0):
    """Propose conservative growth behind a fixed lens. The contact guard has final say."""
    from .contour_fit import _matrices

    if not candidates or seconds <= 0:
        return z
    check()
    end = time.monotonic() + seconds
    target = fit.target
    view = getattr(fit, "moving", None) or rf.MovingView(fit.geo, fit.hulls)
    pose = rf.camera_values(camera)
    rays = rf._rays(target, pose, ref.size)
    mats = _matrices(z, fit.centres, fit.angles, fit.spans)
    layers = _layers(view, mats, target, pose, ref.size, rays, check, end)
    if layers is None:
        return z
    who, front, other, back = layers
    visible = (who >= 0).reshape(ref.mask.shape)
    counts = np.bincount(who[who >= 0], minlength=len(z))
    outside_error = _outline_error(ref.mask)
    tolerance = max(1., min(ref.size) * 0.004)
    result = z.copy()
    for group in sorted(candidates, key=lambda ids: -counts[ids].sum()):
        check()
        if time.monotonic() >= end or counts[group].sum() < 150:
            break
        member = np.zeros(len(z) + 1, bool)  # -1 represents the background
        member[group] = True
        prob = _likelihood(ref.rgb, ref.mask, visible, member[who].reshape(ref.mask.shape))
        if prob is None:
            continue
        for i in sorted(group, key=lambda k: -counts[k]):
            check()
            if time.monotonic() >= end or counts[i] < 30:
                break
            own = who == i
            behind = np.where(own, other, who)
            depth = np.where(own, back, front)

            buffers = behind, depth, member, ref.mask, prob, outside_error
            initial = view.sample(i, mats[i], target, pose, ref.size, rays)
            exterior, value, extent = _score(initial, *buffers)
            best = value + max(2., 0.014 * counts[i])
            for dz, matrix in _choices(fit, i, z[i]):
                if time.monotonic() >= end:
                    return result
                hull = fit.hulls[i] @ matrix[:, :3].T + matrix[:, 3]
                screen = rf.project(hull, target, pose, ref.aspect)
                if np.any(screen.min(0) < 0.002) or np.any(screen.max(0) > [0.998, ref.aspect - 0.002]):
                    continue
                cost = 0.065 * counts[i] * np.abs(dz[3:6] - z[i, 3:6]).sum()
                sample = view.sample(i, matrix, target, pose, ref.size, rays)
                edge, benefit, error = _score(sample, *buffers)
                if edge >= exterior and error <= extent + tolerance and benefit - cost > best:
                    result[i], best = dz, benefit - cost
    return result
