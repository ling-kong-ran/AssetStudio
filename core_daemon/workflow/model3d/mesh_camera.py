"""Resolve an approximate box camera against the actual mesh, with the object held fixed.

The search uses low-resolution silhouette rays and relative material colours.
Publication needs a separate full-frame pass, width and height containment,
and agreement on interior edges and colour structure.
The estimate carries through to the two master renders and delivery validation.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from . import blockout, contour_fit, reference_fit as rf


def _proximity(mask, sigma):
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)
    return np.exp(-.5 * np.square(distance / sigma))


def _correlate(a, b):
    return cv2.matchTemplate(a.astype(np.float32, copy=False), b.astype(np.float32, copy=False), cv2.TM_CCORR)


def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2Lab).astype(np.float32)


def _palette(geo):
    """Use the authored swatches only. Texture pixels and the reference never enter the mesh."""

    materials = getattr(geo, "materials", None)
    if not materials or not len(geo.slots) or geo.slots.min() < 0 or geo.slots.max() >= len(materials):
        return None
    rows = []
    try:
        for material in materials:
            parameters = material["extras"]["studioTile"]["parameters"]
            color, _, _, _, emission, _, _ = parameters[:7]
            rgb = np.asarray(list(bytes.fromhex(color)), float)
            if rgb.shape != (3,) or not np.isfinite(emission):
                return None
            rows.append(rgb)
    except (ValueError, TypeError, KeyError, OverflowError, IndexError):
        return None
    palette = _lab(np.asarray(rows)[None, ...])[0]
    return palette if np.ptp(palette, axis=0).max() >= 6 else None


def _whiten(colors, active):
    """Smooth material arrangements in a common, exposure-independent space."""
    local = colors[active]
    if len(local) < 12:
        return None
    scale = np.maximum([12., 6., 6.], np.std(local, axis=0))
    z = np.clip((colors - local.mean(axis=0)) / scale, -1.8, 1.8) * active[..., None]
    smooth = cv2.GaussianBlur(z.astype(np.float32), (0, 0), max(1., colors.shape[1] * .008))
    smooth *= np.array([1., .65, .65], np.float32)
    norm = cv2.norm(smooth)
    if norm < .05 * np.sqrt(len(local)):
        return None
    return smooth / norm


class Search:
    """One overscanned ray pass per lens. Correlate all principal points at once."""

    def __init__(self, geo, camera, reference, check, *, width=152, seconds=4.):
        self.end = time.monotonic() + seconds
        self.check = check
        self.geo = geo
        self.target = np.asarray(camera["target"])
        w, h = width, round(width * reference.aspect)
        if min(w, h) < 40 or w * h > 85000:
            raise ValueError("unreliable camera aspect")
        self.dims = np.array([w, h])
        self.pad = round(.08 * min(w, h))
        self.large = self.dims + 2 * self.pad
        small = cv2.resize(reference.mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        self.mask = small >= .5
        self.edge = rf._edge(self.mask)
        self.total = self.mask.sum()
        self.ref_dist = _proximity(self.edge, 1.9)
        self.offsets = self.pad - np.arange(2 * self.pad + 1)
        self.samples = []
        self.palette = _palette(geo)
        self.reference = None
        if self.palette is not None:
            rgb = cv2.resize(reference.rgb, (w, h), interpolation=cv2.INTER_AREA)
            self.reference = _whiten(_lab(rgb), self.mask)

    def test(self, x):
        self.check()
        if time.monotonic() >= self.end:
            return -np.inf, x
        probe = x.copy()
        probe[2] *= self.large[0] / self.dims[0]
        probe[3] *= self.dims[0] / self.large[0]
        probe[4:] = (x[4:] * self.dims + self.pad) / self.large
        ids, _ = self.geo.trace(self.target, probe, tuple(self.large))
        mask = ids >= 0
        y, u = np.nonzero(mask)
        if len(y) < 12 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            return -np.inf, x
        edge = rf._edge(mask)
        both = _correlate(mask, self.mask)
        iou = both / np.maximum(1., self.total + len(y) - both)
        forward = _correlate(edge, self.ref_dist) / max(1, edge.sum())
        back = _correlate(_proximity(edge, 1.9), self.edge) / max(1, self.edge.sum())
        agreement = 2 * forward * back / np.maximum(1.e-6, forward + back)
        score = .72 * iou + .28 * agreement
        if self.reference is not None:
            colors = _whiten(self.palette[self.geo.slots[ids]], mask)
            if colors is not None:
                score += .18 * _correlate(colors, self.reference)
        lower = np.array([u.min(), y.min()]) - self.pad
        upper = np.array([u.max(), y.max()]) - self.pad
        shift = self.offsets[:, None]
        clip = np.maximum(-lower - shift, upper + shift - self.dims + 1).clip(0)
        score -= np.maximum(clip[:, 1, None], clip[None, :, 0]) * .006
        v, u = np.unravel_index(np.argmax(score), score.shape)
        out = x.copy()
        out[4:] += np.array([self.offsets[u], self.offsets[v]]) / self.dims
        value = float(score[v, u])
        self.samples.append((value, out))
        return value, out

    def fit(self, camera):
        x = rf.camera_values(camera)
        limits = np.array([13., 13., max(.18, x[2] * .56), .19 * x[3], .09, .09])
        low, high = x - limits, x + limits
        low[1], high[1] = max(-83., low[1]), min(83., high[1])
        low[2] = max(.03, low[2])
        best = self.test(x)
        if not np.isfinite(best[0]):
            # A near clipping plane or a bad first framing may fill the
            # overscan. Widen the film without moving the eye or target.
            for zoom in (.92, .85):
                trial = x.copy()
                trial[2] /= zoom
                trial[3] *= zoom
                if trial[2] <= high[2]:
                    best = self.test(trial)
                    if np.isfinite(best[0]):
                        break
        for scale in (1., .60, .35, .20, .11):
            for axis, step in enumerate((5.5, 5.5, .16, .055 * x[3])):
                anchor = best[1]
                for sign in (1, -1):
                    trial = anchor.copy()
                    trial[axis] += sign * scale * step
                    if not low[axis] <= trial[axis] <= high[axis]:
                        continue
                    trial[4:] = x[4:]
                    value, new = self.test(trial)
                    if value > best[0]:
                        best = value, new
            if time.monotonic() >= self.end:
                break
        return best


def _contain(geo, cam, x, ref):
    """Check all vertices including needles thinner than one search pixel."""
    low, high = geo.projected_bounds(cam["target"], x, ref.aspect)
    frame = np.array([1., ref.aspect])
    margin = 1.25 / ref.size[0]
    zoom = min(1., float(np.min((frame - 2 * margin) / np.maximum(high - low, 1.e-8))))
    if zoom < .90:
        return None
    q = x.copy()
    principal = q[4:] * frame
    delta = np.clip(principal * (1. - zoom), margin - low * zoom, frame - margin - high * zoom)
    q[4:] = (principal * zoom + delta) / frame
    q[2] /= zoom
    q[3] *= zoom
    return rf.as_camera(cam, q)


def _inside(ref, geo, camera, *, palette=None):
    """Independently compare full-size material areas and internal edges."""
    ids, hit = geo.trace(camera["target"], rf.camera_values(camera), ref.size)
    active = ids >= 0
    color = None
    if palette is not None:
        observed = _whiten(_lab(ref.rgb), ref.mask)
        model = _whiten(palette[geo.slots[ids]], active)
        if observed is not None and model is not None:
            color = round(float((observed * model).sum()), 5)
    mask = cv2.erode(ref.mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    tone = cv2.cvtColor(ref.rgb, cv2.COLOR_RGB2GRAY)
    lines = (cv2.Canny(cv2.GaussianBlur(tone, (5, 5), .95), 40, 100) != 0) & mask
    if lines.sum() < max(60, mask.sum() * .004):
        return None, color
    edge = np.zeros_like(mask)
    depth = hit["tfar"].reshape(ids.shape)
    occupied = depth[active]
    if not len(occupied):
        return 0., color
    distance = max(.01 * np.ptp(occupied), 1.e-6)
    labels = geo.slots[ids]
    owners = geo.nodes[ids]
    visible = np.where(active, depth, 0.)
    for axis in (0, 1):
        different = (labels != np.roll(labels, 1, axis)) | (owners != np.roll(owners, 1, axis))
        # A steep projected plane is not a succession of internal edges.
        # Remove its first-order depth gradient on either side of the pair.
        delta = visible - np.roll(visible, 1, axis)
        residual = np.minimum(np.abs(delta - np.roll(delta, 1, axis)),
                              np.abs(delta - np.roll(delta, -1, axis)))
        edge |= (different | (residual > distance)) & active & np.roll(active, 1, axis)
    edge &= mask & cv2.erode(active.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if edge.sum() < 60:
        return None, color
    sigma = max(1.2, .0075 * ref.size[0])
    forward = _proximity(lines, sigma)[edge].mean()
    reverse = _proximity(edge, sigma)[lines].mean()
    return round(float(2 * forward * reverse / max(1.e-6, forward + reverse)), 5), color


def _compatible(camera, option):
    try:
        x = rf.camera_values(option)
        target = np.asarray(option["target"], float)
        return (x.shape == (6,) and np.isfinite(x).all() and min(x[2:4]) > 0.
                and not option.get("roll") and abs(x[1]) < 83.
                and blockout._angle_gap(x[0], camera["azimuthDeg"]) <= 16
                and abs(x[1] - camera["elevationDeg"]) <= 16
                and target.shape == (3,) and np.isfinite(target).all()
                and np.allclose(target, camera["target"])
                and option["image"]["aspect"] == camera["image"]["aspect"])
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False


def refine(geo, camera, ref, check, *, seconds=4., baseline=None):
    """Test a bounded camera change. Never alter a placement, surface or evaluator."""
    if not _compatible(camera, camera):
        return None
    options = camera.get("candidates") if camera.get("ambiguous") else [camera]
    if (not options or len(options) > 4 or (camera.get("ambiguous") and len(options) < 2)
            or any(not _compatible(camera, c) for c in options)):
        return None
    check()
    before = baseline or contour_fit._metrics(geo, camera, ref)
    if before["silhouette"] >= 97. or before["iou"] < .30:
        return None
    search = Search(geo, camera, ref, check, seconds=seconds)
    for option in options:
        search.fit(option)
    examined = []
    if not search.samples:
        return None
    original, hue = _inside(ref, geo, camera, palette=search.palette)
    for _, x in sorted(search.samples, key=lambda pair: -pair[0]):
        if any(np.allclose(x, old) for old in examined):
            continue
        check()
        if len(examined) >= 3:
            break
        examined.append(x)
        candidate = _contain(geo, camera, x, ref)
        if candidate is None:
            continue
        after = contour_fit._metrics(geo, candidate, ref)
        if after["clipped"] or not contour_fit._improved(before, after):
            continue
        measured, color = _inside(ref, geo, candidate, palette=search.palette)
        if original is not None and (measured is None or measured < original):
            continue
        if hue is not None and (color is None or color < hue):
            continue
        return {**candidate, "meshIoU": after["iou"]}, {
            "before": before, "after": after, "interiorBefore": original,
            "interiorAfter": measured, "colorBefore": hue, "colorAfter": color,
            "tested": len(search.samples),
        }
    return None
