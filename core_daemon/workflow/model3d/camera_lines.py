"""Extract a weak perspective prior from three orthogonal families of straight edges.

Bounding boxes overestimate tapered and partially occluded forms. A separate
camera observation from image lines can disambiguate focal length and pitch.
It cannot resolve the asset's front/back convention or absolute scale.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image
from scipy import optimize

from ...blueprint_vision import _foreground_mask
from .blockout import _basis


def _segments(image):
    sample = image.convert("RGB")
    sample.thumbnail((1200, 1200))
    if min(sample.size) < 96:
        return None
    gray = np.asarray(sample.convert("L"))
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if lines is None:
        return None
    mask = _foreground_mask(sample)
    if not 0.02 < mask.mean() < 0.94:
        return None
    a, b = lines.reshape(-1, 2, 2).transpose(1, 0, 2)
    centres = (a + b) * 0.5
    delta = b - a
    length = np.linalg.norm(delta, axis=1)
    keep = (length >= max(10, max(sample.size) * 0.018)) & mask[
        centres[:, 1].astype(int), centres[:, 0].astype(int)
    ]
    if keep.sum() < 24:
        return None
    indexes = np.flatnonzero(keep)[np.argsort(-length[keep])[:2000]]
    normals = delta[indexes, ::-1] * [-1, 1] / length[indexes, None]
    return centres[indexes] / sample.width, normals, (length[indexes] / sample.width) ** 1.35


def _angles(pose, centres, normals):
    az, el, inv_f, cx, cy = pose
    right, up, eye = _basis(az, el)
    rel = centres - [cx, cy]
    dx = right + rel[:, 0, None] * eye * inv_f
    dy = -up + rel[:, 1, None] * eye * inv_f
    error = np.abs(dx * normals[:, 0, None] + dy * normals[:, 1, None]) / np.maximum(1e-8, np.hypot(dx, dy))
    return error.min(1), error.argmin(1)


def _fit(segments, aspect):
    centres, normals, weights = segments
    principal = np.array([0.5, 0.5 * aspect])
    # Deterministic held-out lines across the full length distribution.
    verify = np.arange(len(weights)) % 4 == 0

    def agreement(x, subset):
        errors, ids = _angles(x, centres[subset], normals[subset])
        supported = np.exp(-0.5 * (errors / 0.042) ** 2) * weights[subset]
        return np.bincount(ids, weights=supported, minlength=3) / weights[subset].sum()

    def loss(x):
        return float(-agreement(x, ~verify).sum() + 0.65 * np.square(x[3:] - principal).sum())

    bounds = [(2.0, 88.0), (5.0, 80.0), (0.002, 1.9), (0.32, 0.68), (0.32 * aspect, 0.68 * aspect)]
    starts = [
        (loss([a, e, f, *principal]), a, e, f)
        for a in range(5, 90, 10)
        for e in range(10, 80, 10)
        for f in (0.05, 0.45, 1.0)
    ]
    best = None
    for _, a, e, f in sorted(starts)[:7]:
        result = optimize.minimize(
            loss, [a, e, f, *principal], method="L-BFGS-B", bounds=bounds, options={"maxiter": 80, "ftol": 1e-8}
        )
        if np.isfinite(result.fun) and (best is None or result.fun < best.fun):
            best = result
    if best is None:
        return None
    x = best.x
    held = agreement(x, verify)
    support = agreement(x, slice(None))
    # Reject a one-axis texture pattern, conflicting perspective systems and
    # weak chance fits. Require independent support along each world axis.
    if held.sum() < 0.24 or support.sum() < 0.29 or support.min() < 0.035 or held.min() < 0.012:
        return None
    return {
        "azimuthMod90": round(float(x[0]), 3),
        "elevationDeg": round(float(x[1]), 3),
        "inverseFocalWidths": round(float(x[2]), 5),
        "principal": [round(float(x[3]), 5), round(float(x[4] / aspect), 5)],
        "fovDeg": round(math.degrees(2 * math.atan(x[2] * aspect / 2)), 3),
        "axisSupport": np.round(support, 4).tolist(),
        "heldOut": round(float(held.sum()), 4),
        "lineCount": len(weights),
    }


def camera_prior(image: Image.Image):
    lines = _segments(image)
    return _fit(lines, image.height / image.width) if lines is not None else None
