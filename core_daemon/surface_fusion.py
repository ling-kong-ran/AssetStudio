"""Bake registered orthographic views onto a shared circumferential loft chart.

No perspective view participates. The chart follows the actual mesh diagonal.
Only the body is affected, retaining separate materials for the inset, trim,
end caps and relief insert. Mirrored and unobserved surfaces remain estimates.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .surface_materials import _luma, _separate_light, _view


def _fade(x, low, high):
    t = np.clip((x - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


def _axis(lengths, density):
    # Preserve narrow bevels and irregular station spacing. Integer knots
    # align shared boundaries with pixel centres, including the duplicate seam.
    widths = np.maximum(2, np.rint(lengths * density))
    if widths.sum() > 1279:
        widths = 1 + np.floor(widths * ((1279 - len(widths)) / widths.sum()))
    knots = np.r_[0, widths.cumsum(dtype=int)]
    indices = np.repeat(np.arange(len(widths)), widths.astype(int))
    indices = np.r_[indices, indices[-1]]
    fraction = (np.arange(len(indices)) - knots[indices]) / widths[indices]
    return (knots + 0.5) / len(indices), indices, fraction.astype(np.float32)


def _chart(rings, dims, density, active):
    """Return UVs, material cell indices, world samples and surface normals."""
    loop = np.concatenate([rings, rings[:, :1]], axis=1)
    physical = loop * dims
    length = np.linalg.norm(np.diff(physical, axis=0), axis=2)
    perimeter = np.linalg.norm(np.diff(physical, axis=1), axis=2)
    u, i, fi = _axis(np.quantile(length, 0.85, axis=1), density)
    # A wide inset can share a strip with a tiny forward-facing end. Using
    # the full inset for the strip size overmagnifies that end in UV space,
    # causing GPU mip filtering to erase transverse detail on the adjacent axis.
    used = np.vstack((active, active[-1]))
    used[1:] |= active
    width = np.array(
        [
            np.quantile(column[keep], 0.9) if keep.any() else np.median(column)
            for column, keep in zip(perimeter.T, used.T)
        ]
    )
    v, j, fj = _axis(width, density)
    uv = np.stack(np.broadcast_arrays(u[:, None], v), axis=-1)
    # A,B,C,D are (i,j), (i,j+1), (i+1,j+1), (i+1,j).
    a, b, c, d = (physical[:-1, :-1], physical[:-1, 1:], physical[1:, 1:], physical[1:, :-1])
    first = np.cross(b - a, c - a)
    second = np.cross(c - a, d - a)
    area = 0.5 * (np.linalg.norm(first, axis=2) + np.linalg.norm(second, axis=2))
    index = (i[None, :], j[:, None])
    fj = fj[:, None]
    weights = (1 - np.maximum(fi, fj), np.maximum(fj - fi, 0), np.minimum(fi, fj), np.maximum(fi - fj, 0))
    xyz = np.zeros((*weights[0].shape, 3), np.float32)
    for corner, weight in zip((loop[:-1, :-1], loop[:-1, 1:], loop[1:, 1:], loop[1:, :-1]), weights):
        xyz += corner.astype(np.float32)[index] * weight[..., None]
    for normal in (first, second):
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-18)
    normal = np.where(
        (fi <= fj)[..., None], first.astype(np.float32)[index], second.astype(np.float32)[index]
    )
    # Regularise incidence over neighbours, never filter the observed paint.
    normal = cv2.GaussianBlur(normal, (0, 0), 1.5)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)
    return uv, index, xyz, normal, area


def _visible(u, v, depth, cosine, shape, pixel_size):
    """Depth test in source pixel units. Correct tolerance for oblique rays."""
    h, w = shape
    x = np.clip(np.rint(u).astype(np.int32), 0, w - 1)
    y = np.clip(np.rint(v).astype(np.int32), 0, h - 1)
    nearest = np.full(shape, -np.inf, np.float32)
    np.maximum.at(nearest, (y, x), depth)
    # Cover subpixel gaps in the sampled depth raster. Only one pixel of
    # perspective-free parallax is expected from that neighbourhood.
    error = (cv2.dilate(nearest, None)[y, x] - depth) * np.maximum(cosine, 0.15) / pixel_size
    return 1 - _fade(error, 1.65, 3.5)


def _sample(view, coords, pixel_size, observed):
    if not view[1].any():
        # Entirely hidden views have no vote. In particular, never fall
        # back to sampling an attachment when it covers the full surface.
        empty = np.zeros_like(coords[0])
        return np.zeros((*empty.shape, 3), np.float32), empty, empty, empty
    image, mask = _view(*view, 2048)
    image = _separate_light(image, mask)
    h, w = mask.shape
    u, v, depth, cosine = coords
    u = u * w - 0.5
    v = v * h - 0.5

    def sample(source):
        return cv2.remap(source, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    valid = sample(mask.astype(np.float32))
    if not mask.all():
        # Silhouette pixels frequently contain a fraction of the backdrop.
        interior = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        valid *= _fade(sample(interior), 0.5, 2.5)
    seen = (
        valid
        if observed is None
        else sample(cv2.resize(observed.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA))
    )
    # Inpainted pixels can bridge an occlusion but should lose to a clear
    # measurement in another view. Silhouette mattes never become albedo.
    visibility = _visible(u, v, depth, cosine, mask.shape, pixel_size / w)
    confidence = np.maximum(cosine, 0) * visibility * valid
    score = confidence * (0.45 + 0.55 * seen)
    rgb = cv2.remap(image, u, v, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # A cubic kernel alone can overshoot either side of a printed edge.
    np.clip(rgb, sample(cv2.erode(image, None)), sample(cv2.dilate(image, None)), out=rgb)
    return rgb.astype(np.float32), score, seen, confidence


def _exposed_top(top, pairs):
    """Exclude neighbouring components absent from the body depth raster."""
    image, mask = top
    visible = mask.copy()
    h, w = mask.shape
    for pair in pairs:
        for member in pair["members"]:
            bbox = member["bbox01"]
            x0, x1 = bbox["x"]
            y0, y1 = bbox["y"]
            # The colour outline is usually inset from the actual silhouette.
            # Retain a small margin for the registration error of narrow parts.
            rows = slice(max(0, int(h * x0) - 2), int(h * x1) + 3)
            cols = slice(max(0, int(w * y0) - 2), int(w * y1) + 3)
            visible[rows, cols] = False
    return image, visible


def _match_exposure(reference, source, overlap):
    """Estimate a bounded exposure and neutral cast on compatible shared paint."""
    a = reference[overlap]
    b = source[overlap]
    if len(a) < 64:
        return [0.0] * 3
    diff = a - b
    same = (np.ptp(diff, axis=1) <= 18) & (np.abs(diff.mean(axis=1)) < 85)
    same &= (a.max(axis=1) < 233) & (b.max(axis=1) < 233)
    if same.sum() < max(64, 0.35 * len(a)):
        return [0.0] * 3
    # An isolated flat label can legitimately be a different shade. Require
    # tonal support and reject contradictory differences before calibrating.
    if min(_luma(q[same]).std() for q in (a, b)) < 4:
        return [0.0] * 3
    difference = diff[same]
    offset = np.median(difference, axis=0)
    spread = np.median(np.abs(difference - offset))
    if spread > 34:
        return [0.0] * 3
    change = np.clip(offset.mean(), -23, 23) + np.clip(offset - offset.mean(), -5, 5)
    return np.round(change.astype(float), 2).tolist()


def _lower_finish(side, observed, y):
    """Estimate slow tint variation from the lower visible band, never its markings."""
    image, mask = _view(*side, 1024)
    rows = np.arange(len(mask))[:, None] + 0.5
    start = mask.argmax(axis=0)
    span = len(mask) - mask[::-1].argmax(axis=0) - start
    fraction = (rows - start) / np.maximum(span, 1)
    support = mask & (fraction > 0.67) & (fraction < 0.94)
    if observed is not None:
        if observed.shape != mask.shape:
            observed = cv2.resize(observed.astype(np.uint8), mask.shape[::-1], interpolation=cv2.INTER_AREA)
        support &= observed.astype(bool, copy=False)
    if not support.any():
        support = mask
    center = np.median(image[support], axis=0).astype(np.float32)
    rgb = image.astype(np.float32)
    support &= np.abs(rgb - center).max(axis=2) < 34
    sigma = max(2.0, mask.shape[1] / 17)
    weight = ndi.gaussian_filter1d(support.sum(axis=0).astype(np.float32), sigma)
    tint = ndi.gaussian_filter1d((rgb * support[..., None]).sum(axis=0), sigma, axis=0)
    fallback = (1 + 0.35 * weight)[:, None]
    smooth = (tint + center * fallback) / (weight[:, None] + fallback)
    return smooth[np.clip((y * len(smooth)).astype(int), 0, len(smooth) - 1)]


def _blend(samples, fallback, normal, front_bias):
    """Prefer a consistent camera for fine structure, feather its low frequencies."""
    side, front, top = samples
    _, lateral, observed, _ = side
    offsets = {}
    for name, (image, weight, seen, _) in (("front", front), ("top", top)):
        shared = (lateral > 0.32) & (weight > 0.32) & (observed > 0.85) & (seen > 0.85)
        offset = _match_exposure(side[0], image, shared)
        offsets[name] = offset
        # Leave the projection on orthogonal end caps and top panels intact.
        image += _fade(lateral, 0.04, 0.42)[..., None] * np.asarray(offset, np.float32)
    weights = np.stack([sample[1] for sample in samples], axis=2)
    # A registered end projection is reliable on its continuous forward
    # slope. Do not ghost the upper engraving onto that same material.
    weights[..., 1] *= 1 + 2.5 * front_bias
    weights[..., 2] *= 1 - 0.88 * front_bias
    # Reject conflicting top markings crossing a lateral wall when that
    # wall is also well observed. Keep true top-facing paint elsewhere.
    conflict = np.ptp(side[0] - top[0], axis=2)
    weights[..., 2] *= 1 - _fade(conflict, 14, 35) * _fade(lateral, 0.24, 0.55)
    weights = cv2.GaussianBlur(weights, (0, 0), 1.25)
    best = np.maximum.reduce([sample[3] for sample in samples])
    # At grazing incidence projected texels stretch into long lines. On a
    # downward-facing surface fade to the inferred finish before that occurs.
    down = _fade(-normal[..., 2], 0.33, 0.75)
    coverage = _fade(best, 0.08 + 0.23 * down, 0.35 + 0.24 * down)
    coverage = cv2.GaussianBlur(coverage, (0, 0), max(2, min(best.shape) / 215))
    weights **= 2
    weights /= np.maximum(weights.sum(axis=2, keepdims=True), 1e-12)
    detail = weights**3
    detail /= np.maximum(detail.sum(axis=2, keepdims=True), 1e-12)
    blended = np.zeros_like(fallback)
    for k, (sample, _, _, _) in enumerate(samples):
        base = cv2.GaussianBlur(sample, (0, 0), 1.5)
        fine = sample - base
        # Compensate for the second interpolation in the renderer without
        # introducing bright or dark ringing along high-contrast artwork.
        gain = 0.38 * fine * (1 - _fade(np.abs(fine), 13, 38))
        fine += np.clip(gain, cv2.erode(sample, None) - sample, cv2.dilate(sample, None) - sample)
        blended += weights[..., k, None] * base + detail[..., k, None] * fine
    coverage *= weights.sum(axis=2)
    result = fallback + coverage[..., None] * (blended - fallback)
    # The two UV borders represent the same world samples.
    result[[0, -1]] = result[[0, -1]].mean(axis=0)
    return np.rint(result.clip(0, 255)).astype(np.uint8), weights * coverage[..., None], offsets


def fuse_shell(
    model, rings, strips, cells, patch, *, top, side, front, observed=None, front_observed=None, pairs=()
):
    """Retarget shell faces to one continuous atlas while retaining provenance."""
    dims = np.asarray(model.dims, dtype=np.float32)
    density = 1.25 * max(side[1].shape[1] / dims[1], front[1].shape[1] / dims[0], top[1].shape[1] / dims[1])
    selected = np.zeros((len(rings) - 1, len(strips)), bool)
    for i, j in np.ndindex(selected.shape):
        if patch is not None and (i, j) in patch.skip:
            continue
        selected[i, j] = cells.get((i, j), strips[j])[1] in ("side", "front", "wrap")
    uv, index, xyz, normals, area = _chart(np.asarray(rings), dims, density, selected)
    x, y, z = np.moveaxis(xyz, 2, 0)
    nx, ny, nz = np.moveaxis(normals, 2, 0)
    # Only the positive X flank is observed. Use its symmetric projection
    # on the other flank, counting the mirrored contribution as inferred.
    lateral = (y, 1 - z, abs(x - 0.5) * dims[0], np.where(x < 0.5, -nx, nx))
    frontal = (x, 1 - z, -y * dims[1], -ny)
    upper = (y, x, z * dims[2], nz)
    samples = (
        _sample(side, lateral, dims[1], observed),
        _sample(front, frontal, dims[0], front_observed),
        _sample(_exposed_top(top, pairs), upper, dims[1], None),
    )
    end = np.zeros(area.shape, np.float32)
    for cell, (_, plane) in cells.items():
        if plane == "front":
            end[cell] = 1
    front_bias = cv2.GaussianBlur(end[index], (0, 0), max(2, len(y) / 100))
    image, contribution, offsets = _blend(samples, _lower_finish(side, observed, y), normals, front_bias)
    measured = contribution[..., 0] * samples[0][2] * (x >= 0.5)
    measured += contribution[..., 1] * samples[1][2] + contribution[..., 2] * samples[2][2]
    projected = model.material("Fused surface", image=image, delit=True, **model.pbr("fused"))
    inferred = model.writer.inferred(projected)
    # Classify at face granularity, not by the number of atlas pixels.
    ids = np.arange(area.size).reshape(area.shape)[index].ravel()
    counts = np.bincount(ids)
    observed_fraction = (np.bincount(ids, weights=measured.ravel()) / counts).reshape(area.shape)
    updated = dict(cells)
    for i, j in zip(*np.where(selected)):
        updated[i, j] = (projected if observed_fraction[i, j] >= 0.5 else inferred, "fused")
    mass = (area * selected).ravel()
    mass /= max(mass.sum(), 1e-16)
    weights = (mass / counts)[ids].reshape(image.shape[:2])

    def percent(value):
        return round(float((weights * value).sum() * 100), 2)

    stats = {
        "method": "visibility_weighted_atlas",
        "size": list(image.shape[1::-1]),
        "exposureOffsetRgb": offsets,
        "observedPct": percent(measured),
        "inferredPct": percent(1 - measured),
        "unseenFinishPct": percent(1 - contribution.sum(axis=2)),
        "blendedPct": percent((contribution > 0.1).sum(axis=2) > 1),
    }
    return strips, updated, {"fused": uv}, stats
