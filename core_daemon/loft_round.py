"""Fit a common meridian and bake local cylindrical maps for paired round parts."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi

from .component_loft import UnsupportedShape


def _profile(fg, member):
    """Use isolated spans to refine the axis and outboard tangents where the body overlaps."""
    h, w = fg.shape
    box = member["bbox01"]
    axis = min(member["pivot01"][0], 1 - member["pivot01"][0]) * h
    scale = np.ptp(box["x"]) * h / 2
    lo, hi = box["y"]
    # Retain only strictly interior pixel centres. A bound can itself
    # coincide with one, and coincident stations have zero UV area.
    left, right = max(0, int(np.floor(w * lo + 0.5))), min(w, int(np.ceil(w * hi - 0.5)))
    if right - left < 4 or scale < 1:
        raise UnsupportedShape("回转截面采样不足")
    # Radius observations are in source pixels. Keep narrow gaps between a
    # member and the rest of the object, but close holes inside highlights.
    area = ndi.binary_fill_holes(fg[:, left:right])
    middle = int(axis)
    spans = []
    for image in (area, area[::-1]):
        exposed = np.logical_and.accumulate(image[middle::-1], axis=0).sum(axis=0)
        inside = np.logical_and.accumulate(image[middle:], axis=0).sum(axis=0)
        spans.append([middle + 1 - exposed, middle + inside])
    outer, inner = np.moveaxis(np.array(spans), 1, 0)
    valid = (inner > outer) & (outer >= axis - 1.5 * scale)
    midpoint = (outer + inner) / 2
    isolated = valid & (np.abs(midpoint - axis) <= 0.21 * scale) & (inner - outer > 0.6 * scale)
    if isolated.sum() >= max(6, 0.15 * (right - left)):
        axis = np.median(midpoint[isolated])
    distance = np.where(isolated, (inner - outer) / 2, axis - outer)
    valid &= distance > 0
    seen = valid.any(axis=0)
    if seen.sum() < max(4, 0.42 * (right - left)):
        raise UnsupportedShape("回转截面缺少可测量的外轮廓")
    cols = np.arange(right - left)
    average = np.where(valid, distance, 0).sum(axis=0) / np.maximum(1, valid.sum(axis=0))
    raw = np.interp(cols, cols[seen], average[seen])
    raw = ndi.median_filter(raw, 3, mode="nearest")

    # A short spur exceeding the measured diameter on the exposed side alone
    # cannot justify a larger ring. Keep it local to that angular sector.
    excess = np.zeros_like(raw)
    support = np.abs(raw - scale) <= max(1.5, 0.09 * scale)
    if support.sum() >= max(4, 0.15 * len(raw)):
        level = np.median(raw[support])
        high = (raw - level > max(1.5, 0.06 * scale)) & ~isolated.any(axis=0)
        for (sl,) in ndi.find_objects(ndi.label(high)[0]):
            if sl.stop - sl.start < scale and sl.start and sl.stop < len(raw):
                excess[sl] = raw[sl] - level
                raw[sl] = level

    # Squared radii vary smoothly up to a pole. Extend oddly at a rounded
    # end and evenly at a cut end, retaining both flat faces on a cylinder.
    sigma = max(0.85, min(0.064 * scale, 0.045 * len(raw)))
    square = (raw / scale) ** 2
    first, last = np.where(square[[0, -1]] < 0.13, -1, 1)
    ext = np.r_[first * square[::-1], square, last * square[::-1]]
    filtered = ndi.gaussian_filter1d(ext, sigma)[len(raw) : 2 * len(raw)]
    ends = np.where(np.array([first, last]) < 0, 0.015**2, filtered[[0, -1]])
    radii = np.sqrt(np.r_[ends[0], filtered, ends[1]])
    y = np.r_[lo, (left + cols + 0.5) / w, hi]
    spur = ndi.gaussian_filter1d(np.r_[0, excess, 0] / scale, sigma)
    return axis / h, y, radii, spur


def _sample(rgb, row, col):
    coords = np.broadcast_arrays(row, col)
    return np.stack(
        [
            ndi.map_coordinates(channel, coords, order=1, mode="nearest", output=np.float32)
            for channel in np.moveaxis(rgb, -1, 0)
        ],
        axis=-1,
    )


def _strip(view, y, center, radii, offset=0):
    """Rectify the visible diameter. Exclude studio pixels from interpolation."""
    rgb, fg = view
    h, w = fg.shape
    across = np.linspace(-1, 1, np.clip(round(2 * h * radii.max()) + 1, 17, 257))[:, None]
    rows = (center + radii * across) * h - 0.5
    cols = (y + offset) * w - 0.5
    # Premultiply by the mask before interpolation, then extend only from
    # other samples on this local surface. Never sample a bright backdrop.
    support = ndi.map_coordinates(fg.astype(np.float32), np.broadcast_arrays(rows, cols), order=1)
    if support.max() < 0.5:
        return None
    pixels = _sample(np.where(fg[..., None], rgb, 0), rows, cols) / np.maximum(1e-6, support[..., None])
    nearest = ndi.distance_transform_edt(support < 0.5, return_distances=False, return_indices=True)
    return pixels[tuple(nearest)]


def _register(top, side, limit):
    """Estimate axial parallax from matching transitions, ignoring exposure."""

    def gradient(strip):
        line = np.median(strip, axis=0)
        return np.diff(ndi.gaussian_filter1d(line, 1, axis=0), axis=0)

    t, s = gradient(top), gradient(side)
    limit = min(limit, len(t) // 5)
    if not limit:
        return 0
    t = t[limit:-limit]
    scores = []
    for d in range(-limit, limit + 1):
        shifted = s[limit + d : limit + d + len(t)]
        strength = np.linalg.norm(t) * np.linalg.norm(shifted)
        scores.append(np.sum(t * shifted) / max(strength, 1) - 0.1 * abs(d / limit))
    best = int(np.argmax(scores))
    return best - limit if scores[best] > max(0.32, scores[limit] + 0.06) else 0


def _frontal_rings(view, axis, cz, rx, rz):
    """Locate concentric front edges despite different foreground crops.

    A well registered annulus has a coherent radial derivative over many
    angles. Average the two members before searching, and reject a fit that
    has no such evidence inside the projected diameter.
    """
    rgb, fg = view
    h, w = fg.shape
    if min(rx * w, rz * h) < 12:
        return None
    radius = np.linspace(0.08, 0.96, 40)
    angle = np.arange(48) * (2 * np.pi / 48)
    z, x = np.mgrid[-0.85:0.86:0.07, -0.25:0.26:0.07]
    rows = ((1 - cz) + rz * (z[..., None, None] + radius[:, None] * np.sin(angle))) * h - 0.5
    cols = (axis + rx * (x[..., None, None] + radius[:, None] * np.cos(angle))) * w - 0.5
    both = fg & fg[:, ::-1]
    source = (rgb.astype(np.float32) + rgb[:, ::-1]) * 0.5
    value = ndi.map_coordinates(source.mean(axis=2), [rows, cols], order=1)
    valid = ndi.map_coordinates(both, [rows, cols], order=0)
    good = valid[..., :-2, :] & valid[..., 2:, :]
    delta = np.median(np.where(good, value[..., 2:, :] - value[..., :-2, :], 0), axis=-1)
    score = np.sum(delta**2, axis=-1)
    best = np.unravel_index(score.argmax(), score.shape)
    if score[best] < max(450, 2 * np.median(score)) or valid[best].mean() < 0.8:
        return None
    evidence = _sample(source, rows[best], cols[best])
    valid_angles = valid[best]
    if (valid_angles.mean(axis=1) < 0.5).any():
        return None
    colour = np.nanmedian(np.where(valid_angles[..., None], evidence, np.nan), axis=1)
    return radius, colour


def _sections(y, radius, spur, top, side, samples, scale, front, pads):
    """Adaptive stations at observed colour boundaries and changes of slope."""

    # A coherent dark line seen in both directions can locate a parting
    # groove on a shoulder. A paint boundary alone cannot dent the surface.
    def contrast(strip):
        margin = len(strip) // 5
        band = strip[margin:-margin]
        smooth = ndi.gaussian_filter1d(band, 0.8, axis=1)
        edge = np.median(np.linalg.norm(np.gradient(smooth, axis=1), axis=2), axis=0)
        light = smooth.mean(axis=2)
        reach = max(2, round(0.13 * scale))
        pad = np.pad(light, ((0, 0), (reach, reach)), mode="edge")
        dip = np.minimum(pad[:, : -2 * reach], pad[:, 2 * reach :]) - light
        return edge, np.median(dip, axis=0)

    edge, dip = contrast(top)
    paired = np.zeros_like(edge)
    if side is not None:
        lateral, darkness = contrast(side)
        paired = np.minimum(edge, ndi.maximum_filter1d(lateral, 5))
        edge = (edge + lateral) / 2
        dip = np.minimum(dip, ndi.maximum_filter1d(darkness, 5))
    else:
        dip[:] = 0
    span = max(3, round(0.35 * scale))

    def peaks(values, threshold):
        maxima = (values > threshold) & (values == ndi.maximum_filter1d(values, span))
        # Several adjacent samples can refer to the same edge on a plateau.
        return np.array(
            [int((s.start + s.stop - 1) / 2) for (s,) in ndi.find_objects(ndi.label(maxima)[0])], dtype=int
        )

    change = ndi.maximum_filter1d(radius, span) - ndi.minimum_filter1d(radius, span)
    if front is not None:
        radial, rgb = front
        light = rgb.mean(axis=1)
        dark = ndi.gaussian_filter1d(light, 3.5) - light
        # Only the increasing, front-facing part is visible from this camera.
        facing = radius >= np.maximum.accumulate(radius)
        support = np.interp(radius, radial, ndi.maximum_filter1d(dark, 5), left=0, right=0)
        dip = np.where(facing & (paired > 6), np.maximum(dip, support * 1.35 + np.maximum(0, dip) * 0.5), dip)
    # A smooth ellipsoid obeys a quadratic law in squared radius; paint
    # bands on it are not evidence of a recess, even in two views.
    grid = np.arange(len(y))
    t = (y - y[0]) / (y[-1] - y[0])
    oval = 4 * t * (1 - t) * radius.max() ** 2
    smooth = np.max(radius[[0, -1]]) < 0.1 and np.mean(np.abs(oval - radius**2)) < 0.055
    # A nearly constant run flanked by two supported shoulders is a
    # cylinder. Remove subpixel ripples inside the run, never on a pole.
    if not smooth:
        radius = radius.copy()
        for (run,) in ndi.find_objects(ndi.label(change * scale < 0.5)[0]):
            a, b = run.start, run.stop
            if b - a > 2 * span and min(a, len(y) - 1 - b) >= span:
                level = np.median(radius[run])
                if max(radius[a - span], radius[b + span]) < level - 0.05:
                    radius[run] = level
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(y) / np.median(np.diff(y)), np.diff(radius) * scale))]
    knots = np.interp(np.linspace(0, arc[-1], samples), arc, grid)
    cuts = []

    def cut(positions, values):
        nonlocal knots
        left, right = positions.min(), positions.max()
        if left <= 0.5 or right >= len(y) - 1.5:
            return
        if any(other.min() <= right + 0.3 and other.max() >= left - 0.3 for other, _ in cuts):
            return
        cuts.append((positions, values))
        knots = knots[(knots < left - 0.3) | (knots > right + 0.3)]

    # Replace a blur at each confirmed seam with two short flanks and a
    # narrow, flat bottom. The flanks follow the measured local slope.
    for i in peaks(np.where(change > 0.055, dip, 0), 13):
        if not smooth and span // 2 < i < len(y) - 1 - span // 2:
            half = max(1, 0.047 * scale)
            positions = i + half * np.array([-1.0, -0.37, 0.37, 1.0])
            values = np.interp(positions, grid, radius)
            depth = min(0.075, dip[i] * 0.003, radius[i] * 0.12)
            values[1:3] = min(values[1:3]) - depth
            cut(positions, values)

    # Keep the run adjoining a shoulder cylindrical. Both views must
    # agree on the edge and the silhouette must turn into that run.
    for i in peaks(paired, 16):
        if not smooth and span <= i < len(y) - span:
            drop = radius[i] - radius[[i - span, i + span]]
            if drop.max() > 0.06 and abs(drop.min()) < 0.025:
                toward = np.sign(drop[1] - drop[0])
                width = max(1, 0.065 * scale)
                level = radius[int(i - toward * span)]
                height = min(0.055, drop.max() / 3)
                positions = i + toward * width * np.array([-0.12, 0.22, 1.9, 2.22])
                values = np.array(
                    [level, level + height, level + height, np.interp(positions[-1], grid, radius)]
                )
                cut(positions, values)

    for pad in pads:
        a, b = pad.start, pad.stop
        step = min((b - a) * 0.12, max(1, scale * 0.043))
        for edge in (a, b):
            positions = np.array([edge - step / 2, edge + step / 2])
            cut(positions, np.interp(positions, grid, radius))

    # Explicit support loops replace nearby regular stations, keeping
    # the face count independent of texture frequency.
    stations = np.concatenate([knots] + [p for p, _ in cuts])
    values = np.concatenate([np.interp(knots, grid, radius)] + [v for _, v in cuts])
    order = np.argsort(stations)
    stations = stations[order]
    profile = np.maximum(values[order], 0.015)
    slope = np.arctan2(np.diff(profile) * scale, np.diff(stations))
    corner = (np.abs(np.diff(slope)) > np.deg2rad(23)) & ~np.isin(stations[1:-1], knots)
    regions = np.cumsum(np.r_[0, corner]) % 2
    return np.interp(stations, grid, y), profile, np.interp(stations, grid, spur), regions


class _Pad(NamedTuple):
    upper: bool
    center: float
    width: float
    start: float
    stop: float
    depth: float


def _footprint(strip, spur, radius, *, upper=False):
    """Cross-check a local silhouette protrusion against the facing view."""
    if strip is None or spur.max() <= 0.06:
        return None
    high = spur > 0.45 * spur.max()
    nearby = (spur < 0.02) & (np.abs(radius - np.median(radius[high])) < 0.04)
    if nearby.sum() < 4 or high.sum() < 3:
        return None
    difference = np.median(strip[:, high], axis=1) - np.median(strip[:, nearby], axis=1)
    energy = ndi.gaussian_filter1d(np.linalg.norm(difference, axis=1), 1)
    transverse = np.linspace(1, -1, len(strip))
    peak = np.argmax(np.where(np.abs(transverse) < 0.4, energy, 0))
    valid = energy > max(18, 0.45 * energy[peak])
    labels, _ = ndi.label(valid)
    if not valid[peak]:
        return None
    segment = transverse[labels == labels[peak]]
    center, width = np.mean(segment), np.ptp(segment) / 2
    if not 0.065 < width < 0.45 or abs(center) + width > 0.65:
        return None
    # Locate the axial edges by projecting onto the observed colour change.
    line = np.median(strip[np.abs(transverse - center) < width * 0.8], axis=0)
    delta = line - np.median(line[nearby], axis=0)
    direction = np.median(delta[high], axis=0)
    strength = np.linalg.norm(direction)
    signal = delta @ direction / max(1, strength)
    visible = signal > max(18, 0.5 * strength)
    for (run,) in ndi.find_objects(ndi.label(visible)[0]):
        length = run.stop - run.start
        overlap = high[run].sum() / max(length, high.sum())
        if (
            1 < run.start
            and run.stop < len(radius) - 1
            and length >= 4
            and overlap >= 0.45
            and np.ptp(radius[run]) < 0.05
        ):
            return _Pad(upper, center, width, run.start - 0.5, run.stop - 0.5, min(spur.max(), width))
    return None


def _upper_spur(fg, y, cz, radius, scale):
    """Isolate a short bump above the expected tangent in the side view."""
    rows = int((1 - cz) * len(fg))
    columns = np.clip((y * fg.shape[1]).astype(int), 0, fg.shape[1] - 1)
    span = np.logical_and.accumulate(ndi.binary_fill_holes(fg)[rows::-1, columns], axis=0).sum(axis=0)
    excess = span / scale - radius
    # A large discrepancy usually belongs to the enclosing body. A local
    # opening removes that slowly varying baseline and any adjacent pole.
    feature = ndi.white_tophat(
        np.maximum(excess, 0), size=max(3, round(scale / (np.median(np.diff(y)) * fg.shape[1])))
    )
    return np.where((excess < 0.42) & (radius > 0.7) & (feature * scale >= 1.5), feature, 0)


def _angles(count, pads, sign):
    """Insert narrow bevel edges on the exposed side and mirror the same grid."""
    phi = np.arange(count) * (2 * np.pi / count)
    phi[count // 2] = np.pi
    for pad in pads:
        border = min(pad.width * 0.32, 0.045)
        for edge in (pad.center - pad.width, pad.center + pad.width):
            x, z = np.cos(phi), -np.sin(phi)
            facing, transverse = (z, x) if pad.upper else (x, z)
            keep = (phi == 0) | (np.abs(transverse - edge) > border) | (facing < 0)
            limits = [edge - border / 2, edge + border / 2]
            angles = (-np.arccos(limits) if pad.upper else -np.arcsin(limits)) % (2 * np.pi)
            phi = np.sort(np.r_[phi[keep], angles[(angles > 0.003) & (angles < 2 * np.pi - 0.003)]])
    return phi if sign > 0 else np.sort((np.pi - phi) % (2 * np.pi))


def _surface(phi, sign, radius, relief, stations, regions, pads):
    """Classify flat faces and bevels separately for shared UVs and hard normals."""
    x, z = np.cos(phi), -np.sin(phi)
    along, height = radius[:, None] * x, radius[:, None] * z
    groups = np.broadcast_to(regions[:, None], (len(regions), len(phi))).copy()
    if not any(not pad.upper for pad in pads):
        # With only one visible tangent, keep a smooth local correction.
        shape = np.clip(1.5 - np.abs(z) / 0.2, 0, 1)
        shape = shape**2 * (3 - 2 * shape)
        along += sign * np.minimum(relief[:, None], 0.2) * shape * (sign * x > 0)
    for pad in pads:
        facing, transverse = (z, x * sign) if pad.upper else (x * sign, z)
        high = (stations > pad.start) & (stations < pad.stop)
        if high.sum() < 2:
            continue
        outward = (facing > 0) & (np.abs(transverse - pad.center) < pad.width)
        face = high[:, None] & outward
        level = np.median(radius[high]) + pad.depth
        if pad.upper:
            height[face] = level
        else:
            along[face] = sign * level
        n_high = high[:-1].astype(int) + high[1:]
        n_outer = outward.astype(int) + np.roll(outward, -1)
        groups[(n_high[:, None] == 2) & (n_outer == 2)] = 2
        groups[(n_high[:, None] == 2) & (n_outer == 1)] = 3
        groups[(n_high[:, None] == 1) & (n_outer >= 1)] = 4
    return along, height, groups


def _wrap(y, radius, top, side, sign, arc, scale, reference, front):
    """Blend transverse observations by incidence. Do not reflect hidden markings."""
    w = np.clip(round(2 * arc[-1]), 48, 1024)
    h = np.clip(round(4 * np.pi * scale), 64, 1024)
    angle = np.linspace(0, -2 * np.pi, h)[:, None]
    x, z = np.cos(angle), np.sin(angle)
    axial = np.interp(np.linspace(0, arc[-1], w), arc, y)
    cols = np.interp(axial, reference, np.arange(len(reference)))
    # The robust ring colour preserves longitudinal boundaries underneath
    # without duplicating camera-specific labels on the opposite surface.
    source = [top] if side is None else [top, side]
    colour = np.mean([np.median(q, axis=0) for q in source], axis=0)
    base = _sample(colour[None, ...], np.zeros(1), cols)
    section = np.interp(axial, y, radius)
    confidence = np.clip(section / 0.72, 0, 1)
    if front is not None:
        radial, rgb = front
        # Narrow tips have almost no transverse sampling density. Blend
        # radial consensus, avoiding the singularity of a planar projection.
        face = np.stack([np.interp(section, radial, channel) for channel in rgb.T], axis=-1)
        blend = np.clip((0.91 - np.maximum.accumulate(section)) / 0.25, 0, 1)
        base += (face - base) * (0.72 * blend[:, None])
        confidence *= 1 - 0.77 * blend
    total = np.zeros((h, w, 1))
    image = np.zeros((h, w, 3))
    for strip, row, incidence in ((top, x, z), (side, -z, x * sign)):
        if strip is None:
            continue
        projected = _sample(strip, (row + 1) * 0.5 * (len(strip) - 1), cols)
        weight = np.clip((incidence - 0.38) / 0.45, 0, 1)
        weight = (weight * weight * (3 - 2 * weight) * confidence)[..., None]
        # Suppress view-dependent white glare without removing paint breaks.
        light = np.maximum(np.min(projected - np.maximum(base, 145), axis=2), 0)
        projected -= (light - 28 * np.tanh(light / 28))[..., None]
        image += weight * projected
        total += weight
    image = image / np.maximum(1, total) + base * np.maximum(0, 1 - total)
    # Restore small, coherent edges lost to two resamplings. Bound the
    # luminance correction so a strong paint edge cannot produce a halo.
    intensity = image.mean(axis=2)
    detail = intensity - ndi.gaussian_filter(intensity, 1.7, mode=("wrap", "nearest"))
    image += np.clip(0.55 * detail, -9, 9)[..., None]
    image[[0, -1]] = image[[0, -1]].mean(axis=0)
    return np.rint(np.clip(image, 0, 255)).astype(np.uint8)


def _cap(model, name, view, center, radii, image):
    """Only broad, observed front faces receive a planar image."""
    if view is not None:
        rgb, fg = view
        h, w = fg.shape
        ax, az = center
        rx, rz = radii
        size = min(512, round(2 * max(rx * w, rz * h)))
        if size >= 8:
            z, x = np.meshgrid(*[np.linspace(-1, 1, size)] * 2, indexing="ij")
            rows = (1 - az - rz * z) * h - 0.5
            cols = (ax + rx * x) * w - 0.5
            valid = ndi.map_coordinates(fg, [rows, cols], order=0)
            disk = x**2 + z**2 < 0.95
            if valid[disk].mean() >= 0.88:
                pixels = _sample(rgb, rows, cols)
                material = model.material(
                    name, image=np.rint(pixels).astype(np.uint8), mask=disk & valid, **model.pbr("cap")
                )
                return material, "cap_xz"
    # End the surface in its own local finish. The other end and the main
    # object's front material carry no evidence for an unobserved face.
    size = np.clip(round(2 * len(image) / np.pi), 16, 256)
    z, x = np.meshgrid(*[np.linspace(-1, 1, size)] * 2, indexing="ij")
    angle = np.mod(np.arctan2(-z, x) / (2 * np.pi), 1)
    smooth = ndi.gaussian_filter1d(image.astype(float), max(1, len(image) * 0.03), mode="wrap", axis=0)
    rim = _sample(smooth[:, None], angle * (len(image) - 1), np.zeros_like(x))
    mean = np.median(image, axis=0)
    pixels = mean + (rim - mean) * np.minimum(np.hypot(x, z), 1)[..., None] ** 2
    material = model.material(name, image=np.rint(pixels).astype(np.uint8), inferred=True, **model.pbr("cap"))
    return material, "cap_xz"


def round_pair(model, pair, samples, *, views):
    """Emit two closed, independently pivoted surfaces from the orthographic crops."""
    top, fg = views["top"]
    member = pair["members"][0]
    box = member["bbox01"]
    axis, y, r, spur = _profile(fg, member)
    rx, rz = (np.ptp(box[k]) * 0.5 for k in ("x", "z"))
    cz = member["pivot01"][2]
    scale = len(fg) * rx
    tops = [_strip((top, fg), y, cx, r * rx) for cx in (axis, 1 - axis)]
    if any(q is None for q in tops):
        raise UnsupportedShape("缺少双侧表面颜色")
    mean_top = (tops[0] + tops[1][::-1]) / 2
    shift = 0
    side = _strip(views["right"], y, 1 - cz, r * rz)
    if side is not None:
        shift = _register(mean_top, side, round(scale * 0.4))
        if shift:
            side = _strip(views["right"], y, 1 - cz, r * rz, shift / fg.shape[1])
    front = _frontal_rings(views["front"], axis, cz, rx, rz) if r[0] < 0.45 else None
    side_fg = views["right"][1]
    raised = _upper_spur(side_fg, y + shift / fg.shape[1], cz, r, rz * len(side_fg))
    lateral = _footprint(side, spur, r)
    upper = _footprint(mean_top, raised, r, upper=True)
    pads = [pad for pad in (lateral, upper) if pad is not None]
    ys, radius, relief, regions = _sections(y, r, spur, mean_top, side, samples, scale, front, pads)
    stations = np.interp(ys, y, np.arange(len(y)))
    n = max(48 - 4 * len(pads), 4 * int(np.ceil(samples / 4)))
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(ys) * fg.shape[1], np.diff(radius) * scale))]
    for member in pair["members"]:
        sign = 1 if member["side"] == "posX" else -1
        cx = 1 - axis if sign > 0 else axis
        pivot = [cx, member["pivot01"][1], cz]
        name = member["id"]
        phi = _angles(n, pads, sign)
        x, z, groups = _surface(phi, sign, radius, relief, stations, regions, pads)
        rings = np.stack(np.broadcast_arrays(cx + rx * x, ys[:, None], cz + rz * z), axis=-1)
        tex = _wrap(ys, radius, tops[int(sign > 0)], side, sign, arc, scale, y, front)
        material = model.material(name + " surface", image=tex, **model.pbr("round_surface"))
        hidden = model.writer.inferred(material)
        mid = -(phi + np.r_[phi[1:], 2 * np.pi]) * 0.5
        observed = (np.sin(mid) > 0.55) | ((np.cos(mid) > 0.55) & (sign > 0) & (side is not None))
        strips = [(material if visible else hidden, "round") for visible in observed]
        v, u = np.meshgrid(np.r_[phi / (2 * np.pi), 1], arc / arc[-1])
        h, w = tex.shape[:2]
        uv = np.stack(((u * (w - 1) + 0.5) / w, (v * (h - 1) + 0.5) / h), axis=-1)
        planes = ["round", "shoulder", "pad", "pad_sides", "pad_ends"]
        cells = {(i, j): (strips[j][0], planes[groups[i, j]]) for i, j in zip(*np.nonzero(groups))}
        radii = radius[0] * np.array([rx, rz])
        disk = views["front"] if radius[0] > 0.45 else None
        model.loft(
            name,
            rings,
            pivot,
            strips,
            _cap(model, name + " rear", None, None, None, tex[:, -1]),
            front_cap=_cap(model, name + " front", disk, (cx, cz), radii, tex[:, :4].mean(axis=1)),
            uv_maps={planes[k]: uv for k in np.unique(groups)},
            cells=cells,
        )
