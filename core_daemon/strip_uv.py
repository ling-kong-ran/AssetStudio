"""Metric charts for closed, ordered sections of a loft or lathed part."""

from __future__ import annotations

import numpy as np


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.0e-15)


def _unwrap(rings):
    # The cut goes along the least visible generator. In Y-up a barrel's
    # underside is preferred. Vertical stacks hide it behind the back face.
    centre = rings.mean(1, keepdims=True)
    radial = _unit(rings - centre)
    visibility = radial.mean(0) @ np.array([0.07, 1.0, 0.2])
    cut = int(np.argmin(visibility))
    points = np.roll(rings, -cut, axis=1)
    strips = np.roll(points, -1, axis=1) - points
    lengths = np.linalg.norm(strips, axis=-1)
    # Measure meridians orthogonally to the local perimeter, hence rotation
    # and nonuniform scale of the actual *fitted* model are both included.
    tangent = _unit(strips + np.roll(strips, 1, axis=1))
    tangent = _unit(tangent[1:] + tangent[:-1])
    step = np.diff(points, axis=0)
    shear = (step * tangent).sum(-1)
    heights = np.linalg.norm(step - shear[..., None] * tangent, axis=-1).mean(1)
    v = np.r_[0.0, np.cumsum(heights)]
    width = lengths.mean(0)
    u = np.r_[0.0, np.cumsum(width)]
    s = u - u[-1] * 0.5
    offsets = np.r_[0.0, np.cumsum(shear.mean(1))]
    # Develop a taper onto an annular sector. Its arc length varies with the
    # measured perimeter, so small tips aren't stretched to fit the base.
    radius = lengths.sum(1) / (2 * np.pi)
    rate = (radius[-1] - radius[0]) / max(v[-1], 1.0e-10)
    if 0.015 < abs(rate) < 1.001 and np.max(np.abs(radius - (radius[0] + rate * v))) < 0.025 * radius.mean():
        angle = (s[None, :] / radius.mean() + offsets[:, None] / radius[:, None]) * rate
        r = radius[:, None] / rate
        chart = np.stack([r * np.sin(angle), r * np.cos(angle) - r[0]], axis=-1)
    else:
        chart = np.stack((s[None, :] + offsets[:, None], np.broadcast_to(v[:, None], (len(v), len(s)))), axis=-1)
    quads = np.stack([chart[:-1, :-1], chart[:-1, 1:], chart[1:, 1:], chart[1:, :-1]], axis=2)
    return np.roll(quads, cut, axis=1)


def _valid(q, uv):
    # Refuse high distortion, zero-area and folded charts including the
    # diagonal actually used by the GLB triangulation.
    for i, j in ((1, 2), (2, 3)):
        a, b = uv[:, :, i] - uv[:, :, 0], uv[:, :, j] - uv[:, :, 0]
        x, y = q[:, :, i] - q[:, :, 0], q[:, :, j] - q[:, :, 0]
        area = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
        ref = np.linalg.norm(np.cross(x, y), axis=2)
        if np.any((area < ref * 0.52) | (area > ref * 1.85) | (area < 1.0e-13)):
            return False
        # Frobenius norm of the surface differential detects shear too.
        du = x * b[..., 1, None] - y * a[..., 1, None]
        dv = y * a[..., 0, None] - x * b[..., 0, None]
        if np.any(np.sum(du * du + dv * dv, axis=2) > 2.8 * area * ref):
            return False
    return True


def develop_mitres(points, faces, charts, sides):
    """Develop the wall between oblique planes in fitted mesh coordinates.

    Across one straight run, all generators of an extruded section stay
    parallel under any affine fit. Measure arc length in the transverse
    plane and axial position along that common direction. This keeps the
    two ends oblique and all but one longitudinal seam welded. Caps and
    branch networks do not share this indexing and keep their own charts.
    """
    if sides < 4 or len(faces) < sides:
        return charts
    # A round open section has two fan caps, together one extra row.
    periodic = len(faces) == len(points)
    caps = 0 if periodic else (2 if sides == 4 else sides)
    count, tail = divmod(len(faces) - caps, sides)
    rings = count if periodic else count + 1
    if tail or count < 1 or len(points) != rings * sides + (0 if periodic or sides == 4 else 2):
        return charts
    cols = np.arange(sides)
    start = np.arange(count)[:, None] * sides
    left, right = start + cols, start + np.roll(cols, -1)
    expected = np.stack([left, right, right + sides, left + sides], axis=2) % (rings * sides)
    order = [0, 3, 2, 1] if faces[0, 1] != faces[1, 0] else [0, 1, 2, 3]
    if not np.array_equal(faces[: count * sides, order], expected.reshape(-1, 4)):
        return charts
    result = charts.copy()
    for i, ring in enumerate(expected):
        q = points[ring]
        axis = _unit(q[:, 3] - q[:, 0])
        if np.min(axis @ axis[0]) < 1.0 - 1.0e-7:
            continue
        along = _unit(axis.mean(0))
        a = q[:, 0] - q[:, 0].mean(axis=0)
        radial = a - np.outer(a @ along, along)
        cut = int(np.argmin(_unit(radial) @ np.array([0.07, 1.0, 0.2])))
        arc = np.linalg.norm(np.roll(radial, -1, axis=0) - radial, axis=1)
        u = np.r_[0.0, np.cumsum(np.roll(arc, -cut))]
        left_u, right_u = np.roll(u[:-1], cut), np.roll(u[1:], cut)
        across = np.stack([left_u, right_u, right_u, left_u], axis=1)
        uv = np.stack([across, (q - q[0, 0]) @ along], axis=-1)
        if _valid(q[None], uv[None]):
            result[i * sides : (i + 1) * sides] = uv[:, order]
    return result


def develop_extrusion(q, normals):
    """Recover metric strips on clipped, triangulated cylindrical walls.

    CSG can remove every original ring edge and add interior Steiner points.
    The null direction of the normal covariance is the extrusion axis. A
    single measured convex perimeter supplies arc length even for ellipses.
    Refuse open, bent, concave or tapered walls and any distorted triangle.
    """
    from scipy.spatial import ConvexHull, QhullError

    if len(q) < 12:
        return None
    values, axes = np.linalg.eigh(normals.T @ normals / len(q))
    if values[0] > 1.0e-5 or values[1] < 0.025:
        return None
    axis = axes[:, 0]
    # Fix the sign even for a circular profile with two equal eigenvalues.
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    u = _unit(np.cross(np.eye(3)[np.argmin(abs(axis))], axis))
    basis = np.stack([u, np.cross(axis, u)], axis=1)
    points = q.reshape(-1, 3)
    flat = points @ basis
    try:
        hull = flat[ConvexHull(flat).vertices]
    except QhullError:
        return None
    if len(hull) < 8:
        return None
    centre = (hull.max(0) + hull.min(0)) / 2
    profile = hull - centre
    angles = np.arctan2(profile[:, 1], profile[:, 0])
    order = angles.argsort()
    angles, hull = angles[order], hull[order]
    if np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) > 1.1:
        return None
    samples = flat - centre
    heading = np.arctan2(samples[:, 1], samples[:, 0])
    segment = np.searchsorted(angles, heading, side="right") - 1
    edge = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edge, axis=1)
    if lengths.min() <= 0:
        return None
    tangent = edge / lengths[:, None]
    delta = flat - hull[segment]
    along = (delta * tangent[segment]).sum(1)
    foot = np.clip(along, 0, lengths[segment])
    if np.linalg.norm(delta - foot[:, None] * tangent[segment], axis=1).max() > lengths.sum() * 1.0e-5:
        return None
    facing = (normals @ basis * samples.reshape(-1, 4, 2).mean(1)).sum(1)
    if not (np.all(facing < 0) or np.all(facing > 0)):
        return None
    sign = np.sign(facing[0])
    cut = np.argmin(sign * (hull @ (basis.T @ [0.07, 1.0, 0.2])))
    offsets = np.r_[0.0, np.cumsum(lengths)]
    period = offsets[-1]
    arc = (offsets[:-1][segment] + foot - offsets[cut]).reshape(-1, 4)
    # Choose one side of the single cut per face, including points at its ends.
    arc -= np.rint((arc - arc[:, :1]) / period) * period
    arc -= np.floor(arc.mean(1, keepdims=True) / period) * period
    uv = np.stack((arc * sign, q @ axis), axis=2)
    if not _valid(q[None], uv[None]):
        return None
    return uv


def develop(points, faces, charts, sides, bands):
    """Keep both ends of every shared edge identical except the hidden cut.

    Tops and openings belong to separate planar charts. Split at a sharp
    change of profile, or retry on shorter spans if a strip would fold.
    """
    # For polygonal prisms the creases between the facets are natural UV
    # cuts. Keep each planar panel connected vertically (stitch_metric).
    if not bands or sides < 12:
        return charts
    result = charts.copy()
    mirror = faces[0, 1] != faces[1, 0]
    order = [0, 3, 2, 1] if mirror else [0, 1, 2, 3]

    def fit(start, rows):
        if not len(rows):
            return
        rings = np.concatenate([rows[:1, :, 0], rows[:, :, 3]])
        uv = _unwrap(rings)
        if _valid(rows, uv):
            result[start : start + len(rows) * sides] = uv[:, :, order].reshape(-1, 4, 2)
        elif len(rows) > 1:
            mid = len(rows) // 2
            fit(start, rows[:mid])
            fit(start + mid * sides, rows[mid:])

    for indices in np.split(np.asarray(bands), np.flatnonzero(np.diff(bands) != 1) + 1):
        first = int(indices[0]) * sides
        ids = faces[first : first + len(indices) * sides, order]
        rows = points[ids].reshape(-1, sides, 4, 3)
        if len(rows) == 1:
            fit(first, rows)
            continue
        # Split only sharp changes: avoid creating extra seams on shallow
        # fillets or continuously tapered sections.
        normals = _unit(np.cross(rows[:, :, 2] - rows[:, :, 0], rows[:, :, 3] - rows[:, :, 1]))
        bends = np.mean((normals[1:] * normals[:-1]).sum(2), axis=1)
        for group in np.split(rows, np.flatnonzero(bends < 0.79) + 1):
            fit(first, group)
            first += len(group) * sides
    return result
