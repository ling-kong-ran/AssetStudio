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


def valid_rows(q, uv):
    # Refuse high distortion, zero-area and folded charts including the
    # diagonal actually used by the GLB triangulation.
    ok = np.ones(len(q), bool)
    for i, j in ((1, 2), (2, 3)):
        a, b = uv[:, :, i] - uv[:, :, 0], uv[:, :, j] - uv[:, :, 0]
        x, y = q[:, :, i] - q[:, :, 0], q[:, :, j] - q[:, :, 0]
        area = a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0]
        ref = np.linalg.norm(np.cross(x, y), axis=2)
        ok &= ((area >= ref * 0.52) & (area <= ref * 1.85) & (area >= 1.0e-13)).all(1)
        # Frobenius norm of the surface differential detects shear too.
        du = x * b[..., 1, None] - y * a[..., 1, None]
        dv = y * a[..., 0, None] - x * b[..., 0, None]
        ok &= (np.sum(du * du + dv * dv, axis=2) <= 2.8 * area * ref).all(1)
    return ok


def _valid(q, uv):
    return valid_rows(q, uv).all()


def _metric_strip(points):
    """Flat coordinates for a sequence of open arcs, including taper and side drift."""
    arc = np.diff(points, axis=1)
    edge = _unit(arc)
    tangent = np.concatenate([edge[:, :1], _unit(edge[:, 1:] + edge[:, :-1]), edge[:, -1:]], axis=1)
    tangent = _unit(tangent[:-1] + tangent[1:])
    step = np.diff(points, axis=0)
    shear = (step * tangent).sum(-1)
    height = np.linalg.norm(step - shear[..., None] * tangent, axis=-1).mean(1)
    u = np.pad(np.cumsum(np.linalg.norm(arc, axis=-1), axis=1), ((0, 0), (1, 0)))
    u -= u.mean(1, keepdims=True)
    u += np.r_[0., np.cumsum(shear.mean(1))][:, None]
    v = np.broadcast_to(np.r_[0., np.cumsum(height)][:, None], u.shape)
    chart = np.stack([u, v], axis=2)
    return np.stack([chart[:-1, :-1], chart[:-1, 1:], chart[1:, 1:], chart[1:, :-1]], axis=2)


def _open_strip(patch):
    first = np.concatenate([patch[:1, :, 0], patch[:1, -1:, 1]], axis=1)
    others = np.concatenate([patch[:, :, 3], patch[:, -1:, 2]], axis=1)
    return _metric_strip(np.concatenate([first, others]))


def _separated_strip(q, normals):
    """Keep persistent creases as boundaries when a single developed strip would fold."""
    cosine = (normals * np.roll(normals, 1, axis=1)).sum(2)
    cuts = np.flatnonzero(cosine.max(axis=0) < 0.79)
    if not len(cuts):
        return None
    result = np.empty((*q.shape[:3], 2))
    for lo, hi in zip(cuts, np.r_[cuts[1:], cuts[0] + q.shape[1]], strict=True):
        cols = np.arange(lo, hi) % q.shape[1]
        result[:, cols] = _open_strip(q[:, cols])
    return result


def _tapered_strip(q):
    """Unfold a drifting or tapering section along two opposing generators of high curvature."""
    sides = q.shape[1]
    normals = _unit(np.cross(q[:, :, 2] - q[:, :, 0], q[:, :, 3] - q[:, :, 1]))
    crease = (normals * np.roll(normals, 1, axis=1)).sum(2).mean(0)
    half = (sides + 1) // 2
    cut = int(np.argmin(crease + np.roll(crease, -half)))

    def fit(section):
        uv = _open_strip(section)
        valid = valid_rows(section, uv)
        if valid.all():
            return uv
        if section.shape[1] < 2:
            return None
        # Split only rows where mapping a single arc would fold or stretch. Each recursive
        # split reduces the width, leaving the valid length of the chart untouched.
        for rows in np.split(np.arange(len(valid)), np.flatnonzero(valid[:-1] != valid[1:]) + 1):
            if valid[rows[0]]:
                continue
            pieces = [fit(part) for part in np.array_split(section[rows], 2, axis=1)]
            if any(piece is None for piece in pieces):
                return None
            uv[rows] = np.concatenate(pieces, axis=1)
        return uv

    parts = [fit(part) for part in np.array_split(np.roll(q, -cut, axis=1), 2, axis=1)]
    if any(part is None for part in parts):
        return None
    return np.roll(np.concatenate(parts, axis=1), cut, axis=1)


def join_sections(points, faces, charts, sides):
    """Replace independent cross-section cuts by one continuous, distortion-checked wall.

    Use only the actual wall connectivity. A branch, hole or arbitrary clipped
    boundary cannot be inferred from vertex counts. Keep caps and geometry intact.
    """
    wall = wall_rows(points, faces, sides)
    if wall is None:
        return charts
    indices, order, _ = wall
    if len(indices) < 2:
        return charts
    q = points[indices]
    normals = _unit(np.cross(q[:, :, 2] - q[:, :, 0], q[:, :, 3] - q[:, :, 1]))
    if np.any((normals[1:] * normals[:-1]).sum(-1) < 0.79):
        return charts
    rings = np.concatenate([q[:1, :, 0], q[:, :, 3]])
    uv = _unwrap(rings)
    if not _valid(q, uv):
        uv = _separated_strip(q, normals)
        if uv is None or not _valid(q, uv):
            return charts
    result = charts.copy()
    result[:len(q) * sides] = uv[:, :, order].reshape(-1, 4, 2)
    return _shorter(points, faces, charts, result, np.arange(len(faces)) < len(q) * sides)


def _shorter(points, faces, charts, result, changed):
    """A new development must shorten both total seam length and the part weighted by smoothness."""
    from .solid_surfaces import _pairs

    a, b = _pairs(faces, len(points))
    an, bn = a // 4 * 4 + (a + 1) % 4, b // 4 * 4 + (b + 1) % 4
    xyz = points[faces]
    length = np.linalg.norm(xyz.reshape(-1, 3)[a] - xyz.reshape(-1, 3)[an], axis=1)
    normal = _unit(np.cross(xyz[:, 2] - xyz[:, 0], xyz[:, 3] - xyz[:, 1]))
    # A cut over two parallel triangles interrupts more of a smooth surface than a geometric crease does.
    smooth = np.maximum(0., (normal[a // 4] * normal[b // 4]).sum(1))

    def seams(values):
        x = values.reshape(-1, 2)
        return (np.max(abs(x[a] - x[bn]), axis=1) > 1.e-7) | (np.max(abs(x[an] - x[b]), axis=1) > 1.e-7)

    before, after = seams(charts), seams(result)
    # Caps are left in their original chart. A rewrap must not cut them away from previously
    # continuous wall facets, even if closing other seams makes the total cut length shorter.
    boundary = changed[a // 4] != changed[b // 4]
    if np.any(boundary & after & ~before):
        return charts
    if length[after].sum() >= length[before].sum() or (length * smooth)[after].sum() >= (length * smooth)[before].sum():
        return charts
    return result


def wall_rows(points, faces, sides):
    """Indexed quad strips of a sweep, excluding caps and branch networks."""
    if sides < 4 or len(faces) < sides:
        return None
    # A round open section has two fan caps, together one extra row.
    periodic = len(faces) == len(points)
    caps = 0 if periodic else (2 if sides == 4 else sides)
    count, tail = divmod(len(faces) - caps, sides)
    rings = count if periodic else count + 1
    if tail or count < 1 or len(points) != rings * sides + (0 if periodic or sides == 4 else 2):
        return None
    cols = np.arange(sides)
    start = np.arange(count)[:, None] * sides
    left, right = start + cols, start + np.roll(cols, -1)
    expected = np.stack([left, right, right + sides, left + sides], axis=2) % (rings * sides)
    order = [0, 3, 2, 1] if faces[0, 1] != faces[1, 0] else [0, 1, 2, 3]
    if not np.array_equal(faces[: count * sides, order], expected.reshape(-1, 4)):
        return None
    return expected, order, periodic


def joined_rows(charts, quads):
    """Unfold neighbouring charts onto their common edge, in wall order."""
    # A UV seam can separate, rotate and rescale the two copies of that
    # edge. Carry the second row into the first row's frame before
    # removing the shared corners. Reject collapsed joins in valid_rows.
    z = charts[..., 0] + 1j * charts[..., 1]
    lower, upper = z[:-1], z[1:]
    edge = upper[:, :, 1] - upper[:, :, 0]
    turn = np.divide(lower[:, :, 2] - lower[:, :, 3], edge, out=np.zeros_like(edge), where=edge != 0)
    merged = lower.copy()
    merged[:, :, 2] += turn * (upper[:, :, 2] - upper[:, :, 1])
    merged[:, :, 3] += turn * (upper[:, :, 3] - upper[:, :, 0])
    merged[edge == 0] = 0
    uv = np.stack([merged.real, merged.imag], axis=-1)

    # A twisted wall may have travelled farther than its new chord. If the
    # old UVs no longer fit, unfold both triangles isometrically about the
    # exported diagonal. Keep its UV direction and the first corner's phase.
    bad = ~valid_rows(quads.reshape(-1, 1, 4, 3), uv.reshape(-1, 1, 4, 2)).reshape(edge.shape)
    if bad.any():
        q, old = quads[bad], uv[bad]
        diagonal = q[:, 2] - q[:, 0]
        axis = _unit(diagonal)
        u = _unit(old[:, 2] - old[:, 0])
        v = np.stack([-u[:, 1], u[:, 0]], axis=1)
        old[:, 2] = old[:, 0] + u * np.linalg.norm(diagonal, axis=1, keepdims=True)
        for j, sign in ((1, -1), (3, 1)):
            p = q[:, j] - q[:, 0]
            x = (p * axis).sum(1, keepdims=True)
            y = np.linalg.norm(np.cross(axis, p), axis=1, keepdims=True)
            old[:, j] = old[:, 0] + u * x + v * sign * y
        uv[bad] = old
    return uv


def develop_mitres(points, faces, charts, sides):
    """Develop the wall between oblique planes in fitted mesh coordinates.

    Across one straight run, all generators of an extruded section stay
    parallel under any affine fit. Measure arc length in the transverse
    plane and axial position along that common direction. This keeps the
    two ends oblique and all but one longitudinal seam welded. Caps and
    branch networks do not share this indexing and keep their own charts.
    """
    rows = wall_rows(points, faces, sides)
    if rows is None:
        return charts
    expected, order, _ = rows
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


def radial_chart(q, normals):
    """A developed angular chart for a clipped wall of varying radius.

    The area-weighted normal covariance identifies the axis even when
    the boolean operation has split some regions into many tiny triangles.
    Reject ambiguous orientations, poles, folds and excessive distortion.
    """
    area = np.linalg.norm(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), axis=1)
    values, axes = np.linalg.eigh(normals.T @ (area[:, None] * normals))
    if values[1] <= values[0] + np.finfo(float).eps * values[-1]:
        return None
    axis = axes[:, 0]
    if axis[np.argmax(abs(axis))] < 0:
        axis = -axis
    u = _unit(np.cross(np.eye(3)[np.argmin(abs(axis))], axis))
    basis = np.stack([u, np.cross(axis, u)], axis=1)
    plane = q @ basis
    plane -= (plane.max((0, 1)) + plane.min((0, 1))) * .5
    facing = (plane.mean(1) * (normals @ basis)).sum(1)
    if not (np.all(facing > 0) or np.all(facing < 0)):
        return None
    sign = np.sign(facing[0])
    radii = np.linalg.norm(plane, axis=2)
    if radii.min() <= 0:
        return None
    radius = np.average(radii.mean(1), weights=area)
    direction = -sign * (basis.T @ [0.07, 1., .2])
    angle = np.arctan2(plane[:, :, 1], plane[:, :, 0]) - np.arctan2(direction[1], direction[0])
    period = 2 * np.pi
    angle -= np.rint((angle - angle[:, :1]) / period) * period
    angle -= np.floor(angle.mean(1, keepdims=True) / period) * period
    uv = np.stack((angle * sign * radius, q @ axis), axis=2)
    return uv if _valid(q[None], uv[None]) else None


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


def develop(points, faces, charts, sides, bands, *, proposals=None):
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

    def fit(start, rows, *, whole=True):
        if not len(rows):
            return
        rings = np.concatenate([rows[:1, :, 0], rows[:, :, 3]])
        uv = _unwrap(rings)
        if _valid(rows, uv):
            result[start : start + len(rows) * sides] = uv[:, :, order].reshape(-1, 4, 2)
        elif len(rows) > 1:
            mid = len(rows) // 2
            fit(start, rows[:mid], whole=False)
            fit(start + mid * sides, rows[mid:], whole=False)
            if proposals is not None and whole and (strip := _tapered_strip(rows)) is not None:
                proposals.append((start, strip[:, :, order].reshape(-1, 4, 2)))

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


def apply_strips(points, faces, charts, proposals):
    """Compare with the fully stitched chart. Never change caps or cut an existing connection to one."""
    revised, changed = charts.copy(), np.zeros(len(charts), dtype=bool)
    for start, patch in proposals:
        revised[start:start + len(patch)] = patch
        changed[start:start + len(patch)] = True
    return _shorter(points, faces, charts, revised, changed)
