"""Bounded, deterministic operators for lofts, sweeps, cuts and placement fields.

In the section frame the first two axes describe the profile. The third
coordinate runs from the lower cap to the upper cap. All physical operations
are performed before fitting to the member's contract.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np

from . import solid_model as sm
from .const import const

SHAPING = {"bend", "twist", "taper"}
CUTTING = {"difference", "fracture"}
EXTRA = SHAPING | CUTTING | {"bevelEnds", "corners", "inset", "curve", "scatter"}
SWEEP_OPTIONS = frozenset({"n", "outline", "cut", "cap", "smooth", "rotate", "detail", "mirror", "array", "radial",
                           "up", "bendRadius", "sections", "interpolate", "bands", "facets"})


def rounded_section(width, depth, radii, segments, *, capsule=False):
    """Independently rounded corners, in perimeter order from (-u,-v)."""
    half = np.array([width, depth]) * 0.5
    # At exactly half-width a pair of adjacent arcs have coincident ends.
    # Keep the short straight interval real at single precision.
    # Keep the prior inset clearance for existing recipes. Near-tangent
    # capsule ends explicitly requested by the artist need the extra span.
    radius = np.minimum(half.min() * (0.998 if capsule else 0.95), radii)
    xy = []
    for j, corner in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        r = radius[j]
        centre = np.array(corner) * (half - r)
        if r > 0:
            a = math.pi * (1 + 0.5 * j + 0.5 * np.linspace(0, 1, segments + 1))
            xy.extend(centre + r * np.stack([np.cos(a), np.sin(a)], axis=1))
        else:
            xy.append(centre)
    p = np.asarray(xy)
    if len(p) % 2:
        p = np.stack([(p + np.roll(p, 1, 0)) * 0.5, p], axis=1).reshape(-1, 2)
    return p


def outline_offsets(points):
    """Unit inward mitres and the first collapse or split of a CCW profile.

    Keep matching edges parallel throughout each round-over. Shrinking the
    bounding rectangle instead twists thin oblique faces and folds their UVs.
    """
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths < 1e-10):
        raise ValueError("outline edge too short for a bevel")
    tangent = edges / lengths[:, None]
    normal = tangent[:, ::-1] * [-1, 1]
    bisect = normal + np.roll(normal, 1, axis=0)
    square = (bisect * bisect).sum(1)
    if np.any(square < 1e-12):
        raise ValueError("outline corner too sharp for a bevel")
    velocity = 2 * bisect / square[:, None]
    # Odd convex polygons have intentional collinear midpoints. Keep them
    # centred as their two neighbours move to different mitre distances.
    mid = square > 4 - 1e-12
    if mid.any():
        weight = np.roll(lengths, 1) / (lengths + np.roll(lengths, 1))
        velocity[mid] = (
            np.roll(velocity, 1, 0) * (1 - weight[:, None]) + np.roll(velocity, -1, 0) * weight[:, None]
        )[mid]
    change = ((np.roll(velocity, -1, axis=0) - velocity) * tangent).sum(1)
    shrinking = change < -1e-10
    bound = float(np.min(lengths[shrinking] / -change[shrinking], initial=np.inf))
    # A reflex corner can hit a non-adjacent segment before any edge
    # collapses. Intersect its path with the translating line, then test
    # against the finite segment at that exact time.
    reflex = sm._cross(np.roll(tangent, 1, axis=0), tangent) < -1e-10
    for i in np.flatnonzero(reflex):
        offset = points[i] - points
        speed = velocity[i] - velocity
        rate = (speed * normal).sum(1)
        time = np.divide(-(offset * normal).sum(1), rate, out=np.zeros_like(rate), where=np.abs(rate) > 1e-10)
        along = ((offset + time[:, None] * speed) * tangent).sum(1)
        hits = (time > 0) & (along >= -1e-10) & (along <= lengths + time * change + 1e-10)
        hits[[i - 1, i]] = False
        bound = min(bound, float(np.min(time[hits], initial=np.inf)))
    return velocity, 0.96 * bound


def fillets(dims, opt, high, level, cross, *, max_inset=math.inf):
    """Real quarter-circle profiles with independent lower and upper radii."""
    w, d, length = dims
    a, b = sm._vec(opt["bevelEnds"], 2, "bevelEnds", 49)
    if min(a, b) < 0 or "bevel" in opt:
        raise ValueError("use bevelEnds with two non-negative values instead of bevel")
    loop = []
    bands = []
    for sign, percent in ((-1, a), (1, b)):
        radius = min(percent * min(dims) / 100.0, max_inset) if level < 2 else 0.0
        steps = (3 if high else 1) if radius else 0
        bands.append(steps)
        rows = []
        for angle in np.linspace(0.0, math.pi / 2, steps + 1):
            amount = radius * (1 - math.sin(angle))
            z = sign * (length * 0.5 - radius * (1 - math.cos(angle)))
            poly = cross(w - 2 * amount, d - 2 * amount, amount)
            rows.append(np.column_stack([poly, np.full(len(poly), z)]))
        loop.extend(rows if sign < 0 else reversed(rows))
    return loop, tuple(bands) if any(bands) else False


def _deformation(opt):
    bend = sm._vec(opt.get("bend", [0, 0]), 2, "bend", 360)
    angle = float(np.linalg.norm(bend))
    if angle > 360:
        raise ValueError("bend exceeds 360 degrees, where the two ends meet; beyond it the solid runs through itself")
    twist = sm._number(opt.get("twist", 0), -sm.FAR, sm.FAR, "twist")
    taper = opt.get("taper", [100, 100])
    if type(taper) in (int, float):
        taper = [taper, taper]
    ratio = sm._vec(taper, 2, "taper") / 100.0
    if ratio.min() <= 0:
        raise ValueError("taper must be above 0: an end without area has no walls")
    return math.radians(angle), bend / max(angle, 1.0e-12), math.radians(twist), ratio


def subdivide(rings, opt, high, level, fillet):
    """Insert support sections before bending so straight spans become true curves."""
    angle, _, twist, _ = _deformation(opt)
    steps = math.ceil(math.degrees(max(angle, abs(twist))) / (8 if high else (12, 16, 20, 24, 30)[level]))
    if steps <= 1:
        return rings
    sm.room(steps * len(rings[0]), "the bent or twisted solid")
    bands = fillet if isinstance(fillet, tuple) else (int(fillet), int(fillet))
    span = rings[-1][0, 2] - rings[0][0, 2]
    result = []
    for i, (a, b) in enumerate(itertools.pairwise(rings)):
        n = 1
        if bands[0] <= i < len(rings) - 1 - bands[1]:
            n = max(1, math.ceil(steps * (b[0, 2] - a[0, 2]) / span))
        result.extend(a + (b - a) * (j / n) for j in range(n))
    return result + [rings[-1]]


def deform(points, opt):
    """Parallel transport a twisted, tapered profile on a circular neutral axis."""
    angle, axis, twist, ratio = _deformation(opt)
    z = points[:, 2]
    length = np.ptp(z)
    t = (z - z.min()) / length
    xy = points[:, :2] * (1.0 + (ratio - 1.0) * t[:, None])
    c, s = np.cos(t * twist), np.sin(t * twist)
    x, y = xy.T
    uv = np.column_stack([c * x - s * y, s * x + c * y])
    if angle <= 1.0e-8:
        return np.column_stack([uv, z])
    radius = length / angle
    along = uv @ axis
    available = radius - along
    if available.min() < 0.035 * radius:
        raise ValueError("bend would invert the inner wall; reduce bend or section width")
    a = t * angle
    uv += np.outer(available * (1.0 - np.cos(a)), axis)
    return np.column_stack([uv, z.min() + available * np.sin(a)])


def inset_bands(rings, opt, rim):
    """Nested cap relief. A zero rise is a flat inlay with no sidewall."""
    raw = opt["inset"]
    if not isinstance(raw, list) or not raw:
        raise ValueError("inset needs one or more [width,depth,rise,finish?] steps")
    top = rings[-1]
    base = top[:, 2].mean()
    length = base - rings[0][0, 2]
    centre = top[:, :2].mean(0)
    if sm._concave(top[:, :2]):
        raise ValueError("inset requires a convex cap")
    left = top[:, :2] - centre
    extra = []
    prev = top
    for row in raw:
        if not isinstance(row, list) or len(row) not in (3, 4, 6):
            raise ValueError("inset step is [width,depth,rise,finish?,offsetU?,offsetV?]")
        width, depth, rise = sm._vec(row[:3], 3, "inset")
        finish = row[3] if len(row) > 3 else rim
        if not isinstance(finish, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,46}", finish):
            raise ValueError("invalid inset finish")
        if min(width, depth) <= 0 or 0 < abs(rise) < 0.01:
            raise ValueError(
                "inset width and depth must be above 0. A rise of zero is a flat inlay; below 0.01% its wall has no measurable area"
            )
        xy = centre + left * [width / 100.0, depth / 100.0]
        if len(row) == 6:
            # Absolute cap-local centre offsets. Repeated levels can share
            # their centre without accumulating displacement or skew.
            xy += sm._vec(row[4:], 2, "inset offset") * np.ptp(left, axis=0) / 100.
        z = prev[0, 2] + rise * 0.01 * length
        if z <= base - 0.995 * length:
            raise ValueError("a recess has to end inside the solid, above -99.5%")

        def inside(section, xy=xy):
            p = section[:, :2]
            edges = np.roll(p, -1, 0) - p
            return (
                sm._cross(edges[:, None, :], xy[None, :, :] - p[:, None, :]) > 1.0e-10 * np.ptp(p, axis=0).prod()
            ).all()

        if not inside(prev):
            raise ValueError("inset steps must nest strictly within the previous section")
        if rise < 0:
            # Enforce containment at the floor and each traversed section.
            for low, high in itertools.pairwise(rings):
                if high[0, 2] <= z or low[0, 2] >= prev[0, 2]:
                    continue
                t = np.clip((z - low[0, 2]) / (high[0, 2] - low[0, 2]), 0.0, 1.0)
                if not inside(low + (high - low) * t) or not inside(high):
                    raise ValueError("recess exits side wall")
        shoulder = np.column_stack([xy, prev[:, 2]])
        wall = np.column_stack([xy, np.full(len(xy), z)])
        extra.append((shoulder, finish, True))
        if rise:
            extra.append((wall, finish, False))
        prev = wall
    return extra


def _path(raw, size):
    if not isinstance(raw, list) or len(raw) < 2:
        raise ValueError("path needs 2 or more distinct points")
    path = np.array([sm._vec(x, 3, "path point") for x in raw]) * size / 100.0
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    if lengths.min() < 1.0e-7:
        raise ValueError("adjacent path points coincide")
    directions = np.diff(path, axis=0) / lengths[:, None]
    return path, directions, lengths


def _frame(x, up):
    z = np.cross(x, up)
    if np.linalg.norm(z) < 1.0e-7:
        z = np.cross(x, np.eye(3)[np.argmin(np.abs(x))])
    z /= np.linalg.norm(z)
    return np.stack((x, np.cross(z, x), z))


def curve_array(value, size):
    """Place local X along arc length and parallel transport local Y."""
    if not isinstance(value, list) or len(value) < 3:
        raise ValueError("curve is [count,point1,point2,...]")
    count = sm._int(value[0], 2, sm.MANY, "curve count")
    path, directions, lengths = _path(value[1:], size)
    distance = np.cumsum(lengths)
    distance = np.insert(distance, 0, 0.0)
    up = np.array([0.0, 1.0, 0.0])
    frames = []
    for d in directions:
        basis = _frame(d, up)
        frames.append(basis)
        up = basis[1]
    for t in np.linspace(0, distance[-1], count):
        index = max(0, int(np.searchsorted(distance, t)) - 1)
        position = path[index] + directions[index] * (t - distance[index])
        frame = frames[index]
        if index + 1 < len(directions) and abs(t - distance[index + 1]) < 1.0e-8:
            tangent = directions[index] + directions[index + 1]
            if np.linalg.norm(tangent) > 1.0e-6:
                frame = _frame(tangent / np.linalg.norm(tangent), frame[1])
        yield frame, position, 1.0


def _loop_sections(path, direction, length, section):
    """Transport a section around a periodic path and weld the first mitre.

    A spatial loop can return with a rotated frame. Distribute that residual
    roll by path length instead of twisting the last quad strip or leaving
    coincident caps. Planar loops need only the first pass.
    """
    first = direction[0]
    closing = first + direction[-1]
    if len(direction) < 3 or closing @ first < 0.04:
        raise ValueError("sweep doubles back at closure")
    start = path[0] + section - np.outer(section @ closing / (closing @ first), first)

    def transport(twist):
        rings = [start]
        profile = section
        for i, a in enumerate(direction):
            b = direction[(i + 1) % len(direction)]
            mid = a + b
            if mid @ a < 0.04:
                raise ValueError("sweep doubles back")
            if twist:
                angle = twist * length[i]
                profile = profile * math.cos(angle) + np.cross(a, profile) * math.sin(angle)
            mitre = profile - np.outer(profile @ mid / (mid @ a), a)
            rings.append(path[i + 1] + mitre)
            profile = mitre - np.outer(mitre @ b, b)
        return rings, profile

    rings, final = transport(0.0)
    scale = np.linalg.norm(section, axis=1)
    j = scale.argmax()
    tol = scale[j] * 1.0e-6
    if not np.allclose(start, rings[-1], atol=tol, rtol=0):
        roll = math.atan2(first @ np.cross(final[j], section[j]), final[j] @ section[j])
        rings, _ = transport(roll / length.sum())
        if not np.allclose(start, rings[-1], atol=tol, rtol=0):
            raise ValueError("unable to close sweep without a twist discontinuity")
    rings[-1] = start
    return rings


def _fillet_path(path, direction, length, radius, clearance, closed, high, level):
    """Intersect successive circle tangents to produce a mitred approximation of a round bend.

    Adjacent bends reserve half of their shared span each. Both ends of
    an open path and the straight sections stay in the original frame.
    """
    steps = 12 if high else (8, 6, 4, 3, 2)[min(4, level)]
    count = len(direction)
    start = 0 if closed else 1
    points = [] if closed else [path[0]]
    seam = 0
    for i in range(start, count):
        a, b = direction[i - 1], direction[i]
        dot = np.clip(a @ b, -1., 1.)
        if dot < -.96:
            raise ValueError("sweep doubles back")
        angle = math.acos(dot)
        n = math.ceil(2 * angle * steps / math.pi)
        if angle < 1.e-5:
            points.append(path[i])
            continue
        half = math.tan(angle / 2)
        limit = min(length[i - 1] * (.46 if closed or i > 1 else .92),
                    length[i] * (.46 if closed or i < count - 1 else .92))
        r = min(radius, limit / half)
        if r <= clearance * 1.001:
            raise ValueError(
                f"tight bend at path[{i}] (metres): requested {radius:.8g}, span limit {limit / half:.8g}, "
                f"effective radius {r:.8g} must exceed {clearance * 1.001:.8g} for this section. "
                "Increase bendRadius and adjacent path lengths, or narrow the sweep"
            )
        entry = path[i] - a * (r * half)
        lateral = (b - dot * a) / math.sin(angle)
        increment = angle / n
        tangent = math.tan(increment / 2)
        for j in range(n):
            sn, cs = math.sin(j * increment), math.cos(j * increment)
            points.append(entry + r * ((sn + cs * tangent) * a + (1 - cs + sn * tangent) * lateral))
        if i == 0:
            # Put the initial section on the original first straight edge.
            seam = len(points) - 1
    if closed:
        points = points[seam:] + points[:seam]
        points.append(points[0])
    else:
        points.append(path[-1])
    positions = np.asarray(points)
    delta = np.diff(positions, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if lengths.min() < 1.e-7:
        raise ValueError("adjacent tangent sections coincide")
    return positions, delta / lengths[:, None], lengths


def _mitres(path, direction, length, section, closed):
    if closed:
        return _loop_sections(path, direction, length, section)
    rings = [path[0] + section]
    for p, a, b in zip(path[1:-1], direction[:-1], direction[1:]):
        mid = a + b
        if mid @ a < 0.04:
            raise ValueError("sweep doubles back")
        mitre = section - np.outer(section @ mid / (mid @ a), a)
        rings.append(p + mitre)
        section = mitre - np.outer(mitre @ b, b)
    rings.append(path[-1] + section)
    return rings


def _sweep_keys(opt, closed):
    rows = opt["sections"]
    if not isinstance(rows, list) or len(rows) < 2:
        raise ValueError("sweep sections must cover both ends: [distance%,width%,depth%,roll] from 0 to 100")
    if opt.get("interpolate", "linear") not in ("linear", "smooth"):
        raise ValueError("interpolate must be linear or smooth")
    keys = np.array([sm._vec(row, 4, "sweep section [distance%,width%,depth%,roll]") for row in rows])
    if keys[0, 0] != 0 or keys[-1, 0] != 100 or (np.diff(keys[:, 0]) <= 0).any():
        raise ValueError("sweep section distances must increase from 0 to 100 to cover the path")
    if (keys[:, 1:3] <= 0).any():
        raise ValueError("sweep section width and depth must be positive to enclose an area")
    if closed:
        turns = (keys[-1, 3] - keys[0, 3]) / 360
        if not np.array_equal(keys[0, 1:3], keys[-1, 1:3]) or abs(turns - round(turns)) > 1.e-12:
            raise ValueError("a welded loop needs equal first and last dimensions and rolls differing by whole turns")
    return keys


def _vary_sweep(path, direction, length, basis, polygon, closed, keys, smooth, high, level):
    """Insert section keys and intermediate turns without moving a path corner.

    Transport the two axes instead of a fixed perimeter. Projecting a new
    section onto planes perpendicular to a span can cut through the previous
    mitre. Carry the mitres' axial shear along that span as well.
    """
    from .loft_sections import sample
    from .sweep import profiles

    knots = np.r_[0., np.cumsum(length)]
    knots = knots / knots[-1] * 100
    # A corner and a key at the same fraction can differ by roundoff.
    at = keys[:, 0]
    right = np.searchsorted(knots, at).clip(1, len(knots) - 1)
    near = np.where(at - knots[right - 1] < knots[right] - at, knots[right - 1], knots[right])
    at[:] = np.where(np.abs(at - near) < 1.e-11, near, at)
    if np.any(np.diff(at) <= 0) or np.any(np.diff(knots) <= 0):
        raise ValueError("sweep sections coincide at this path's precision")
    samples = sample(keys, smooth=smooth, high=high, simplify=level, sides=len(polygon), stations=knots)
    stations, width, depth, roll = np.asarray(samples).T
    span = np.searchsorted(knots, stations, side="right").clip(1, len(knots) - 1) - 1
    t = ((stations - knots[span]) / np.diff(knots)[span])[:, None]
    centres = path[span] * (1 - t) + path[span + 1] * t
    axes = np.asarray(_mitres(path, direction, length, basis, closed)) - path[:, None]
    frames = axes[span] * (1 - t[:, None]) + axes[span + 1] * t[:, None]
    if closed:
        # The residual roll distributed along a spatial loop rotates each
        # frame. Interpolating two unit vectors shortens both equally.
        tangents = direction[span, None]
        axial = (frames * tangents).sum(2, keepdims=True) * tangents
        flat = frames - axial
        frames = axial + flat / np.linalg.norm(flat, axis=2, keepdims=True)
    contours = profiles(polygon, width / 100, depth / 100, roll)
    rings = centres[:, None] + contours @ frames
    if closed:
        rings[-1] = rings[0]
    return centres, direction[span[:-1]], np.diff(stations) * (length.sum() / 100), rings, contours, stations


def sweep(args, size, opt, finish, high, level, *, close_loops=False):
    """Mitred parallel-transport sweep with a shared UV seam."""
    if len(args) != 3:
        raise ValueError("sweep requires a path, width and depth")
    path, direction, length = _path(args[0], size)
    w, d = [sm._number(x, 1e-6, sm.FAR, "sweep width/depth") * min(size) / 100 for x in args[1:]]
    if unknown := set(opt) - SWEEP_OPTIONS:
        raise ValueError(f"unsupported sweep options {sorted(unknown)}. Sweep accepts {sorted(SWEEP_OPTIONS)}.")
    if sum(k in opt for k in ("cut", "outline", "n")) > 1:
        raise ValueError("use a cut, polygon or circular sweep section")
    if "outline" in opt:
        polygon = sm._outline(opt["outline"], np.array([w, d]))
        if sm._concave(polygon):
            raise ValueError("sweep requires a convex section")
    elif "n" in opt:
        n = sm._side_count(sm._int(opt["n"], 3, sm.MANY, "n"), level)
        sm.room(n * len(direction), "this sweep")
        t = 2 * math.pi * np.arange(n) / n
        polygon = np.column_stack([np.cos(t), np.sin(t)]) * [w / 2, d / 2]
    else:
        polygon = sm._rectangle(w, d, sm._number(opt.get("cut", 0), 0, 49, "cut") * min(w, d) * 0.01)
    n = len(polygon)
    up = sm._vec(opt.get("up", [0, 1, 0]), 3, "sweep up")
    if np.linalg.norm(up) < 1.0e-7:
        raise ValueError("sweep up cannot be zero")
    _, v, minus_u = _frame(direction[0], up)
    basis = np.stack([-minus_u, v])
    closed = close_loops and np.array_equal(path[0], path[-1])
    keys = _sweep_keys(opt, closed) if "sections" in opt else None
    if "bendRadius" in opt:
        radius = sm._number(opt["bendRadius"], 1e-6, sm.FAR, "bendRadius") * min(size) / 100
        # A uniform section has a known bounding radius. With varying
        # dimensions, check actual inner-wall clearance on each span below.
        clearance = max(w, d) / 2 if "n" in opt else math.hypot(w, d) / 2
        if keys is not None:
            clearance = 0.
        path, direction, length = _fillet_path(path, direction, length, radius, clearance, closed, high, level)
    bands = None
    if keys is None:
        rings = _mitres(path, direction, length, polygon @ basis, closed)
        contours = None
    else:
        path, direction, length, rings, contours, stations = _vary_sweep(
            path, direction, length, basis, polygon, closed, keys, opt.get("interpolate") == "smooth", high, level
        )
        if "bands" in opt:
            # Every source station is a ring, even after rounding or LOD sampling.
            bands = np.searchsorted(keys[1:-1, 0], (stations[1:] + stations[:-1]) * .5)
    facets = sm._facet_finishes(opt, polygon, finish)
    names = []
    edges = np.roll(polygon, -1, 0) - polygon
    u = np.insert(np.cumsum(np.linalg.norm(edges, axis=1)), 0, 0.0)
    t0 = 0.0
    faces = []
    charts = []
    for i, axis in enumerate(direction):
        if np.min((rings[i + 1] - rings[i]) @ axis) < 1.0e-7:
            raise ValueError("sweep mitre exceeds segment length")
        slot = opt["bands"][bands[i]] if bands is not None else None
        names.extend([slot] * n if slot is not None else facets)
        g = (rings[i] - path[i]) @ axis + t0
        h = (rings[i + 1] - path[i]) @ axis + t0
        for j in range(n):
            k = (j + 1) % n
            faces.append([i * n + j, i * n + k, i * n + k + n, i * n + j + n])
            charts.append([[u[j], g[j]], [u[j + 1], g[k]], [u[j + 1], h[k]], [u[j], h[j]]])
        t0 += length[i]
    if closed:
        points = np.vstack(rings[:-1])
        return points, np.asarray(faces) % len(points), np.asarray(charts), n, tuple(names)
    points = np.vstack(rings)
    for i, reverse in ((0, True), (len(rings) - 1, False)):
        contour = polygon if contours is None else contours[i]
        cap = sm._end_faces(n, i * n, len(points))
        if n != 4:
            points = np.vstack([points, rings[i].mean(0)])
        uv = np.vstack([contour, contour.mean(0)])
        for face in cap:
            if reverse:
                face = [face[0], face[3], face[2], face[1]]
            faces.append(face)
            names.append(opt.get("cap", finish))
            charts.append(uv[[j - i * n if j < n * len(rings) else n for j in face]])
    return points, np.asarray(faces), np.asarray(charts), n, tuple(names)


def _profile_splits(walls, others):
    """Number of strips across a swept face after the assembly's final scale.

    On a bilinear wall the normal before normalisation is m + x*u + y*v.
    For a strip [x,x+h] the two triangles have these normals at (x+h,0)
    and (x,1). Their dot product is quadratic in x. Check its minimum
    before allocating more vertices, including its limit as h goes to zero.
    """
    a, b, c, d = walls.transpose(1, 0, 2)
    right, up, twist = b - a, d - a, c - d - b + a
    m, u, v = np.cross(right, up), np.cross(right, twist), np.cross(twist, up)
    square = (u * u).sum(1)
    middle = np.divide(-((2*m + v) * u).sum(1), 2*square, out=np.zeros_like(square), where=square > 0)

    def regular(step):
        x = np.clip(middle - step/2, 0, 1-step)
        if step:
            x = np.rint(x / step) * step
        start = m + x[:, None] * u
        return np.all(((start + step*u) * (start + v)).sum(1) > 0)

    if regular(1) or not regular(0):
        raise ValueError("folded or zero area quad")
    divisions = 2
    while not regular(1 / divisions):
        divisions *= 2
        sm.room(others + divisions * len(walls), "this sweep with its twisted walls")
    return divisions


def refine_sweep(shell, points, closed, others):
    """Insert points on the profile edges without moving any control or seam."""
    from dataclasses import replace

    n = shell.sides
    caps = 0 if closed else (2 if n == 4 else n)
    walls = len(shell.faces) - caps
    # Work in the authored order, then put mirrored copies back in their winding.
    order = [0, 1, 2, 3] if shell.faces[0, 1] == 1 else [0, 3, 2, 1]
    k = _profile_splits(points[shell.faces[:walls, order]], others)
    width, count = n * k, walls // n + int(not closed)
    sm.room(others + k * walls + (0 if closed else width), "this sweep with its twisted walls")

    def split(edge):
        return edge[:, None] + (np.roll(edge, -1, axis=0) - edge)[:, None] * (np.arange(k) / k)[:, None]

    rings = points[:count*n].reshape(count, n, 3)
    vertices = np.vstack([split(r).reshape(-1, 3) for r in rings])
    first = np.arange(walls*k)
    next_ = first + 1 - ((first + 1) % width == 0) * width
    faces = np.column_stack([first, next_, next_ + width, first + width]) % len(vertices)
    a, b, c, d = shell.charts[:walls, order].transpose(1, 0, 2)
    t = np.linspace(0., 1., k + 1)[None, :, None]
    start = a[:, None] + t * (b-a)[:, None]
    end = d[:, None] + t * (c-d)[:, None]
    charts = np.stack([start[:, :-1], start[:, 1:], end[:, 1:], end[:, :-1]], axis=2).reshape(-1, 4, 2)
    names = [name for name in shell.finishes[:walls] for _ in range(k)]
    if not closed:
        for side, ring in enumerate((0, count - 1)):
            base = walls + side * (caps // 2)
            previous = slice(base, base + caps // 2)
            ids = shell.faces[previous] - ring*n
            uv = np.empty((n, 2))
            uv[ids[ids < n]] = shell.charts[previous][ids < n]
            contour = np.vstack([split(uv).reshape(-1, 2), uv.mean(0)])
            cap = np.array(sm._end_faces(width, ring * width, len(vertices)))
            if side == 0:
                cap = cap[:, [0, 3, 2, 1]]
            vertices = np.vstack([vertices, rings[ring].mean(0)])
            faces = np.vstack([faces, cap])
            names.extend([shell.finishes[base]] * len(cap))
            charts = np.vstack([charts, contour[np.where(cap < count*width, cap - ring*width, width)]])
    return replace(shell, points=vertices.astype(np.float32).astype(float), faces=faces[:, order],
                   charts=charts[:, order], sides=width, finishes=tuple(names))


def _spread_samples(rng, area, vertices, count, minimum):
    """A bounded second pass for a crowded surface. Preserve the requested spacing.

    A greedy rejection pass can paint itself into a corner. Grow new sets by
    farthest-point sampling on real triangles. No unsampled positions or
    relaxation of the requested minimum are allowed.
    """
    a, b, c = vertices
    faces = rng.choice(len(area), size=max(512, count * 112), p=area / area.sum())
    # One pass compares every copy with all samples. Few copies are tried from several places, for many the first pass is as good.
    starts = max(1, min(8, 512 // count))
    t = rng.random((len(faces), 2))
    outside = t.sum(1) > 1.
    t[outside] = 1. - t[outside]
    points = (a[faces] + t[:, :1] * (b[faces] - a[faces]) + t[:, 1:] * (c[faces] - a[faces]))
    best = 0
    widest, choice = -1., None
    for first in range(starts):
        indices = [first]
        distance = np.full(len(points), np.inf)
        separation = np.inf
        while len(indices) < count:
            offset = points - points[indices[-1]]
            np.minimum(distance, np.einsum("ij,ij->i", offset, offset), out=distance)
            next_id = int(np.argmax(distance))
            if distance[next_id] == 0. or (minimum is not None and distance[next_id] < minimum**2):
                break
            separation = min(separation, distance[next_id])
            indices.append(next_id)
        if len(indices) == count:
            if minimum is not None:
                return zip(faces[indices], points[indices], strict=True)
            if separation > widest:
                widest, choice = separation, indices
        best = max(best, len(indices))
    if choice is not None:
        return zip(faces[choice], points[choice], strict=True)
    raise ValueError(f"scatter spacing cannot fit the requested count. Placed {best} of {count} samples. "
                     'Use spacing="auto" for free distribution on the eligible surface or reduce count.')


def scatter(value, reference):
    """Seeded area sampling on real prototype triangles, biased to an optional normal."""
    fields = {"on", "count", "seed", "normal", "tilt", "spin", "scale", "spacing"}
    if not isinstance(value, dict) or set(value) - fields or not reference:
        raise ValueError("scatter needs an earlier surface source, count and optional seed")
    count = sm._int(value.get("count"), 1, sm.MANY, "scatter count")
    seed = sm._int(value.get("seed", 0), 0, 2**31 - 1, "seed")
    tilt = sm._number(value.get("tilt", 0), 0, 180, "tilt")
    spin = sm._number(value.get("spin", 180), 0, 180, "spin")
    spread = sm._number(value.get("scale", 0), 0, 99, "scale") * 0.01  # at 100 a copy can have no size at all
    auto = value.get("spacing") == "auto"
    spacing = 0. if auto else sm._number(value.get("spacing", 0), 0, 100, "spacing") * 0.01
    normal = sm._vec(value.get("normal", [0, 1, 0]), 3, "normal")
    rng = np.random.default_rng(seed)
    q = np.vstack([s.points[s.faces] for s in reference])
    triangles = q[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    vector = np.cross(b - a, c - a)
    area = np.linalg.norm(vector, axis=1)
    direction = vector / np.maximum(area[:, None], 1.0e-22)
    if np.linalg.norm(normal) > 1.0e-7:
        area *= np.maximum(0.0, direction @ (normal / np.linalg.norm(normal)) - 0.4)
    if area.sum() <= 1.0e-14:
        raise ValueError("no surface faces the requested scatter direction")
    minimum = spacing * np.ptp(triangles.reshape(-1, 3), axis=0).max()

    def place(i, p):
        y = direction[i]
        z = np.array([0.0, 0.0, 1.0])
        x = np.cross(y, z)
        if np.linalg.norm(x) < 1.0e-5:
            x = np.cross(y, [1.0, 0.0, 0.0])
        x /= np.linalg.norm(x)
        basis = np.stack([x, y, np.cross(x, y)])
        rot = sm._rot(1, rng.uniform(-spin, spin)) @ sm._rot(2, rng.uniform(-tilt, tilt))
        return rot.T @ basis, p, float(rng.uniform(1.0 - spread, 1.0 + spread))

    if auto:
        # The support can be very long while its eligible face is tiny.
        # Maximise separation on that surface, independent of the span.
        for i, p in _spread_samples(rng, area, (a, b, c), count, None):
            yield place(i, p)
        return

    # Preserve the exact RNG stream for every previously successful recipe.
    # Buffer before yielding so a failed pack cannot leak extra copies.
    indices = rng.choice(len(area), size=count * 24, p=area / area.sum())
    chosen, positions = [], np.empty((count, 3))
    for i in indices:
        v = rng.random(2)
        if v.sum() > 1.0:
            v = 1.0 - v
        p = a[i] + v[0] * (b[i] - a[i]) + v[1] * (c[i] - a[i])
        if minimum and chosen and np.linalg.norm(positions[:len(chosen)] - p, axis=1).min() < minimum:
            continue
        positions[len(chosen)] = p
        chosen.append(place(i, p))
        if len(chosen) == count:
            yield from chosen
            return
    for i, p in _spread_samples(rng, area, (a, b, c), count, minimum):
        yield place(i, p)


def distribution(opt, size, reference):
    if "curve" in opt and "scatter" in opt:
        raise ValueError("choose curve or scatter")
    if "curve" in opt:
        yield from curve_array(opt["curve"], size)
    elif "scatter" in opt:
        yield from scatter(opt["scatter"], reference)
    else:
        yield np.eye(3), np.zeros(3), 1.0


def _collapse_cut_vertex(verts, triangles, names, a, b, tolerance, *, min_area2=None):
    """Return the maximum change to an incident plane and the reconnected boundary."""
    incident = np.flatnonzero(np.any(triangles == a, axis=1))
    if not len(incident):
        return None
    patch = triangles[incident]
    both = (patch == b).any(1)
    if both.sum() != 2:
        return None
    # Edge contraction on a manifold needs exactly the two opposite
    # vertices in its link. Avoid pinching a nearby opening across the edge.
    adjacent = triangles[(triangles == b).any(1)]
    common = set(patch.ravel()) & set(adjacent.ravel())
    if len(common) != 4 or common != set(patch[both].ravel()):
        return None
    xyz = verts[patch]
    normal = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    length = np.linalg.norm(normal, axis=1)
    if not length.min() > 0:
        return None
    normal /= length[:, None]
    distance = np.max(np.abs(normal @ (verts[b] - verts[a])))
    if distance > tolerance:
        return None
    # A painted seam within a plane must not slide. Only different planes
    # can have different finishes through the removable vertex.
    finish = names[incident]
    if len(np.unique(finish)) > 1:
        if len(incident) > 128:
            return None
        differing = finish[:, None] != finish[None, :]
        if np.any((np.abs(normal @ normal.T) > 1 - 1.0e-9) & differing):
            return None
    repl = patch[~both].copy()
    repl[repl == a] = b
    xyz = verts[repl]
    changed = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    floor = tolerance**2 if min_area2 is None else min_area2
    if not np.all(np.einsum("ij,ij->i", changed, normal[~both]) > floor):
        return None
    live = np.ones(len(triangles), bool)
    live[incident[both]] = False
    out = triangles.copy()
    out[incident[~both]] = repl
    return distance, out[live], names[live]


def _straight_cuts(verts, triangles, names, weld, *, originals=None, diagonal=False):
    """Remove slivers created where a cutter crosses a coplanar triangulation.

    Edge midpoints added by quadrangulation halve clearances. A rigid
    placement can change the grid phase and increase its span by sqrt(3).
    The initial pass only contracts points on the same support planes.
    After exact retessellation, an edge's two half-edges may be shorter
    than the weld-cell diagonal. In addition, the two midpoints opposite
    that edge are half an edge apart and may weld into a duplicate face.
    Version 20 measured two cell widths along a single axis. Version 21
    uses the diagonal for arbitrary orientations. Only in this second pass,
    allow collapsing a new intersection on a single finish. Preserve the
    source vertices, extreme planes and the positions of surviving points.
    """
    edges = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=2).reshape(-1, 2)
    delta = verts[edges[:, 1]] - verts[edges[:, 0]]
    length2 = np.einsum("ij,ij->i", delta, delta)
    limit = (6.2 if originals is None else 2) * weld
    if originals is not None and diagonal:
        limit *= math.sqrt(3)
    short = np.flatnonzero((edges[:, 0] < edges[:, 1]) & (length2 < limit**2))
    if not len(short):
        return verts, triangles, names
    tolerance = max(float(np.ptp(verts, axis=0).max()) * 1.0e-11, 1.0e-13)
    # Bound work on pathological inputs. The normal topology audit remains
    # mandatory regardless of how many edges can be contracted here.
    chosen = edges[short[np.argsort(length2[short], kind="stable")[:min(128, 2_000_000 // len(triangles))]]]
    generated = None
    if originals is not None:
        low, high = verts.min(axis=0), verts.max(axis=0)
        generated = {tuple(v) for v in verts[np.unique(chosen)] if np.all((low < v) & (v < high))}
        for points in originals:
            if not generated:
                return verts, triangles, names
            generated.difference_update(map(tuple, points))
    for a, b in chosen:
        if generated is None:
            for source, target in ((a, b), (b, a)):
                reduced = _collapse_cut_vertex(verts, triangles, names, source, target, tolerance)
                if reduced is not None:
                    _, triangles, names = reduced
                    break
            continue
        ring = ((triangles == a) | (triangles == b)).any(axis=1)
        if len(np.unique(names[ring])) != 1:
            continue
        # Each incident triangle is split into six. Keep all signed areas
        # above the export floor and never move the same corner twice.
        best = None
        for source, target in ((a, b), (b, a)):
            if tuple(verts[source]) not in generated:
                continue
            trial = _collapse_cut_vertex(verts, triangles, names, source, target, limit, min_area2=12 * weld**2)
            if trial is not None and (best is None or trial[0] < best[0]):
                best = trial
        if best is not None:
            _, triangles, names = best
            generated.discard(tuple(verts[a]))
            generated.discard(tuple(verts[b]))
    used, ids = np.unique(triangles, return_inverse=True)
    return verts[used], ids.reshape(-1, 3), names


def _retessellate_cuts(verts, triangles, names, weld):
    """Flip a cut's internal diagonal only inside a planar patch of one finish.

    A triangle is split into six equal areas on export. A thin ear on a
    plane can therefore disappear even when all its edges have ample
    clearance. At a short edge an adjacent ear can also flatten when a
    redundant vertex is contracted. Change the diagonal in that ear,
    then retry the exact contraction without displacing any vertex.
    """
    xyz = verts[triangles]
    edges = xyz - np.roll(xyz, -1, axis=1)
    normals = np.cross(edges[:, 0], edges[:, 1])
    area2 = np.linalg.norm(normals, axis=1)
    lengths = np.linalg.norm(edges, axis=2)
    del xyz, edges
    # The export audit's area floor is weld². Half an edge must span
    # more than the diagonal of a weld cell to survive any grid phase.
    diagonal = math.sqrt(3) * weld
    small = area2 <= 12 * weld**2
    short = lengths <= 2 * diagonal
    if not (small.any() or short.any()):
        return verts, triangles, names
    near = np.zeros(len(verts), dtype=bool)
    near[triangles[short | np.roll(short, 1, axis=1)]] = True
    fragile = near[triangles].any(axis=1) & ~short.any(axis=1) & (area2 <= lengths.max(axis=1) * diagonal)
    candidates = np.flatnonzero(small | fragile)
    if not len(candidates):
        return verts, triangles, names

    # Look up oriented neighbours once. Try at most one diagonal per
    # candidate, and never edit either face twice in the same pass.
    n = len(verts)
    keys = (triangles.astype(np.int64) * n + np.roll(triangles, -1, axis=1)).ravel()
    order = np.argsort(keys)
    keys = keys[order]
    def edge(a, b):
        key = a * n + b
        pos = np.searchsorted(keys, key)
        return int(order[pos]) if pos < len(keys) and keys[pos] == key else None

    tolerance = max(float(np.ptp(verts, axis=0).max()) * 1.0e-11, 1.0e-13)
    touched = np.zeros(len(triangles), dtype=bool)
    added = set()
    result = triangles.copy()
    for i in candidates:
        if touched[i]:
            continue
        a, b, c = map(int, np.roll(triangles[i], -lengths[i].argmax()))
        other = edge(b, a)
        if other is None:
            continue
        j, k = divmod(other, 3)
        if touched[j] or names[i] != names[j] or min(area2[i], area2[j]) <= 0:
            continue
        d = int(triangles[j, (k + 2) % 3])
        new = min(c, d), max(c, d)
        if c == d or new in added or edge(*new) is not None:
            continue
        # Test both supporting planes. A large face alone cannot
        # distinguish a very thin crease from a planar boundary.
        first, second = normals[i] / area2[i], normals[j] / area2[j]
        if (first @ second <= 0 or abs(first @ (verts[d] - verts[a])) > tolerance
                or abs(second @ (verts[c] - verts[a])) > tolerance):
            continue
        pair = np.array([[c, a, d], [c, d, b]])
        x, y, z = verts[pair].transpose(1, 0, 2)
        # Both signed areas must improve on the smaller triangle. This
        # also rejects concavities where the new diagonal leaves the patch.
        if np.all(np.cross(y - x, z - x) @ first > min(area2[i], area2[j])):
            result[[i, j]] = pair
            touched[[i, j]] = True
            added.add(new)
    if added and short.any():
        return _straight_cuts(verts, result, names, weld)
    return verts, result, names


def _quad_mesh(result, sources, rim, *, weld=None, retessellate=False, originals=None, diagonal=False):
    """Recover closed quad connectivity from the exact CSG boundary.

    Insert one shared midpoint per edge. Each triangular face contributes
    three quads in its plane. Material provenance survives the boolean.
    """
    mesh = result.to_mesh64()
    verts = np.asarray(mesh.vert_properties, dtype=float)[:, :3]
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)
    runs = np.asarray(mesh.run_index, dtype=np.int64) // 3
    ids = np.asarray(mesh.face_id, dtype=np.int64)
    names = np.full(len(tris), rim, dtype="U47")
    for i, source in enumerate(mesh.run_original_id):
        if source in sources:
            selection = slice(runs[i], runs[i + 1])
            names[selection] = np.array(sources[source])[ids[selection]]
    if weld is not None:
        verts, tris, names = _straight_cuts(verts, tris, names, weld)
        if retessellate:
            verts, tris, names = _retessellate_cuts(verts, tris, names, weld)
        if originals is not None:
            verts, tris, names = _straight_cuts(verts, tris, names, weld, originals=originals, diagonal=diagonal)
    return _triangle_quads(verts, tris, names)


def _triangle_quads(verts, tris, names):
    """Split a closed oriented boundary into quads without duplicating edge vertices."""
    if not len(tris):
        raise ValueError("cut leaves no geometry")
    # Make serialization independent of the process-wide manifold ID counter.
    order = np.lexsort(verts.T)
    verts = verts[order]
    tris = np.argsort(order)[tris]
    first = tris.argmin(1)
    tris = np.take_along_axis(tris, (first[:, None] + np.arange(3)) % 3, axis=1)
    order = np.lexsort(tris.T)
    tris = tris[order]
    names = names[order]
    edges = np.stack([tris, np.roll(tris, -1, 1)], axis=2)
    undirected, back, count = np.unique(
        np.sort(edges, axis=2).reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    if np.any(count != 2):
        raise ValueError("cut produced a non-manifold edge")
    oriented = edges.reshape(-1, 2)
    if np.any(np.bincount(back.ravel(), np.sign(oriented[:, 0] - oriented[:, 1]))):
        raise ValueError("inconsistent boundary winding")
    centres = verts[tris].mean(1)
    mid = back.reshape(-1, 3) + len(verts)
    centre = np.broadcast_to(np.arange(len(tris))[:, None] + len(verts) + len(undirected), tris.shape)
    points = np.vstack([verts, verts[undirected].mean(1), centres])
    faces = np.stack([tris, mid, centre, np.roll(mid, 1, axis=1)], axis=2).reshape(-1, 4)
    # Planar triplanar basis, shared within each source facet.
    a, b, c = verts[tris].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-15)
    major = np.argmax(np.abs(normal), axis=1)
    u = np.cross(np.eye(3)[(major + 1) % 3], normal)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1.0e-15)
    basis = np.stack([u, np.cross(normal, u)], axis=1)
    charts = np.einsum("nfkj,nij->nfki", points[faces].reshape(-1, 3, 4, 3), basis)
    return points, faces, tuple(np.repeat(names, 3).tolist()), charts.reshape(-1, 4, 2)


def _cut_margin(body, weld):
    """Normalised clearance of a plane cut after converting triangles to quads.

    The six exported triangles in each parent triangle have equal areas.
    Their shortest edge is either a half-edge or a centroid to midpoint
    segment. A diagonal across a weld grid cell is sqrt(3) times its step.
    """
    if body.is_empty() or body.num_tri() > const("model3d.faces") // 3:
        return 0.0
    mesh = body.to_mesh64()
    triangles = np.asarray(mesh.vert_properties)[:, :3][np.asarray(mesh.tri_verts)]
    edges = np.roll(triangles, -1, 1) - triangles
    medians = triangles - triangles.mean(1, keepdims=True)
    shortest = min(np.linalg.norm(edges, axis=2).min(), np.linalg.norm(medians, axis=2).min()) * 0.5
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1).min() / 12.0
    return min(float(shortest) / (1.8 * weld), float(area) / (1.2 * weld * weld))


def _safe_fracture(body, normal, offset, depth, weld):
    """Nudge only the generated fracture plane, never a user-specified cutter."""
    original = body.trim_by_plane(normal, offset)
    margin = _cut_margin(original, weld)
    if margin >= 1 or original.is_empty():
        return original
    # Avoid a near-coincident cut through an existing vertex. Bound the
    # perturbation by both the weld tolerance and the designed chip depth.
    scale = min(2.0 * weld, depth * 0.01)
    if scale <= 0:
        return original
    volume = original.volume()
    best = original
    for step in (1, -1, 2, -2, 4, -4):
        trial = body.trim_by_plane(normal, offset + step * scale)
        if trial.is_empty() or abs(trial.volume() - volume) > volume * 0.001:
            continue
        value = _cut_margin(trial, weld)
        if value > margin:
            best, margin = trial, value
            if margin >= 1:
                break
    return best


def sculpt(geometry, opt, finish, centre, size, level, high, *, construction_version=2):
    """Subtract bounded primitive solids and optionally cut irregular fracture planes."""
    import manifold3d as m
    from .workflow import procs

    cutters = opt.get("difference", [])
    if not isinstance(cutters, list) or ("difference" in opt and not cutters):
        raise ValueError("difference needs one or more intersecting cutter solids")
    inputs = [geometry]
    origins = [""]
    count = len(geometry[1])
    # Before revision 15 a cutter was always built by the original revision 2 generator.
    # Keep that tessellation for reproducible older masters; new cuts share the parent's capabilities.
    cutter_version = construction_version if construction_version >= 15 else 2
    for index, cutter in enumerate(cutters):
        procs.check_stop()
        if not isinstance(cutter, list) or len(cutter) < (2 if cutter_version >= 15 else 8):
            raise ValueError(f"difference[{index}]: cutters use ordinary solid rows in member coordinates")
        params = cutter[-1] if isinstance(cutter[-1], dict) else {}
        if set(params) & (CUTTING | {"scatter", "weldGroup"}):
            raise ValueError(f"difference[{index}]: a cutter cannot include other cuts, surface scatter or weld groups")
        if cutter_version < 15 and set(params) & {"curve", "array", "mirror", "radial"}:
            raise ValueError(f"difference[{index}]: cutter copies require construction version 15 or later")
        try:
            for copy, solid in enumerate(sm._expand(cutter, size, 0, level, high, construction_version=cutter_version)):
                procs.check_stop()
                count += len(solid.faces)
                if cutter_version >= 15:
                    sm.room(count, "host and cutting meshes together")
                inputs.append((solid.points, solid.faces, solid.finishes))
                origins.append(f"difference[{index}] copy {copy}: ")
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f"difference[{index}]: {exc}") from exc
    solids = []
    sources = {}
    counter = m.Manifold.reserve_ids(len(inputs))
    for i, (points, faces, names) in enumerate(inputs):
        procs.check_stop()
        tri = np.ascontiguousarray(faces[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3), dtype=np.uint64)
        oid = counter + i
        mesh = m.Mesh64(
            np.ascontiguousarray(points - centre, dtype=np.float64),
            tri,
            run_index=np.array([0, len(tri) * 3], np.uint64),
            run_original_id=np.array([oid], np.uint32),
            face_id=np.arange(len(tri), dtype=np.uint64) // 2,
        )
        obj = m.Manifold(mesh)
        if obj.status() != m.Error.NoError or obj.volume() <= 0:
            raise ValueError(origins[i] + "cut requires a closed positive volume")
        solids.append(obj)
        sources[oid] = names
    body = solids[0]
    if cutters:
        initial = body.volume()
        procs.check_stop()
        body = m.Manifold.batch_boolean(solids, m.OpType.Subtract)
        procs.check_stop()
        if body.volume() >= initial * (1.0 - 1.0e-9):
            raise ValueError("cutter misses the solid")
    if "fracture" in opt:
        raw = opt["fracture"]
        if not isinstance(raw, list) or len(raw) != 3:
            raise ValueError("fracture is [plane count, depth percent, seed]")
        count = sm._int(raw[0], 1, sm.MANY, "fracture planes")
        depth = sm._number(raw[1], 0.01, 99, "fracture depth") * 0.01  # at 100 a plane can take the whole solid
        rng = np.random.default_rng(sm._int(raw[2], 0, 2**31 - 1, "seed"))
        extents = np.maximum(np.ptp(geometry[0], axis=0), 1.0e-9)
        for _ in range(count):
            n = rng.normal(size=3) / extents
            n /= np.linalg.norm(n)
            projection = (geometry[0] - centre) @ n
            offset = float(projection.min() + np.ptp(projection) * depth * rng.uniform(0.45, 1.0))
            if construction_version >= 4:
                body = _safe_fracture(
                    body, n, offset, offset - float(projection.min()), max(max(size) * 1.0e-5, 1.0e-6)
                )
            else:
                body = body.trim_by_plane(n, offset)
    if (
        body.status() != m.Error.NoError
        or body.is_empty()
        or body.volume() < solids[0].volume() * 1.0e-6
    ):
        raise ValueError("cut removes the body")
    if body.num_tri() > const("model3d.faces") // 3:
        raise ValueError(f"the cut solid has more than {const('model3d.faces')} faces, the safety limit. Use fewer or simpler cutters")
    weld = max(max(size) * 1.0e-5, 1.0e-6) if construction_version >= 5 and cutters else None
    points, faces, names, charts = _quad_mesh(
        body, sources, opt.get("rim", finish), weld=weld, retessellate=construction_version >= 18,
        originals=(points - centre for points, _, _ in inputs) if construction_version >= 20 else None,
        diagonal=construction_version >= 21,
    )
    return points + centre, faces, names, charts


def _weld_shells(entries, group):
    """One explicit weld group. Match complete opposite quads only, in final glTF positions."""
    from dataclasses import replace
    from .solid_surfaces import _pairs, _smooth_fans

    if len({s.smooth for _, s in entries}) != 1:
        raise ValueError(f"weldGroup {group} requires the same smooth setting on all members")
    raw = np.vstack([s.points[s.faces] for _, s in entries])
    # Mirrored end sections can carry opposite signs on a mathematical zero after trig and frame transforms.
    # Canonicalise only float64 arithmetic noise at zero, never snap a glTF-scale gap or quantise the mesh.
    raw[np.abs(raw) <= np.finfo(float).eps * np.abs(raw).max()] = 0.
    points, indices = np.unique(raw.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 4)
    owners = np.repeat(np.arange(len(entries)), [len(s.faces) for _, s in entries])
    _, ids, count = np.unique(np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True)
    if np.any(count > 2):
        raise ValueError(f"weldGroup {group} has more than two coincident faces")
    ids = ids.ravel()
    remove = count[ids] == 2
    if np.unique(owners[remove]).size != len(entries):
        raise ValueError(f"weldGroup {group}: every shell needs an exact pair of opposite shared faces")
    paired = np.flatnonzero(remove)[np.argsort(ids[remove])].reshape(-1, 2)
    first, second = paired.T
    ordered = np.take_along_axis(faces, (faces.argmin(1)[:, None] + np.arange(4)) % 4, axis=1)
    if np.any(owners[first] == owners[second]) or not np.array_equal(ordered[first], ordered[second][:, [0, 3, 2, 1]]):
        raise ValueError(f"weldGroup {group} needs opposite faces on distinct shells")
    keep = ~remove
    if np.unique(owners[keep]).size != len(entries):
        raise ValueError(f"weldGroup {group} would consume a complete shell")
    used, index = np.unique(faces[keep], return_inverse=True)
    points, faces = points[used], index.reshape(-1, 4)
    # A closed, orientable boundary needs two opposite half-edges per edge and one fan per vertex.
    left, _ = _pairs(faces, len(points))
    if len(left) * 2 != faces.size:
        raise ValueError(f"weldGroup {group} would leave a boundary or non-manifold edge")
    fans = _smooth_fans(faces, np.zeros((len(faces), 3)), len(points), crease=-1)
    if len(np.unique(fans)) != len(points):
        raise ValueError(f"weldGroup {group} would leave disjoint fans at a vertex")
    finishes = tuple(name for _, shell in entries for name in shell.finishes)
    charts = np.concatenate([s.charts for _, s in entries])[keep]
    sources = tuple(sorted({s.source for _, s in entries}))
    slot, target = entries[0]
    return replace(target, faces=faces, points=points, finishes=tuple(finishes[i] for i in np.flatnonzero(keep)),
                   charts=charts, bands=(), joined=sources, tile_index=slot, source=min(sources),
                   detail=min(s.detail for _, s in entries), sides=min(s.sides for _, s in entries))


def weld_groups(operations, shells):
    """No spatial search between unbound operations. A missing member invalidates its explicit weld."""
    from dataclasses import replace

    linked = {i: row[-1]["weldGroup"] for i, row in enumerate(operations)
              if isinstance(row[-1], dict) and "weldGroup" in row[-1]}
    if not linked:
        return shells
    entries = {}
    chosen = set()
    for index, shell in enumerate(shells):
        if shell.source in linked:
            entries.setdefault(linked[shell.source], []).append((index, shell))
            chosen.add(shell.source)
    if chosen != set(linked):
        raise ValueError(f"weldGroup refers to missing solids {sorted(linked.keys() - chosen)}")
    joined = {rows[0][0]: _weld_shells(rows, group) for group, rows in entries.items()}
    return [joined[index] if index in joined else replace(shell, tile_index=index)
            for index, shell in enumerate(shells) if shell.source not in linked or index in joined]


def _junctions(members, rods, shells):
    """Join an equal-radius tube graph with open collars and a closed outer skin.

    Trim each incident rod far enough that no neighbouring section can
    cross its end plane. Every rim is shared with the convex node surface.
    External end caps survive. Internal partitions do not.
    """
    from collections import defaultdict

    from scipy.spatial import ConvexHull

    incident = defaultdict(list)
    for i in members:
        (a, b), radius = rods[i]
        for key, peer in ((a, b), (b, a)):
            v = np.subtract(peer[1], key[1])
            incident[key].append((i, v / np.linalg.norm(v)))
    cut = {}
    for key, neighbours in incident.items():
        if len(neighbours) == 1:
            cut[key] = 0.0
            continue
        axes = np.array([v for _, v in neighbours])
        pair = axes @ axes.T
        np.fill_diagonal(pair, -1.0)
        dot = np.clip(pair.max(), -1.0, 1.0)
        if dot > 0.999:
            return None
        cut[key] = radius * max(0.4, 1.05 * math.sqrt((1.0 + dot) / (1.0 - dot)))

    points = []
    rings = defaultdict(list)
    tris = []
    labels = []
    for i in members:
        (a, b), _ = rods[i]
        shell = shells[i]
        n = shell.sides
        direction = np.subtract(b[1], a[1])
        length = np.linalg.norm(direction)
        if length < cut[a] + cut[b] + radius * 0.25:
            return None
        first = len(points)
        direction /= length
        for side, (key, sign) in enumerate(((a, 1.0), (b, -1.0))):
            ring = shell.points[side * n : (side + 1) * n] + sign * direction * cut[key]
            rings[key].append((np.arange(n) + len(points), shell.finishes[0]))
            points.extend(ring)
        # Use the actual wall winding (including reflected operations).
        wall = shell.faces[:n]
        if np.any(wall >= 2 * n):
            return None
        tris.extend((wall[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3) + first).tolist())
        labels.extend([shell.finishes[0]] * (2 * n))
    for key, group in rings.items():
        if len(group) == 1:
            ring, finish = group[0]
            _, d = incident[key][0]
            centre = len(points)
            points.append(np.array(key[1]))
            for a, b in zip(ring, np.roll(ring, -1), strict=True):
                normal = np.cross(points[a] - points[centre], points[b] - points[centre])
                tris.append([centre, a, b] if normal @ d < 0 else [centre, b, a])
                labels.append(finish)
            continue
        ids = np.concatenate([g[0] for g in group])
        mark = np.repeat(np.arange(len(group)), [len(g[0]) for g in group])
        xyz = (np.asarray([points[k] for k in ids]) - key[1]) / radius
        # At a fork whose arms all point to one side, preserve the node
        # instead of shortcutting its apex between the trimmed sections.
        inner = np.array(list(np.ndindex(3, 3, 3)), float) - 1.0
        inner = inner[np.linalg.norm(inner, axis=1) > 0]
        inner *= min(0.94, cut[key] / radius * 0.92) / np.linalg.norm(inner, axis=1, keepdims=True)
        surface = ConvexHull(np.vstack([xyz, inner]))
        indices = ids.tolist() + [-1] * len(inner)
        for j in surface.vertices:
            if j >= len(ids):
                indices[j] = len(points)
                points.append(surface.points[j] * radius + key[1])
        for face, eq in zip(surface.simplices, surface.equations, strict=True):
            tag = mark[face[face < len(ids)]]
            if len(tag) == 3 and len(set(tag)) == 1:
                continue
            a, b, c = [indices[k] for k in face]
            normal = np.cross(points[b] - points[a], points[c] - points[a])
            tris.append([a, b, c] if normal @ eq[:3] > 0 else [a, c, b])
            labels.append(group[np.argmax(np.bincount(tag)) if len(tag) else 0][1])
    points, faces, names, charts = _triangle_quads(np.array(points), np.array(tris), np.array(labels))
    sm._validate(points[faces])
    return sm.Shell(
        points,
        faces,
        names,
        charts,
        all(shells[i].smooth for i in members),
        max(shells[i].sides for i in members),
        min(shells[i].detail for i in members),
        min(shells[i].source for i in members),
    )


def sweep_junctions(ends, rods, shells, operations):
    """Join matching round posts to the bends of circular sweeps.

    Keep an unbranched sweep's original mitres and developed UVs. For a
    branch, recover the perpendicular sections of each straight span in
    placed coordinates, including mirrors. Publish only a complete outer
    skin. A rejected network leaves every original sweep intact.
    """
    from collections import defaultdict
    from dataclasses import replace

    segments = list(shells)
    paths = dict(rods)
    links = defaultdict(list, {key: list(ids) for key, ids in ends.items()})
    owner = {}
    for i, shell in enumerate(shells):
        row = operations[shell.source]
        if (
            row[0] != "sweep"
            or not isinstance(row[-1], dict)
            or "weldGroup" in row[-1]
            or "bendRadius" in row[-1]
            or "sections" in row[-1]
            or "n" not in row[-1]
            or row[3] != row[4]
            or len(set(shell.finishes)) != 1
        ):
            continue
        count, n = len(row[2]), shell.sides
        if len(shell.points) < count * n:
            continue
        rings = shell.points[: count * n].reshape(count, n, 3)
        centres = rings.mean(axis=1)
        radius = np.linalg.norm(rings[0, 0] - centres[0])
        key = (None, round(float(radius), 8))
        keys = [(key, tuple(c.round(8))) for c in centres]
        if len(set(keys)) != count:
            continue
        for j, axis in enumerate(np.diff(centres, axis=0)):
            axis /= np.linalg.norm(axis)
            pair = rings[j : j + 2]
            along = (pair - centres[j : j + 2, None]) @ axis
            section = pair - along[:, :, None] * axis
            index = len(segments)
            segments.append(replace(shell, points=section.reshape(2 * n, 3), faces=shell.faces[:n]))
            owner[index] = i
            paths[index] = (keys[j : j + 2], radius)
            links[keys[j]].append(index)
            links[keys[j + 1]].append(index)
    if not owner:
        return
    for members, result in networks(links, paths, segments, require=owner):
        yield {owner.get(i, i) for i in members}, result


def networks(ends, rods, shells, *, require=None):
    """Yield only safe, complete branched components. A failed join leaves the inputs intact."""
    from scipy.spatial import QhullError

    scanned = set()
    for adj in ends.values():
        if len(adj) < 3 or adj[0] in scanned:
            continue
        connected = set(adj)
        stack = list(adj)
        while stack:
            for key in rods[stack.pop()][0]:
                fresh = set(ends[key]) - connected
                connected.update(fresh)
                stack.extend(sorted(fresh))
        scanned.update(connected)
        if require is not None and connected.isdisjoint(require):
            continue
        if len(connected) > 48 or sum(shells[i].sides for i in connected) > 768:
            continue
        try:
            result = _junctions(sorted(connected), rods, shells)
        except (ValueError, QhullError, ArithmeticError):
            continue
        if result is not None:
            yield connected, result
