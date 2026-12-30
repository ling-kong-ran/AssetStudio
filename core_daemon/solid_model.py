"""Parametric construction for rigid game props.

The design is data, never Python. Dimensions and centres are percentages of
the local part envelope. Revolutions, chamfers and rotations happen in metres,
before the final fit to the contract. Each shell has real connected quad faces
and shared corner indices; material and UV splits happen only on export.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace

import numpy as np

from .const import const

CONSTRUCTION_VERSION = 22
KINDS = ("box", "cylinder", "tube", "loft", "rod", "prism", "sweep")
OPTIONS = {
    "axis",
    "bevel",
    "cut",
    "n",
    "rings",
    "sections",
    "interpolate",
    "endOutline",
    "outline",
    "hole",
    "rotate",
    "mirror",
    "array",
    "radial",
    "cap",
    "rim",
    "bands",
    "facets",
    "smooth",
    "detail",
    "bevelEnds",
    "corners",
    "inset",
    "bend",
    "twist",
    "taper",
    "difference",
    "fracture",
    "curve",
    "scatter",
    "bendRadius",
    "up",
    "weldGroup",
}


@dataclass(frozen=True)
class Shell:
    points: np.ndarray  # local Y-up metres
    faces: np.ndarray  # quad corner indices, right handed
    finishes: tuple[str, ...]  # material slot per quad
    charts: np.ndarray  # quad-local, metres, contiguous on caps and cylinders
    smooth: bool  # smooth cylindrical walls only
    sides: int  # ring vertex count
    detail: int  # 0 structural, 1 secondary, 2 trim, 3 micro detail
    source: int  # originating operation, remains stable across LODs
    bands: tuple[int, ...] = ()  # contiguous rows of the revolved profile
    joined: tuple[int, ...] = ()  # source operations sharing one cross-section
    frame: tuple = ()  # unfitted prototype bounds, shared by all its operations
    tile_index: int = -1  # original material phase for downstream levels
    facets: bool = False  # restore CSG triangles on distant levels only
    precise_tiles: bool = False  # preserve the pre-float32 UV winding of repeating maps
    interpolate_normals: bool = False  # transfer shading across exact midpoint / centroid subdivisions


def triangle_split(shell):
    """Direction of the adjacent corner for a complete, undeformed 3-quad split, or 0 otherwise.

    Both LOD reconstruction and normal interpolation require the same proof. A partial cap,
    an unrelated set of quads, or a subsequently deformed surface does not satisfy it.
    """
    if not len(shell.faces) or len(shell.faces) % 3:
        return 0
    groups = shell.faces.reshape(-1, 3, 4)
    if not np.all(groups[:, :, 2] == groups[:, :1, 2]):
        return 0
    step = next((d for d in (-1, 1) if np.array_equal(groups[:, :, 1], np.roll(groups[:, :, 3], d, axis=1))), 0)
    if not step:
        return 0
    names = np.asarray(shell.finishes).reshape(-1, 3)
    if not np.all(names == names[:, :1]):
        return 0
    points = shell.points[groups]
    scale = max(np.max(np.abs(points)), 1.0e-8)
    corners = points[:, :, 0]
    if np.max(abs(points[:, :, 2] - corners.mean(1, keepdims=True))) > scale * 4.0e-7:
        return 0
    if np.max(abs(2 * points[:, :, 1] - corners - np.roll(corners, step, axis=1))) > scale * 8.0e-7:
        return 0
    return step


# Coordinates are percent of a part and end as 32-bit floats. Beside a larger number the rest of the part would vanish in their rounding.
FAR = 1.0e6
MANY = 2**31 - 1  # what a count can be; `room` holds the solid to the faces there is memory for


def room(faces, what):
    """Refuse a solid that is too big before it is made. `faces`: what it has at least."""
    if faces > (limit := const("model3d.faces")):
        raise ValueError(f"{what} has {faces} faces and the safety limit is {limit}, because more may not fit in memory")


def _vec(value, n, name, limit=FAR):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != n
        or any(type(x) not in (int, float) or not -limit <= x <= limit for x in value)
    ):
        raise ValueError(f"{name} needs {n} finite numbers within ±{limit}")
    return np.asarray(value, dtype=float)


def _number(value, lo, hi, key):
    if type(value) not in (float, int) or not lo <= value <= hi:
        raise ValueError(f"{key} must be in [{lo}, {hi}]")
    return float(value)


def _int(value, lo, hi, key):
    v = _number(value, lo, hi, key)
    if v != int(v):
        raise ValueError(f"{key} must be an integer")
    return int(v)


def _axis(axis):
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z")
    return "xyz".index(axis)


def _rot(i, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    out = np.eye(3)
    j, k = (i + 1) % 3, (i + 2) % 3
    out[j, j], out[k, k], out[j, k], out[k, j] = c, c, -s, s
    return out


def _copy_count(opt):
    """How many copies the options ask for, before any of them is made. Mirrored ones that fall on another are dropped later."""
    total = 2 ** len(mirror) if isinstance(mirror := opt.get("mirror", ""), str) else 1
    if "array" in opt:
        total *= _int(float(_vec(opt["array"], 4, "array")[0]), 1, MANY, "array count")
    if "radial" in opt:
        if not isinstance(opt["radial"], list) or len(opt["radial"]) != 2:
            raise ValueError("radial needs an axis and count")
        total *= _int(opt["radial"][1], 1, MANY, "radial count")
    for key, count in (("curve", lambda raw: raw[0]), ("scatter", lambda raw: raw["count"])):
        if isinstance(raw := opt.get(key), (list, dict)) and raw:
            try:
                total *= _int(count(raw), 1, MANY, f"{key} count")
            except (KeyError, IndexError, TypeError):
                raise ValueError(f"{key} needs a count") from None
    return total


def _copies(opt, size):
    rotation = _vec(opt.get("rotate", [0, 0, 0]), 3, "rotate")
    transform = _rot(2, rotation[2]) @ _rot(1, rotation[1]) @ _rot(0, rotation[0])
    offsets = np.zeros((1, 3))
    if "array" in opt:
        count, *delta = _vec(opt["array"], 4, "array")
        offsets = np.arange(int(count))[:, None] * delta * size / 100
    mirror = opt.get("mirror", "")
    if not isinstance(mirror, str) or len(mirror) > 3 or len(set(mirror)) != len(mirror):
        raise ValueError("mirror must list unique axes")
    reflections = [np.eye(3)]
    for name in mirror:
        r = np.eye(3)
        r[_axis(name), _axis(name)] = -1
        reflections.extend([r @ t for t in reflections])
    turns = [np.eye(3)]
    if "radial" in opt:
        axis, count = opt["radial"]
        turns = [_rot(_axis(axis), i * 360 / count) for i in range(count)]
    for offset in offsets:
        for turn in turns:
            for reflect in reflections:
                yield transform, offset, reflect @ turn


def _rectangle(width, depth, cut):
    x, y = width / 2, depth / 2
    c = min(cut, min(x, y) * 0.96)
    if not c:
        return np.array([[-x, -y], [x, -y], [x, y], [-x, y]])
    return np.array(
        [[-x + c, -y], [x - c, -y], [x, -y + c], [x, y - c], [x - c, y], [-x + c, y], [-x, y - c], [-x, -y + c]]
    )


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _concave(p):
    edges = np.roll(p, -1, 0) - p
    return bool(np.any(_cross(edges, np.roll(edges, -1, 0)) < -1e-10 * np.max(np.abs(edges)) ** 2))


def _outline(raw, scale):
    # Every edge is tested against every other one for a crossing, so memory and time grow with the square.
    if not isinstance(raw, list) or not 3 <= len(raw) <= 2048:
        raise ValueError("outline needs 3 to 2048 vertices in perimeter order: each of its edges is tested against all others for a crossing")
    p = np.array([_vec(x, 2, "outline point") for x in raw])
    if np.array_equal(p[0], p[-1]):
        p = p[:-1]
    # Remove redundant subdivisions only when the two segments run forward.
    while len(p) >= 3:
        edge = np.roll(p, -1, 0) - p
        prev = np.roll(edge, 1, 0)
        flat = np.abs(_cross(prev, edge)) <= 1e-7
        if not flat.any():
            break
        if np.any((prev[flat] * edge[flat]).sum(1) <= 0):
            raise ValueError("overlapping or repeated outline edge")
        p = p[~flat]
    if len(p) < 3:
        raise ValueError("outline has no area")
    # Intersections include non-neighbouring endpoints that touch an edge.
    nxt = np.roll(p, -1, 0)
    side = _cross((nxt - p)[:, None], p[None] - p[:, None])
    straddle = side * np.roll(side, -1, 1) <= 1e-12
    lo, hi = np.minimum(p, nxt), np.maximum(p, nxt)
    overlap = np.all(hi[:, None] >= lo[None] - 1e-8, axis=-1)
    i, j = np.indices(side.shape)
    apart = (np.abs(i - j) > 1) & (np.abs(i - j) < len(p) - 1)
    if (apart & overlap & overlap.T & straddle & straddle.T).any():
        raise ValueError("self-intersecting outline")
    if _cross(p, nxt).sum() < 0:
        p = p[::-1]
    if len(p) % 2 and not _concave(p):
        p = np.stack([(p + np.roll(p, 1, 0)) / 2, p], axis=1).reshape(-1, 2)
    return p * scale / 100


def _triangulate(p):
    """Ear clipping for a simple CCW polygon. Prefer the largest safe ear."""
    if len(p) > 32:  # comparing all ears each time grows with the third power of the points: seconds from a few hundred on
        import manifold3d

        tri = manifold3d.triangulate([np.ascontiguousarray(p, dtype=np.float64)])
        a, b, c = p[tri].transpose(1, 0, 2)
        if len(tri) != len(p) - 2 or (_cross(b - a, c - a) <= 0).any():
            raise ValueError("outline cannot be triangulated without a fold")
        return [tuple(int(i) for i in row) for row in tri]
    ids = list(range(len(p)))
    result = []
    eps = 1e-10 * np.ptp(p, axis=0).prod()
    while len(ids) > 3:
        rows = np.column_stack([np.roll(ids, 1), ids, np.roll(ids, -1)])
        v = p[rows]
        a, b, c = v.transpose(1, 0, 2)
        area = _cross(b - a, c - a)
        tests = _cross((np.roll(v, -1, 1) - v)[:, :, None, :], p[ids][None, None, :, :] - v[:, :, None, :])
        inside = (tests >= -eps).all(axis=1)
        # Each candidate contains its three endpoints. A fourth point on an
        # edge is also disqualifying, or we would introduce a T junction.
        valid = (area > eps) & (inside.sum(1) == 3)
        if not valid.any():
            raise ValueError("outline cannot be triangulated without a fold")
        index = int(np.argmax(np.where(valid, area, 0)))
        result.append(tuple(rows[index]))
        ids.pop(index)
    return result + [tuple(ids)]


def _cap_quads(ring, ears, start, extra_start):
    # Every triangle has three quads. The boundary midpoints already belong
    # to the side walls. Reuse internal edge midpoints in both adjacent ears.
    count = len(ring) // 2
    mid = {tuple(sorted((i, (i + 1) % count))): start + 2 * i + 1 for i in range(count)}
    extra = []
    faces = []
    for tri in ears:
        centre = extra_start + len(extra)
        extra.append(ring[2 * np.asarray(tri)].mean(0))
        mids = []
        for i, a in enumerate(tri):
            b = tri[(i + 1) % 3]
            key = tuple(sorted((a, b)))
            if key not in mid:
                mid[key] = extra_start + len(extra)
                extra.append((ring[2 * a] + ring[2 * b]) * 0.5)
            mids.append(mid[key])
        for i, a in enumerate(tri):
            faces.append([start + 2 * a, mids[i], centre, mids[i - 1]])
    return np.asarray(faces), np.asarray(extra)


def _end_faces(n, start, centre):
    if n == 4:
        return [[start + j for j in range(n)]]
    # One quad per pair of half-edges. The diagonal lies through the centre;
    # this also handles the paired midpoints of odd-sided convex outlines.
    return [[centre, start + i, start + i + 1, start + (i + 2) % n] for i in range(0, n, 2)]


def _convex_cap(ring, start, centre):
    """Make every quad valid along *both* diagonals of an uneven convex rim.

    A polygon centroid can sit outside the polygon of alternate vertices.
    In that case the centre-to-rim fan folds when a cap is wound backwards.
    Try both alternate polygons, then pair triangles from a boundary vertex.
    No rim vertex moves and no diagonal can enter a neighbouring face.
    """
    n = len(ring)
    xy = ring[:, :2]
    pole = xy.mean(0)
    for parity in (0, 1):
        ids = np.arange(parity, n, 2)
        a = xy[ids] - pole
        if np.all(_cross(a, np.roll(a, -1, 0)) > 0):
            faces = np.column_stack([np.full(len(ids), centre), start + ids,
                                     start + (ids+1) % n, start + (ids+2) % n])
            return faces, True
    # All original edges are strictly convex here. Odd outlines already
    # have paired midpoints and their alternate polygon contains its mean.
    roots = np.arange(n)[:, None, None]
    sequence = np.arange(1, n-1, 2)[:, None] + np.arange(3)
    fans = (roots + np.column_stack([np.zeros(len(sequence), int), sequence])) % n
    polygons = xy[fans]
    edges = np.roll(polygons, -1, 2) - polygons
    turn = _cross(edges, np.roll(edges, -1, 2))
    strength = turn.min((1, 2))
    if strength.max() <= 0:
        raise ValueError("outline needs a non-degenerate cap")
    return start + fans[strength.argmax()], False


SMOOTH_SIDES = 12  # Last regular sample count before switching to broad facets.


def _side_count(n, simplify):
    if simplify:
        n = min(n, (max(SMOOTH_SIDES, 4 * int(n * 0.8 / 4)), 8, 6, 4)[simplify - 1])
    return n + n % 2


def _lathe_rings(kind, dims, opt, simplify, high_poly=False, construction_version=2, *, game_sampling=0):
    """Cross-section planes have local coordinates u,v and axial height h."""
    w, d, length = dims
    scale = np.array([w, d])
    curved = kind in ("cylinder", "rod", "tube") or (kind == "loft" and "n" in opt)
    n = _int(opt.get("n", 32 if high_poly else 16), 3, MANY, "n")
    room(n, "a section with so many sides")
    # On a low-sided prism each face defines a whole reflection plane.
    # Changing six sides into four rotates every normal, including the ones
    # that survive in the silhouette. A smooth lathe can still be resampled.
    broad = game_sampling and n <= 8 and not opt.get("smooth", False)
    n = _side_count(n, 0 if broad else simplify)
    t = 2 * math.pi * np.arange(n) / n
    unit = np.column_stack([np.cos(t), np.sin(t)]) / 2
    # At 50 percent two opposite edges meet, and nothing of the face between them is left.
    bevel = _number(opt.get("bevel", 0), 0, 49, "bevel") * min(dims) / 100
    if simplify >= 2:
        bevel = 0
    cut = _number(opt.get("cut", 0), 0, 49, "cut") * min(w, d) / 100
    # A large clipped corner defines the silhouette, even on a thin panel.
    # Removing it extrapolates texels outside the projection cage.
    if (simplify >= 4 and construction_version < 2) or (simplify >= 3 and cut < min(w, d) * 0.15):
        cut = 0
    if kind == "box" and bevel:
        cut = max(cut, bevel * 1.25)
    corners = None
    if "corners" in opt:
        if curved or kind == "prism" or "outline" in opt or "cut" in opt:
            raise ValueError("corners controls the four corners of a rectangular section")
        corners = _vec(opt["corners"], 4, "corners", 50) * min(w, d) / 100.0
        if corners.min() < 0:
            raise ValueError("corners must be non-negative")
    if kind == "prism" or ("outline" in opt and kind == "loft"):
        if curved:
            raise ValueError("choose a polygon outline or circular sections")
        outline = _outline(opt.get("outline"), scale)
    else:
        outline = None

    inset_directions = None
    max_inset = math.inf
    if construction_version >= 10 and curved and (kind == "tube" or "hole" in opt) and "rings" not in opt:
        # Both rims consume the same wall. Retain a positive land between
        # the tangent fillets even on a thin or elliptical tube.
        bore = _number(opt.get("hole", 66), 0.1, 99.9, "hole") / 100
        max_inset = 0.23 * min(w, d) * (1.0 - bore)
        bevel = min(bevel, max_inset)
    if construction_version >= 6 and outline is not None and (bevel or "bevelEnds" in opt):
        from .solid_ops import outline_offsets

        inset_directions, max_inset = outline_offsets(outline)
        bevel = min(bevel, max_inset)

    def cross(width, depth, amount=0.0):
        if outline is not None:
            if inset_directions is not None and amount:
                return outline + amount * inset_directions
            return outline * (np.array([width, depth]) / scale)
        if curved:
            return unit * [width, depth]
        if corners is not None:
            from .solid_ops import rounded_section

            return rounded_section(
                width,
                depth,
                np.maximum(0.22 * corners, corners - amount),
                4 if high_poly else (2 if simplify == 0 else 1),
                capsule=max(opt["corners"]) > 48,
            )
        return _rectangle(width, depth, max(cut * 0.3, cut - 0.58 * amount))

    def ring(points, h):
        return np.column_stack([points, np.full(len(points), h)])

    if "rings" in opt:
        if "bevelEnds" in opt:
            raise ValueError("control loft end sections with rings")
        data = opt["rings"]
        if not isinstance(data, list) or len(data) < 2:
            raise ValueError("rings must list 2 or more cross sections")
        if construction_version >= 10 and (
            "interpolate" in opt or "endOutline" in opt or any(isinstance(r, list) and len(r) == 6 for r in data)
        ):
            from .loft_sections import build

            return build(opt, scale, length, outline, cross, high_poly, simplify), curved, False
        result = []
        for row in data:
            if not isinstance(row, list) or len(row) not in (2, 3, 5):
                raise ValueError("ring is [height,width,depth?,du?,dv?]")
            values = _vec(row, len(row), "ring")
            h, width = values[:2]
            depth = width if len(values) == 2 else values[2]
            if min(width, depth) <= 0:
                raise ValueError("ring width and depth must be above 0: a section without area has no walls. A point is a small flat tip")
            offset = values[3:5] * scale / 100 if len(values) == 5 else 0
            plane = ring(cross(width * w / 100, depth * d / 100) + offset, h * length / 100)
            if result and plane[0, 2] <= result[-1][0, 2]:
                raise ValueError("ring heights must increase")
            result.append(plane)
        return result, curved, False
    if kind == "loft":
        raise ValueError("a loft needs rings")
    if "bevelEnds" in opt:
        from .solid_ops import fillets

        ends, steps = fillets(dims, opt, high_poly, simplify, cross, max_inset=max_inset)
        return ends, curved, steps
    outer = cross(w, d)
    half = length / 2
    if bevel:
        if high_poly:
            # Tangent quarter-circle edge fillets in physical units. Use the
            # actual scale of each end ring, so an oblong section keeps its
            # proportions instead of being rounded in normalised space.
            low = []
            high = []
            for angle in np.linspace(0.0, math.pi / 2, 4):
                inset = bevel * (1 - math.sin(angle))
                height = half - bevel * (1 - math.cos(angle))
                section = cross(w - 2 * inset, d - 2 * inset, inset)
                low.append(ring(section, -height))
                high.append(ring(section, height))
            return low + high[::-1], curved, 3
        inset = cross(w - 2 * bevel, d - 2 * bevel, bevel)
        return (
            [ring(inset, -half), ring(outer, -half + bevel), ring(outer, half - bevel), ring(inset, half)],
            curved,
            True,
        )
    return [ring(outer, -half), ring(outer, half)], curved, False


def _wall_finishes(opt, rings, source_heights, i, name):
    """Stable finish selection in the original, undeformed profile frame.

    A bend may insert several wall strips inside a single source interval.
    Assign each by height, not its index. Angular sectors stay attached to
    the material through bending, mirroring, and changes in ring sampling.
    """
    if "bands" in opt:
        mid = (rings[i][0, 2] + rings[i + 1][0, 2]) * 0.5
        slot = opt["bands"][int(np.searchsorted(source_heights[1:-1], mid))]
        if slot:
            return [slot] * len(rings[i])
    section = rings[i][:, :2] + rings[i + 1][:, :2]
    return _facet_finishes(opt, section, name)


def _facet_finishes(opt, section, name):
    """Select sectors by the outward normal of the undeformed contour."""
    if "facets" not in opt:
        return [name] * len(section)
    sectors = opt["facets"]
    dx, dy = (np.roll(section, -1, 0) - section).T
    angles = np.arctan2(-dx, dy)
    indices = np.floor(angles * (len(sectors) / (2 * math.pi)) + 0.50000001).astype(int)
    return [sectors[j % len(sectors)] or name for j in indices]


def _connect(rings, opt, finish, curved, bevelled, kind, source_heights=None, *, robust_caps=False, round_lips=False):
    n, count = len(rings[0]), len(rings)
    caps, rim = opt.get("cap", finish), opt.get("rim", finish)
    loop = kind == "tube" or "hole" in opt
    ears = None
    if (kind == "prism" or "outline" in opt) and _concave(rings[0][:, :2]):
        if loop:
            raise ValueError("holes require a convex outline")
        ears = _triangulate(rings[0][:, :2])
        rings = [np.stack([r, (r + np.roll(r, -1, 0)) * 0.5], axis=1).reshape(-1, 3) for r in rings]
        n *= 2
    relief = {}
    walls = count - 1
    if "inset" in opt:
        from .solid_ops import inset_bands

        if loop or ears:
            raise ValueError("inset needs a closed convex upper cap")
        for ring, material, flat in inset_bands(rings, opt, rim):
            relief[len(rings) - 1] = (material, flat)
            rings.append(ring)
        count = len(rings)
    a, b = bevelled if isinstance(bevelled, tuple) else (int(bevelled), int(bevelled))
    if loop:
        ratio = _number(opt.get("hole", 66), 0.1, 99.9, "hole") / 100
        section = rings[a][:, :2]
        for r in reversed(rings[:]):
            if round_lips and curved and bevelled:
                # Offset a straight bore outward at both mouths. Merely
                # shrinking the exterior profile produces an inward hook.
                inner = r.copy()
                inner[:, :2] = ratio * section + (section - r[:, :2])
                rings.append(inner)
            else:
                centre = r.mean(axis=0)
                rings.append(centre + (r - centre) * ratio)
    points = np.concatenate(rings)
    faces, names, charts = [], [], []
    walls_to_develop = []
    start = np.arange(n)
    end = np.roll(start, -1)
    for i in range(len(rings) if loop else count - 1):
        j = (i + 1) % len(rings)
        top = j == count or j == 0
        band = i if i < count else len(rings) - 2 - i
        fillet = band < a or band >= walls - b
        name = caps if top else rim if fillet else finish
        if i in relief:
            name, top = relief[i]
        # Ring offsets along the perimeter give continuous U on smooth walls.
        q = np.stack([start + i * n, end + i * n, end + j * n, start + j * n], axis=1)
        faces.append(q)
        if i < walls and not fillet and ("bands" in opt or "facets" in opt):
            names.extend(_wall_finishes(opt, rings, source_heights, i, name))
        else:
            names.extend([name] * n)
        # Continue each planar end chart over its adjacent tangent row.
        # The first real change of slope is a better place for the UV cut.
        lip = round_lips and curved and ((a >= 3 and band == 0) or (b >= 3 and band == walls - 1))
        if top or lip:
            charts.append(points[q, :2])
        else:
            e0 = rings[i][end] - rings[i]
            e1 = rings[j][end] - rings[j]
            # Symmetric development about the mid-edge of a conical frustum.
            across = (e0 + e1) * 0.5
            unit = across / np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-12)
            width = np.linalg.norm(across, axis=1)
            rel = points[q] - points[q[:, :1]]
            u = np.einsum("nki,ni->nk", rel, unit)
            v = np.linalg.norm(rel - u[..., None] * unit[:, None], axis=2)
            if curved:
                u += (np.cumsum(width) - width)[:, None]
                walls_to_develop.append(i)
            charts.append(np.stack([u, v], axis=2))

    if not loop:
        for idx, sign in [(0, -1), (count - 1, 1)]:
            if ears:
                q, extra = _cap_quads(rings[idx], ears, idx * n, len(points))
                points = np.vstack([points, extra])
            else:
                if robust_caps and n > 4 and (kind == "prism" or "outline" in opt):
                    q, pole = _convex_cap(rings[idx], idx * n, len(points))
                else:
                    q = np.asarray(_end_faces(n, idx * n, len(points)))
                    pole = n != 4
                if pole:
                    points = np.vstack([points, rings[idx].mean(axis=0)])
            faces.append(q[:, ::sign])
            charts.append(points[q[:, ::sign], :2])
            names.extend([caps] * len(q))
    return points, np.concatenate(faces), tuple(names), np.concatenate(charts), n, tuple(walls_to_develop)


def _frame(kind, raw, size, opt):
    if kind == "rod":
        start, end = raw[:3] * size / 100, raw[3:6] * size / 100
        diameter = _number(float(raw[6]), 1e-6, FAR, "diameter") * min(size) / 100
        length = np.linalg.norm(end - start)
        if length < 1e-7:
            raise ValueError("rod endpoints coincide")
        w = (end - start) / length
        u = np.cross(w, np.eye(3)[np.argmin(np.abs(w))])
        u /= np.linalg.norm(u)
        return (start + end) / 2, np.array([diameter, diameter, length]), np.stack([u, np.cross(w, u), w])
    centre, dims = raw[:3] * size / 100, raw[3:] * size / 100
    if np.min(dims) <= 0:
        raise ValueError("all dimensions must be positive")
    axis = _axis(opt.get("axis", "y"))
    order = [[1, 2, 0], [0, 2, 1], [0, 1, 2]][axis]
    return centre, dims[order], np.eye(3)[order]


def _expand(op, size, idx, simplify, high_poly=False, reference=None, construction_version=2, *, game_sampling=0):
    from . import solid_ops

    if not isinstance(op, list) or len(op) < 2 or op[0] not in KINDS:
        raise ValueError("unknown solid or missing dimensions")
    kind, finish = op[:2]
    args = op[2:]
    opt = args.pop() if args and isinstance(args[-1], dict) else {}
    unknown = set(opt) - OPTIONS
    if unknown:
        raise ValueError(f"unknown parameters: {sorted(unknown)}")
    if "weldGroup" in opt:
        if construction_version < 14 or type(opt["weldGroup"]) is not int or opt["weldGroup"] < 0:
            raise ValueError("weldGroup requires a non-negative integer and construction version 14 or later")
        # Applies across complete operations, including explicitly requested copies, after all fit transforms.
        opt = {k: v for k, v in opt.items() if k != "weldGroup"}
    if {"bendRadius", "up"}.intersection(opt) and (kind != "sweep" or construction_version < 12):
        raise ValueError("bendRadius and up require a sweep with construction version 12 or later")
    if "sections" in opt and (kind != "sweep" or construction_version < 13):
        raise ValueError("sections require a sweep with construction version 13 or later")
    if kind == "sweep" and "interpolate" in opt and "sections" not in opt:
        raise ValueError("sweep interpolation requires sections")
    if construction_version < 12 and isinstance(opt.get("inset"), list) and any(
        isinstance(step, list) and len(step) == 6 for step in opt["inset"]
    ):
        raise ValueError("offset insets require construction version 12 or later")
    if ("endOutline" in opt or ("interpolate" in opt and kind != "sweep")) and (
        construction_version < 10 or kind != "loft" or "rings" not in opt
    ):
        raise ValueError("section interpolation requires a loft with rings and construction version 10 or later")
    slots = [finish, opt.get("cap", finish), opt.get("rim", finish)]
    for key in ("bands", "facets"):
        if key not in opt:
            continue
        if kind == "sweep" and construction_version < 13:
            raise ValueError(f"sweep {key} requires construction version 13 or later")
        if kind == "rod" or not isinstance(opt[key], list):
            raise ValueError(f"{key} needs a list of finishes on a sectioned solid")
        if key == "bands":
            source = "sections" if kind == "sweep" else "rings"
            if not isinstance(opt.get(source), list) or len(opt[key]) != len(opt[source]) - 1:
                raise ValueError(f"bands needs one finish or null per gap between source {source}")
        if key == "facets" and len(opt[key]) not in (4, 8):
            raise ValueError("facets needs four or eight finish keys or nulls around the section")
        slots.extend(x for x in opt[key] if x is not None)
    for slot in slots:
        if not isinstance(slot, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,46}", slot):
            raise ValueError("each finish needs a short snake_case key")
    copies = _copy_count(opt)
    room(copies, "this solid with all its copies")
    detail = _int(opt.get("detail", 0), 0, 3, "detail")
    walls = ()
    if kind == "sweep":
        points, faces, charts, sides, names = solid_ops.sweep(
            args, size, opt, finish, high_poly, simplify, close_loops=construction_version >= 8
        )
        basis = np.eye(3)
        centre = (points.min(0) + points.max(0)) * 0.5
        points -= centre
        curved = "n" in opt
        bevelled = False
    else:
        raw = _vec(args, 7 if kind == "rod" else 6, kind)
        centre, dims, basis = _frame(kind, raw, size, opt)
        rings, curved, bevelled = _lathe_rings(
            kind, dims, opt, simplify, high_poly, construction_version, game_sampling=game_sampling
        )
        heights = np.array([r[0] * dims[2] / 100 for r in opt["rings"]]) if "bands" in opt else None
        if solid_ops.SHAPING.intersection(opt):
            rings = solid_ops.subdivide(rings, opt, high_poly, simplify, bevelled)
        room(len(rings) * len(rings[0]) * copies, "this solid with all its copies")
        points, faces, names, charts, sides, walls = _connect(
            rings, opt, finish, curved, bevelled, kind, heights, robust_caps=construction_version >= 9,
            round_lips=construction_version >= 10
        )
        if solid_ops.SHAPING.intersection(opt):
            points = solid_ops.deform(points, opt)
    # Closed native quads are much cheaper than the conforming splits of
    # every triangle after a boolean. On the cheaper game variants project
    # shallow chips from the source, retaining the full underlying profile.
    # Deep cuts and explicit subtractive shapes always remain in geometry.
    bake_chips = (
        game_sampling
        and simplify >= 2
        and "difference" not in opt
        and "fracture" in opt
        and opt["fracture"][1] <= 12
    )
    if solid_ops.CUTTING.intersection(opt) and not bake_chips:
        # Cut in member coordinates before rotating and repeating the result.
        if np.linalg.det(basis) < 0:
            faces = faces[:, [0, 3, 2, 1]]
        mesh = (points @ basis + centre, faces, names)
        points, faces, names, charts = solid_ops.sculpt(
            mesh, opt, finish, centre, size, simplify, high_poly, construction_version=construction_version
        )
        walls = ()
        points -= centre
        basis = np.eye(3)
    smooth = opt.get("smooth", (curved and sides >= SMOOTH_SIDES) or "bendRadius" in opt
                     or (high_poly and bool(bevelled or "corners" in opt)))
    if type(smooth) is not bool:
        raise ValueError("smooth must be a boolean")
    room(len(faces) * copies, "this solid with all its copies")
    frames, copies = list(solid_ops.distribution(opt, size, reference)), list(_copies(opt, size))
    for frame, origin, scale in frames:
        for turn, offset, reflection in copies:
            linear = basis @ turn.T
            local = points @ linear + centre + offset
            if "scatter" in opt or "curve" in opt:
                local = (local * scale) @ frame + origin
            pos = local @ reflection.T
            # Keep corner zero fixed so both orientations tessellate on the same diagonal.
            winding = [0, 3, 2, 1] if np.linalg.det(linear @ reflection.T) < 0 else [0, 1, 2, 3]
            yield Shell(pos, faces[:, winding], names, charts[:, winding], smooth, sides, detail, idx, walls)


def _rescale_charts(q, charts):
    """Update metric UV scale after fitting the whole part to its exact bounds."""
    p = q[:, (1, 3)] - q[:, :1]
    t = charts[:, (1, 3)] - charts[:, :1]
    det = t[:, 0, 0] * t[:, 1, 1] - t[:, 0, 1] * t[:, 1, 0]
    if (np.abs(det) < 1e-14).any():
        raise ValueError("collapsed chart corner")
    du = (p[:, 0] * t[:, 1, 1, None] - p[:, 1] * t[:, 0, 1, None]) / det[:, None]
    dv = (p[:, 1] * t[:, 0, 0, None] - p[:, 0] * t[:, 1, 0, None]) / det[:, None]
    return charts * np.stack([np.linalg.norm(du, axis=1), np.linalg.norm(dv, axis=1)], axis=1)[:, None]


class _Folded(ValueError):
    """A quad's diagonal does not give two consistently oriented triangles."""


def face_normals(q):
    """Area normals on the same diagonal used by the GLB exporter."""
    diagonal = q[..., 2, :] - q[..., 0, :]
    return np.cross(q[..., 1, :] - q[..., 0, :], diagonal), np.cross(diagonal, q[..., 3, :] - q[..., 0, :])


_MIN_DOUBLE_AREA = 2.1e-12


def enough_area(a, b):
    return (np.linalg.norm(a, axis=-1) >= _MIN_DOUBLE_AREA) & (np.linalg.norm(b, axis=-1) >= _MIN_DOUBLE_AREA)


def _validate(q):
    if not np.isfinite(q).all():
        raise _Folded("non-finite quad coordinates")
    a, b = face_normals(q)
    folded = np.einsum("ij,ij->i", a, b) <= 0
    small = ~enough_area(a, b)
    if not (folded.any() or small.any()):
        return
    # Report a real location on the evaluated shell. The failing face may only
    # exist after an intersection, fitting to the part, and GLB quantization.
    failed = np.flatnonzero(folded | small)
    areas = np.minimum(np.linalg.norm(a[failed], axis=1), np.linalg.norm(b[failed], axis=1)) / 2
    i = int(np.argmin(areas))
    face = q[failed[i]]
    xyz = ", ".join(f"{v:.8g}" for v in face.mean(axis=0))
    edge = np.linalg.norm(face - np.roll(face, 1, axis=0), axis=1).min()
    reason = (f"{len(failed)} invalid quads ({folded.sum()} folded/zero, {small.sum()} below area threshold); "
              f"face {failed[i]} near [{xyz}] m has shortest edge {edge:.5g} m and smaller triangle "
              f"area {areas[i]:.5g} m^2. Each triangle needs at least {_MIN_DOUBLE_AREA / 2:g} m^2 "
              "and both must face the same side for export")
    if folded.any():
        raise _Folded(f"folded or zero area quad: {reason}")
    raise ValueError(f"undersized feature: {reason}")


def _swept_chain(path, rods, radius, *, closed=False):
    """Join compatible rods with true bisector mitres and no internal caps."""
    n = max(s.sides for s in rods)  # Each segment has already been simplified once.
    path = np.asarray(path)
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    directions = delta / lengths[:, None]
    axis = directions[0]
    u = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
    u /= np.linalg.norm(u)
    theta = 2 * math.pi * np.arange(n) / n
    disk = radius * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    r = disk @ np.stack([u, np.cross(axis, u)])
    if closed:
        closing = directions[-1] + axis
        if closing @ axis < 0.002:
            return None
        rings = [path[0] + r - np.outer(r @ closing / (closing @ axis), axis)]
    else:
        rings = [path[0] + r]
    for p, a, b in zip(path[1:-1], directions[:-1], directions[1:]):
        mid = a + b
        if mid @ a < (0.002 if closed else 0.04):
            return None
        mitre = r - np.outer(r @ mid / (mid @ a), a)
        rings.append(p + mitre)
        # Parallel transport the cross-section through the bend.
        r = mitre - np.outer(mitre @ b, b)
    if closed:
        # Parallel transport closes exactly on a planar frame. A spatial
        # loop may accrue twist, in which case retain the independent rods.
        final = r - np.outer(r @ closing / (closing @ directions[-1]), directions[-1])
        if not np.allclose(path[0] + final, rings[0], atol=radius * 1.0e-6, rtol=0):
            return None
        points = np.vstack(rings)
        rings.append(rings[0])
    else:
        rings.append(path[-1] + r)
        points = np.vstack(rings)
    f = []
    charts = []
    finishes = []
    around = np.arange(n)
    nxt = (around + 1) % n
    interval = np.linalg.norm(disk[1] - disk[0])
    for i, d in enumerate(directions):
        segment = rings[i + 1] - rings[i]
        if np.min(segment @ d) < 1e-7:
            return None
        f.extend((np.stack([around, nxt, nxt + n, around + n], axis=1) + i * n) % len(points))
        finishes.extend([rods[i].finishes[0]] * n)
        # Exact development of a strip between two mitred ends.
        g = (rings[i] - path[i]) @ d
        h = (rings[i + 1] - path[i]) @ d
        for j, k in zip(around, nxt):
            x = j * interval
            charts.append([[x, g[j]], [x + interval, g[k]], [x + interval, h[k]], [x, h[j]]])
    for ring, sign in () if closed else ((0, -1), (len(rings) - 1, 1)):
        caps = np.asarray(_end_faces(n, ring * n, len(points)))[:, ::sign]
        if n != 4:
            points = np.vstack([points, path[ring]])
        f.extend(caps)
        finishes.extend([rods[0 if ring == 0 else -1].finishes[0]] * len(caps))
        projected = np.vstack([disk, [0.0, 0.0]])
        charts.extend(projected[np.where(caps >= len(rings) * n, n, caps - ring * n)])
    faces = np.array(f)
    _validate(points[faces])
    return Shell(
        points,
        faces,
        tuple(finishes),
        np.array(charts),
        all(s.smooth for s in rods),
        n,
        min(s.detail for s in rods),
        min(s.source for s in rods),
    )


def _join_rods(shells, operations, *, extended=False, with_sweeps=False, stable_keys=False):
    """Weld equal-section runs and collars inside one prototype only."""
    from collections import defaultdict

    ends = defaultdict(list)
    rods = {}
    for i, s in enumerate(shells):
        row = operations[s.source]
        opt = row[-1] if isinstance(row[-1], dict) else {}
        if (
            row[0] != "rod"
            or len(set(s.finishes)) != 1
            or opt.get("bevel")
            or set(opt) - {"rotate", "array", "radial", "mirror", "n", "detail", "smooth"}
        ):
            continue
        a = s.points[: s.sides].mean(0)
        b = s.points[s.sides : 2 * s.sides].mean(0)
        radius = np.linalg.norm(s.points[0] - a)
        if stable_keys:
            # At a half-grid point the summation order of 6, 8 or 32
            # vertices used to decide which end joined which neighbour.
            # Remove only roundoff, well below the 1e-8 matching grid.
            a, b = np.round([a, b], 12)
            radius = round(float(radius), 12)
        k = (None if extended else s.finishes[0], round(float(radius), 8))
        keys = [(k, tuple(p.round(8))) for p in (a, b)]
        if keys[0] == keys[1]:
            continue
        rods[i] = (keys, radius)
        for key in keys:
            ends[key].append(i)
    done = set()
    removed = set()
    merged = {}
    if extended:
        from .solid_ops import networks

        if with_sweeps:
            from .solid_ops import sweep_junctions

            for members, result in sweep_junctions(ends, rods, shells, operations):
                done.update(members)
                removed.update(members)
                merged[min(members)] = replace(result, joined=tuple(sorted({shells[i].source for i in members})))
            if done:
                ends = {key: [i for i in ids if i not in done] for key, ids in ends.items()}
        for members, result in networks(ends, rods, shells):
            done.update(members)
            removed.update(members)
            merged[min(members)] = replace(result, joined=tuple(sorted({shells[i].source for i in members})))
    seeds = sorted(ends.items(), key=lambda row: len(row[1]) == 2) if extended else ends.items()
    for seed, adj in seeds:
        if len(adj) == 2 and not extended:
            continue
        for i in adj:
            if i in done:
                continue
            chain = []
            path = [seed[1]]
            loc = seed
            while i not in done:
                done.add(i)
                chain.append(i)
                keys, radius = rods[i]
                loc = keys[1] if loc == keys[0] else keys[0]
                path.append(loc[1])
                if len(ends[loc]) != 2:
                    break
                i = next(j for j in ends[loc] if j != i)
            if len(chain) < 2:
                continue
            run = [shells[j] for j in chain]
            # A sweep shares its finest section to avoid mismatched joins.
            if not extended:
                run.sort(key=lambda s: s.source)
            result = _swept_chain(path, run, radius, closed=extended and path[0] == path[-1])
            if result:
                merged[min(chain)] = replace(result, joined=tuple(sorted({s.source for s in run})))
                removed.update(chain)
    return [merged.get(i, s) for i, s in enumerate(shells) if i not in removed or i in merged]


def construction_frame(shells, size):
    """Measure the common fit applied by construct, before instance rotation or mirroring."""
    low, high = np.asarray(shells[0].frame, dtype=float)
    span = high - low
    # Map the original operation coordinates to the centred, fitted member. Its origin
    # need not be a pivot, contact point or symmetry axis, and may lie outside the mesh.
    return {"originFraction": (-(low + high) / (2 * span)).tolist(),
            "scale": (np.asarray(size, dtype=float) / span).tolist()}


def construct(
    operations: list,
    size_y_up: list,
    *,
    centre=(0, 0, 0),
    simplify=0,
    resolutions=None,
    high_poly=False,
    construction_version=2,
    game_sampling=0,
) -> list[Shell]:
    """Expand analytic solids into closed part-local shells."""
    size = _vec(size_y_up, 3, "size")
    centre = _vec(centre, 3, "centre")
    if min(size) < 1e-5 or not isinstance(operations, list) or not operations:
        raise ValueError("expected positive part dimensions and a nonempty solids list")
    simplify = _int(simplify, 0, 4, "simplify")
    if type(game_sampling) is not int or game_sampling not in (0, 1) or (high_poly and game_sampling):
        raise ValueError("invalid game sampling version")
    faces, shells = 0, []
    seen = set()
    support = {}
    for i, row in enumerate(operations):
        try:
            level = _int((resolutions or {}).get(str(i), simplify), 0, 4, "resolution")
            if high_poly and level:
                raise ValueError("master cannot be simplified")
            reference = None
            if isinstance(row, list) and row and isinstance(row[-1], dict) and "scatter" in row[-1]:
                config = row[-1]["scatter"]
                if not isinstance(config, dict):
                    raise ValueError("scatter needs an on, count and seed object")
                source = _int(config.get("on"), 0, i - 1, "scatter source")
                base = operations[source]
                if isinstance(base[-1], dict) and "scatter" in base[-1]:
                    raise ValueError("scatter supports cannot be nested")
                # Stable sampling on the high surface keeps object identity,
                # position and random streams identical across detail levels.
                if source not in support:
                    support[source] = list(
                        _expand(base, size, source, 0, True, construction_version=construction_version)
                    )
                reference = support[source]
            for shell in _expand(
                row, size, i, level, high_poly, reference, construction_version, game_sampling=game_sampling
            ):
                # Reject exact coincident copies produced by mirroring on a symmetry plane.
                rounded = np.round(shell.points, decimals=7)
                rounded[rounded == 0] = 0.0  # canonicalize signed zero
                key = rounded[np.lexsort(rounded.T)].tobytes()
                if key in seen:
                    continue
                seen.add(key)
                faces += len(shell.faces)
                room(faces, "this part up to here")
                shells.append(shell)
        except (ValueError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError(f"solids[{i}]: {exc}") from exc
    shells = _join_rods(
        shells, operations, extended=construction_version >= 2, with_sweeps=construction_version >= 7,
        stable_keys=construction_version >= 11,
    )
    if construction_version >= 6:
        from .surface_offsets import separate

        shells = separate(shells, size)
    positions = np.vstack([s.points for s in shells])
    low, high = positions.min(axis=0), positions.max(axis=0)
    if np.any(high - low < 1e-7):
        raise ValueError("part has zero extent")
    scale = size / (high - low)
    frame = (tuple(low), tuple(high))
    out = []
    for s in shells:
        p = ((s.points - (low + high) / 2) * scale + centre).astype(np.float32).astype(float)
        q = p[s.faces]
        try:
            try:
                _validate(q)
            except _Folded:
                op = operations[s.source]
                if (construction_version < 13 or op[0] != "sweep" or not isinstance(op[-1], dict)
                        or "sections" not in op[-1] or not np.isfinite(q).all()):
                    raise
                from .solid_ops import refine_sweep

                # Fitting a whole prototype may make a single wall very
                # wide compared with its twist per metre. Subdivide across
                # that wall only if its continuous surface is still regular.
                faces -= len(s.faces)
                s = refine_sweep(s, p, np.array_equal(op[2][0], op[2][-1]), faces)
                faces += len(s.faces)
                p, q = s.points, s.points[s.faces]
                _validate(q)
            charts = _rescale_charts(q, s.charts)
            proposals = [] if construction_version >= 17 else None
            if construction_version >= 8 and not s.bands and (s.joined or operations[s.source][0] == "sweep"):
                from .strip_uv import develop_mitres

                charts = develop_mitres(p, s.faces, charts, s.sides)
            elif construction_version >= 2 and s.bands:
                from .strip_uv import develop

                charts = develop(p, s.faces, charts, s.sides, s.bands, proposals=proposals)
            elif construction_version >= 3 and len(s.faces) % 3 == 0:
                from .solid_surfaces import stitch_metric

                # Include the measured charts in the cached geometry and in
                # the archive digest. Versions 1 and 2 keep their original UVs.
                charts = stitch_metric(replace(s, points=p, charts=charts), develop_curves=True,
                                       develop_radial=construction_version >= 16)
            if construction_version >= 7:
                from .solid_surfaces import stitch_patches

                charts = stitch_patches(replace(s, points=p, charts=charts), metric_only=construction_version >= 10)
            if construction_version >= 16 and not s.bands:
                from .strip_uv import join_sections

                charts = join_sections(p, s.faces, charts, s.sides)
            if proposals:
                from .strip_uv import apply_strips

                charts = apply_strips(p, s.faces, charts, proposals)
        except ValueError as exc:
            raise ValueError(f"solids[{s.source}]: {exc}") from exc
        out.append(replace(s, points=p, charts=charts, frame=frame, precise_tiles=construction_version >= 19))
    if construction_version >= 14:
        from .solid_ops import weld_groups

        out = weld_groups(operations, out)
    if construction_version >= 22:
        out = [replace(shell, interpolate_normals=True) if shell.smooth else shell for shell in out]
    return out
