"""Registered turnaround views for the Blender runner: measure and trace geometry.

Runs inside Blender's Python, so only numpy and the bundled modules are used.
Concept drawings are reference only (used here for metric silhouette/tube/form measurement
and for Stage 3 lit-interior palette sampling in `studio_materials.py`, never projected as textures).
"""

import math

import numpy as np

AXES = {"front": (0, 2), "back": (0, 2), "side": (1, 2), "top": (0, 1)}


class Sheet:
    """Four orthographic drawings in one metric frame. Boxes are (u0, v0, u1, v1)
    in a view's own axes: front and back (x, z), side (y, z), top (x, y)."""

    def __init__(self, path):
        data = np.load(path)
        self.rgb = {v: data["rgb_" + v] for v in AXES}
        self.masks = {v: data["mask_" + v] for v in AXES}
        self.extents = {v: tuple(float(x) for x in data["extent_" + v]) for v in AXES}
        front, side, top = self.extents["front"], self.extents["side"], self.extents["top"]
        self.low = (min(front[0], top[0]), side[0], 0.0)
        self.high = (max(front[1], top[1]), side[1], max(front[3], side[3]))
        self.size = tuple(h - l for l, h in zip(self.low, self.high))

    def _view(self, view):
        if view not in AXES:
            raise ValueError("view must be front, side, back or top")
        return self.masks[view], self.extents[view]

    def pixels(self, view, u, v):
        """World coordinates in a view's axes to fractional (column, row)."""
        mask, (left, right, bottom, top) = self._view(view)
        h, w = mask.shape
        return (np.asarray(u, float) - left) / (right - left) * w, (top - np.asarray(v, float)) / (top - bottom) * h

    def world(self, view, column, row):
        mask, (left, right, bottom, top) = self._view(view)
        h, w = mask.shape
        return left + np.asarray(column, float) / w * (right - left), top - np.asarray(row, float) / h * (top - bottom)

    def region(self, view, box=None, color=None, tol=60):
        """Boolean mask of the drawing inside a world box, optionally one colour."""
        mask, _ = self._view(view)
        out = mask.copy()
        h, w = mask.shape
        if box is not None:
            u0, v0, u1, v1 = box
            (c0, c1), (r0, r1) = self.pixels(view, (u0, u1), (v0, v1))
            c0, c1 = sorted((int(round(float(c0))), int(round(float(c1)))))
            r0, r1 = sorted((int(round(float(r0))), int(round(float(r1)))))
            keep = np.zeros_like(out)
            keep[max(0, r0):min(h, r1), max(0, c0):min(w, c1)] = True
            out &= keep
        if color is not None:
            target = np.array(list(bytes.fromhex(color.lstrip("#"))), np.int16)
            out &= np.abs(self.rgb[view].astype(np.int16) - target).max(axis=2) <= tol
        if not out.any():
            raise ValueError(f"Nothing is drawn in that part of the {view} view. Check the box against the rulers.")
        return out

    def spans(self, view, along, box=None, color=None, tol=60, steps=40):
        """Stations along one image axis of a view: [(position, low, high)] in world units.

        along="v" walks bottom to top and measures the u extent, along="u" walks
        left to right and measures the v extent. Several runs in one row or
        column are bridged, so isolate separate limbs with a box.
        """
        mask = self.region(view, box, color, tol)
        if along == "u":
            mask = mask.T
        filled = np.nonzero(mask.any(axis=1))[0]
        first, last = int(filled[0]), int(filled[-1])
        # Sample cell centres, plus both ends so caps sit on the true extent.
        picks = np.unique(np.round(np.linspace(first, last, max(2, min(steps, last - first + 1)))).astype(int))
        out = []
        for i in picks:
            line = np.nonzero(mask[i])[0]
            if not len(line):
                continue
            a, b = float(line[0]), float(line[-1] + 1)
            if along == "v":
                (lo, hi), (_, pos) = self.world(view, (a, b), (i + 0.5, i + 0.5))
                out.append((float(pos), float(min(lo, hi)), float(max(lo, hi))))
            else:
                (pos, _), (hi, lo) = self.world(view, (i + 0.5, i + 0.5), (a, b))
                out.append((float(pos), float(min(lo, hi)), float(max(lo, hi))))
        if len(out) < 2:
            raise ValueError("The selected region is too small to measure")
        return sorted(out)

    def outline(self, view, box=None, color=None, tol=60, detail=0.004):
        """Closed loops of a region in world units, outer boundaries first.

        Returns [(points, is_hole)]. detail is the simplification tolerance as a
        fraction of the longest sheet dimension. Specks are dropped.
        """
        mask = self.region(view, box, color, tol)
        _, (left, right, bottom, top) = self._view(view)
        h, w = mask.shape
        tolerance = max(0.6, detail * max(self.size) / abs((right - left) / w))
        loops = []
        for points in _loops(mask):
            points = _simplify(points, tolerance)
            if len(points) < 3:
                continue
            area = 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))
            loops.append((abs(area), area < 0, points))
        if not loops:
            raise ValueError("The selected region has no traceable outline")
        largest = max(a for a, hole, _ in loops if not hole)
        out = []
        for area, hole, points in sorted(loops, key=lambda item: (item[1], -item[0])):
            if area < largest * 0.004:
                continue
            us, vs = self.world(view, [p[0] for p in points], [p[1] for p in points])
            out.append(([(float(a), float(b)) for a, b in zip(us, vs)], hole))
        return out


def _loops(mask):
    """Pixel-edge boundary loops. Foreground stays on the right of each edge,
    so outer loops and holes get opposite signed areas."""
    m = np.pad(mask, 1)
    rows, cols = np.nonzero(m)
    rows, cols = rows - 1, cols - 1
    padded = np.pad(mask, 1)
    edges = {}

    def add(select, ax, ay, bx, by):
        for r, c in zip(rows[select], cols[select]):
            edges.setdefault((c + ax, r + ay), []).append((c + bx, r + by))

    r, c = rows + 1, cols + 1
    add(~padded[r - 1, c], 0, 0, 1, 0)
    add(~padded[r, c + 1], 1, 0, 1, 1)
    add(~padded[r + 1, c], 1, 1, 0, 1)
    add(~padded[r, c - 1], 0, 1, 0, 0)
    loops = []
    while edges:
        start = next(iter(edges))
        point, loop = start, []
        while True:
            loop.append(point)
            targets = edges[point]
            following = targets.pop()
            if not targets:
                del edges[point]
            point = following
            if point == start:
                break
        loops.append(loop)
    return loops


def _simplify(points, tolerance):
    """Douglas-Peucker on a closed loop, split at its two farthest-apart points."""
    pts = np.asarray(points, float)
    if len(pts) < 8:
        return [tuple(p) for p in pts]
    first = int(np.argmax(((pts - pts[0]) ** 2).sum(axis=1)))
    second = int(np.argmax(((pts - pts[first]) ** 2).sum(axis=1)))
    a, b = sorted((first, second))
    halves = (pts[a:b + 1], np.concatenate([pts[b:], pts[:a + 1]]))
    out = np.concatenate([_reduce(halves[0], tolerance)[:-1], _reduce(halves[1], tolerance)[:-1]])
    return [tuple(p) for p in out]


def _reduce(line, tolerance):
    """Douglas-Peucker on an open polyline, both ends kept."""
    keep = np.zeros(len(line), bool)
    keep[[0, -1]] = True
    stack = [(0, len(line) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        seg = line[j] - line[i]
        length = math.hypot(*seg)
        rel = line[i + 1:j] - line[i]
        distance = np.abs(rel[:, 0] * seg[1] - rel[:, 1] * seg[0]) / length if length else np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(distance))
        if distance[k] > tolerance:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return line[keep]


def section(center, half, axis, power, n):
    """Superellipse loop around an axis. power 2 is an ellipse, larger is boxier."""
    others = [k for k in range(3) if k != axis]
    points = []
    for i in range(n):
        t = math.tau * i / n
        c, s = math.cos(t), math.sin(t)
        p = [0.0, 0.0, 0.0]
        p[axis] = center[axis]
        p[others[0]] = center[others[0]] + half[0] * math.copysign(abs(c) ** (2 / power), c)
        p[others[1]] = center[others[1]] + half[1] * math.copysign(abs(s) ** (2 / power), s)
        points.append(tuple(p))
    # Keep the winding that lofts outward along +axis for every axis.
    return points if axis != 1 else points[::-1]


def form_rings(sheet, axis, first, second, power, steps, n):
    """Section loops along a world axis from two views that both see that axis.

    first and second are (view, box, color) and give the extent across the two
    other axes. With one view the section is round.
    """
    def measure(spec):
        view, box, color = spec
        a, b = AXES[view]
        if axis not in (a, b):
            raise ValueError(f"The {view} view does not show that axis")
        along = "u" if a == axis else "v"
        return (b if a == axis else a), sheet.spans(view, along, box, color, steps=steps)

    across = [measure(spec) for spec in (first, second) if spec is not None]
    if not across:
        raise ValueError("Give at least one view")
    lo = max(rows[0][0] for _, rows in across)
    hi = min(rows[-1][0] for _, rows in across)
    if hi <= lo:
        raise ValueError("The two views do not overlap along the chosen axis. Check both boxes on the rulers.")
    stations = np.linspace(lo, hi, steps)
    others = [k for k in range(3) if k != axis]
    rings = []
    for t in stations:
        center, half = [0.0, 0.0, 0.0], {}
        center[axis] = float(t)
        for other, rows in across:
            pos = np.array([r[0] for r in rows])
            a = float(np.interp(t, pos, [r[1] for r in rows]))
            b = float(np.interp(t, pos, [r[2] for r in rows]))
            center[other] = (a + b) / 2
            half[other] = max((b - a) / 2, 1e-5)
        if len(half) == 1:
            known = next(iter(half))
            missing = others[0] if others[1] == known else others[1]
            half[missing] = half[known]
        rings.append(section(center, (half[others[0]], half[others[1]]), axis, power, n))
    return rings


SIDES = {"left": (-1, 0), "right": (1, 0), "bottom": (0, -1), "top": (0, 1)}


def fillet(distance, width):
    """Rise of a rounded rim: 0 on the outline, 1 at `width` inside, a quarter ellipse between."""
    t = np.clip(np.asarray(distance, float) / width, 0, 1)
    return np.sqrt(1 - (1 - t) ** 2)


def taper(points, toward, floor=0.06):
    """Linear thickness factor over a region: 1 at the far side, `floor` at the side `toward` points to."""
    s = np.asarray(points, float) @ np.asarray(toward, float)
    span = max(float(s.max() - s.min()), 1e-12)
    return 1 - (1 - floor) * (s - s.min()) / span


def _edge(sheet, view, edge):
    """World (u, v) direction of a side of a drawing as it is shown on the rulers."""
    if edge not in SIDES:
        raise ValueError("edge is left, right, top or bottom as the drawing shows it")
    left, right, bottom, top = sheet.extents[view]
    du, dv = SIDES[edge]
    return du * math.copysign(1, right - left), dv * math.copysign(1, top - bottom)


def inside(points, loops):
    """Even-odd test of (N, 2) points against closed loops, so holes stay out."""
    p = np.asarray(points, float)
    x, y = p[:, :1], p[:, 1:]
    hit = np.zeros(len(p), bool)
    for loop in loops:
        a = np.asarray(loop, float)
        b = np.roll(a, -1, axis=0)
        crosses = (a[:, 1] > y) != (b[:, 1] > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
        hit ^= (crosses & (x < at)).sum(axis=1) % 2 == 1
    return hit


def clearance(points, loops):
    """Distance from each point to the nearest outline segment."""
    a = np.vstack([np.asarray(loop, float) for loop in loops])
    d = np.vstack([np.roll(np.asarray(loop, float), -1, axis=0) for loop in loops]) - a
    length = np.maximum((d * d).sum(axis=1), 1e-30)
    p = np.asarray(points, float)
    out = np.empty(len(p))
    for i in range(0, len(p), 256):
        q = p[i:i + 256, None, :]
        t = np.clip(((q - a) * d).sum(axis=2) / length, 0, 1)
        out[i:i + 256] = np.sqrt(((a + t[..., None] * d - q) ** 2).sum(axis=2)).min(axis=1)
    return out


def _oriented(loops):
    """Outlines counter-clockwise and holes clockwise, so the region lies left of every edge."""
    out = []
    for points, hole in loops:
        a = np.asarray(points, float)
        signed = float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) - np.roll(a[:, 0], -1) * a[:, 1])) / 2
        out.append((a if (signed > 0) != hole else a[::-1], abs(signed), hole))
    return out


def _samples(loops, rounding, pixel=0.0, budget=300):
    """Points for a rounded trace: each outline resampled as a rim, rings just
    inside it where the surface bends fastest, and a lattice over the rest.
    Returns the rims, the interior points and the width of the rounded band."""
    loops = _oriented(loops)
    shapes = [a for a, _, _ in loops]
    # Finer than two drawing pixels only adds triangles.
    step = max(math.sqrt(max(sum(-s if hole else s for _, s, hole in loops), 1e-12) / budget), 2 * pixel)
    rims, normals = [], []
    for a in shapes:
        d = np.roll(a, -1, axis=0) - a
        length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-12)
        side = np.stack([-d[:, 1], d[:, 0]], axis=1) / length[:, None]
        # Mitred corners keep every ring at its distance from both edges.
        corner = side + np.roll(side, 1, axis=0)
        corner /= np.maximum((corner * side).sum(axis=1), 0.5)[:, None]
        run = []
        for p, q, n, m, size in zip(a, d, side, corner, length):
            k = max(1, math.ceil(size / (step * 0.8)))
            run.extend(p + q * (j / k) for j in range(k))
            normals.extend([m] + [n] * (k - 1))
        rims.append(np.asarray(run))
    rim = np.vstack(rims)
    normals = np.asarray(normals)
    low, high = rim.min(axis=0), rim.max(axis=0)
    lattice = np.array([(x + (i % 2) * step / 2, y)
                        for i, y in enumerate(np.arange(low[1] + step / 2, high[1], step * 0.866))
                        for x in np.arange(low[0] + step / 4, high[0], step)]).reshape(-1, 2)
    lattice = lattice[inside(lattice, shapes)]
    reach = clearance(lattice, shapes)
    width = rounding * max(float(reach.max(initial=0)), step / 2)
    band = min(width, step)
    candidates, gaps, previous = [], [], 0.0
    for offset in (0.04 * band, 0.15 * band, 0.4 * band, 0.8 * band):
        ring = rim + normals * offset
        ok = inside(ring, shapes)
        ok[ok] = np.abs(clearance(ring[ok], shapes) - offset) < 0.35 * offset
        candidates.append(ring[ok])
        gaps.append(np.full(int(ok.sum()), 0.45 * min(offset - previous, step)))
        previous = offset
    deep = reach > band
    candidates.append(lattice[deep])
    gaps.append(np.full(int(deep.sum()), 0.5 * step))
    candidates, gaps = np.vstack(candidates), np.concatenate(gaps)
    kept = np.vstack([rim, candidates])
    count = len(rim)
    for point, gap in zip(candidates, gaps):
        if ((kept[:count] - point) ** 2).sum(axis=1).min() >= gap * gap:
            kept[count] = point
            count += 1
    return rims, kept[len(rim):count], width


def _pillow(loops, axes, depth, rounding, toward, pixel):
    """Both faces bend down to meet on the outline. They share the rim, so the
    solid is closed and its silhouette in the traced view is the outline."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt

    a, b, normal = axes
    near, far = depth
    middle, half = (near + far) / 2, (far - near) / 2
    rims, points, width = _samples(loops, rounding, pixel)
    rim = np.vstack(rims)
    edges, start = [], 0
    for run in rims:
        edges += [(start + i, start + (i + 1) % len(run)) for i in range(len(run))]
        start += len(run)
    points = np.vstack([rim, points])
    epsilon = float(np.ptp(rim, axis=0).max()) * 1e-7
    for attempt in range(2):
        coords, _, tris, origin, _, _ = delaunay_2d_cdt([Vector(p) for p in points], edges, [], 1, epsilon, True)
        xy = np.array([(v[0], v[1]) for v in coords])
        on_rim = np.array([not o or min(o) < len(rim) for o in origin])
        tris = np.array([t for t in tris if len(t) == 3], np.int64).reshape(-1, 3)
        centres = xy[tris].mean(axis=1)
        keep = inside(centres, rims)
        tris, centres = tris[keep], centres[keep]
        # A triangle with all three corners on the rim would have no thickness.
        flat = on_rim[tris].all(axis=1)
        if not flat.any() or attempt:
            break
        points = np.vstack([points, centres[flat]])
    tris = tris[~flat]
    rise = np.where(on_rim, 0.0, fillet(clearance(xy, rims), width))
    if toward is not None:
        rise *= taper(xy, toward)
    level = half * rise
    inner = np.flatnonzero(~on_rim)
    back = np.arange(len(xy))
    back[inner] = len(xy) + np.arange(len(inner))

    def lift(point, offset):
        p = [0.0, 0.0, 0.0]
        p[a], p[b], p[normal] = float(point[0]), float(point[1]), middle + offset
        return tuple(p)

    vertices = [lift(p, -h) for p, h in zip(xy, level)] + [lift(xy[i], level[i]) for i in inner]
    # Counter-clockwise in (a, b) faces along +normal when a, b, normal are in cyclic order.
    cyclic = (b - a) % 3 == 1
    front = tris[:, ::-1] if cyclic else tris
    faces = [tuple(int(i) for i in f) for f in front] + [tuple(int(i) for i in back[f[::-1]]) for f in front]
    return vertices, faces


def prism(sheet, view, box, depth, color, tol, detail, rounding=0, edge=None):
    """Vertices and faces of a traced region extruded along the view direction.

    rounding > 0 bends both faces down to the outline over that share of the
    region's deepest inset, edge thins the solid linearly toward one side."""
    from mathutils import Vector
    from mathutils.geometry import tessellate_polygon

    a, b = AXES[view]
    normal = 3 - a - b
    near, far = sorted(depth)
    if far - near <= 0:
        raise ValueError("depth needs two different coordinates along the view direction")
    if not 0 <= rounding <= 1:
        raise ValueError("round is 0 for flat sides up to 1 for a fully rounded cross-section")
    loops = sheet.outline(view, box, color, tol, detail)
    toward = _edge(sheet, view, edge) if edge is not None else None
    if rounding:
        mask, (left, right, _, _) = sheet._view(view)
        return _pillow(loops, (a, b, normal), (near, far), rounding, toward, abs(right - left) / mask.shape[1])
    vertices, faces = [], []
    outers = [points for points, hole in loops if not hole]
    holes = [points for points, hole in loops if hole]
    if toward is not None:
        every = [p for points, _ in loops for p in points]
        factor = dict(zip(every, taper(every, toward)))
        middle, half = (near + far) / 2, (far - near) / 2

    def lift(point, level):
        p = [0.0, 0.0, 0.0]
        if toward is not None:
            level = middle + math.copysign(half, level - middle) * factor[point]
        p[a], p[b], p[normal] = point[0], point[1], level
        return tuple(p)

    def inside(point, polygon):
        x, y = point
        hit = False
        for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                hit = not hit
        return hit

    for outer in outers:
        group = [outer] + [h for h in holes if inside(h[0], outer)]
        flat = [p for loop in group for p in loop]
        triangles = tessellate_polygon([[Vector((p[0], p[1], 0)) for p in loop] for loop in group])
        base = len(vertices)
        count = len(flat)
        vertices += [lift(p, near) for p in flat] + [lift(p, far) for p in flat]
        for tri in triangles:
            (ax, ay), (bx, by), (cx, cy) = (flat[i] for i in tri)
            # Ear clipping bridges holes through collinear points and then emits slivers.
            if abs((bx - ax) * (cy - ay) - (cx - ax) * (by - ay)) < 1e-12:
                continue
            faces.append(tuple(base + i for i in tri))
            faces.append(tuple(base + count + i for i in reversed(tri)))
        offset = 0
        for loop in group:
            k = len(loop)
            for i in range(k):
                j = (i + 1) % k
                faces.append((base + offset + i, base + offset + j, base + count + offset + j, base + count + offset + i))
            offset += k
    return vertices, faces


def _around(m):
    """The eight neighbours of every inner pixel of a padded mask, clockwise from north."""
    return [m[:-2, 1:-1], m[:-2, 2:], m[1:-1, 2:], m[2:, 2:], m[2:, 1:-1], m[2:, :-2], m[1:-1, :-2], m[:-2, :-2]]


def thin(mask):
    """Zhang-Suen thinning, then the corner pixels of diagonal steps removed, so
    every pixel along a line has exactly two neighbours."""
    m = np.pad(np.asarray(mask, bool), 1)
    changed = True
    while changed:
        changed = False
        for phase in (0, 1):
            ring = _around(m)
            n, ne, e, se, s, sw, w, nw = ring
            count = sum(r.astype(np.int8) for r in ring)
            rises = sum((~ring[i] & ring[(i + 1) % 8]).astype(np.int8) for i in range(8))
            if phase == 0:
                side = ~(n & e & s) & ~(e & s & w)
            else:
                side = ~(n & e & w) & ~(n & s & w)
            drop = m[1:-1, 1:-1] & (count >= 2) & (count <= 6) & (rises == 1) & side
            if drop.any():
                m[1:-1, 1:-1] &= ~drop
                changed = True
    steps = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]  # E, NE, N, NW, W, SW, S, SE
    ring = _around(m)
    corner = m[1:-1, 1:-1] & ((ring[0] | ring[4]) & (ring[2] | ring[6]))
    for r, c in zip(*np.nonzero(corner)):
        r, c = r + 1, c + 1
        x = [bool(m[r + dr, c + dc]) for dr, dc in steps]
        # Yokoi's 8-connectivity number: 1 means removing the pixel keeps its neighbours joined.
        joins = sum((not x[k]) - (not x[k]) * (not x[k + 1]) * (not x[(k + 2) % 8]) for k in (0, 2, 4, 6))
        if joins == 1 and sum(x) >= 2:
            m[r, c] = False
    return m[1:-1, 1:-1]


def depth_to_edge(mask, pixels):
    """Distance in pixels from each (row, col) pixel centre to the nearest pixel outside the mask."""
    m = np.pad(np.asarray(mask, bool), 1)
    ring = _around(m)
    border = ~m[1:-1, 1:-1] & (ring[0] | ring[2] | ring[4] | ring[6])
    outside = np.argwhere(border).astype(float)
    p = np.asarray(pixels, float).reshape(-1, 2)
    out = np.empty(len(p))
    for i in range(0, len(p), 256):
        out[i:i + 256] = np.sqrt(((p[i:i + 256, None, :] - outside) ** 2).sum(axis=2)).min(axis=1)
    return out


def centrelines(mask):
    """Polylines along the middle of a drawn region, in (row, col) pixel coordinates.

    Returns [(points, radius)] and joints [(point, radius)]. Spurs shorter than
    the tube is thick and specks are dropped, runs meet at junction centres and
    each radius is the median distance from its centre line to the outline."""
    mask = np.asarray(mask, bool)
    skeleton = thin(mask)
    on = {tuple(p) for p in np.argwhere(skeleton)}
    near = {p: [(p[0] + dr, p[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (p[0] + dr, p[1] + dc) in on] for p in on}
    nodes = {p for p, q in near.items() if len(q) != 2}
    # Neighbouring branch pixels form one junction.
    group, centres = {}, []
    for p in nodes:
        if p in group or not near[p]:
            continue
        stack, members = [p], []
        group[p] = len(centres)
        while stack:
            q = stack.pop()
            members.append(q)
            for r in near[q]:
                if r in nodes and r not in group and len(near[r]) > 2 and len(near[q]) > 2:
                    group[r] = group[p]
                    stack.append(r)
        centres.append(np.mean(members, axis=0))
    runs, seen, direct = [], set(), set()
    for p in group:
        for q in near[p]:
            if q in group:
                key = tuple(sorted((group[p], group[q])))
                if group[q] != group[p] and key not in direct:
                    direct.add(key)
                    runs.append([key[0], [centres[key[0]], centres[key[1]]], key[1]])
                continue
            if q in seen:
                continue
            line, before, at = [centres[group[p]]], p, q
            while at not in group:
                seen.add(at)
                line.append(np.array(at, float))
                before, at = at, next(r for r in near[at] if r != before)
            line.append(centres[group[at]])
            runs.append([group[p], line, group[at]])
    for p in on - seen - set(group):
        if p in seen or len(near[p]) != 2:
            continue
        line, before, at = [np.array(p, float)], near[p][0], p
        while True:
            seen.add(at)
            following = next(r for r in near[at] if r != before)
            if following == p:
                break
            line.append(np.array(following, float))
            before, at = at, following
        line.append(line[0])
        runs.append([None, line, None])
    runs = [[a, np.asarray(line), b] for a, line, b in runs]
    if not runs:
        return [], []
    for run in runs:
        run.append(float(np.median(depth_to_edge(mask, run[1]))))
    thick = depth_to_edge(mask, centres) if centres else []

    def length(line):
        return float(np.hypot(*np.diff(line, axis=0).T).sum())

    def degree():
        count = {}
        for a, _, b, _ in runs:
            for end in (a, b):
                if end is not None:
                    count[end] = count.get(end, 0) + 1
        return count

    def spur(run, count):
        a, line, b, _ = run
        ends = [e for e in (a, b) if e is not None]
        held = [e for e in ends if count[e] > 2]
        if a is not None and a == b:
            return length(line) < 2 * thick[a] + 2
        return sum(count[e] == 1 for e in ends) == 1 and held and length(line) < 2 * thick[held[0]] + 2

    while True:
        count = degree()
        short = next((run for run in runs if spur(run, count)), None)
        if short is not None:
            runs[:] = [run for run in runs if run is not short]
            continue
        # A junction left with two runs is just a bend in one longer run.
        pair = next(([run for run in runs if node in (run[0], run[2])] for node, k in count.items() if k == 2
                     and sum(node in (run[0], run[2]) for run in runs) == 2), None)
        if pair is None:
            break
        first, second = pair
        node = first[2] if first[2] in (second[0], second[2]) else first[0]
        line = first[1] if first[2] == node else first[1][::-1]
        other = second[1] if second[0] == node else second[1][::-1]
        start = first[0] if first[2] == node else first[2]
        end = second[2] if second[0] == node else second[0]
        total = max(length(first[1]) + length(second[1]), 1e-9)
        width = (first[3] * length(first[1]) + second[3] * length(second[1])) / total
        runs[:] = [run for run in runs if run is not first and run is not second]
        runs.append([start, np.vstack([line, other[1:]]), end, width])
    count = degree()
    out, joints = [], {}
    for a, line, b, width in runs:
        radius = max(width - 0.25, 0.5)
        if all(e is None or count[e] == 1 for e in (a, b)) and length(line) < max(4.0, 2 * radius):
            continue
        out.append((line, radius))
        for end in (a, b):
            if end is not None:
                joints[end] = max(joints.get(end, 0), radius)
    return out, [(centres[k], r) for k, r in joints.items()]


def _steady(line, reach=3):
    """Moving average of a pixel centre line, ends fixed, so staircase steps do not read as corners."""
    if len(line) < 2 * reach + 3:
        return line
    kernel = np.ones(2 * reach + 1) / (2 * reach + 1)
    out = np.stack([np.convolve(np.r_[[c[0]] * reach, c, [c[-1]] * reach], kernel, "valid") for c in line.T], axis=1)
    out[0], out[-1] = line[0], line[-1]
    return out


def bend(t, rows):
    """Depth through (position, depth) rows: smooth, without overshoot, constant beyond the ends."""
    xs, ys = (np.array(col, float) for col in zip(*rows))
    t = np.clip(np.asarray(t, float), xs[0], xs[-1])
    if len(xs) < 2:
        return np.full(t.shape, ys[0])
    h = np.maximum(np.diff(xs), 1e-12)
    slope = np.diff(ys) / h
    d = np.zeros(len(xs))
    d[0], d[-1] = slope[0], slope[-1]
    same = slope[:-1] * slope[1:] > 0
    d[1:-1][same] = 2 * slope[:-1][same] * slope[1:][same] / (slope[:-1][same] + slope[1:][same])
    i = np.clip(np.searchsorted(xs, t, side="right") - 1, 0, len(h) - 1)
    s = (t - xs[i]) / h[i]
    return (ys[i] * (1 + 2 * s) * (1 - s) ** 2 + ys[i + 1] * s * s * (3 - 2 * s)
            + h[i] * (d[i] * s * (1 - s) ** 2 - d[i + 1] * s * s * (1 - s)))


def tubes(sheet, view, box, color, tol, depth, radius=None, along="v"):
    """Round tubes along the centre lines of a region: [(points, radius)] and joints
    [(centre, radius)] in world units. depth is one coordinate along the view
    direction or [(position, depth)] pairs along the drawing's v (or u) axis."""
    mask = sheet.region(view, box, color, tol)
    _, (left, right, bottom, top) = sheet._view(view)
    pixel = abs(right - left) / mask.shape[1]
    lines, joints = centrelines(mask)
    if not lines:
        raise ValueError(f"No centre line found in that part of the {view} view. Check the box against the rulers.")
    a, b = AXES[view]
    normal = 3 - a - b
    if isinstance(depth, (int, float)):
        rows = None
    elif along not in ("u", "v") or not depth or not all(isinstance(r, (tuple, list)) and len(r) == 2 for r in depth):
        raise ValueError("A tube's depth is its centre line's one coordinate along the view direction, "
                         "or [(position, depth), ...] along the drawing's v (or u) axis, not a near-far pair")
    else:
        rows = sorted((float(p), float(d)) for p, d in depth)
    step = max(sheet.size) / 48

    c = 0 if along == "u" else 1
    if rows is not None:
        moving = [p for (p, d), (q, e) in zip(rows, rows[1:]) if d != e for p in (p, q)]
        lo, hi = (min(moving), max(moving)) if moving else (0.0, 0.0)

    def lift(points):
        u, v = sheet.world(view, points[:, 1] + 0.5, points[:, 0] + 0.5)
        uv = np.stack([u, v], axis=1)
        if rows is not None and len(uv) > 1:
            # Stations where the depth bends, so straight runs in this view can curve away from it.
            dense = [uv[0]]
            for p, q in zip(uv[:-1], uv[1:]):
                if p[c] != q[c]:
                    stops = np.arange(lo, hi, step)
                    f = (stops - p[c]) / (q[c] - p[c])
                    dense.extend(p + (q - p) * t for t in np.sort(f[(f > 0.01) & (f < 0.99)]))
                dense.append(q)
            uv = np.asarray(dense)
        w = np.full(len(uv), float(depth)) if rows is None else bend(uv[:, c], rows)
        out = np.zeros((len(uv), 3))
        out[:, a], out[:, b], out[:, normal] = uv[:, 0], uv[:, 1], w
        return out

    runs, balls = [], []
    for line, r in lines:
        size = radius if radius is not None else r * pixel
        points = _reduce(_steady(line), max(1.5, 0.5 * r))
        # Sharp corners split the run: a swept ring at a corner pinches the tube. Short jogs are pixel steps.
        cut = [0]
        for i in range(1, len(points) - 1):
            p, q = points[i] - points[i - 1], points[i + 1] - points[i]
            if (p @ q < math.cos(math.radians(40)) * math.hypot(*p) * math.hypot(*q)
                    and min(math.hypot(*p), math.hypot(*q)) > max(2 * r, 4)):
                cut.append(i)
        cut.append(len(points) - 1)
        for i, j in zip(cut, cut[1:]):
            if j > i:
                runs.append((lift(points[i:j + 1]), size))
        for i in cut[1:-1]:
            balls.append((lift(points[i:i + 1])[0], size))
        if np.allclose(points[0], points[-1]):
            balls.append((lift(points[:1])[0], size))
    for centre, r in joints:
        balls.append((lift(np.asarray(centre, float)[None])[0], radius if radius is not None else r * pixel))
    return runs, balls

