"""Art layers as real meshes (Python twin of src/vfxArt.ts for the mesh-material roles).

The workshop draws some spatial layers as procedural meshes (src/vfxArt/geometry.ts).
For the roles listed in MESH_ROLES the engine export carries the same geometry and the
per-frame instance transforms, drawn with the one effect material whose parameters live
in core_daemon/data/vfx_effect_materials.json. tests/backend/test_vfx_art.py checks the
geometry and transforms against golden vectors written from the TypeScript.
"""

import functools
import json
import math
from pathlib import Path

TAU = 2 * math.pi
ROOT = Path(__file__).resolve().parents[1] / "public" / "vfx" / "art"
M32 = 0xFFFFFFFF

# Roles drawn with the effect material (pilot): ice cluster, portal gate, outer ring,
# throat. Their passes and the material entry of each pass.
# Engines that draw art layers as meshes (pilot: Godot). Others keep the baked sheet.
MESH_ENGINES = {"godot", "unity", "unreal"}

# Every setting of the effect material with its neutral value (docs/VFX_EFFECT_MATERIAL.md);
# a pass's data entry lists only what it changes.
SETTING_DEFAULTS = {
    "map": 0, "mapU": [1, 0, 0], "mapV": [0, 1, 0], "radius": 2, "twist": [0, 0], "twistEps": 0.026,
    "idShift": 0, "scale1": [1, 1], "scroll1": [0, 0], "offset1": [0, 0], "parallax1": 0,
    "scale2": [1, 1], "scroll2": [0, 0], "offset2": [0, 0], "parallax2": 0, "warp2": 0, "warp2y": 0, "bandWarpB": 0,
    "bandCoord": 0, "bandDir": [0, 1, 0], "band": [0, 0, 1, 0], "band2": [0, 0, 1, 0], "bandWarp": 0,
    "edge": 0, "gleam": [0, 1, 0, 0], "gleamWidth": 0, "spark": [0, 0, 1, 1], "light": [0, 0, 1],
    "rings": [0, 0, 0, 0], "ringSpace": 0, "ringWarp": 0, "rimPower": 2, "rimPower2": 1, "facing": [0, 0],
    "hitSpace": 0, "hitWake": [0.09, 4.5], "window": [0, 0, 0, 0], "dissolve": [0, 0, 0, 0],
    "dissolveMix": [0, 0, 0], "impact": [0, 0, 0], "wave1": [0, 0, 0, 0], "wave2": [0, 0, 0, 0],
    "xyScale": 1, "nearCue": [0, 0, 0, 0], "nearScale": [1, 0, 0], "smooth": [0, 0, 0],
    "aperture": 0, "regions": False, "depth": False, "frontOnly": False,
}


def settings(name):
    """All settings of one pass, defaults filled in (for engines that read fixed fields)."""
    entry = materials()["passes"][name]["settings"]
    return {key: entry.get(key, value) for key, value in SETTING_DEFAULTS.items()}

# Art role -> (surface passes drawn with the effect material, particle passes drawn
# as sprites or ribbons), as in vfxArt.update.
MESH_ROLES = {
    "cluster": (["cluster"], []),
    "ice": (["ice"], []),
    "gate": (["aura", "gate"], ["orbit"]),
    "outer": (["outer"], []),
    "throat": (["throat"], []),
    "lens": (["air", "lens"], []),
    "plates": (["plates"], []),
    "disc": (["horizon", "disc"], []),
    "ribbons": (["ribbons"], []),
    "debris": (["debris"], ["trail"]),
    # Solid bodies (layer["solid"]): tumbling rocks, swords.
    "rock": (["rock"], []),
    "blade": (["blade"], []),
    "dust": ([], ["dust"]),
    "star": ([], ["star"]),
    "frost": (["frost"], []),
    "ground": (["ground"], []),
}


@functools.lru_cache(maxsize=1)
def materials():
    path = Path(__file__).with_name("data") / "vfx_effect_materials.json"
    return json.loads(path.read_text(encoding="utf8"))


def role(layer, graph):
    """Render only the mesh pass the author assigned to this layer."""
    if layer.get("texture"):
        return None
    return layer.get("solid") or layer.get("art")


class _Surface:
    def __init__(self):
        self.position, self.uv, self.detail = [], [], []

    def vertex(self, point, u, v, x, y, z):
        self.position.append(tuple(point))
        self.uv.append((u, v))
        self.detail.append((x, y, z))


def _p(x, y, z):
    return (x, y, z)


def crystal(cluster):
    """Ice prism, or a cluster of 15 (src/vfxArt/geometry.ts crystal)."""
    surface = _Surface()
    state = [39]

    def rand():
        state[0] = (1664525 * state[0] + 1013904223) & M32
        return state[0] / 4294967296

    def prism(at, h, r, lean, a, sides):
        def point(theta, radius, y):
            return (
                at[0] + math.cos(a) * y * lean + radius * math.cos(theta) * r,
                at[1] + h * y,
                at[2] + math.sin(a) * y * lean + radius * math.sin(theta) * r,
            )

        root, body, crown = [], [], []
        start = TAU * rand()
        for i in range(sides):
            theta = start + (TAU * (i + 0.21 * rand())) / sides
            root.append(point(theta, 0.56 + 0.22 * rand(), 0))
            body.append(point(theta + 0.14, 0.83 + 0.24 * rand(), 0.16 + rand() * 0.24))
            crown.append(point(theta + 0.03, 0.58 + 0.26 * rand(), 0.53 + rand() * 0.27))
        tip = point(start, 0.23, 1)

        def tri(a_, b, c, x, y, z):
            face = rand()
            surface.vertex(a_, h, face, 1, y, z)
            surface.vertex(b, h, face, x, 1, z)
            surface.vertex(c, h, face, x, y, 1)

        for i in range(sides):
            j = (i + 1) % sides
            tri(at, root[i], root[j], 1, 1, 1)
            tri(root[i], body[i], body[j], 1, 1, 0)
            tri(root[i], body[j], root[j], 0, 1, 1)
            tri(body[i], crown[i], body[j], 1, 1, 0)
            tri(crown[i], crown[j], body[j], 0, 1, 1)
            tri(crown[i], tip, crown[j], 0, 1, 0)

    prism((0, 0, 0), 1, 0.301 if cluster else 0.407, 0.06, 0.54, 6)
    if cluster:
        for i in range(14):
            a = i * 2.39996
            h = 0.38 + 0.19 * rand() if i < 2 else 0.044 + 0.23 * rand() ** 2
            r = 0.06 + 0.28 * rand()
            prism((math.cos(a) * r, 0, math.sin(a) * r), h, h * 0.24 + 0.045,
                  0.085 + h * (0.42 + 0.5 * rand()), a, 5 if i < 2 else 4)
    return surface


def _polar(a, r, z):
    return (math.cos(a) * r, math.sin(a) * r, z)


def disc():
    """The throat's rings laid flat (src/vfxArt/geometry.ts disc)."""
    mesh = throat()
    mesh.position = [(x, y, 0.0) for x, y, _z in mesh.position]
    return mesh


def throat():
    """Recessed aperture (src/vfxArt/geometry.ts throat)."""
    mesh = _Surface()

    def vertex(u, v):
        a = TAU * u
        h = (1 - v) ** 2
        r = 0.5 * h
        d = 0.31 * (1 - h ** 1.9)
        mesh.vertex(_polar(a, r, -d), u, v, 0, 0, 0)

    for i in range(96):
        for j in range(22):
            u, v, s, t = i / 96, j / 22, (i + 1) / 96, (j + 1) / 22
            for uu, vv in ((u, v), (s, v), (s, t), (u, v), (s, t), (u, t)):
                vertex(uu, vv)
    return mesh


def gate(outer):
    """Broken ornamental torus (src/vfxArt/geometry.ts gate)."""
    mesh = _Surface()

    def strip(start, length, count, kind, path):
        last = path(start, 0)
        for j in range(1, count + 1):
            t = j / count
            now = path(start + length * t, t)
            for k in range(len(now) - 1):
                def corner(q, i, u, k=k):
                    mesh.vertex(q[i], u, i / (len(q) - 1), kind, k, start)

                corner(last, k, t - 1 / count)
                corner(last, k + 1, t - 1 / count)
                corner(now, k, t)
                corner(now, k, t)
                corner(last, k + 1, t - 1 / count)
                corner(now, k + 1, t)
            last = now

    def band(r, h, w, kind):
        strip(0, TAU, 128, kind, lambda a, t: [_polar(a, r - w, h - w), _polar(a, r, h + w), _polar(a, r + w, h - w)])

    if not outer:
        band(0.457, 0.008, 0.009, 1)
        band(0.47, 0.016, 0.002, 1)
        band(0.508, 0.002, 0.003, 0)
    parts = 16 if outer else 12
    step = TAU / parts
    for i in range(parts):
        a = step * i
        rad = 0.521 if outer else 0.485
        width = 0.009 if outer else 0.017

        def body(angle, t):
            w = width * (0.72 + 0.34 * math.sin(math.pi * t))
            return [
                _polar(angle, rad - w, -0.018),
                _polar(angle, rad - w, 0.014),
                _polar(angle, rad - 0.57 * w, 0.022),
                _polar(angle, rad + 0.5 * w, 0.023),
                _polar(angle, rad + w, 0.011),
                _polar(angle, rad + w, -0.014),
                _polar(angle, rad - w, -0.018),
            ]

        strip(a + 0.079 * step, step * 0.842, 9, 0, body)
        for side in (-1, 1):
            def knot(angle, t, side=side):
                r = rad + side * width * 0.43 * math.sin(3 * math.pi * t)
                return [_polar(angle, r - 0.0017, 0.024), _polar(angle, r + 0.0017, 0.024)]

            strip(a + 0.1 * step, step * 0.8, 12, 1, knot)
        far = i % 3 == 0 and not outer
        fin = 0.11 if far else 0.027 if outer else 0.045
        length = 0.095 if far else 0.042
        for side in (-1, 1):
            def spike(angle, t):
                tip = rad + fin * (1 - t) ** 2
                return [
                    _polar(angle, rad - 0.012, 0.024),
                    _polar(angle, tip - 0.006, 0.048 - 0.019 * t),
                    _polar(angle, tip, 0.013),
                    _polar(angle, tip, -0.017),
                    _polar(angle, rad - 0.012, -0.008),
                ]

            strip(a, side * length, 5, 0, spike)

        def jewel(angle, t):
            h = 1 - abs(2 * t - 1)
            return [
                _polar(angle, rad + 0.011 - h * 0.037, 0.049),
                _polar(angle, rad + 0.011, 0.051 + 0.024 * h),
                _polar(angle, rad + 0.011 + h * fin * 0.52, 0.049),
            ]

        strip(a - length * 0.42, length * 0.84, 2, 2, jewel)
    return mesh


def ellipsoid(radius=0.7, depth=0.45, widths=48, heights=24):
    """three.js SphereGeometry(radius, widths, heights).scale(1, 1, depth), non-indexed."""
    mesh = _Surface()
    grid = []
    for iy in range(heights + 1):
        v = iy / heights
        row = []
        # three.js offsets the pole rows' u by half a segment.
        shift = 0.5 / widths if iy == 0 else -0.5 / widths if iy == heights else 0
        for ix in range(widths + 1):
            u = ix / widths
            x = -radius * math.cos(u * TAU) * math.sin(v * math.pi)
            y = radius * math.cos(v * math.pi)
            z = radius * math.sin(u * TAU) * math.sin(v * math.pi)
            row.append(((x, y, z * depth), (u + shift, 1 - v)))
        grid.append(row)
    for iy in range(heights):
        for ix in range(widths):
            a, b = grid[iy][ix + 1], grid[iy][ix]
            c, d = grid[iy + 1][ix], grid[iy + 1][ix + 1]
            tris = []
            if iy != 0:
                tris.append((a, b, d))
            if iy != heights - 1:
                tris.append((b, c, d))
            for tri in tris:
                for (point, (u, v)) in tri:
                    mesh.vertex(point, u, v, 0, 0, 0)
    return mesh


def plane():
    """three.js PlaneGeometry(1, 1) in XY, as triangles."""
    mesh = _Surface()
    corners = [((-0.5, 0.5, 0.0), (0, 1)), ((0.5, 0.5, 0.0), (1, 1)), ((-0.5, -0.5, 0.0), (0, 0)), ((0.5, -0.5, 0.0), (1, 0))]
    for index in (0, 2, 1, 2, 3, 1):
        point, (u, v) = corners[index]
        mesh.vertex(point, u, v, 0, 0, 0)
    return mesh


def _icosahedron(detail):
    """three.js IcosahedronGeometry(1, detail) positions, non-indexed (PolyhedronGeometry)."""
    t = (1 + math.sqrt(5)) / 2
    v = [-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0, 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1]
    idx = [0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
           3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1]
    out = []

    def lerp(a, b, k):
        return tuple(a[n] + (b[n] - a[n]) * k for n in range(3))

    for i in range(0, len(idx), 3):
        a, b, c = (tuple(v[3 * idx[i + n]:3 * idx[i + n] + 3]) for n in range(3))
        cols = detail + 1
        grid = []
        for i2 in range(cols + 1):
            aj, bj = lerp(a, c, i2 / cols), lerp(b, c, i2 / cols)
            rows = cols - i2
            grid.append([aj if (j == 0 and i2 == cols) else lerp(aj, bj, j / rows) for j in range(rows + 1)])
        for i2 in range(cols):
            for j in range(2 * (cols - i2) - 1):
                k = j // 2
                if j % 2 == 0:
                    out += [grid[i2][k + 1], grid[i2 + 1][k], grid[i2][k]]
                else:
                    out += [grid[i2][k + 1], grid[i2 + 1][k + 1], grid[i2 + 1][k]]
    normed = []
    for p_ in out:
        n = math.sqrt(sum(x * x for x in p_))
        normed.append(tuple(x / n for x in p_))
    return normed


def _js_round(x):
    return math.floor(x + 0.5)


def shield_plates(frequency):
    """Dual of a subdivided icosahedron: one fan per plate (src/vfxArt/geometry.ts shieldPlates)."""
    source = _icosahedron(frequency - 1)
    cells = {}
    for i in range(0, len(source), 3):
        tri = source[i:i + 3]
        c = [tri[0][n] + tri[1][n] + tri[2][n] for n in range(3)]
        cn = math.sqrt(sum(x * x for x in c))
        corner = tuple(x / cn for x in c)
        for normal in tri:
            key = ",".join(str(_js_round(n * 1e4)) for n in normal)
            if key not in cells:
                cells[key] = (normal, [])
            cells[key][1].append(corner)
    surface = _Surface()

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def norm(a):
        n = math.sqrt(sum(x * x for x in a)) or 1
        return tuple(x / n for x in a)

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    for n, corners in cells.values():
        u = norm(cross(n, corners[0]))
        v = cross(n, u)
        corners = sorted(corners, key=lambda c: math.atan2(dot(v, c), dot(u, c)))
        center = tuple(x * 0.985 for x in n)
        for j, a in enumerate(corners):
            b = corners[(j + 1) % len(corners)]
            surface.vertex(center, 0, 0, *n)
            surface.vertex(a, 1, -1, *n)
            surface.vertex(b, 1, 1, *n)
    return surface



def _facet(surface, a, b, c, face, centre=None):
    """One outward triangle: away from `centre`, else from the Y axis (facet() in geometry.ts)."""
    n = (
        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
    )
    out = [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3, (a[2] + b[2] + c[2]) / 3]
    centre = centre if centre is not None else (0.0, out[1], 0.0)
    out = [out[k] - centre[k] for k in range(3)]
    if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0:
        b, c = c, b
    surface.vertex(a, a[1] + 0.5, face, 1, 0, 0)
    surface.vertex(b, b[1] + 0.5, face, 0, 1, 0)
    surface.vertex(c, c[1] + 0.5, face, 0, 0, 1)


def rock():
    """A rock: a once-subdivided icosahedron with hashed radii (src/vfxArt/geometry.ts rock)."""
    surface = _Surface()
    state = [71]

    def rand():
        state[0] = (1664525 * state[0] + 1013904223) & M32
        return state[0] / 4294967296

    t = (1 + math.sqrt(5)) / 2
    corners = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
               (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]

    def norm(v):
        length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        return (v[0] / length, v[1] / length, v[2] / length)

    unit = [norm(c) for c in corners]
    middle = {}

    def half(a, b):
        key = (min(a, b), max(a, b))
        if key not in middle:
            middle[key] = len(unit)
            unit.append(norm(tuple(unit[a][k] + unit[b][k] for k in range(3))))
        return middle[key]

    fine = []
    for a, b, c in faces:
        ab, bc, ca = half(a, b), half(b, c), half(c, a)
        fine += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    points = []
    for u in unit:
        r = 0.5 * (0.76 + 0.36 * rand())
        points.append((u[0] * r, u[1] * r * 0.84, u[2] * r))
    for a, b, c in fine:
        _facet(surface, points[a], points[b], points[c], rand(), (0.0, 0.0, 0.0))
    return surface


def blade():
    """A sword along +Y, centred (src/vfxArt/geometry.ts blade)."""
    surface = _Surface()

    def box(x0, x1, y0, y1, z0, z1, face):
        c = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        for a, b, d, e in ((0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)):
            centre = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
            _facet(surface, c[a], c[b], c[d], face, centre)
            _facet(surface, c[a], c[d], c[e], face, centre)

    box(-0.06, 0.06, -0.5, -0.43, -0.06, 0.06, 0.1)
    box(-0.035, 0.035, -0.43, -0.2, -0.035, 0.035, 0.3)
    box(-0.5, 0.5, -0.2, -0.155, -0.07, 0.07, 0.5)
    rows = [(-0.155, 0.17, 0.035), (0.3, 0.14, 0.03), (0.44, 0.07, 0.016)]

    def ring(row):
        y, w, d = row
        return [(w, y, 0), (0, y, d), (-w, y, 0), (0, y, -d)]

    for r in range(len(rows) - 1):
        lo, hi = ring(rows[r]), ring(rows[r + 1])
        for k in range(4):
            j = (k + 1) % 4
            _facet(surface, lo[k], lo[j], hi[j], 0.7 + 0.1 * r)
            _facet(surface, lo[k], hi[j], hi[k], 0.7 + 0.1 * r)
    tip, last = (0, 0.5, 0), ring(rows[-1])
    for k in range(4):
        _facet(surface, last[k], last[(k + 1) % 4], tip, 0.95)
    return surface

GEOMETRY = {
    "cluster": lambda: crystal(True),
    "ice": lambda: crystal(False),
    "debris": lambda: crystal(False),
    "rock": rock,
    "blade": blade,
    "throat": throat,
    "disc": disc,
    "ribbons": disc,
    "gate": lambda: gate(False),
    "outer": lambda: gate(True),
    "aura": ellipsoid,
    "lens": lambda: ellipsoid(0.5, 1, 56, 36),
    "air": lambda: ellipsoid(0.595, 1, 56, 36),
    "horizon": lambda: ellipsoid(0.157, 1, 56, 36),
    "frost": plane,
    "ground": plane,
}
for _f in range(1, 9):
    GEOMETRY[f"plates{_f}"] = (lambda f: lambda: shield_plates(f))(_f)


@functools.lru_cache(maxsize=None)
def geometry(name):
    """Welded, indexed mesh: (positions, uvs, details, indices) as flat lists."""
    surface = GEOMETRY[name]()
    seen, positions, uvs, details, indices = {}, [], [], [], []
    for p, t, d in zip(surface.position, surface.uv, surface.detail):
        key = (tuple(round(v, 6) for v in p), tuple(round(v, 6) for v in t), tuple(round(v, 6) for v in d))
        index = seen.get(key)
        if index is None:
            index = seen[key] = len(seen)
            positions.extend(p)
            uvs.extend(t)
            details.extend(d)
        indices.append(index)
    return positions, uvs, details, indices


def _quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def _axis_angle(axis, angle):
    s = math.sin(angle / 2)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2))


FLAT = _axis_angle((1, 0, 0), -math.pi / 2)


def _euler(order, x, y, z):
    """three.js Quaternion.setFromEuler for orders XYZ and YXZ."""
    qx, qy, qz = _axis_angle((1, 0, 0), x), _axis_angle((0, 1, 0), y), _axis_angle((0, 0, 1), z)
    if order == "XYZ":
        return _quat_mul(_quat_mul(qx, qy), qz)
    return _quat_mul(_quat_mul(qy, qx), qz)


def _pose(yaw, vertical, direction):
    """The design quad's rotation as src/vfxDesign.ts sets it: Euler XYZ (upright, yaw, 0),
    then turned about world Y by the particle's travel azimuth (advect layers)."""
    q = _axis_angle((0, 1, 0), yaw)
    if vertical:
        q = _quat_mul(_axis_angle((1, 0, 0), math.pi / 2), q)
    if direction is not None:
        q = _quat_mul(_axis_angle((0, 1, 0), direction), q)
    return q


def direction_of(part, f, i, count):
    """The world-Y turn of instance i at frame f that src/vfxDesign.ts gives a design quad (not a
    camera-facing sprite): an advect particle's travel azimuth (one per frame and instance), or
    the fixed fan of a volumetric motion (vfx_flow.orientations, one per instance); else None."""
    azimuth = part.get("azimuth")
    if not azimuth or part.get("kind") == "sprite":
        return None
    if len(azimuth) > count:
        return azimuth[f * count + i]
    return azimuth[i] if i < len(azimuth) else None


def instance(pass_name, design, i, sample, vertical, size=1.0, phase=0.0, direction=None):
    """Translation, rotation (x, y, z, w) and scale of one art instance, in design radii.

    `sample` is the design pose (x, y, z, yaw, w, h); same rules as artInstance() in
    src/vfxArt.ts (`size` is the layer's size parameter, `phase` its clock, `direction`
    the travel azimuth of an advect particle, which the workshop turns its quad by)."""
    x, y, z, yaw, w, h = sample[:6]
    offset = (i * 0.754877666 + design["seed"] * 0.175) % 1
    if pass_name.startswith("plates"):
        q = _pose(yaw, vertical, direction)
        return (x, y - 0.009, z), _quat_mul(q, FLAT), (0.661 * size,) * 3
    if pass_name == "rock":
        # A chunk as big as the quad's area, tumbling with the distance it has travelled so
        # that a chunk that has landed lies still (artInstance in src/vfxArt.ts).
        size = 1.2 * math.sqrt(w * h) * (0.75 + 0.5 * offset)
        scale = (size * (0.8 + 0.4 * abs(math.sin(i * 2.44))), size * (0.8 + 0.4 * abs(math.sin(i * 5.6))),
                 size * (0.8 + 0.4 * abs(math.cos(i * 4.27))))
        q = _euler("XYZ", offset * TAU + 3.1 * y + 1.7 * x, offset * 19 + 2.3 * z - 1.3 * x, 2.9 * z + 1.1 * y)
        return (x, y, z), q, scale
    if pass_name in ("ice", "disc", "horizon", "ribbons", "debris", "trail", "dust"):
        q = _pose(yaw, vertical, direction)
        q = _quat_mul(q, FLAT)
        sx, sy, sz = w, h, w
        px, py, pz = x, y, z
        if pass_name == "ice":
            d = _rotate(q, (0, -0.5 * sy, 0))
            return (px + d[0], py + d[1], pz + d[2]), q, (sx, sy, sz)
        if pass_name in ("disc", "horizon", "ribbons"):
            return (px, py + (0.29 if pass_name == "ribbons" else 0.37), pz), q, (sx, sy, sz)
        px *= 1.39
        pz *= 1.39
        if pass_name == "dust":
            return (px, py, pz), q, (sx * 1.72, sy * 1.72, sz * 1.72)
        k = 0.16 + 0.57 * offset * offset
        sx, sy, sz = sx * k, sy * k, sz * k
        sx *= 0.61 + 0.58 * abs(math.sin(i * 2.44))
        sz *= 0.52 + 0.55 * abs(math.cos(i * 4.27))
        sy *= 0.76 + 0.62 * abs(math.sin(i * 5.6))
        q = _euler("XYZ", offset * TAU + phase * TAU, offset * 19 + phase * TAU * 2, phase * TAU)
        if pass_name == "debris":
            d = _rotate(q, (0, -0.5 * sy, 0))
            px, py, pz = px + d[0], py + d[1], pz + d[2]
        return (px, py, pz), q, (sx, sy, sz)
    if pass_name == "cluster":
        azimuth = math.atan2(x, z)
        lean = 0.12 + offset * 0.49
        radius = math.hypot(x, z)
        root = max(0.0, radius - (0.46 - 0.35 * offset) * h)
        position = (math.sin(azimuth) * root, 0.015, math.cos(azimuth) * root)
        # Euler YXZ (lean about X, azimuth about Y), then a spin about the growth axis.
        q = _quat_mul(_axis_angle((0, 1, 0), azimuth), _axis_angle((1, 0, 0), lean))
        q = _quat_mul(q, _axis_angle((0, 1, 0), offset * TAU))
        return position, q, (w, h * (1.26 - 0.47 * offset), w)
    # Euler XYZ (upright, yaw, 0) of the design quad, then into XY with depth = width.
    q = _pose(yaw, vertical, direction)
    return (x, y, z), _quat_mul(q, FLAT), (w, h, w)


def _rotate(q, v):
    x, y, z, w = q
    # v' = v + 2w (q x v) + 2 q x (q x v)
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    cx2, cy2, cz2 = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (v[0] + 2 * (w * cx + cx2), v[1] + 2 * (w * cy + cy2), v[2] + 2 * (w * cz + cz2))


MOTES = 128
SHELLS = ((-2, 0.35), (-1, 0.6), (1, 0.6), (2, 0.35))


def motes_visible(graph):
    return not graph["design"].get("excludeParticles")


def mote_rows(phase, transforms):
    """Orbiting grains around a gate (vfxArt shaders ORBIT) as sprite poses for one frame:
    (x, y, z, 0, w, h) in design radii per gate instance and grain."""
    rows = []
    for position, q, scale in transforms:
        for m in range(MOTES):
            dx, dy, dz = m / MOTES, (m * 0.754877666) % 1, (m * 0.56984029) % 1
            life = (phase + dy) % 1
            a = TAU * (dx + phase + 0.067 * math.sin(TAU * (phase + dz)))
            r = 0.46 + 0.036 * dz + 0.162 * life * life
            local = (r * math.cos(a) * scale[0], r * math.sin(a) * scale[1], 0.094 * math.sin(dy * 28 + TAU * phase) * scale[2])
            p = _rotate(q, local)
            size = 2 * scale[0] * (0.0025 + 0.012 * dy ** 4) * math.sin(math.pi * life)
            rows.append((position[0] + p[0], position[1] + p[1], position[2] + p[2], 0.0, max(0.0, size), max(0.0, size)))
    return rows


def mote_png():
    """The grain picture (vfxArt shaders orbit): soft core and a small cross glint."""
    from io import BytesIO

    from PIL import Image

    size = 64
    img = Image.new("RGBA", (size, size))
    pixels = []
    for y in range(size):
        for x in range(size):
            sx, sy = (x + 0.5) / size * 2 - 1, (y + 0.5) / size * 2 - 1
            r = math.hypot(sx, sy)
            bell = lambda v: 2 ** (-v * v)
            glint = bell(sx * 11) * bell(sy * 1.9) + bell(sy * 13) * bell(sx * 2)
            pixels.append((255, 255, 255, round(255 * min(1.0, bell(r * 2.3) + glint * 0.58))))
    img.putdata(pixels)
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def noise_id(i, seed):
    """Per-piece random in [0, 1) (noiseId(gl_InstanceID + 13.81) of the old programs)."""
    x = 0.06711 * (i + 13.81) + 0.00584 * seed
    y = 52.982 * (x - math.floor(x))
    return y - math.floor(y)


def piece_sprites(kind, transforms, phase, seed):
    """Sparkles (star, flickering with the clock) and dust: one sprite per art piece,
    (x, y, z, width, height, opacity); same as pieceSprites() in src/vfxArt/particles.ts."""
    out = []
    for i, (position, _q, scale) in enumerate(transforms):
        flicker = 0.73 + 0.27 * math.cos(TAU * (noise_id(i, seed) + phase)) if kind == "star" else 1.0
        out.append((*position, scale[0], scale[1], flicker))
    return out


def debris_trail(transform, i, seed, radius):
    """Trail behind one tumbling piece, head first (debrisTrail() in particles.ts)."""
    position, _q, scale = transform
    reach = (0.49 - 0.17 * noise_id(i, seed)) * min(1.0, scale[0] * radius * 9)
    points, width = [], []
    for k in range(13):
        u = k / 12
        lag = u * reach
        c, s = math.cos(lag), math.sin(lag)
        shrink = 1 - 0.26 * lag
        x, y, z = position
        points.append(((c * x - s * z) * shrink, y - lag * 0.13, (s * x + c * z) * shrink))
        width.append(scale[0] * (0.57 - 0.49 * u))
    return points, width


def _png(size, pixel):
    from io import BytesIO

    from PIL import Image

    w, h = size
    img = Image.new("RGBA", (w, h))
    img.putdata([pixel((x + 0.5) / w, (y + 0.5) / h) for y in range(h) for x in range(w)])
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def _bell(v):
    return 2 ** (-v * v)


def star_png():
    """Sparkle (old star program): bright core, four rays, soft halo; white."""
    def pixel(u, v):
        x, y = u * 2 - 1, v * 2 - 1
        r = math.hypot(x, y)
        rays = _bell(x * 14) * _bell(y * 2.5) + _bell(y * 17) * _bell(x * 3)
        return (255, 255, 255, round(255 * min(1.0, _bell(r * 9) + rays * 0.68 + 0.23 * _bell(r * 2.42))))
    return _png((64, 64), pixel)


def dust_png():
    """Dust wisp (old dust program): its opacity from the current field."""
    from PIL import Image

    with Image.open(ROOT / "current.png") as im:
        field_img = im.convert("RGB")
    fw, fh = field_img.size
    data = field_img.load()

    def pixel(u, v):
        # three samples with v = 0 at the image bottom; st * 0.59 (id 0, clock 0).
        fx = int((u * 0.59) % 1 * fw) % fw
        fy = int((1 - (v * 0.59) % 1) * fh) % fh
        r, g, b = data[fx, fy]
        x, y = u * 2 - 1, v * 2 - 1
        a = (r / 255 * 0.62 + g / 255 * 0.22) * _bell(math.hypot(x, y) * 1.76)
        # White: the colour is mix(deep, paint, 0.5) for the whole wisp (the old
        # program varied it with the field's blue channel).
        return (255, 255, 255, round(255 * min(1.0, a)))

    return _png((64, 64), pixel)


def trail_png():
    """Debris trail strip (old trail program): u across, v along with the head at the
    top: a soft core fading as (1 - along)^2 toward the tail."""
    def pixel(u, v):
        along = 1 - v  # image rows start at the top (the head)
        return (255, 255, 255, round(255 * _bell((u - 0.5) * 5) * along * along))
    return _png((32, 64), pixel)


PARTICLE_PICTURES = {"mote": mote_png, "star": star_png, "dust": dust_png, "trail": trail_png}
