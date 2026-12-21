"""How a design layer is drawn so it has depth from every side (Python twin of src/vfxForms.ts).

The workshop draws each layer as a ground quad, an upright quad with depth shells, a
camera-facing sprite, a two-point axial quad, or a ribbon (bolt, slash, trail) widened
across the view. The engine export carries the same decision and, for ribbons, the same
polylines. Every generator is plain arithmetic on the pose and a 32-bit integer hash so
both sides give the same numbers; tests/backend/test_vfx_forms.py checks this module
against golden vectors written by tests/vfx-forms-golden.mjs from the TypeScript.
"""

import functools
import json
import math
from pathlib import Path

TAU = math.pi * 2
M32 = 0xFFFFFFFF

# Depth shells of standing surfaces: offsets along the normal in steps of 2% of the
# quad's larger side, and their opacity. The middle quad (offset 0, opacity 1) is the
# instance itself. A camera-facing glow of 0.55 x that side at 0.3 opacity sits at the centre.
SHELLS = ((-2, 0.35), (-1, 0.6), (1, 0.6), (2, 0.35))
SHELL_STEP = 0.02
GLOW_SCALE = 0.55
GLOW_OPACITY = 0.3
# Trails look back over the previous 24 frames; samples further apart than GAP end them.
TRAIL_FRAMES = 24
TRAIL_GAP = 0.3


@functools.lru_cache(maxsize=1)
def table():
    path = Path(__file__).with_name("data") / "vfx_layer_forms.json"
    data = json.loads(path.read_text(encoding="utf8"))
    return {k: (set(v) if isinstance(v, list) else v) for k, v in data.items()}


def layer_form(layer):
    """{"kind": ground|upright|particle|sprite|ribbon, "path": straight|trail|bolt|slash}."""
    t = table()
    shape, motion = layer.get("shape") or "", layer.get("motion") or ""
    if not motion:
        return {"kind": "ground"}
    if motion == "advect":
        return {"kind": "particle"}
    if motion in t["groundMotions"]:
        return {"kind": "ground"}
    if motion in t["surfaceMotions"] and shape in t["surfaceShapes"]:
        return {"kind": "upright"}
    if motion in t["sheetMotions"] and (shape in t["lineShapes"] or shape in t["surfaceShapes"]):
        return {"kind": "upright"}
    if motion in t["spriteMotions"]:
        return {"kind": "sprite"}
    if shape in t["lineShapes"]:
        if shape in t["jaggedShapes"]:
            return {"kind": "ribbon", "path": "bolt"}
        if motion in t["slashMotions"]:
            return {"kind": "ribbon", "path": "slash"}
        if motion in t["travelMotions"]:
            return {"kind": "ribbon", "path": "trail"}
        return {"kind": "ribbon", "path": "straight"}
    return {"kind": "sprite"}


def facing(form):
    """Vertex mode of the instanced quads: 0 world-fixed, 1 axial, 2 sprite."""
    if form["kind"] == "particle" or (form["kind"] == "ribbon" and form["path"] == "straight"):
        return 1
    return 2 if form["kind"] == "sprite" else 0


def faces(layer, form):
    """Sprites and ribbons of an upright face (front) turn as a whole toward the camera."""
    return form["kind"] in ("sprite", "ribbon") and (layer.get("motion") or "") in table()["faceMotions"]


def strip_kind(shape):
    return table()["proceduralStrips"].get(shape)


def strip_name(layer, path):
    """Exported picture of a ribbon layer: strip_<core|edge|streak>, or None for a custom one."""
    if (layer.get("texture") or {}).get("url"):
        return None
    return "strip_" + ("streak" if path == "trail" else strip_kind(layer.get("shape")) or "core")


def _u32(x):
    # JavaScript ToUint32 of a double: truncate, then wrap modulo 2^32.
    return int(math.trunc(x)) & M32


def _imul(a, b):
    return (a * b) & M32


def hash(a, b=0, c=0, d=0):
    """32-bit integer hash (lowbias32) in [0, 1); same bits as hash() in src/vfxForms.ts."""
    h = (
        _u32(a * 0x9E3779B1)
        ^ _u32(b * 0x85EBCA77)
        ^ _u32(c * 0xC2B2AE3D)
        ^ _u32(d * 0x27D4EB2F)
    )
    h = _imul(h ^ (h >> 16), 0x7FEB352D)
    h = _imul(h ^ (h >> 15), 0x846CA68B)
    h ^= h >> 16
    return h / 4294967296


def axis_of(angle, upright):
    """Unit vector of the quad's long axis (texture top); upright quads tilt in XY."""
    if upright:
        return (-math.sin(angle), math.cos(angle), 0.0)
    return (-math.sin(angle), 0.0, -math.cos(angle))


def bolt(center, axis, length, width, seed, instance, key, structure=None):
    """Lightning: main channel with drift and jags, plus 2-3 tapering branches. `structure`
    (layer["bolt"]): branches, reach (branch length / channel), top (extra channel above,
    design radii; the bottom stays) and a width factor, as bolt() in src/vfxForms.ts."""
    structure = structure or {}
    ax, ay, az = axis
    top = structure.get("top", 0)
    if top > 0:
        center = (center[0] + ax * top / 2, center[1] + ay * top / 2, center[2] + az * top / 2)
        length += top
    width *= structure.get("width", 1)
    near = abs(ax) > 0.9
    u = (-az, 0.0, ax) if near else (0.0, az, -ay)
    un = math.hypot(*u) or 1
    u = (u[0] / un, u[1] / un, u[2] / un)
    v = (ay * u[2] - az * u[1], az * u[0] - ax * u[2], ax * u[1] - ay * u[0])

    def r(j, k):
        return hash(seed, instance * 97 + j, key, k)

    def sr(j, k):
        return 2 * r(j, k) - 1

    def off(p, q):
        return (u[0] * p + v[0] * q, u[1] * p + v[1] * q, u[2] * p + v[2] * q)

    fu, fv = 0.07 * length * sr(0, 1), 0.07 * length * sr(0, 2)
    pu, pv = r(0, 3) * 6.283, r(0, 4) * 6.283
    steps = 16
    main, mw = [], []
    for j in range(steps + 1):
        s = j / steps
        along = (0.5 - s) * length
        env = math.sin(math.pi * s)
        jag = 0 if j in (0, steps) else 0.035 * length
        o = off(
            fu * env * math.sin(math.pi * s + pu) + jag * sr(j, 5),
            fv * env * math.sin(math.pi * s + pv) + jag * sr(j, 6),
        )
        main.append(
            (center[0] + ax * along + o[0], center[1] + ay * along + o[1], center[2] + az * along + o[2])
        )
        mw.append(width * (1 - 0.4 * s) * min(1, s * 12 + 0.25))
    out = [(main, mw)]
    branches = structure["branches"] if "branches" in structure else 2 + math.floor(r(1, 7) * 2)
    for b in range(branches):
        start_index = 4 + math.floor(r(2 + b, 8) * 9)
        start = main[start_index]
        tilt = (35 + 20 * r(2 + b, 9)) * (math.pi / 180)
        turn = r(2 + b, 10) * 6.283
        side = off(math.cos(turn), math.sin(turn))
        ct, st = math.cos(tilt), math.sin(tilt)
        direction = (-ax * ct + side[0] * st, -ay * ct + side[1] * st, -az * ct + side[2] * st)
        reach = structure.get("reach")
        span = (0.16 + 0.14 * r(2 + b, 11) if reach is None else reach * (0.75 + 0.5 * r(2 + b, 11))) * length
        # Longer branches get more jags; their hashes use their own range.
        n = 6 if reach is None else max(6, math.floor(reach * 24 + 0.5))
        at = 20 + b * 8 if reach is None else 20 + b * 40
        points, w = [], []
        for j in range(n + 1):
            s = j / n
            o = (
                off(0.02 * length * sr(at + j, 12), 0.02 * length * sr(at + j, 13))
                if j
                else (0.0, 0.0, 0.0)
            )
            points.append(tuple(start[k] + direction[k] * span * s + o[k] for k in range(3)))
            w.append(mw[start_index] * 0.45 * (1 - s))
        out.append((points, w))
    return out


def slash_arc(center, axis, length, width, instance):
    """Slash: thin crescent whose chord is the axis, leaning 60 degrees out of the plane."""
    ax, ay, az = axis
    px, py = ay, -ax
    lean = -1 if instance % 2 else 1
    b = (px * 0.5, py * 0.5, 0.866 * lean)
    radius, span = 0.62 * length, 1.9
    sag = math.cos(span / 2)
    points, w = [], []
    n = 19
    for j in range(n + 1):
        s = j / n
        th = (s - 0.5) * span
        along = radius * math.sin(th)
        out = radius * (math.cos(th) - sag)
        points.append(
            (center[0] + ax * along + b[0] * out, center[1] + ay * along + b[1] * out, center[2] + az * along + b[2] * out)
        )
        w.append(width * math.sin(math.pi * s) ** 1.3 * (0.75 + 0.25 * s))
    return points, w


def trail(history, length, width, gap):
    """Trail: the recent path, newest first, clipped to `length`; a jump over `gap` ends it."""
    points, along = [tuple(history[0])], [0.0]
    total = 0.0
    k = 1
    while k < len(history) and total < length:
        a, b = points[-1], history[k]
        d = math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        if d > gap:
            break
        p = tuple(b)
        if total + d > length:
            s = (length - total) / d
            p = (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s, a[2] + (b[2] - a[2]) * s)
        total += min(d, length - total)
        points.append(p)
        along.append(total)
        k += 1
    w = [width * (1 - 0.8 * (d / total if total > 0 else 0)) for d in along]
    return points, w


def ribbon_lines(path, d, layer, count, f, at, clock):
    """Same as ribbonLines() in src/vfxDesign.ts: returns lines(i, pose) for frame f.

    `at(i, c)` is the instance pose for clock `c`; `clock(frame)` gives the clock of a
    whole frame. Poses carry design radii; w and h already include the opacity gain.
    """
    from . import vfx_motion as moving

    upright = layer.get("motion") in moving.VERTICAL
    history = []
    if path == "trail":
        for k in range(TRAIL_FRAMES):
            back = f - (k + 1)
            history.append(clock(back % d["frames"] if d["loop"] else max(0, back)))

    def strike(i):
        return math.floor((f + 4 * i / count) / 4)

    def lines(i, p):
        x, y, z, yaw, w, h = p[:6]
        if not (w > 1e-5 and h > 1e-5):
            return []
        if path == "bolt":
            apart = 1 if count > 1 and math.hypot(x, z) < 0.05 else 0
            turn = TAU * (i / count + 0.37 * d["seed"])
            ring = (x + apart * 0.22 * h * math.sin(turn), y, z + apart * 0.22 * h * math.cos(turn))
            return bolt(ring, axis_of(yaw, upright), h, 0.6 * w, d["seed"], i, strike(i), layer.get("bolt"))
        if path == "slash":
            return [slash_arc((x, y, z), axis_of(yaw, upright), h, 0.22 * w, i)]
        past = [at(i, c)[:3] for c in history]
        return [trail([(x, y, z), *past], h, w, TRAIL_GAP)]

    return lines


def strip_alpha(kind):
    """Alpha rows (bottom row first, v = 0 at the tail) of the procedural strip pictures."""
    w, h = 64, 32 if kind == "streak" else 4
    rows = []
    for y in range(h):
        along = (y + 0.5) / h
        row = []
        for x in range(w):
            u = (x + 0.5) / w
            dd = abs(u - 0.5) * 2
            if kind == "core":
                a = (math.exp(-((dd / 0.056) ** 2)) + 0.38 * math.exp(-((dd / 0.24) ** 2))
                     + 0.04 * math.exp(-((dd / 0.47) ** 2))) * (1-dd*dd)**2
            elif kind == "edge":
                a = (
                    math.exp(-(((u - 0.1) / 0.03) ** 2))
                    if u < 0.1
                    else math.exp(-(((u - 0.1) / 0.035) ** 2)) + 0.5 * (1 - u) ** 1.6
                )
            else:
                a = (math.exp(-((dd / 0.14) ** 2)) + 0.4 * math.exp(-((dd / 0.6) ** 2))) * along**1.4
            row.append(round(255 * min(1, a)))
        rows.append(row)
    return rows


def strip_png(kind):
    """White strip picture with the alpha above, as PNG bytes (top row = head, v = 1)."""
    from io import BytesIO

    from PIL import Image

    rows = strip_alpha(kind)
    img = Image.new("RGBA", (len(rows[0]), len(rows)))
    # Three's DataTexture puts row 0 at v = 0; image files start at the top (v = 1).
    img.putdata([(255, 255, 255, a) for row in reversed(rows) for a in row])
    out = BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()
