"""Declared joints of a multi-part asset: validation, the motion sweep and a poses sheet, in glTF world metres."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from .stage_quality import load_stage_thresholds
from .store import Problem
from .workflow import procs

TYPES = ("hinge", "spin", "slide", "fixed")
_JOINT_CFG = load_stage_thresholds("joints")
# Overlap that grows by less than this share of the smaller solid is a graze, not a collision.
GRAZE = float(_JOINT_CFG.get("maxGrazeVolumePct", 0.5))
PIVOT_AXIS_TOL = float(_JOINT_CFG.get("pivotOnAxisTolMeters", 0.02))
ORIGIN_BOX_REL_TOL = float(_JOINT_CFG.get("originBoxRelTol", 0.15))
STEP_DEGREES = 5.0
SLIDE_STEPS = 24
# Measured on a 6-part prop with four moving joints, 8 shared cores under load: 0.2-0.7 s at 4k triangles,
# 2.4 s at 24k, 3-4 s at 74k, nearly all of it in booleans. The surface sweep of open meshes, same sampling: 1.8 s for
# a 36k-triangle chest with three hinges, 3.5 s for a 39k-triangle cannon with four spinning wheels, under load 10 on
# 8 cores. Past the budget a joint is unverified, not failed.
SECONDS = 10.0
MAX_POSES = 6  # one picture that a model can still read; every joint is checked, drawn or not
# Modelling frame of the single-concept scripts (X right, Y rear, Z up) to glTF world: (x, y, z) -> (x, z, -y).
_FRAME = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])
_LETTERS = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
_REASONS = {
    "invalid_mesh": "a part it moves or meets has unusable triangles",
    "time_budget": "the motion check ran out of time",
    "missing_part": "the part is not in the model",
}


def _numbers(value, count):
    return (isinstance(value, (list, tuple)) and len(value) == count
            and all(type(v) in (int, float) and math.isfinite(v) for v in value))


def declare(raw, names, *, modelling=False, spin_axes=None):
    """Validated joints in glTF world, parents before children. origin is absent when it defaults to the pivot."""
    names = list(names)
    if not isinstance(raw, dict):
        raise Problem(422, "joints maps part names to {type, axis, range, origin, parent}")
    frame = _FRAME if modelling else np.eye(3)
    specs = {}
    for name, spec in raw.items():
        if name not in names:
            raise Problem(422, f"joints names {name!r}, which is not a part. Parts: {', '.join(names)}")
        if not isinstance(spec, dict) or spec.get("type") not in TYPES:
            raise Problem(422, f"{name}: type is hinge, spin, slide or fixed")
        if unknown := set(spec) - {"type", "axis", "range", "origin", "parent", "asked"}:
            raise Problem(422, f"{name}: unknown joint fields {sorted(unknown)}")
        kind, parent = spec["type"], spec.get("parent")
        if parent is not None and (parent not in names or parent == name):
            raise Problem(422, f"{name}: parent must be another part")
        if kind == "fixed":
            if set(spec) - {"type", "parent"} or parent is None:
                raise Problem(422, f"{name}: a fixed joint has no motion of its own and only takes a parent to follow")
            specs[name] = {"name": name, "type": "fixed", "parent": parent}
            continue
        axis = spec.get("axis")
        vec = np.array(_LETTERS[axis]) if isinstance(axis, str) and axis in _LETTERS else (
            np.array(axis, float) if _numbers(axis, 3) else None)
        if vec is None or np.linalg.norm(vec) < 1e-9:
            raise Problem(422, f'{name}: axis is "X", "Y", "Z" or three numbers that are not all zero')
        record = {"name": name, "type": kind, "axis": [round(float(v), 9) + 0.0 for v in frame @ vec / np.linalg.norm(vec)],
                  "parent": parent}
        if kind == "spin":
            if "range" in spec:
                raise Problem(422, f"{name}: spin turns without limits and takes no range. A limited turn is a hinge")
            record["declaredRange"] = [0, 360]
        else:
            r = spec.get("range")
            unit = "degrees" if kind == "hinge" else "metres"
            if not _numbers(r, 2) or not r[0] <= 0 <= r[1] or not r[0] < r[1] or (kind == "hinge" and r[1] - r[0] > 360):
                raise Problem(422, f"{name}: range is [low, high] in {unit} with low <= 0 <= high and low < high"
                                   + (", spanning at most 360" if kind == "hinge" else "") + ". The modelled pose is 0")
            record["declaredRange"] = list(r)
        if "asked" in spec:
            if type(spec["asked"]) is not bool:
                raise Problem(422, f"{name}: asked is true or false")
            record["asked"] = spec["asked"]
        origin = spec.get("origin")
        if origin is not None and kind != "slide":
            if not _numbers(origin, 3):
                raise Problem(422, f"{name}: origin is a point [x, y, z] on the axis")
            record["origin"] = [float(v) + 0.0 for v in frame @ np.array(origin, float)]
        specs[name] = record
    for name, letter in (spin_axes or {}).items():
        if name in specs:
            raise Problem(422, f"{name} is in both spin_axes and joints. Declare it once, in joints")
        specs[name] = {"name": name, "type": "spin", "axis": list(_LETTERS[letter]), "parent": None,
                       "declaredRange": [0, 360]}
    depth = {}
    for name in specs:
        seen, at = [name], specs[name]["parent"]
        while at in specs:
            if at in seen:
                raise Problem(422, "joint parents form a loop: " + " -> ".join([*seen, at]))
            seen.append(at)
            at = specs[at]["parent"]
        depth[name] = len(seen)
    return [specs[n] for n in sorted(specs, key=depth.get)]


def status(records):
    if not records:
        return "none"
    return "partial" if any(r["type"] != "fixed" and not r["verified"] for r in records) else "ready"


def _narrow(record):
    """A range nobody asked for is a guess of the design. What is free of collisions replaces it, unless nothing is."""
    low, high = record["range"]
    if record.get("asked") is False and record["hits"] and record["type"] != "spin" and high > low:
        record.update(narrowedFrom=record["declaredRange"], declaredRange=[low, high], narrowedHits=record["hits"], hits=[])


def keeps_range(before, after):
    """Whether a moved part still has the same declaration, and no less of it where it is narrowed."""
    def wanted(r):
        return r.get("narrowedFrom") or r.get("declaredRange")

    if wanted(before) != wanted(after):
        return False
    if "narrowedFrom" not in after:
        return True
    return ("narrowedFrom" in before and after["range"][0] <= before["range"][0] + 1e-6
            and after["range"][1] >= before["range"][1] - 1e-6)


def package(records):
    """The joints.json entries: the clear range ships, the declared one only where they differ."""
    out = []
    for r in records:
        if r["type"] == "fixed":
            out.append({k: r[k] for k in ("name", "type", "parent")})
            continue
        row = {k: r[k] for k in ("name", "type", "axis", "origin")}
        declared = r.get("narrowedFrom") or r["declaredRange"]
        differs = [float(v) for v in r["range"]] != [float(v) for v in declared]
        if r["type"] != "spin" or differs:
            row["range"] = r["range"]
        if differs:
            row["declaredRange"] = declared
        if "narrowedFrom" in r:  # the next check of the shipped model may reduce it too
            row["asked"] = False
        out.append({**row, "parent": r["parent"], "verified": r["verified"]})
    return out


class _Body:
    def __init__(self, blocks):
        n, points, faces = 0, [], []
        for prim in blocks:
            points.append(prim.points)
            faces.append(prim.indices.astype(np.int64) + n)
            n += len(prim.points)
        self.xyz = np.vstack(points).astype(np.float64)
        self.faces = np.vstack(faces)
        self.used = self.xyz[np.unique(self.faces)]
        self.lo, self.hi = self.used.min(0), self.used.max(0)
        self._solid = False
        self.bvh = None
        from .mesh_clearance import _geometry_key
        self.key = _geometry_key(self.xyz,self.faces)

    def solid(self):
        if self._solid is False:
            from .mesh_clearance import _solid, _geometry_for

            self._solid = _geometry_for(self.key,"solid",_solid,self.xyz, self.faces)
        return self._solid

    def surface(self):
        """The fcl tree and seam-welded corner ids the surface sweep needs."""
        if self.bvh is None:
            from .mesh_clearance import _bvh, _geometry_for, _weld

            if not np.isfinite(self.xyz).all():
                raise _Unknown("invalid_mesh")
            self.bvh = _geometry_for(self.key,"surface",_bvh,self.xyz, self.faces)
            self.welded = _weld(self.xyz)[1][self.faces]
        return self


def _matrix(record, value):
    axis = np.asarray(record["axis"], float)
    if record["type"] == "slide":
        return np.hstack([np.eye(3), (axis * value)[:, None]])
    t = math.radians(value)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + math.sin(t) * k + (1 - math.cos(t)) * k @ k
    origin = np.asarray(record["origin"], float)
    return np.hstack([rot, (origin - rot @ origin)[:, None]])


def _swept(record, body):
    """Bounds of everything the part passes through over its declared travel."""
    lo, hi = record["declaredRange"]
    axis = np.asarray(record["axis"], float)
    if record["type"] == "slide":
        return np.minimum(body.lo + axis * lo, body.lo + axis * hi), np.maximum(body.hi + axis * lo, body.hi + axis * hi)
    rel = body.used - np.asarray(record["origin"], float)
    along = rel @ axis
    radius = float(np.sqrt(np.max(np.sum((rel - along[:, None] * axis) ** 2, axis=1))))
    ends = np.asarray(record["origin"], float) + np.outer([along.min(), along.max()], axis)
    reach = radius * np.sqrt(np.clip(1 - axis * axis, 0, 1))
    return ends.min(0) - reach, ends.max(0) + reach


def _group(name, records):
    """The part and every part whose parent chain reaches it."""
    parent = {r["name"]: r["parent"] for r in records}
    group = {name}
    for other in parent:
        at = other
        while at is not None and at not in group:
            at = parent.get(at)
        if at is not None:
            group.add(other)
    return group


def _samples(record):
    lo, hi = record["declaredRange"]
    if record["type"] == "spin":
        return [float(v) for v in np.arange(0, 360, STEP_DEGREES)], [0.0]
    step = STEP_DEGREES if record["type"] == "hinge" else (hi - lo) / SLIDE_STEPS
    return ([float(v) for v in np.linspace(0, end, max(1, math.ceil(abs(end) / step - 1e-9)) + 1)] if end else [0.0]
            for end in (hi, lo))


class _Unknown(Exception):
    pass


def _sweep(record, records, bodies, deadline, *, margins=None):
    """Clear range, hits, the sides that hit at the first step, and the method: volumes when every part involved is a
    closed solid, surfaces otherwise."""
    name = record["name"]
    if name not in bodies:
        raise _Unknown("missing_part")
    group = _group(name, records)
    pairs = []
    for member in sorted(group & bodies.keys()):
        lo, hi = _swept(record, bodies[member])
        pairs += [(member, other) for other, body in bodies.items()
                  if other not in group and not ((hi < body.lo).any() or (body.hi < lo).any())]
    if all(bodies[p].solid() is not None for p in group & bodies.keys() | {o for _, o in pairs}):
        try:
            probe = _volumes(record, pairs, bodies, deadline)
            result = _scan(record, probe, GRAZE)
            if margins is not None and not result[1]:
                # Reuse cached measurements without changing the acceptance
                # threshold, the declared range or the public joint record.
                peak = _margin(record, probe)
                if peak:
                    margins[name] = peak
            return (*result, "solid")
        except _Unknown as exc:
            if exc.args[0] != "open_or_invalid_solid":
                raise
    return (*_scan(record, _surfaces(record, pairs, bodies, deadline), 0), "surface")


def _apart(points, body):
    return (points.max(0) < body.lo).any() or (body.hi < points.min(0)).any()


def _posed_bounds(body, moved):
    """Extrema of the actual transformed mesh, shared by every neighbour."""
    points=body.used @ moved[:, :3].T + moved[:, 3]
    # Contiguous reductions avoid strided per-row operations over dense meshes.
    xyz=np.ascontiguousarray(points.T)
    return xyz.min(1),xyz.max(1)


def _outside(bounds,other):
    lo,hi=bounds
    return (hi<other.lo).any() or (other.hi<lo).any()


def _volumes(record, pairs, bodies, deadline):
    """Per part outside the moving group, the overlap volume over its rest value, in % of the smaller solid."""
    from manifold3d import Error
    from .mesh_clearance import _inspection
    inspection=_inspection.get()

    def overlap(moved, member, other):
        if inspection is not None:
            key = bodies[member].key,bodies[other].key,None if moved is None else moved.tobytes()
            if key in inspection["motion"]:
                return inspection["motion"][key]
        a, b = bodies[member].solid(), bodies[other].solid()
        cut = (a if moved is None else a.transform(moved)) ^ b
        if cut.status() != Error.NoError:
            raise _Unknown("open_or_invalid_solid")
        pct = 0.0 if cut.is_empty() else cut.volume() * 100 / min(a.volume(), b.volume())
        if not math.isfinite(pct):
            raise _Unknown("open_or_invalid_solid")
        if inspection is not None and len(inspection["motion"])<16384:
            inspection["motion"][key]=max(pct,0.)
        return max(pct, 0.0)

    rest = {(m, o): 0.0 if _outside((bodies[m].lo,bodies[m].hi), bodies[o]) else overlap(None, m, o) for m, o in pairs}
    cache = {0.0: {o: 0.0 for _, o in pairs}}

    def probe(value):
        if value not in cache:
            moved = _matrix(record, value)
            out = {}
            bounds={}
            for m, o in pairs:
                procs.check_stop()
                if time.monotonic() >= deadline:
                    raise _Unknown("time_budget")
                if m not in bounds:
                    bounds[m]=_posed_bounds(bodies[m],moved)
                pct = 0.0 if _outside(bounds[m], bodies[o]) else overlap(moved, m, o)
                out[o] = max(out.get(o, -math.inf), pct - rest[m, o])
            cache[value] = out
        return cache[value]

    return probe


def _surfaces(record, pairs, bodies, deadline):
    """Per part outside the moving group, how many triangle pairs cross that are not the seat. Open meshes have no
    inside, so surfaces passing through each other stand in for overlap, and the seat stands in for rest overlap: the
    obstacle triangles already crossed at rest and their neighbours (a socket, a hole, a threshold), and for a turn whose
    innermost rest crossing lies near the axis, everything as close to the axis as that crossing plus two triangle
    widths (a pin, seated at both ends, scanned a little out of round)."""
    from .mesh_clearance import crossings

    every = np.vstack([b.used for b in bodies.values()])
    tol = float((every.max(0) - every.min(0)).max()) * 2e-6
    axis = np.asarray(record["axis"], float)
    origin = np.asarray(record.get("origin", (0.0, 0.0, 0.0)), float)

    def radius(points):
        rel = points - origin
        return np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)

    still = np.hstack([np.eye(3), np.zeros((3, 1))])
    seat, radii, widths = {}, [], []
    for m, o in pairs:
        a, b = bodies[m].surface(), bodies[o].surface()
        i, j, points = crossings(a, b, still, tol)
        corners = np.zeros(b.welded.max() + 1, bool)
        corners[b.welded[j]] = True
        seat[m, o] = corners[b.welded].any(1)
        tri = a.xyz[a.faces[i]]
        radii.append(radius(points))
        widths.append(np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).min(1))
    radii, widths = np.concatenate(radii or [[]]), np.concatenate(widths or [[]])
    pin = -1.0
    reach = max((radius(bodies[m].used).max() for m, _ in pairs), default=0.0)
    # Only a rest crossing in the inner quarter of the part's reach is a pin: a latch or a tyre on the ground is not.
    if len(radii) and record["type"] != "slide" and radii.min() <= reach / 4:
        # Widths of the triangles at the innermost crossings, not of the whole part: CAD boxes have huge faces.
        inner = np.argsort(radii)[:8]
        pin = float(radii[inner[0]] + 2 * np.median(widths[inner]))
    cache = {0.0: {o: 0 for _, o in pairs}}

    def probe(value):
        if value not in cache:
            moved = _matrix(record, value)
            out = {o: 0 for _, o in pairs}
            bounds={}
            for m, o in pairs:
                procs.check_stop()
                if time.monotonic() >= deadline:
                    raise _Unknown("time_budget")
                if m not in bounds:
                    bounds[m]=_posed_bounds(bodies[m],moved)
                if _outside(bounds[m],bodies[o]):
                    continue
                _, j, points = crossings(bodies[m], bodies[o], moved, tol)
                out[o] += int((~seat[m, o][j] & (radius(points) > pin)).sum())
            cache[value] = out
        return cache[value]

    return probe


def _margin(record, probe):
    """Find a verified bearing with little clearance left for tessellation changes."""
    if record["type"] not in ("hinge", "spin"):
        return None
    growth, angle, other = max(
        ((pct, value, key) for branch in _samples(record) for value in branch for key, pct in probe(value).items()),
        default=(0.0, 0.0, None),
    )
    if GRAZE * 0.5 < growth <= GRAZE:
        return {"with": other, "at": float(angle), "peakPct": round(float(growth), 5)}
    return None


def _scan(record, probe, limit):
    """Sample each side from rest outwards, bisect the first hit three times, and gather runs of hits per part."""
    surface = limit == 0
    digits = 4 if record["type"] == "slide" else 2
    clear, hits, first = [0.0, 0.0], [], {}
    for side, values in enumerate(_samples(record)):
        rows = [(v, probe(v)) for v in values]
        hit = [any(x > limit for x in row.values()) for _, row in rows]
        if True in hit:
            k = hit.index(True)
            good, bad = rows[k - 1][0], rows[k][0]
            for _ in range(3):
                mid = (good + bad) / 2
                if any(x > limit for x in probe(mid).values()):
                    bad = mid
                else:
                    good = mid
            clear[side] = good
            first[side] = (rows[k][0], bad, {o for o, x in probe(bad).items() if x > limit}, k == 1)
        else:
            clear[side] = values[-1]
        for other in sorted({o for _, row in rows for o in row}):
            run = None
            for v, row in rows + [(None, {})]:
                excess = row.get(other, -math.inf)
                if excess > limit:
                    if run is None:
                        run = {"with": other, "from": v, "to": v, "peak": excess, "at": v}
                    run["to"] = v
                    if excess > run["peak"]:
                        run.update(peak=excess, at=v)
                elif run is not None:
                    sample, refined, touching, _ = first[side]
                    if run["from"] == sample and other in touching:
                        run["from"] = refined
                    peak = run.pop("peak")
                    hits.append({**run, "from": round(run["from"], digits), "to": round(run["to"], digits),
                                 "at": round(run["at"], digits),
                                 **({"peakPct": None, "crossings": peak} if surface else {"peakPct": round(peak, 2)})})
                    run = None
    declared = record["declaredRange"]
    if record["type"] == "spin":
        span = [0, 360 if not first else round(clear[0], digits)]
    else:
        span = [d if c == d else round(c, digits) + 0 for c, d in zip((clear[1], clear[0]), declared)]
    hits.sort(key=lambda h: (abs(h["from"]), h["with"]))
    return span, hits, {side for side, (*_, at_once) in first.items() if at_once}


def _pivots(glb):
    """Node name (or mesh name, as the renderer names parts) to its world position."""
    from .delivery_audit import _instances
    from .motion_edit import _load_glb

    gltf = _load_glb(glb).gltf
    pivots = {}
    for _, node, world, _ in _instances(gltf):
        pivots.setdefault(node.get("name") or gltf["meshes"][node["mesh"]].get("name"), world[:3, 3].tolist())
    return pivots


def part_names(glb):
    return list(_pivots(glb))


def bounds(glb):
    from .quality_render import load_scene

    used = np.vstack([prim.points[np.unique(prim.indices)] for prim, _ in load_scene(glb)[0]])
    return used.min(0), used.max(0)


def resized(raw, factors, before, after, pivots):
    """A glTF-world declaration carried through a resize that scaled each world axis by factors and took the box
    before to the box after. A turn survives only when the resize is even across its axis, so it stays a turn by the
    same angles; the others are dropped. Slides take the stretched direction and length."""
    scale = np.asarray(factors, float)
    shift = (after[0] + after[1]) / 2 - scale * (before[0] + before[1]) / 2
    out, dropped = {}, []
    for name, spec in raw.items():
        spec = dict(spec)
        if spec["type"] != "fixed":
            axis = np.array(_LETTERS[spec["axis"]] if isinstance(spec["axis"], str) else spec["axis"], float)
            axis /= np.linalg.norm(axis)
            if spec["type"] == "slide":
                moved = scale * axis
                length = float(np.linalg.norm(moved))
                spec.update(axis=[round(float(v), 9) + 0.0 for v in moved / length],
                            range=[round(v * length, 6) + 0.0 for v in spec["range"]])
            else:
                across = np.eye(3) - np.outer(axis, axis)
                squeeze = across @ np.diag(scale) @ across
                if not (np.allclose(scale * axis, axis @ (scale * axis) * axis, atol=1e-9)
                        and np.allclose(squeeze, np.trace(squeeze) / 2 * across, atol=1e-9)):
                    dropped.append(name)
                    continue
                origin = np.asarray(spec.get("origin", pivots.get(name, (0.0, 0.0, 0.0))), float)
                spec["origin"] = [round(float(v), 6) + 0.0 for v in scale * origin + shift]
        out[name] = spec
    return out, dropped


def check(glb, specs, *, seconds=SECONDS, articulated=False, poses=None, geometry=None, margins=None):
    """Sweep each moving joint alone, all other joints at rest. The block that check.joints holds."""
    from .mesh_clearance import time_for
    from .quality_render import load_scene

    start = time.monotonic()
    if geometry is not None and poses is None:
        scene, owners = geometry
    else:
        owners = []
        scene = load_scene(glb, owners=owners)[0]
    moving = sum(spec["type"] != "fixed" for spec in specs)
    deadline = start + time_for(scene, seconds) * max(1.0, moving / 40)
    pivots = _pivots(glb)
    grouped = {}
    for (prim, _), owner in zip(scene, owners, strict=True):
        grouped.setdefault(owner, []).append(prim)
    bodies = {name: _Body(blocks) for name, blocks in grouped.items()}
    records, warnings, unknown = [], [], {}
    for spec in specs:
        record = dict(spec)
        if record["type"] != "fixed" and record.get("origin") is None:
            record["origin"] = [round(float(v), 6) + 0.0 for v in pivots.get(record["name"], (0.0, 0.0, 0.0))]
        records.append(record)
    for record in records:
        if record["type"] == "fixed":
            continue
        try:
            record["range"], record["hits"], wrong, record["method"] = _sweep(
                record, records, bodies, deadline, margins=margins
            )
            record["verified"] = True
            _narrow(record)
        except _Unknown as exc:
            record.update(range=list(record["declaredRange"]), hits=[], verified=False, reason=exc.args[0])
            unknown.setdefault(exc.args[0], []).append(record["name"])
            continue
        except (ValueError, RuntimeError, OverflowError) as exc:
            record.update(range=list(record["declaredRange"]), hits=[], verified=False, reason=type(exc).__name__)
            unknown.setdefault("invalid_mesh", []).append(record["name"])
            continue
        unit = " deg" if record["type"] != "slide" else " m"
        for h in record["hits"][:3]:
            deepest = (f"deepest {h['peakPct']:g}%" if h["peakPct"] is not None else
                       f"surfaces cross most ({h['crossings']} triangle pairs)")
            warnings.append(f"{record['name']} ({record['type']}) hits {h['with']} from {h['from']:g}{unit} to "
                            f"{h['to']:g}{unit}, {deepest} at {h['at']:g}{unit}.")
        if record["hits"]:
            (lo, hi), (clo, chi) = record["declaredRange"], record["range"]
            text = (f"{record['name']} is clear over [{clo:g}, {chi:g}] of the declared [{lo:g}, {hi:g}]. Narrow the "
                    "range to that, move the part or its origin, or change the shape.")
            if len(wrong) == 2:
                text += (" It hits at the first step in both directions, so the origin is probably not on the line it "
                         "turns about, or the part is buried in its neighbour.")
            elif wrong and record["type"] == "hinge" and 0 in (lo, hi):
                text += (f" It hits at the first step past 0, so the range sign or the pivot is probably wrong: try "
                         f"range [{0 - hi:g}, {0 - lo:g}], or put origin on the hinge line.")
            elif wrong:
                text += (" It hits at the first step past 0 on the " + ("high" if 0 in wrong else "low") + " side, so "
                         "that direction is probably wrong: check the range sign, the axis and the origin.")
            warnings.append(text)
    for reason, names in unknown.items():
        warnings.append(f"Joints not verified: {', '.join(names)} ({_REASONS.get(reason, reason)}). "
                        "They ship marked unverified.")
    moving = [r for r in records if r["type"] != "fixed"]
    pivot_errors = []
    for r in moving:
        if r["type"] not in ("hinge", "spin") or r["name"] not in bodies:
            continue
        origin = np.asarray(r["origin"], float)
        body = bodies[r["name"]]
        clamped = np.minimum(np.maximum(origin, body.lo), body.hi)
        box_dist = float(np.linalg.norm(origin - clamped))
        box_lim = max(PIVOT_AXIS_TOL, ORIGIN_BOX_REL_TOL * float(max((body.hi - body.lo).max(), 1e-6)))
        if box_dist > box_lim:
            msg = f"{r['name']} ({r['type']}) origin is {box_dist:.3f} m outside the part bounds (limit {box_lim:.3f} m)."
            pivot_errors.append(msg)
            warnings.append(msg)
    if articulated and not moving:
        warnings.append("This job is articulated but declares no moving joint. Declare them with params.joints.")
    block = {
        "status": "partial" if any(not r["verified"] for r in moving) else "ready",
        "ready": not any(r["verified"] and r["hits"] for r in moving) and not (articulated and not moving) and not pivot_errors,
        "joints": records,
        "pivotErrors": pivot_errors,
        "posesPath": None,
        "warnings": warnings,
    }
    if poses is not None and moving:
        try:
            block["posesPath"] = str(_poses(scene, owners, records, Path(poses)))
            if len(moving) > MAX_POSES:
                warnings.append(f"The poses image shows {MAX_POSES} of the {len(moving)} moving joints, the ones with hits first. "
                                "All of them were checked.")
        except ValueError as exc:
            warnings.append(f"The poses image could not be drawn: {exc}")
    block["seconds"] = round(time.monotonic() - start, 3)
    return block


def apply(store, ident, raw):
    """Check a declaration in glTF world against a stored asset and keep the result on it. Empty clears."""
    store.asset(ident)
    if not raw:
        store.set_joints(ident, [])
        return {"joints": [], "status": "none"}
    with store.open_asset_path(ident) as glb:
        try:
            names = part_names(glb)
        except ValueError as exc:
            raise Problem(422, f"The model's parts cannot be read: {exc}") from exc
        block = check(glb, declare(raw, names))
    store.set_joints(ident, block["joints"])
    return {"joints": block["joints"], "status": status(block["joints"]), "warnings": block["warnings"]}


def _depth(hit):
    return hit["crossings"] if hit.get("peakPct") is None else hit["peakPct"]


def _shown(record):
    """The far end of the travel, on the side that collides when one does."""
    lo, hi = record["declaredRange"]
    if record["type"] == "spin":
        return max(record["hits"], key=_depth)["at"] if record["hits"] else 90.0
    if record["hits"]:
        worst = max(record["hits"], key=_depth)
        return hi if worst["at"] > 0 else lo
    return hi if abs(hi) >= abs(lo) else lo


def _camera(axis, toward):
    """An oblique camera about 50 degrees off the axis, on the side of the moving part, front views first."""
    best = None
    for azimuth, elevation in ((35, 24), (-35, 24), (145, 24), (-145, 24), (35, 60)):
        a, e = np.radians([azimuth, elevation])
        eye = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
        score = abs(abs(eye @ axis) - 0.6) - 0.4 * (eye @ toward)
        if best is None or score < best[0] - 0.05:
            best = (score, a, eye)
    a, eye = best[1], best[2]
    right = np.array([np.cos(a), 0.0, -np.sin(a)])
    return np.column_stack([right, np.cross(eye, right), eye])


def _poses(scene, owners, records, path, tile=384):
    """One oblique render per moving joint at the far end of its travel. The rest pose is a blue outline,
    parts it hits are red, parts that stay still are faded."""
    from dataclasses import replace

    from PIL import Image, ImageDraw, ImageFont

    from .quality_render import render

    moving = sorted((r for r in records if r["type"] != "fixed"), key=lambda r: not r["hits"])[:MAX_POSES]
    columns = min(3, len(moving))
    sheet = Image.new("RGB", (tile * columns, tile * math.ceil(len(moving) / columns)), (246, 246, 248))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    light = np.array([-0.36, -0.54, 0.76]) / np.linalg.norm([-0.36, -0.54, 0.76])
    every = np.vstack([prim.points for prim, _ in scene])
    middle = (every.min(0) + every.max(0)) / 2
    for index, record in enumerate(moving):
        value = _shown(record)
        moved = _matrix(record, value)
        group = _group(record["name"], records)
        side = [h for h in record["hits"] if (h["at"] > 0) == (value > 0) or record["type"] == "spin"]
        struck = {h["with"] for h in side}
        mine = [prim.points for (prim, _), owner in zip(scene, owners, strict=True) if owner in group]
        toward = (np.vstack(mine).mean(0) @ moved[:, :3].T + moved[:, 3] - middle) if mine else np.zeros(3)
        camera = _camera(np.asarray(record["axis"], float), toward / max(np.linalg.norm(toward), 1e-9))
        posed, ghost, codes = [], [], []
        low, high = np.full(3, np.inf), np.full(3, -np.inf)
        for (prim, normals), owner in zip(scene, owners, strict=True):
            points, turned = prim.points, normals
            if owner in group:
                points = points @ moved[:, :3].T + moved[:, 3]
                turned = None if normals is None else normals @ moved[:, :3].T
                ghost.append((replace(prim, points=prim.points @ camera), None))
            elif owner in struck:
                prim = replace(prim, factor=np.array([0.86, 0.1, 0.08, 1.0], np.float32), colors=None, image=None)
            codes.append(1 if owner in group else 2 if owner in struck else 0)
            rotated = points @ camera
            used = np.vstack([rotated[np.unique(prim.indices)], prim.points[np.unique(prim.indices)] @ camera])
            low, high = np.minimum(low, used.min(0)), np.maximum(high, used.max(0))
            posed.append((replace(prim, points=rotated), None if turned is None else turned @ camera))
        frame = render(posed, low, high, "front", "y_horiz", (False, False), size=tile, owner_ids=codes)
        rest = render(ghost, low, high, "front", "y_horiz", (False, False), size=tile).rgba[..., 3] > 0
        alpha = frame.rgba[..., 3] > 0
        shade = 0.55 + 0.45 * np.clip(frame.normal @ light, 0, 1)[..., None]
        rgb = frame.rgba[..., :3] * shade
        still = alpha & (frame.owners == 0)
        rgb[still] = rgb[still] * 0.55 + 246 * 0.45
        rgb = np.where(alpha[..., None], rgb, 246)
        edge = rest & ~(np.roll(rest, 1, 0) & np.roll(rest, -1, 0) & np.roll(rest, 1, 1) & np.roll(rest, -1, 1))
        edge |= np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
        rgb[edge] = (40, 110, 230)
        x, y = index % columns * tile, index // columns * tile
        sheet.paste(Image.fromarray(np.uint8(np.clip(rgb, 0, 255))), (x, y))
        unit = "m" if record["type"] == "slide" else "deg"
        lo, hi = record["declaredRange"]
        draw.text((x + 8, y + 6), f"{record['name']} {record['type']} at {value:g} {unit}"
                  + ("" if record["type"] == "spin" else f" (declared {lo:g}..{hi:g})"), fill=(10, 10, 10), font=font)
        verdict = ("not verified" if not record["verified"] else
                   "hits " + ", ".join(sorted(struck)) if struck else "hits nothing on the way" if not record["hits"]
                   else "clear on this side")
        draw.text((x + 8, y + 24), verdict + "   blue: rest pose", fill=(170, 20, 10) if struck else (10, 10, 10),
                  font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=88)
    return path
