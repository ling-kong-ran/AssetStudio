"""Inter-part surface clearance and closed-solid intersection in glTF world units."""

from __future__ import annotations

import time
from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from itertools import combinations
from types import SimpleNamespace

import numpy as np

from .memory_cache import MemoryCache
from .workflow import procs

_inspection = ContextVar("mesh_inspection", default=None)
# Only the numeric evidence crosses inspections. Never retain native geometry or the verdict.
_pair_evidence = MemoryCache(16 * 1024 * 1024)


@contextmanager
def inspection():
    """Bound native data to one inspection and its candidate layouts.

    Pair and motion results require byte-identical world coordinates and
    connectivity. Acceleration structures can follow a pure translation.
    """
    state = {"faces":0,"geometry":{},"pairs":{},"motion":{}}
    token = _inspection.set(state)
    try:
        yield state
    finally:
        _inspection.reset(token)


def nearest_surface(points, triangles, *, indices=None, front=None, limit=np.inf):
    """Closest nondegenerate triangle, barycentric coordinates and distance for each point.

    With indices (three per face), triangles contains just the vertex positions.
    With front=(normals, cosine), keep faces with dot product above the given cosine.
    A query with no match inside the limit has index -1.

    Project onto the triangle planes and all three closed edges. This is an
    exact surface sample, never a vertex colour or extrapolation into padding.
    Use bounded batches so large sweeps cannot allocate an N by M scene matrix.
    """
    dtype = np.result_type(points.dtype, triangles.dtype, np.float32)
    n = len(points)
    ids = np.full(n, -1, np.int32)
    bary = np.zeros((n, 3), dtype)
    best = np.full(n, limit**2, dtype)
    for first in range(0, len(triangles if indices is None else indices), 512):
        batch = slice(first, first + 512)
        tri = triangles[batch] if indices is None else triangles[indices[batch]]
        tri = tri.astype(dtype, copy=False)
        a, b, c = tri.transpose(1, 0, 2)
        edges = np.roll(tri, -1, axis=1) - tri
        axes = np.cross(b - a, c - a)
        area2 = (axes * axes).sum(1)
        valid = area2 > 0
        area2 = np.where(valid, area2, 1)
        perpendicular = axes / np.sqrt(area2)[:, None]
        # Rows of a dual basis turn a position relative to a into (v,w).
        dv = np.cross(c - a, axes) / area2[:, None]
        dw = np.cross(axes, b - a) / area2[:, None]
        steps = max(1, 65536 // len(tri))
        for start in range(0, n, steps):
            sl = slice(start, start + steps)
            p = points[sl, None, :]
            d = p - a

            def dot(x, y):
                return np.einsum("ijk,jk->ij", x, y)

            if front is not None:
                normals, cosine = front
                facing = dot(np.broadcast_to(normals[sl, None, :], d.shape), perpendicular) > cosine
            v, w = dot(d, dv), dot(d, dw)
            inside = (v >= 0) & (w >= 0) & (v + w <= 1)
            dist = np.where(inside, dot(d, perpendicular) ** 2, np.inf)
            for k in range(3):
                e = edges[:, k]
                offset = p - tri[:, k]
                length2 = (e * e).sum(1)
                t = np.clip(dot(offset, e) / np.where(valid, length2, 1), 0, 1)
                q = offset - e * t[..., None]
                d2 = np.einsum("ijk,ijk->ij", q, q)
                better = d2 < dist
                dist[better] = d2[better]
                v[better] = t[better] if k == 0 else 1 - t[better] if k == 1 else 0
                w[better] = t[better] if k == 1 else 1 - t[better] if k == 2 else 0
            dist[:, ~valid] = np.inf
            if front is not None:
                dist[~facing] = np.inf
            column = np.argmin(dist, axis=1)
            row = np.flatnonzero(dist[np.arange(len(p)), column] < best[sl])
            column = column[row]
            s = start + row
            ids[s] = column + first
            best[s] = dist[row, column]
            x, y = v[row, column], w[row, column]
            bary[s] = np.column_stack([1 - x - y, x, y])
    return ids, bary, np.sqrt(best)


def _geometry_key(points,faces):
    if _inspection.get() is None:
        return None
    h=sha256()
    h.update(np.array([len(points),len(faces)],np.int64))
    h.update(np.ascontiguousarray(points,np.float64))
    h.update(np.ascontiguousarray(faces,np.int64))
    return h.digest()


def _geometry_for(key,kind,build,points,faces):
    session=_inspection.get()
    if key is None or session is None:
        return build(points,faces)
    data=session["geometry"]
    if key not in data:
        if len(faces)>2_500_000:
            return build(points,faces)
        # Keep the latest candidate resident for its own motion checks.
        # Never rebuild a large solid on every access once the first
        # two layouts have filled the cache.
        while data and session["faces"]+len(faces)>2_500_000:
            session["faces"]-=data.pop(next(iter(data)))["count"]
        data[key]={"count":len(faces)}
        session["faces"]+=len(faces)
    else:
        data[key]=data.pop(key)
    if kind not in data[key]:
        value = None
        if kind == "solid" and "translated" in data[key]:
            source, shift = data[key]["translated"]
            previous = data.get(source, {}).get("solid")
            if previous is not None:
                value = previous.translate(shift)
        data[key][kind]=build(points,faces) if value is None else value
    return data[key][kind]


def _static_geometry(key, points, faces):
    """Share the native tree only when every vertex follows the same translation.

    Sweeps keep world-space vertices and triangle IDs. This never reuses a
    distance, intersection, contact decision or pose from an earlier location.
    """
    import fcl
    session = _inspection.get()
    if session is None or key is None or len(faces) < 512 or len(faces) > 2_500_000:
        return fcl.CollisionObject(_geometry_for(key, "surface", _bvh, points, faces))
    data = session["geometry"]
    if key in data and "static" in data[key]:
        data[key] = data.pop(key)
        return data[key]["static"]
    topology = (len(points), sha256(faces).digest())
    for source, item in reversed(data.items()):
        if item.get("topology") != topology:
            continue
        orig = item["reference"]
        delta = points[0] - orig[0]
        # Only roundoff in the double-precision sum of the local vertices
        # and node translations is permitted. Reject changes in local shape.
        eps = np.finfo(float).eps * 16 * float(np.max(np.ptp(orig, axis=0)))
        if np.max(np.abs((points - orig) - delta)) > eps:
            continue
        obj = fcl.CollisionObject(item["surface"], fcl.Transform(delta))
        _geometry_for(key, "static", lambda *_: obj, points, faces)
        data[key]["translated"] = (source, delta)
        return obj
    model = _geometry_for(key, "surface", _bvh, points, faces)
    obj = fcl.CollisionObject(model)
    data[key].update(static=obj, topology=topology, reference=points)
    return obj


def _weld(points):
    """Exact row uniqueness with the same lexicographic order as unique(axis=0)."""
    order=np.lexsort(points.T[::-1])
    vertices=points[order]
    keep=np.r_[True,np.any(vertices[1:]!=vertices[:-1],axis=1)]
    ids=np.empty(len(points),np.intp)
    ids[order]=np.cumsum(keep)-1
    return vertices[keep],ids


class SurfaceEdges:
    """Edge distances on a rest surface. Only exactly coincident vertices of the same instance are welded."""

    def __init__(self, points, faces, instances):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        vertices, self.vertices = _weld(np.column_stack((instances, points)))
        triangles = self.vertices[faces]
        start = triangles.ravel()
        end = triangles[:, [1, 2, 0]].ravel()
        self.edges = csr_matrix((np.ones(len(start), dtype=bool), (start, end)), shape=(len(vertices),) * 2)
        _, self.components = connected_components(self.edges, directed=False)

    def between(self, a, b):
        """Count connected pairs, then measure the shortest edge path between the two sets of faces.

        One search from all vertices on the first side keeps memory linear, including for a large contact patch.
        """
        from scipy.sparse.csgraph import dijkstra

        left, right = self.vertices[a], self.vertices[b]
        connected = self.components[left[:, 0]] == self.components[right[:, 0]]
        count = int(connected.sum())
        if not count:
            return 0, None
        start, end = np.unique(left[connected]), np.unique(right[connected])
        if np.intersect1d(start, end, assume_unique=True).size:
            return count, 0
        steps = dijkstra(self.edges, directed=False, indices=start, unweighted=True, min_only=True)
        return count, int(steps[end].min())


def _solid(points, faces):
    """Weld identical seam vertices without bridging small real gaps."""
    import manifold3d as md

    if not len(points):
        return None
    verts,ids=_weld(points)
    tri = ids.reshape(-1)[faces]
    obj = md.Manifold(
        md.Mesh64(np.ascontiguousarray(verts), np.ascontiguousarray(tri, np.uint64))
    )
    if obj.status() != md.Error.NoError or obj.is_empty():
        return None
    shells = obj.decompose()
    # A reversed inner shell describes a sealed void. Unioning all shells
    # with positive orientation would silently fill it. Process by size so
    # disjoint reversed solids and globally inverted meshes also work.
    bodies = []
    signs, boxes = np.zeros(len(shells), bool), np.zeros((len(shells), 2, 3))
    for shell in sorted(shells, key=lambda s: -abs(s.volume())):
        sign = shell.volume() < 0
        if sign:
            raw = shell.to_mesh64()
            shell = md.Manifold(
                md.Mesh64(
                    np.array(
                        raw.vert_properties[:, :3],
                        dtype=np.float64,
                        order="C",
                        copy=True,
                    ),
                    np.array(
                        raw.tri_verts[:, ::-1], dtype=np.uint64, order="C", copy=True
                    ),
                )
            )
        bounds = np.array(shell.bounding_box()).reshape(2, 3)
        if shell.status() != md.Error.NoError or shell.volume() <= 0:
            return None
        n = len(bodies)
        around = (signs[:n] != sign) & (boxes[:n, 0] <= bounds[0]).all(1) & (boxes[:n, 1] >= bounds[1]).all(1)
        for i in np.flatnonzero(around)[::-1]:
            remainder = shell - bodies[i]
            if remainder.status() == md.Error.NoError and remainder.is_empty():
                bodies[i] = bodies[i] - shell
                break
        else:
            signs[n], boxes[n] = sign, bounds
            bodies.append(shell)
    if not bodies:
        return None
    obj = (
        bodies[0]
        if len(bodies) == 1
        else md.Manifold.batch_boolean(bodies, md.OpType.Add)
    )
    if obj.status() != md.Error.NoError or obj.volume() <= 0:
        return None
    return obj


class _Part:
    def __init__(self, blocks):
        vertices, faces, n = [], [], 0
        for prim in blocks:
            vertices.append(prim.points)
            faces.append(prim.indices.astype(np.int64) + n)
            n += len(prim.points)
        self.xyz = np.ascontiguousarray(np.vstack(vertices), np.float64)
        self.faces = np.ascontiguousarray(np.vstack(faces), np.int32)
        if not np.isfinite(self.xyz).all() or not len(self.faces):
            raise ValueError("Invalid triangle data")
        self.key=_geometry_key(self.xyz,self.faces)
        self.geom = _static_geometry(self.key,self.xyz,self.faces)
        used = self.xyz[self.faces.ravel()]
        self.lo, self.hi = used.min(0), used.max(0)
        self._computed = False

    def solid(self):
        if not self._computed:
            self.obj = _geometry_for(self.key,"solid",_solid,self.xyz,self.faces)
            self._computed = True
        return self.obj


def _straddles(a, b, tol):
    """Both sides of the second plane, excluding edge and vertex contact."""
    u, v, w = b.transpose(1, 0, 2)
    n = np.cross(v - u, w - u)
    d = np.einsum("ijk,ik->ij", a - u[:, None], n)
    eps = tol * np.linalg.norm(n, axis=1)
    return (d.min(1) < -eps) & (d.max(1) > eps)


def _bvh(points, faces):
    import fcl

    # UV and shading seams duplicate positions. Preserve triangle order,
    # including any coincident triangles, when inserting a compact vertex array.
    if len(faces) >= 1024 and len(points) > len(faces):
        points, ids = _weld(points)
        faces = ids[faces]
    model = fcl.BVHModel()
    model.beginModel(len(faces), len(points))
    model.addSubModel(np.ascontiguousarray(points, np.float64), np.ascontiguousarray(faces, np.int32))
    model.endModel()
    return model


def _edge_cuts(a, b):
    """Where each edge of a[k] passes through the triangle b[k], and whether it does."""
    u, v, w = b.transpose(1, 0, 2)
    n = np.cross(v - u, w - u)
    points, inside = [], []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = a[:, i], a[:, j]
        dp, dq = np.einsum("ij,ij->i", p - u, n), np.einsum("ij,ij->i", q - u, n)
        cut = dp * dq < 0
        x = p + (q - p) * (dp / np.where(cut, dp - dq, 1))[:, None]
        for s, t in ((u, v), (v, w), (w, u)):
            cut &= np.einsum("ij,ij->i", np.cross(t - s, x - s), n) >= 0
        points.append(x)
        inside.append(cut)
    return np.stack(points, 1), np.stack(inside, 1)


CONTACTS = 200_000  # held at once, 140 MiB; where there are more, the surface is taken piece by piece
PIECE = 12_000  # triangles; a surface tested against itself touches about 13 at each


def surface_crossings(points, parts, tol, *, hits=None):
    """Crossing triangle pairs between disjoint face groups on the same deformed vertex array.

    Use the existing strict plane test after pruning both groups to their common bounds.
    Touching at a point or running along a shared edge is not a crossing. Counts measure
    mesh topology, not physical penetration depth. An optional hits dictionary receives
    the two sets of triangle indices and crossing positions for localisation.
    """
    groups, found = {}, {}
    for key, faces in parts.items():
        if len(faces):
            triangles = points[faces]
            low, high = triangles.min(1), triangles.max(1)
            groups[key] = (faces, low, high, low.min(0), high.max(0))

    def clipped(group, low, high):
        faces, lower, upper, _, _ = group
        return faces[((lower <= high) & (upper >= low)).all(1)]

    def surface(faces):
        indices, local = np.unique(faces.reshape(-1), return_inverse=True)
        xyz, ids = points[indices], local.reshape(-1, 3)
        return SimpleNamespace(xyz=xyz, faces=ids, bvh=_bvh(xyz, ids))

    for a, b in combinations(groups, 2):
        procs.check_stop()
        first, second = groups[a], groups[b]
        low, high = np.maximum(first[3], second[3]), np.minimum(first[4], second[4])
        if np.any(high < low):
            continue
        one, two = clipped(first, low, high), clipped(second, low, high)
        if len(one) and len(two):
            hit, other, at = crossings(surface(one), surface(two), np.eye(3, 4), tol)
            if len(hit):
                found[a, b] = len(hit)
                if hits is not None:
                    hits[a, b] = one[hit], two[other], at
    return found


def crossings(a, b, moved, tol):
    """Triangle pairs where a's surface, moved by the 3x4 matrix, passes through b's rather than touching it:
    a's triangles, b's triangles and a point on each crossing. a and b carry xyz, faces and an fcl bvh."""
    import fcl

    there, other = fcl.Transform(moved[:, :3], moved[:, 3]), fcl.CollisionObject(b.bvh)
    found, left = [], [np.arange(len(a.faces))]
    while left:
        some = left.pop()
        whole = len(some) == len(a.faces)
        bvh = a.bvh if whole else _bvh(a.xyz[a.faces[some]].reshape(-1, 3), np.arange(3 * len(some)).reshape(-1, 3))
        cap = CONTACTS if len(some) > 1 else len(b.faces) + 1
        result = fcl.CollisionResult()
        fcl.collide(fcl.CollisionObject(bvh, there), other, fcl.CollisionRequest(num_max_contacts=cap), result)
        if len(result.contacts) >= cap:
            left += reversed(np.array_split(some, min(len(some), max(4, len(some) // PIECE))))
            continue
        i = some[np.fromiter((c.b1 for c in result.contacts), np.int64, len(result.contacts))]
        j = np.fromiter((c.b2 for c in result.contacts), np.int64, len(result.contacts))
        found.append(_crossed(a, b, i, j, moved, tol))
    return tuple(np.concatenate(rows) for rows in zip(*found))


def _crossed(a, b, i, j, moved, tol):
    """Those of the pairs of touching triangles that cross."""
    ta = a.xyz[a.faces[i]] @ moved[:, :3].T + moved[:, 3]
    tb = b.xyz[b.faces[j]]
    keep = _straddles(ta, tb, tol) & _straddles(tb, ta, tol)
    ta, tb = ta[keep], tb[keep]
    pa, ka = _edge_cuts(ta, tb)
    pb, kb = _edge_cuts(tb, ta)
    points, found = np.concatenate([pa, pb], 1), np.concatenate([ka, kb], 1)
    count = found.sum(1)[:, None]
    middle = np.where(count > 0, (points * found[..., None]).sum(1) / np.maximum(count, 1),
                      (ta.mean(1) + tb.mean(1)) / 2)
    return i[keep], j[keep], middle


def _surface_test(a, b, tol):
    import fcl

    result = fcl.CollisionResult()
    cap = 1024
    fcl.collide(
        a.geom,
        b.geom,
        fcl.CollisionRequest(num_max_contacts=cap, enable_contact=True),
        result,
    )
    if not result.contacts:
        return "touching"
    ta = a.xyz[a.faces[[x.b1 for x in result.contacts]]]
    tb = b.xyz[b.faces[[x.b2 for x in result.contacts]]]
    if (_straddles(ta, tb, tol) & _straddles(tb, ta, tol)).any():
        return "crossing"
    return "uncertain" if len(result.contacts) >= cap else "touching"


def _pair(a, b, tol):
    import fcl
    import manifold3d as md

    r = fcl.DistanceResult()
    d = float(
        fcl.distance(a.geom, b.geom, fcl.DistanceRequest(enable_nearest_points=True), r)
    )
    witness = np.array(r.nearest_points, dtype=float)
    if (
        not np.isfinite(d)
        or d < 0
        or witness.shape != (2, 3)
        or not np.isfinite(witness).all()
    ):
        raise ValueError("No reliable closest surface points")
    row = {
        "distance": d,
        "points": witness.tolist(),
        "state": "clear" if d > tol else "touching",
    }
    overlap = np.minimum(a.hi, b.hi) - np.maximum(a.lo, b.lo)
    if np.any(overlap < -tol):
        return row
    first, second = a.solid(), b.solid()
    if first is not None and second is not None:
        cut = first ^ second
        if cut.status() == md.Error.NoError:
            volume = max(0.0, float(cut.volume()))
            smaller = min(first.volume(), second.volume())
            ratio = volume / smaller
            if not np.isfinite(ratio) or ratio > 1.0001:
                row["state"] = "uncertain"
                return row
            row.update(overlapVolume=volume, smallerVolumePct=round(100 * ratio, 5))
            session=_inspection.get()
            if session is not None and len(session["motion"])<16_382:
                rest=volume*100/smaller
                session["motion"][a.key,b.key,None]=rest
                session["motion"][b.key,a.key,None]=rest
            if volume > max(tol**3, smaller * 1e-7):
                row["state"] = (
                    "contained" if d > tol and ratio > 0.99999 else "penetrating"
                )
                # Surface witnesses on intersecting meshes do not necessarily
                # coincide. Use the intersection box centre as a joint anchor.
                bounds = np.asarray(cut.bounding_box()).reshape(2, 3)
                row["anchor"] = bounds.mean(0).tolist()
            return row
    row["volumeUnknown"] = True
    if d <= tol:
        row["state"] = _surface_test(a, b, tol)
    return row


def _groups(names, links):
    groups = {name: {name} for name in names}
    for a, b in links:
        group = groups[a] | groups[b]
        for key in group:
            groups[key] = group
    return [sorted(g) for g in {frozenset(v) for v in groups.values()}]


def time_for(scene, seconds):
    """Seconds a check of these surfaces may take: a large model needs longer than a small one."""
    return seconds * max(1.0, sum(len(prim.indices) for prim, _ in scene) / 500_000)


def measure(scene, owners, *, seconds=4.0, spin_axes=None, pivots=None, solve_motion=False, observed=None,
            required_pairs=()):
    """Return exact nearest mesh neighbours and nearby pairs, never infer a hit from bounds.

    `seconds` is for a small model, see `time_for`. An interface inspector can also retain exact measurements outside the
    neighbourhood report. A nearby third part must not hide a known gap.
    """
    started = time.monotonic()
    blocks = {}
    for (prim, _), name in zip(scene, owners, strict=True):
        blocks.setdefault(name, []).append(prim)
    if len(blocks) < 2:
        return {"status": "single"}
    seconds = time_for(scene, seconds)
    parts = {key: _Part(ps) for key, ps in sorted(blocks.items())}
    lo = np.min([p.lo for p in parts.values()], axis=0)
    hi = np.max([p.hi for p in parts.values()], axis=0)
    extent = float(max(hi - lo))
    tol = extent * 2e-6
    nearest = {k: float("inf") for k in parts}
    candidates = []
    for (i, a), (j, b) in combinations(parts.items(), 2):
        lower = np.linalg.norm(np.maximum(0, np.maximum(a.lo - b.hi, b.lo - a.hi)))
        candidates.append((float(lower), i, j))
    rows = []
    status = "ready"
    reused = []
    required = {tuple(sorted(pair)) for pair in required_pairs}
    for lower, i, j in sorted(candidates):
        if (i, j) not in required and lower > max(extent * 0.025, nearest[i], nearest[j]):
            continue
        procs.check_stop()
        if time.monotonic() - started >= seconds:
            status = "partial"
            break
        a,b=parts[i],parts[j]
        session=_inspection.get()
        if session is None:
            row = _pair(a,b,tol)
        else:
            pair=(a.key,b.key,float(tol))
            memo=session["pairs"]
            row = memo.get(pair)
            if row is None:
                row = _pair_evidence.get(pair)
            if row is None:
                row = _pair(a, b, tol)
                if row["state"] != "uncertain":
                    _pair_evidence.put(pair, deepcopy(row))
            else:
                reused.append([i, j])
            memo[pair] = row
            row = deepcopy(row)
        d = row["distance"]
        nearest[i] = min(nearest[i], d)
        nearest[j] = min(nearest[j], d)
        rows.append(dict(nodes=[i, j], **row))
        if observed is not None:
            observed[i, j] = rows[-1]
    contact = extent * 0.002
    rows = [
        r
        for r in rows
        if tuple(r["nodes"]) in required or r["distance"] <= max(extent * 0.025, *(nearest[k] for k in r["nodes"]))
        or r["state"] != "clear"
    ]
    links = [
        r["nodes"]
        for r in rows
        if r["distance"] <= contact
        or r["state"] in ("contained", "penetrating", "crossing")
    ]
    result = {
        "status": status,
        "extent": extent,
        **({"reusedPairs": reused} if observed is not None else {}),
        "contactTolerance": contact,
        "pairs": rows,
        "contacts": links,
        "groups": sorted(_groups(parts, links)) if status == "ready" else [],
        "seconds": round(time.monotonic() - started, 3),
    }
    if spin_axes and status == "ready":
        from .rotation_clearance import sample

        result["rotation"] = sample(parts, pivots or {}, spin_axes)
        if solve_motion and result["rotation"]["status"] == "ready":
            from .rotation_fit import solve

            result["motionFit"] = solve(parts, pivots, result)
    return result


def violations(previous, current):
    prior = {tuple(r["nodes"]): r for r in previous["pairs"]}
    states = {"crossing", "penetrating", "contained"}
    contacts = set(map(tuple, current["contacts"]))
    for pair in previous["contacts"]:
        if tuple(pair) not in contacts:
            yield "lost_mesh_contact", pair
    for now in current["pairs"]:
        old = prior.get(tuple(now["nodes"]), {})
        if now["state"] == "uncertain" and old.get("state") != "uncertain":
            yield "mesh_check_incomplete", now["nodes"]
        if now["state"] in states:
            if old.get("state") not in states or (
                now["state"] == "contained" and old["state"] != "contained"
            ):
                yield "new_mesh_intersection", now["nodes"]
                continue
            a, b = old.get("smallerVolumePct"), now.get("smallerVolumePct")
            if a is not None and (b is None or b > a + max(0.15, 0.1 * a)):
                yield "deeper_mesh_intersection", now["nodes"]


def regression(previous, current):
    """Existing seating overlap is allowed. Reject new or deeper interference."""
    if not previous or previous.get("status") == "single":
        return None
    if previous.get("status") != "ready" or current.get("status") != "ready":
        return "mesh_check_incomplete"
    return next((reason for reason, _ in violations(previous, current)), None)
