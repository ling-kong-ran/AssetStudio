"""Per-prototype UV charts and CPU projection from an immutable high-poly mesh.

UV0 is a metric tiling material. UV1 is a unique secondary atlas for baked
normal and occlusion data. The latter is packed once per physical prototype.
All queries use real geometry in metres, including self-occlusion.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .solid_surfaces import _normals, _unit

CORNERS = np.array([0, 1, 2, 0, 2, 3])
CHANNELS = ("normal", "ao", "curvature", "thickness", "material_id")


@dataclass
class Surface:
    points: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    groups: np.ndarray
    starts: np.ndarray
    finishes: np.ndarray
    curve: np.ndarray


def _array(surface):
    return np.ascontiguousarray(surface, dtype=np.float32)


def _field(shell):
    """Area-independent signed dihedral at welded source vertices."""
    q = shell.points[shell.faces]
    normals = _unit(np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]))
    start = shell.faces.ravel()
    end = np.roll(shell.faces, -1, axis=1).ravel()
    edge_key = start * len(shell.points) + end
    order = np.argsort(edge_key)
    twins = order[np.searchsorted(edge_key[order], end * len(shell.points) + start)]
    a = normals.repeat(4, axis=0)
    b = a[twins]
    edge = _unit(shell.points[end] - shell.points[start])
    angle = np.arctan2((np.cross(a, b) * edge).sum(1), (a * b).sum(1))
    v = np.bincount(start, weights=angle, minlength=len(shell.points)) / np.maximum(
        1, np.bincount(start, minlength=len(shell.points))
    )
    return np.clip(0.5 + v[shell.faces[:, CORNERS]].reshape(-1, 3) / math.pi, 0, 1)


def surface(shells, palette, *, high=False):
    vertices, faces, normals, finishes, groups, curve = [], [], [], [], [], []
    offset = 0
    ids = {key: i + 1 for i, key in enumerate(sorted(palette))}
    if len(ids) > 255:
        raise ValueError("too many finishes for an indexed material map")
    for i, s in enumerate(shells):
        vertices.append(s.points)
        f = s.faces[:, CORNERS].reshape(-1, 3) + offset
        faces.append(f)
        offset += len(s.points)
        normals.append(_normals(s, s.points[s.faces])[:, CORNERS].reshape(-1, 3, 3))
        finishes.extend([ids[k] for k in s.finishes for _ in range(2)])
        groups.append(np.full(len(f), i, dtype=np.int32))
        if high:
            curve.append(_field(s))
    return Surface(
        _array(np.vstack(vertices)),
        _array(np.vstack(normals)),
        np.vstack(faces).astype(np.int32),
        np.concatenate(groups),
        np.cumsum([0] + [len(f) for f in faces]),
        np.asarray(finishes, np.uint8),
        _array(np.vstack(curve)) if high else np.empty(0),
    )


def atlas_size(shells, max_side, density):
    """Default for stand-alone assets. Workflow builds use the high-poly assessment."""
    from . import texture_plan

    return texture_plan.for_platform(texture_plan.assess(shells), max_side, density)


def _chart_scale(points, faces):
    """Work in stable units for charting only. Never move source vertices.

    xatlas has an absolute area epsilon. A perfectly valid face after a
    boolean cut may be smaller than that epsilon in metres, in which case
    the entire triangle is mapped to (0, 0). A power of two keeps every
    representable bit and preserves angles and relative texel density.
    """
    tri = points[faces].astype(np.float64)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if not area.size or not np.isfinite(area).all() or area.min() <= 0:
        raise ValueError("degenerate surface in bake atlas")
    factor = math.sqrt(1.0e-4 / float(area.min()))
    return 2 ** min(20, max(0, math.ceil(math.log2(factor))))


def _normal_partitions(geo):
    """Colour smooth surface regions so hard neighbours cannot merge.

    Chart generation can merge two faces when their geometric planes are
    close, even if one endpoint has discontinuous shading normals. Feeding
    neighbouring regions as separate meshes enforces the cut. They still
    pack into one atlas and share its texel scale.
    """
    from .solid_surfaces import _pairs, _regions

    faces = geo.faces
    a, b = _pairs(faces, len(geo.points))
    nxt = lambda i: (i // 3) * 3 + (i + 1) % 3
    normals = geo.normals.reshape(-1, 3)

    def split(x, y):
        return np.einsum("ij,ij->i", normals[x], normals[y]) < math.cos(math.radians(12))

    hard = split(a, nxt(b)) | split(nxt(a), b)
    if not hard.any():
        return np.zeros(len(faces), np.int32)
    i, j = a // 3, b // 3
    groups = _regions(len(faces), i[~hard], j[~hard])
    i, j = i[hard], j[hard]
    # A crease ending in the middle of a patch may be reachable around
    # its tip. Cut one full authoring quad to prevent a partial rejoin.
    separate = np.unique((i[groups[i] == groups[j]] // 2) * 2)
    if len(separate):
        number = np.arange(len(separate)) + len(faces)
        groups[separate] = groups[separate + 1] = number
    links = {}
    for x, y in zip(groups[i], groups[j], strict=True):
        links.setdefault(x, set()).add(y)
        links.setdefault(y, set()).add(x)
    labels = np.full(len(faces) + len(separate), -1, np.int32)
    for key in sorted(links, key=lambda k: (-len(links[k]), k)):
        blocked = {labels[t] for t in links[key]}
        choice = 0
        while choice in blocked:
            choice += 1
        labels[key] = choice
    return np.maximum(0, labels[groups])


def unwrap(shells, palette, resolution, *, oversample=1, exhaustive=False):
    import xatlas

    geo = surface(shells, palette)
    atlas = xatlas.Atlas()
    faces = geo.faces.astype(np.uint32)
    scale = _chart_scale(geo.points, faces)
    # Indexed positions alone lose the normal split between panels. Send
    # the true corner normals and retain the source index for round-trip
    # verification, including distinct shells that happen to touch.
    corners = geo.normals.reshape(-1, 3)
    values = np.column_stack([faces.ravel(), corners.view(np.uint32)])
    _, first, back = np.unique(values, axis=0, return_index=True, return_inverse=True)
    original = faces.ravel()[first]
    indices = back.reshape(-1, 3).astype(np.uint32)
    labels = _normal_partitions(geo)
    batches = []
    for label in np.unique(labels):
        selection = np.flatnonzero(labels == label)
        vertices, remap = np.unique(indices[selection].ravel(), return_inverse=True)
        source = original[vertices]
        atlas.add_mesh(
            _array(geo.points[source] * float(scale)),
            remap.reshape(-1, 3).astype(np.uint32),
            _array(corners[first[vertices]]),
        )
        batches.append((selection, source))
    opt = xatlas.ChartOptions()
    opt.fix_winding = True
    opt.normal_seam_weight = 1001.0
    pack = xatlas.PackOptions()
    pack.resolution = resolution * oversample
    pack.bruteForce = exhaustive
    # xatlas expands *both* islands. The measured gutter is rescaled
    # from the actual atlas size and checked again on the exported GLB.
    pack.padding = max(2, math.ceil(resolution / 512))
    atlas.generate(opt, pack)
    if atlas.atlas_count != 1:
        raise ValueError("one atlas per prototype required")
    result = np.empty((*faces.shape, 2), np.float32)
    indices = np.empty_like(faces)
    offset = 0
    for index, (selection, source) in enumerate(batches):
        mapping, local, uv = atlas[index]
        if not np.array_equal(source[mapping[local]], faces[selection]):
            raise ValueError("UV generation changed triangle order")
        result[selection] = uv[local]
        indices[selection] = local + offset
        offset += len(mapping)
    det = _det(result)
    if not np.isfinite(result).all() or np.any(np.abs(det) < 1e-14) or result.min() < 0 or result.max() > 1:
        raise ValueError("invalid UV coordinates in bake atlas")
    coverage = float(np.abs(det).sum()) * 0.5
    if oversample == 1 and not exhaustive and coverage < 0.425:
        # Repack at the same output resolution before allocating larger maps.
        # Only try the exhaustive rotator on small grids with few islands.
        best = None
        for mult, brute in ((2, False), (1, True), (2, True)):
            if brute and (resolution * mult > 512 or atlas.chart_count > 120):
                continue
            improved, details = unwrap(shells, palette, resolution, oversample=mult, exhaustive=brute)
            gutter = details["padding"] * 2 * resolution / max(details["sourceSize"])
            if details["coverage"] > coverage and gutter >= 2:
                coverage = details["coverage"]
                best = (improved, details)
                if coverage >= 0.425:
                    break
        if best is not None:
            return best
    cuts = (indices[::2, 0] != indices[1::2, 0]) | (indices[::2, 2] != indices[1::2, 1])
    return result, {
        "side": resolution,
        "charts": int(atlas.chart_count),
        "cutDiagonals": int(cuts.sum()),
        "chartScale": scale,
        "triangles": len(result),
        "coverage": coverage,
        "exhaustive": exhaustive,
        "padding": int(pack.padding),
        "sourceSize": [int(atlas.width), int(atlas.height)],
    }


def _det(uv):
    a, b = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    return a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]


def tangent_frame(points, uv, normals):
    """Construct the same tangent basis used for the delivered vertex attributes."""
    e, f = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    a, b = (uv[:, 1:] - uv[:, :1]).transpose(1, 0, 2)
    delta = _det(uv)[:, None]
    s = ((e * b[:, 1:] - f * a[:, 1:]) / delta)[:, None]
    t = ((f * a[:, :1] - e * b[:, :1]) / delta)[:, None]
    tangent = _unit(s - normals * np.sum(s * normals, axis=2, keepdims=True))
    sign = np.sign(np.sum(np.cross(normals, tangent) * t, axis=2, keepdims=True))
    if np.any(sign == 0) or not np.isfinite(tangent).all():
        raise ValueError("invalid tangent frame")
    return _array(np.concatenate([tangent, sign], axis=-1))


class _Scene:
    def __init__(self, triangles):
        from embreex.mesh_construction import TriangleMesh
        from embreex.rtcore_scene import EmbreeScene

        self.scene = EmbreeScene()
        self.mesh = TriangleMesh(self.scene, _array(triangles))

    def hit(self, origin, directions):
        return self.scene.run(_array(origin), _array(directions), output=1)

    def distances(self, p, rays, length):
        result = self.scene.run(
            _array(p), _array(rays), dists=np.full(len(p), length, np.float32), query="DISTANCE"
        )
        return result


def _bary(hit, sel):
    a, b = hit["u"][sel], hit["v"][sel]
    return np.column_stack([1 - a - b, a, b])


def _mix(tri, bary):
    return np.einsum("nk,nkj->nj", bary, tri)


def raster_hits(uv, resolution):
    """Stream exact BVH hits on the UV plane without a full atlas of barycentrics."""
    scene = _Scene(np.dstack((uv, np.zeros(uv.shape[:2], np.float32))))
    for offset in range(0, resolution * resolution, 131072):
        indexes = np.arange(offset, min(offset + 131072, resolution * resolution))
        y, x = np.divmod(indexes, resolution)
        origin = np.column_stack([(x + 0.5) / resolution, (y + 0.5) / resolution, np.ones(len(x))])
        direction = np.zeros_like(origin)
        direction[:, 2] = -1
        yield indexes, scene.hit(origin, direction)


def rasterize(uv, resolution):
    """Use a BVH on the UV plane to find exact sample barycentrics."""
    coords, ids, weights = [], [], []
    for indexes, hit in raster_hits(uv, resolution):
        ok = hit["primID"] >= 0
        coords.append(indexes[ok])
        ids.append(hit["primID"][ok])
        weights.append(_bary(hit, ok))
    return np.concatenate(coords), np.concatenate(ids), np.concatenate(weights)


def _nearest_surface(points, normals, triangles, limit):
    """Closest point on the matching, front-facing high surface for grazing rays.

    Project onto the triangle planes and all three closed edges. This is an
    exact surface sample, never a vertex colour or extrapolation into padding.
    Use bounded batches so large sweeps cannot allocate an N by M scene matrix.
    """
    n = len(points)
    ids = np.full(n, -1, np.int32)
    bary = np.zeros((n, 3), np.float32)
    best = np.full(n, limit**2, np.float32)
    for first in range(0, len(triangles), 512):
        tri = triangles[first : first + 512]
        a, b, c = tri.transpose(1, 0, 2)
        edges = np.roll(tri, -1, axis=1) - tri
        axes = np.cross(b - a, c - a)
        area2 = np.maximum((axes * axes).sum(1), 1e-30)
        perpendicular = _unit(axes)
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

            facing = dot(np.broadcast_to(normals[sl, None, :], d.shape), perpendicular) > 0.05
            v, w = dot(d, dv), dot(d, dw)
            inside = (v >= 0) & (w >= 0) & (v + w <= 1)
            dist = np.where(inside, dot(d, perpendicular) ** 2, np.inf)
            for k in range(3):
                e = edges[:, k]
                offset = p - tri[:, k]
                t = np.clip(dot(offset, e) / np.maximum((e * e).sum(1), 1e-30), 0, 1)
                q = offset - e * t[..., None]
                d2 = np.einsum("ijk,ijk->ij", q, q)
                better = d2 < dist
                dist[better] = d2[better]
                v[better] = t[better] if k == 0 else 1 - t[better] if k == 1 else 0
                w[better] = t[better] if k == 1 else 1 - t[better] if k == 2 else 0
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


def _project(points, normals, local_ids, weights, low_tri, high_tri, scene=None):
    """Cast both ways against the matching solid so adjacent parts cannot bleed."""
    if low_tri.shape == high_tri.shape and np.array_equal(low_tri, high_tri):
        return local_ids, weights, np.ones(len(points), bool), 0, 0, 0.0
    if scene is None:
        scene = _Scene(high_tri)
    span = max(1e-6, float(np.linalg.norm(np.ptp(high_tri.reshape(-1, 3), axis=0))))
    eps = span * 2e-5
    best = np.full(len(points), np.inf, np.float32)
    idx = np.full(len(points), -1, np.int32)
    bary = np.zeros_like(weights)
    for sign in (-1, 1):
        direction = sign * normals
        hit = scene.hit(points - direction * eps, direction)
        usable = (hit["primID"] >= 0) & (hit["tfar"] < best) & (hit["tfar"] < 0.28 * span)
        # Embree leaves the normal field undefined on missed rays.
        ok = np.flatnonzero(usable)
        ok = ok[(hit["Ng"][ok] * normals[ok]).sum(1) > 0]
        idx[ok] = hit["primID"][ok]
        bary[ok] = _bary(hit, ok)
        best[ok] = hit["tfar"][ok]
    missing = np.flatnonzero(idx < 0)
    if len(missing):
        # At a rounded edge, a low-poly face normal may graze the master
        # without touching it. Try a second direction into the same shell.
        centre = (high_tri.reshape(-1, 3).min(0) + high_tri.reshape(-1, 3).max(0)) * 0.5
        radial = _unit(points[missing] - centre)
        for sign in (-1, 1):
            ray = sign * radial
            hit = scene.hit(points[missing] - eps * ray, ray)
            ok = np.flatnonzero((hit["primID"] >= 0) & (hit["tfar"] < 0.16 * span) & (hit["tfar"] < best[missing]))
            ok = ok[(hit["Ng"][ok] * normals[missing[ok]]).sum(1) > 0]
            idx[missing[ok]] = hit["primID"][ok]
            bary[missing[ok]] = _bary(hit, ok)
            best[missing[ok]] = hit["tfar"][ok]
    closest = np.flatnonzero(idx < 0)
    rescued = 0
    distance = 0.0
    if len(closest):
        found, coords, delta = _nearest_surface(points[closest], normals[closest], high_tri, span * 0.12)
        ok = found >= 0
        ix = closest[ok]
        idx[ix] = found[ok]
        bary[ix] = coords[ok]
        rescued = len(ix)
        distance = float(delta[ok].max(initial=0.0))
    return idx, bary, idx >= 0, len(missing), rescued, distance


def _contact(scene, p, n, radius, samples):
    """Deterministic cosine-weighted hemisphere samples, bounded local AO."""
    up = np.zeros_like(n)
    up[:, 1] = 1
    up[np.abs(n[:, 1]) > 0.95] = [1, 0, 0]
    u = _unit(np.cross(n, up))
    v = np.cross(n, u)
    origin = p + n * (radius * 0.0008)
    visible = np.zeros(len(n), np.float32)
    for i in range(samples):
        a = 2.39996322973 * i
        r = math.sqrt((i + 0.5) / samples)
        ray = (r * math.cos(a)) * u + (r * math.sin(a)) * v + math.sqrt(1 - r * r) * n
        dist = scene.distances(origin, ray, radius)
        visible += np.minimum(1, dist / radius)
    return visible / samples


def _correspondence(high, low, omitted):
    """Operations can expand into several instances. Preserve their source order."""
    omitted = set(omitted)
    if not omitted.issubset({s.source for s in high}):
        raise ValueError("unknown bake-only operation")
    retained = [i for i, s in enumerate(high) if s.source not in omitted]
    missing = np.ones(len(high), bool)
    missing[retained] = False

    def signature(s):
        return s.joined or (s.source,)

    before = [signature(high[i]) for i in retained]
    after = [signature(s) for s in low]
    if before == after:
        return retained, missing

    # A mitre can be feasible at one radial sampling and not at another.
    # Resolve each contributor of a split/merged shell back to its source
    # triangles. Never use the neighbouring shell's ordinal as a fallback.
    from collections import Counter

    error = "high and low prototype operations differ"
    counts = Counter(op for row in before for op in row)
    if counts != Counter(op for row in after for op in row):
        raise ValueError(error)
    changed = set(before).symmetric_difference(after)
    if not any(len(row) > 1 for row in changed):
        raise ValueError(error)
    changed_ops = {op for row in changed for op in row}
    if any(counts[op] != 1 for op in changed_ops):
        raise ValueError(error)  # Ambiguous array copies have no unique source.
    if [row for row in before if row not in changed] != [row for row in after if row not in changed]:
        raise ValueError(error)
    stable = iter(i for i, row in zip(retained, before, strict=True) if row not in changed)
    sources = {op: i for i, row in zip(retained, before, strict=True) if row in changed for op in row}
    mapping = []
    for row in after:
        if row not in changed:
            mapping.append(next(stable))
            continue
        indices = tuple(sorted({sources[op] for op in row}))
        mapping.append(indices[0] if len(indices) == 1 else indices)
    return mapping, missing


def _detail_hits(scene, high, only_detail, points, direction, cage):
    """Transfer a raised detail only if it is the foremost surface in a local cage.

    Test the reverse ray too. A retained surface between the base and the
    detail must shield it, even if both are inside the projection cage.
    """
    hit = scene.hit(points + direction * cage, -direction)
    eligible = np.flatnonzero((hit["primID"] >= 0) & (hit["tfar"] < cage * 0.9999))
    faces = hit["primID"][eligible]
    eligible = eligible[only_detail[high.groups[faces]] & ((hit["Ng"][eligible] * direction[eligible]).sum(1) > 0)]
    if len(eligible):
        outward = direction[eligible]
        ray = scene.hit(points[eligible] + outward * (cage * 1e-4), outward)
        candidate = ray["primID"]
        clear = (
            (candidate < 0)
            | (ray["tfar"] >= cage - hit["tfar"][eligible] - cage * 1e-4)
            | only_detail[high.groups[candidate]]
        )
        eligible = eligible[clear]
    return eligible, hit["primID"][eligible], _bary(hit, eligible), cage - hit["tfar"][eligible]


def _source_uv(shells, metres):
    from .solid_surfaces import material_uv

    return _array(
        np.concatenate([material_uv(s, i, metres)[:, CORNERS].reshape(-1, 3, 2) for i, s in enumerate(shells)])
    )


def _base_texels(base, uv, ids):
    """Bilinear repeat of the archived, prefiltered base-colour mip."""
    result = np.empty((len(uv), 3), np.uint8)
    for mid in np.unique(ids):
        rows = np.flatnonzero(ids == mid)
        image = base[mid - 1]
        for start in range(0, len(rows), 32760):
            ix = rows[start : start + 32760]
            samples = uv[ix, None, :] * len(image) - 0.5
            result[ix] = cv2.remap(image, samples, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)[:, 0]
    return result


def _sample(high, low, uv, resolution, samples, check, correspondence, source_uv=None):
    coords, ids, weights = rasterize(uv, resolution)
    if not len(ids):
        raise ValueError("bake has no UV samples")
    high_tri = high.points[high.faces]
    low_tri = low.points[low.faces]
    frame = tangent_frame(low_tri, uv, low.normals)
    common = _Scene(high_tri)
    size = np.linalg.norm(np.ptp(high.points, axis=0))
    radius = float(size * 0.065)
    thickness_scale = float(size * 0.2)
    order = np.argsort(low.groups[ids], kind="stable")
    group_count = np.bincount(low.groups[ids], minlength=len(low.starts) - 1)
    retained, omitted = correspondence
    use_cage = bool(omitted.any())
    detail_pixels = np.zeros(len(omitted), np.int64)
    count = len(ids)
    pixels = np.zeros((count, 7), np.float32)
    lookup = np.zeros((count, 2), np.float32) if source_uv is not None else None
    cursor = misses = grazing = nearest = 0
    max_nearest = 0.0
    for group, n in enumerate(group_count):
        if not n:
            continue
        if group % 20 == 0:
            check()
        start, stop = low.starts[group : group + 2]
        original = retained[group]
        if isinstance(original, tuple):
            indices = np.concatenate([np.arange(*high.starts[i : i + 2]) for i in original])
            tri = high_tri[indices]
        else:
            h0, h1 = high.starts[original : original + 2]
            tri = high_tri[h0:h1]
        # Physical thickness is measured within the object being baked.
        shell_scene = _Scene(tri)
        span = max(1e-6, float(np.linalg.norm(np.ptp(tri.reshape(-1, 3), axis=0))))
        for offset in range(cursor, cursor + n, 65536):
            sel = order[offset : min(cursor + n, offset + 65536)]
            face, bary = ids[sel], weights[sel]
            p = _mix(low_tri[face], bary)
            normal = _unit(_mix(low.normals[face], bary))
            local, b, ok, grazed, rescued, distance = _project(
                p, normal, face - start, bary, low_tri[start:stop], tri, shell_scene
            )
            nearest += rescued
            max_nearest = max(max_nearest, distance)
            grazing += grazed
            misses += int((~ok).sum())
            if not ok.any():
                continue
            sample = sel[ok]
            b = b[ok]
            source = indices[local[ok]] if isinstance(original, tuple) else h0 + local[ok]
            points = _mix(high_tri[source], b)
            N = normal[ok]
            geom = high_tri[source]
            outward = _unit(np.cross(geom[:, 1] - geom[:, 0], geom[:, 2] - geom[:, 0]))
            thick = shell_scene.distances(points - outward * (span * 1e-5), -outward, span)
            if use_cage:
                idx, detail, weights_detail, height = _detail_hits(
                    common, high, omitted, points, outward, min(float(size) * 0.055, span * 0.16)
                )
                if len(idx):
                    detail_pixels += np.bincount(high.groups[detail], minlength=len(omitted))
                    source[idx] = detail
                    b[idx] = weights_detail
                    q = high_tri[detail]
                    points[idx] = _mix(q, weights_detail)
                    outward[idx] = _unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))
                    thick[idx] += height
            hnorm = _unit(_mix(high.normals[source], b))
            tangent = _mix(frame[face[ok]], bary[ok])
            T = tangent[:, :3]
            T = _unit(T - (N * T).sum(1, keepdims=True) * N)
            B = np.cross(N, T) * np.sign(tangent[:, 3:])
            pixels[sample, :3] = np.stack([(a * hnorm).sum(1) for a in (T, B, N)], axis=1)
            if lookup is not None:
                lookup[sample] = _mix(source_uv[source], b)
            pixels[sample, 3] = _contact(common, points, outward, radius, samples)
            pixels[sample, 4] = np.sum(high.curve[source] * b, axis=1)
            pixels[sample, 5] = np.maximum(thick / thickness_scale, 0)
            pixels[sample, 6] = high.finishes[source]
        cursor += n
    valid = pixels[:, 6] > 0
    if not valid.any():
        raise ValueError("no valid high-poly projections")
    info = {
        "activeUVPixels": count,
        "projectionHitRatio": float(valid.mean()),
        "errorPixelRatio": float((~valid).mean()),
        "misses": int(misses),
        "grazingRays": int(grazing),
        "thicknessScaleM": thickness_scale,
        "aoRadiusM": radius,
        "aoSamples": samples,
        "projectedPixels": int(valid.sum()),
    }
    info.update(
        closestSurfacePixels=nearest,
        maxClosestDistanceM=max_nearest,
        detailProjectedPixels=int(detail_pixels.sum()),
        bakeOnlyShells=int(omitted.sum()),
        unprojectedShells=int(np.count_nonzero(omitted & (detail_pixels == 0))),
    )
    return coords[valid], pixels[valid], info, lookup[valid] if lookup is not None else None


def albedo(coords, lookup, ids, base, directory, *, dilation=None):
    """Replay base colour through an existing high-to-low projection."""
    size = len(ids)
    if (
        ids.shape != (size, size)
        or not len(coords)
        or lookup.shape != (len(coords), 2)
        or coords[0] < 0
        or coords[-1] >= size**2
        or not (coords[1:] > coords[:-1]).all()
        or not np.isfinite(lookup).all()
    ):
        raise ValueError("invalid projection correspondence")
    image = np.zeros((size * size, 3), np.uint8)
    image[coords] = _base_texels(base, lookup, ids.ravel()[coords])
    image = image.reshape(size, size, 3)
    if dilation is None:
        empty = np.ones(size**2, bool)
        empty[coords] = False
        empty = empty.reshape(size, size)
        _, labels = cv2.distanceTransformWithLabels(
            empty.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
    else:
        empty, labels = dilation
    image[empty] = image[~empty][labels[empty] - 1]
    path = Path(directory) / "albedo.png"
    Image.fromarray(image).save(path, compress_level=2)
    return str(path)


def maps(
    high_shells,
    low_shells,
    palette,
    uv,
    resolution,
    directory,
    *,
    samples=12,
    check=lambda: None,
    bake_only=(),
    base=None,
    metres=0.5,
    on_projection=None,
):
    correspondence = _correspondence(high_shells, low_shells, bake_only)
    high = surface(high_shells, palette, high=True)
    low = surface(low_shells, palette)
    source_uv = _source_uv(high_shells, metres) if base is not None else None
    from . import bake_backend

    coords, data, info, lookup = bake_backend.sample(
        _sample, high, low, uv, resolution, samples, check, correspondence, source_uv
    )
    # The nominal span was 20% of the prototype diagonal. Opposite faces
    # of a solid can be much further apart. Preserve the observed maximum
    # before converting to fixed-point, identically on CPU and GPU.
    peak = float(data[:, 5].max())
    if not np.isfinite(peak):
        raise ValueError("invalid thickness projection")
    if peak > 1:
        data[:, 5] /= peak
        info["thicknessScaleM"] *= peak
    atlas = np.zeros((resolution * resolution, 7), np.uint8)
    data[:, :3] = data[:, :3] * 0.5 + 0.5
    data[:, :6] *= 255
    atlas[coords] = np.clip(data + 0.5, 0, 255).astype(np.uint8)
    atlas = atlas.reshape(resolution, resolution, 7)
    # Extend edge colours into padding only. Never count an extended texel
    # as a successful high-poly projection.
    empty = atlas[:, :, 6] == 0
    _, labels = cv2.distanceTransformWithLabels(
        empty.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    atlas[empty] = atlas[~empty][labels[empty] - 1]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for channel, field in zip(CHANNELS, [atlas[:, :, :3], *(atlas[:, :, i] for i in range(3, 7))], strict=True):
        path = directory / (channel + ".png")
        Image.fromarray(field).save(path, compress_level=2)
        outputs[channel] = str(path)
    if lookup is not None:
        outputs["albedo"] = albedo(coords, lookup, atlas[:, :, 6], base, directory, dilation=(empty, labels))
        if on_projection is not None:
            on_projection(coords, lookup)
    return {"maps": outputs, "bakeQuality": info, "resolution": resolution, "finishes": sorted(palette)}


def _srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(rgb, np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(linear, np.float32), 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 0.0), 1.0 / 2.4) - 0.055)
    return np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def apply_weathering_tint(albedo_rgb: np.ndarray, tint: np.ndarray) -> np.ndarray:
    """Multiply an sRGB albedo image by a linear texel-space weathering tint."""
    rgb = np.asarray(albedo_rgb)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("albedo image must be HxWx3 RGB")
    t = np.asarray(tint, np.float32)
    if t.shape[:2] != rgb.shape[:2]:
        t = cv2.resize(t, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    if t.ndim == 2:
        t = t[..., None]
    weathered = _linear_to_srgb(_srgb_to_linear(rgb[..., :3]) * t[..., :3])
    if rgb.shape[2] == 4:
        return np.concatenate([weathered, rgb[..., 3:4]], axis=-1)
    return weathered


def paint(info, palette):
    """Use actual material IDs and explicitly authored deltas on the measured masks.

    Computes both ORM roughness/metallic deltas and texel-space weathering tint
    (exposed-edge brightening from `curvature` and contact-AO darkening from `ao`,
    strictly driven by each material's explicit `edge` / `contact` parameters).
    """
    from .solid_surfaces import _png, validate_palette

    palette = validate_palette(palette)

    def read(slot):
        with Image.open(info["maps"][slot]) as image:
            return np.array(image)

    ids = read("material_id")
    if ids.min() < 1 or ids.max() > len(info["finishes"]):
        raise ValueError("material ID is outside the prototype palette")
    slots = [palette[name] for name in info["finishes"]]
    ao = read("ao").astype(np.float32) / 255.0
    packed = np.empty((*ids.shape, 3), np.float32)
    packed[..., 0] = ao
    for channel in (1, 2):
        packed[..., channel] = np.asarray([0, *(p[channel] for p in slots)], np.float32)[ids]

    need_curv = any("edge" in p[3] and p[6] > 0 and any(p[3]["edge"]) for p in slots)
    edge_mask = np.maximum((read("curvature").astype(np.float32) - 128.0) / 127.0, 0.0) if need_curv else None
    contact_mask = 1.0 - ao

    for key in ("edge", "contact"):
        if not any(key in p[3] and p[6] > 0 and any(p[3][key][1:]) for p in slots):
            continue
        mask = edge_mask if key == "edge" else contact_mask
        for channel in (1, 2):
            delta = [p[6] * p[3].get(key, (0, 0, 0))[channel] for p in slots]
            packed[..., channel] += mask * np.asarray([0, *delta], np.float32)[ids]
    orm = _png(255 * packed)

    # Texel-space weathering tint driven strictly by authored edge/contact terms.
    tint_scalar = np.ones(ids.shape, np.float32)
    weathered = False
    if edge_mask is not None and any("edge" in p[3] and p[6] * p[3]["edge"][0] > 0 for p in slots):
        edge_strength = np.asarray([0.0, *(p[6] * p[3].get("edge", (0.0, 0.0, 0.0))[0] for p in slots)], np.float32)[ids]
        # Convex exposed edges brighten slightly to emulate edge wear.
        tint_scalar *= 1.0 + 0.35 * edge_strength * edge_mask
        weathered = True
    if any("contact" in p[3] and p[6] * p[3]["contact"][0] > 0 for p in slots):
        contact_strength = np.asarray([0.0, *(p[6] * p[3].get("contact", (0.0, 0.0, 0.0))[0] for p in slots)], np.float32)[ids]
        # Occluded crevices darken from baked contact AO.
        tint_scalar *= np.clip(1.0 - contact_strength * contact_mask, 0.05, 1.0)
        weathered = True
    tint_scalar = np.clip(tint_scalar, 0.05, 1.5).astype(np.float32)
    tint = np.repeat(tint_scalar[..., None], 3, axis=-1) if weathered else np.broadcast_to(np.float32(1.0), (*ids.shape, 3))

    result = {
        "orm": orm,
        "normal": Path(info["maps"]["normal"]).read_bytes(),
        "tint": tint,
        "weathered": weathered,
        "side": info["resolution"],
    }
    albedo_path = (info.get("maps") or {}).get("albedo")
    if albedo_path and Path(albedo_path).is_file():
        if weathered:
            with Image.open(albedo_path) as image:
                weathered_rgb = apply_weathering_tint(np.asarray(image.convert("RGB")), tint)
            result["albedo"] = _png(weathered_rgb)
        else:
            result["albedo"] = Path(albedo_path).read_bytes()
    return result
