"""Optional CUDA counterpart of solid_bake._sample.

Run only on local analytic geometry. A grouped BVH keeps the source shell
identity during projection and thickness measurement. Queries for occlusion
and small raised detail intentionally see the entire prototype. All ray and
distance limits are expressed in the same metres as the CPU implementation.
"""

import math

import numpy as np
import warp as wp

from . import solid_bake as sb


@wp.func
def _weights(u: float, v: float):
    return wp.vec3(u, v, 1.0 - u - v)


@wp.func
def _v3(data: wp.array[wp.vec3], face: int, b: wp.vec3):
    i = 3 * face
    return data[i] * b[0] + data[i + 1] * b[1] + data[i + 2] * b[2]


@wp.func
def _edge(p: wp.vec3, q: wp.vec3):
    return wp.clamp(wp.dot(p, q) / wp.max(wp.dot(q, q), 1.0e-30), 0.0, 1.0)


@wp.func
def _closest(mesh: wp.uint64, p: wp.vec3, n: wp.vec3, limit: float, group: int, groups: wp.array[int]):
    # The closest point may be on an edge. Test the plane and all three
    # closed segments of each front-facing triangle intersecting the cage.
    bounds = wp.vec3(limit, limit, limit)
    query = wp.mesh_query_aabb(mesh, p - bounds, p + bounds)
    # Warp treats Python numeric literals as compile-time constants. Both
    # the query cursor and the best triangle are updated in a dynamic loop.
    tri = wp.int32(0)
    best = limit * limit
    source = wp.int32(-1)
    bary = wp.vec3()
    while wp.mesh_query_aabb_next(query, tri):
        if groups[tri] != group:
            continue
        a = wp.mesh_eval_position(mesh, tri, 1.0, 0.0)
        b = wp.mesh_eval_position(mesh, tri, 0.0, 1.0)
        c = wp.mesh_eval_position(mesh, tri, 0.0, 0.0)
        axis = wp.cross(b - a, c - a)
        if wp.dot(wp.normalize(axis), n) <= 0.05:
            continue
        inv = 1.0 / wp.max(wp.dot(axis, axis), 1.0e-30)
        v = wp.dot(p - a, wp.cross(c - a, axis)) * inv
        w = wp.dot(p - a, wp.cross(axis, b - a)) * inv
        if v >= 0.0 and w >= 0.0 and (v + w) <= 1.0:
            d2 = wp.length_sq(p - a - v * (b - a) - w * (c - a))
            if d2 < best:
                source = tri
                best = d2
                bary = wp.vec3(1.0 - v - w, v, w)
        else:
            t = _edge(p - a, b - a)
            d2 = wp.length_sq(p - a - t * (b - a))
            if d2 < best:
                source = tri
                best = d2
                bary = wp.vec3(1.0 - t, t, 0.0)
            t = _edge(p - b, c - b)
            d2 = wp.length_sq(p - b - t * (c - b))
            if d2 < best:
                source = tri
                best = d2
                bary = wp.vec3(0.0, 1.0 - t, t)
            t = _edge(p - c, a - c)
            d2 = wp.length_sq(p - c - t * (a - c))
            if d2 < best:
                source = tri
                best = d2
                bary = wp.vec3(t, 0.0, 1.0 - t)
    return source, bary, wp.sqrt(best)


@wp.func
def _occlusion(mesh: wp.uint64, p: wp.vec3, n: wp.vec3, radius: float, dirs: wp.array[wp.vec3]):
    up = wp.vec3(0.0, 1.0, 0.0)
    if wp.abs(n[1]) > 0.95:
        up = wp.vec3(1.0, 0.0, 0.0)
    u = wp.normalize(wp.cross(n, up))
    v = wp.cross(n, u)
    origin = p + n * (radius * 0.0008)
    total = wp.float32(0.0)
    for i in range(dirs.shape[0]):
        d = dirs[i]
        ray = u * d[0] + v * d[1] + n * d[2]
        hit = wp.mesh_query_ray(mesh, origin, ray, radius)
        if hit.result:
            total += wp.min(1.0, hit.t / radius)
        else:
            total += 1.0
    return total / float(dirs.shape[0])


@wp.kernel(enable_backward=False)
def _transfer(
    mesh: wp.uint64,
    hi_groups: wp.array[int],
    hi_normals: wp.array[wp.vec3],
    hi_curves: wp.array[wp.vec3],
    hi_finishes: wp.array[int],
    hi_uv: wp.array[wp.vec2],
    omitted: wp.array[int],
    lo_triangles: wp.array[wp.vec3],
    lo_normals: wp.array[wp.vec3],
    frames: wp.array[wp.vec4],
    lo_source: wp.array[int],
    direct: wp.array[int],
    centres: wp.array[wp.vec3],
    spans: wp.array[float],
    size: float,
    directions: wp.array[wp.vec3],
    faces: wp.array[int],
    coords: wp.array[wp.vec3],
    cage: bool,
    pixels: wp.array2d[float],
    counters: wp.array[int],
    detail: wp.array[int],
    distances: wp.array[float],
):
    tid = wp.tid()
    face = faces[tid]
    b = coords[tid]
    p = _v3(lo_triangles, face, b)
    n = wp.normalize(_v3(lo_normals, face, b))
    group = lo_source[face]
    span = spans[group]
    root = wp.mesh_get_group_root(mesh, group)
    source = direct[face]
    weights = b
    if source < 0:
        eps = span * 2.0e-5
        for axis in range(2):
            direction = n
            limit = span * 0.28
            if axis == 1:
                if source >= 0:
                    break
                wp.atomic_add(counters, 0, 1)
                direction = wp.normalize(p - centres[group])
                limit = span * 0.16
            for side in range(2):
                ray = direction * (2.0 * float(side) - 1.0)
                hit = wp.mesh_query_ray(mesh, p - ray * eps, ray, limit, root)
                if hit.result and hit.t < limit and wp.dot(hit.normal, n) > 0.0:
                    limit = hit.t
                    source = hit.face
                    weights = _weights(hit.u, hit.v)
        if source < 0:
            idx, nearest, distance = _closest(mesh, p, n, span * 0.12, group, hi_groups)
            if idx < 0:
                wp.atomic_add(counters, 1, 1)
                return
            source = idx
            weights = nearest
            wp.atomic_add(counters, 2, 1)
            wp.atomic_max(distances, 0, distance)

    point = wp.mesh_eval_position(mesh, source, weights[0], weights[1])
    normal = wp.mesh_eval_face_normal(mesh, source)
    inner = wp.mesh_query_ray(mesh, point - normal * (span * 1.0e-5), -normal, span, root)
    thickness = span
    if inner.result:
        thickness = inner.t
    if cage:
        radius = wp.min(size * 0.055, span * 0.16)
        top = wp.mesh_query_ray(mesh, point + normal * radius, -normal, radius * 0.9999)
        if top.result and omitted[hi_groups[top.face]] > 0 and wp.dot(top.normal, normal) > 0.0:
            back = wp.mesh_query_ray(mesh, point + normal * (radius * 0.0001), normal, radius)
            if not back.result or back.t >= radius - top.t - radius * 0.0001 or omitted[hi_groups[back.face]] > 0:
                source = top.face
                weights = _weights(top.u, top.v)
                thickness += radius - top.t
                normal = top.normal
                point = wp.mesh_eval_position(mesh, source, top.u, top.v)
                wp.atomic_add(detail, hi_groups[source], 1)
    shading = wp.normalize(_v3(hi_normals, source, weights))
    tangent = frames[face * 3] * b[0] + frames[face * 3 + 1] * b[1] + frames[face * 3 + 2] * b[2]
    t = wp.vec3(tangent[0], tangent[1], tangent[2])
    t = wp.normalize(t - wp.dot(t, n) * n)
    bitangent = wp.cross(n, t) * wp.sign(tangent[3])
    pixels[tid, 0] = wp.dot(t, shading)
    pixels[tid, 1] = wp.dot(bitangent, shading)
    pixels[tid, 2] = wp.dot(n, shading)
    pixels[tid, 3] = _occlusion(mesh, point, normal, size * 0.065, directions)
    pixels[tid, 4] = wp.dot(hi_curves[source], weights)
    # Keep long paths until the common CPU/CUDA atlas encoding step.
    pixels[tid, 5] = wp.max(thickness / (size * 0.2), 0.0)
    pixels[tid, 6] = float(hi_finishes[source])
    if hi_uv.shape[0] > 0:
        k = source * 3
        lookup = hi_uv[k] * weights[0] + hi_uv[k + 1] * weights[1] + hi_uv[k + 2] * weights[2]
        pixels[tid, 7] = lookup[0]
        pixels[tid, 8] = lookup[1]


@wp.kernel(enable_backward=False)
def _layer_fields(
    mesh: wp.uint64,
    points: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    directions: wp.array[wp.vec3],
    scale: float,
    result: wp.array[wp.vec2],
):
    i = wp.tid()
    p = points[i]
    n = normals[i]
    visibility = _occlusion(mesh, p, n, scale * 0.042, directions)
    inner = wp.mesh_query_ray(mesh, p - n * (scale * 0.000025), -n, scale)
    depth = scale
    if inner.result:
        depth = inner.t
    result[i] = wp.vec2(1.0 - visibility, depth)


def _hemisphere(samples):
    directions = []
    for i in range(samples):
        az = 2.39996322973 * i
        r = math.sqrt((i + 0.5) / samples)
        directions.append([r * math.cos(az), r * math.sin(az), math.sqrt(1.0 - r * r)])
    return directions


def layer_fields(triangles, points, normals, indices, scale, samples, check, device):
    """One BVH for one rigid frame. Bound staging memory regardless of corner count."""

    def put(x, kind=wp.vec3):
        return wp.array(np.ascontiguousarray(x), dtype=kind, device=device)

    vertices = put(triangles.reshape(-1, 3))
    faces = put(np.arange(len(triangles) * 3, dtype=np.int32), wp.int32)
    mesh = wp.Mesh(vertices, faces)
    directions = put(_hemisphere(samples))
    out = np.empty((len(indices), 2), np.float32)
    for start in range(0, len(indices), 262144):
        check()
        k = indices[start : start + 262144]
        p = put(points[k])
        n = put(normals[k])
        result = wp.empty(len(k), dtype=wp.vec2, device=device)
        wp.launch(
            _layer_fields, dim=len(k), inputs=[mesh.id, p, n, directions, float(scale), result], device=device
        )
        out[start : start + len(k)] = result.numpy()
    if not np.isfinite(out).all():
        raise ValueError("invalid assembly ray sample")
    return out


def sample(high, low, uv, resolution, samples, check, correspondence, source_uv, device):
    retained, omitted = correspondence
    lo_tri = low.points[low.faces]
    hi_tri = high.points[high.faces]
    bounds = np.array(
        [[a.min(0), a.max(0)] for i, j in zip(high.starts, high.starts[1:]) for a in (hi_tri[i:j].reshape(-1, 3),)]
    )
    extent = float(np.linalg.norm(np.ptp(high.points, axis=0)))
    spans = np.maximum(np.linalg.norm(bounds[:, 1] - bounds[:, 0], axis=1), 1.0e-6)
    direct = np.full(len(lo_tri), -1, np.int32)
    for g, origin in enumerate(retained):
        i, j = low.starts[g : g + 2]
        a, b = high.starts[origin : origin + 2]
        if np.array_equal(lo_tri[i:j], hi_tri[a:b]):
            direct[i:j] = np.arange(a, b, dtype=np.int32)
    directions = _hemisphere(samples)
    check()

    def put(x, kind=wp.vec3):
        return wp.array(np.ascontiguousarray(x), dtype=kind, device=device)

    groups = put(high.groups, wp.int32)
    vertices = put(high.points)
    indices = put(high.faces.ravel(), wp.int32)
    # SAH construction on the host avoids thousands of GPU-wide radix
    # operations for small source shells with only a few dozen triangles.
    mesh = wp.Mesh(vertices, indices, groups=groups, bvh_constructor="sah")
    local_uv = source_uv.reshape(-1, 2) if source_uv is not None else np.empty((0, 2), np.float32)
    args = [
        mesh.id,
        groups,
        put(high.normals.reshape(-1, 3)),
        put(high.curve),
        put(high.finishes.astype(np.int32), wp.int32),
        put(local_uv, wp.vec2),
        put(omitted.astype(np.int32), wp.int32),
        put(lo_tri.reshape(-1, 3)),
        put(low.normals.reshape(-1, 3)),
        put(sb.tangent_frame(lo_tri, uv, low.normals).reshape(-1, 4), wp.vec4),
        put(np.asarray(retained, np.int32)[low.groups], wp.int32),
        put(direct, wp.int32),
        put(bounds.mean(1)),
        put(spans, wp.float32),
        extent,
        put(directions),
    ]
    counters = wp.zeros(3, dtype=wp.int32, device=device)
    detail = wp.zeros(len(omitted), dtype=wp.int32, device=device)
    distance = wp.zeros(1, dtype=wp.float32, device=device)
    coords, faces, weights = sb.rasterize(uv, resolution)
    if not len(faces):
        raise ValueError("bake has no UV samples")
    out = np.empty((len(faces), 9 if source_uv is not None else 7), np.float32)
    for start in range(0, len(faces), 262144):
        check()
        sl = slice(start, start + 262144)
        result = wp.zeros(out[sl].shape, dtype=wp.float32, device=device)
        wp.launch(
            _transfer,
            dim=len(out[sl]),
            device=device,
            inputs=[
                *args,
                put(faces[sl], wp.int32),
                put(weights[sl]),
                bool(omitted.any()),
                result,
                counters,
                detail,
                distance,
            ],
        )
        out[sl] = result.numpy()
    grazing, misses, rescued = counters.numpy().tolist()
    extras = detail.numpy()
    valid = out[:, 6] > 0
    if not valid.any() or int(valid.sum()) + misses != len(coords) or not np.isfinite(out).all():
        raise ValueError("invalid CUDA projection")
    info = {
        "activeUVPixels": len(coords),
        "projectionHitRatio": float(valid.mean()),
        "errorPixelRatio": float((~valid).mean()),
        "misses": misses,
        "grazingRays": grazing,
        "thicknessScaleM": extent * 0.2,
        "aoRadiusM": extent * 0.065,
        "aoSamples": samples,
        "projectedPixels": int(valid.sum()),
        "closestSurfacePixels": rescued,
        "maxClosestDistanceM": float(distance.numpy()[0]),
        "detailProjectedPixels": int(extras.sum()),
        "bakeOnlyShells": int(omitted.sum()),
        "unprojectedShells": int(np.count_nonzero(omitted & (extras == 0))),
        "backend": "cuda",
    }
    if misses:
        out = out[valid]
        coords = coords[valid]
    return coords, out[:, :7], info, out[:, 7:] if source_uv is not None else None
