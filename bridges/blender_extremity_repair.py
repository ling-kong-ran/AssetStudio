"""Replace lost protrusions at a pair of nearby transverse surface collars.

All geometric tests run in world space in rest pose. Source topology is welded
only on a private BMesh. Each proposal owns its destination copy until validated.
"""
import math
from collections import deque
from contextlib import contextmanager

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class CollarError(ValueError):
    """The proposed local surgery cannot be certified."""


class CollarMismatch(CollarError):
    def __init__(self, distance):
        self.distance = distance
        super().__init__('source collar misses base')


def prepare_graft_tessellation(obj):
    """Keep welded glTF triangles manifold when quads meet at a two-edge corner."""
    with _owned(bmesh.new()) as bm:
        bm.from_mesh(obj.data)
        span = float(np.ptp(np.asarray([v.co[:] for v in bm.verts]), axis=0).max())
        tiny = [e for e in bm.edges if e.calc_length() < span*1e-7]
        if tiny:
            bmesh.ops.dissolve_degenerate(bm, edges=tiny, dist=span*1e-7)
        # Neighboring quads can tessellate across the same diagonal, creating
        # duplicate export triangles despite a closed polygon cage. Split them
        # through their two-edge corner to preserve both sides of the surface.
        splits = [(v,f) for v in bm.verts if len(v.link_edges)==2 and v.is_manifold
                  for f in v.link_faces if len(f.verts)==4]
        for v, f in splits:
            if f.is_valid and len(f.verts)==4:
                loop = next(l for l in f.loops if l.vert == v)
                bmesh.utils.face_split(f, v, loop.link_loop_next.link_loop_next.vert)
        if tiny or splits:
            bm.to_mesh(obj.data)


@contextmanager
def _owned(bm):
    try:
        yield bm
    finally:
        bm.free()


def _world_mesh(obj):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    bm.normal_update()
    return bm


def _close_solver_pinholes(base, source, span):
    """Restore small missing faces only when the welded reference is closed."""
    borders = {e for e in base.edges if e.is_boundary}
    if not borders or any(not e.is_manifold for e in source.edges):
        return False
    while borders:
        edge = borders.pop()
        component, stack = {edge}, [edge]
        while stack:
            for v in stack.pop().verts:
                for e in v.link_edges:
                    if e in borders:
                        borders.remove(e)
                        component.add(e)
                        stack.append(e)
        rim = _loop(component)
        if len(rim)>12 or max((v.co-rim[0].co).length for v in rim) > .025*span:
            raise CollarError('open solver boundary exceeds local hole tolerance')
        base.faces.new(rim)
    bmesh.ops.triangulate(base, faces=[f for f in base.faces if len(f.verts)>4])
    bmesh.ops.recalc_face_normals(base, faces=list(base.faces))
    if any(not e.is_manifold for e in base.edges) or any(not v.is_manifold for v in base.verts):
        raise CollarError('open solver boundary could not be closed')
    return True


def _components(faces):
    pending = set(faces)
    while pending:
        stack = [pending.pop()]
        component = set(stack)
        while stack:
            for edge in stack.pop().edges:
                for face in edge.link_faces:
                    if face in pending:
                        pending.remove(face)
                        component.add(face)
                        stack.append(face)
        yield component


def _rim(region):
    return {e for f in region for e in f.edges
            if len(e.link_faces) != 2 or any(g not in region for g in e.link_faces)}


def _face_exclusion(guide, source, span):
    if not guide:
        return lambda point: False
    camera = guide['camera']
    origin, right, up, forward = (Vector(camera[k]) for k in
                                  ('ortho_origin', 'cam_right', 'cam_up', 'cam_forward'))
    scale = camera['ortho_scale']
    oval = np.asarray(guide['landmarks_uv']['face_oval'])
    lower, upper = oval.min(axis=0), oval.max(axis=0)

    def excluded(point):
        offset = point - origin
        uv = (.5 + offset.dot(right) / scale, .5 - offset.dot(up) / scale)
        if not all(lower[i] <= uv[i] <= upper[i] for i in range(2)):
            return False
        hit = source.ray_cast(point - forward * offset.dot(forward), forward)[0]
        return hit is not None and (hit - point).length < .02 * span
    return excluded


def _section(seed, plane, normal, center, radius, limit):
    """Flood only the connected side of the plane containing the damaged tip."""
    height = plane.dot(normal)
    def inside(face):
        return any(v.co.dot(normal) > height for v in face.verts)
    if not inside(seed):
        raise CollarError('seed outside collar')
    faces, stack = {seed}, [seed]
    while stack:
        face = stack.pop()
        if len(faces) > limit or (face.calc_center_median() - center).length > radius:
            raise CollarError('cut extends beyond local patch')
        for e in face.edges:
            if all(v.co.dot(normal) <= height for v in e.verts):
                continue
            for other in e.link_faces:
                if other not in faces and inside(other):
                    faces.add(other)
                    stack.append(other)
    return faces


def _collars(cluster, tip, span, distances):
    """Face-ring growth estimates the inward path even on a bent appendage."""
    region = set(cluster)
    frontier = set(cluster)
    proposals = []
    centers = []
    for ring in range(90):
        border = _rim(frontier) if ring == 0 else {
            e for f in frontier for e in f.edges if any(g not in region for g in e.link_faces)}
        verts = {v for e in border for v in e.verts}
        if not verts:
            break
        center = sum((v.co for v in sorted(verts, key=lambda v: v.index)), Vector()) / len(verts)
        centers.append(center)
        normal = tip.co - center
        depth = normal.length / span
        if depth > .27 or len(region) > 6500:
            break
        if depth > .014 and ring % 2 == 0:
            # Prefer a quiet collar beyond the entire branch over separate
            # fingertip plugs. Verify the actual planar cut again after clipping.
            roughness = np.percentile([distances[v] for v in verts], 90) / span
            directions = [normal.normalized()]
            if len(centers) > 5:
                directions.append((centers[-6] - center).normalized())
            for direction in directions:
                proposals.append((roughness < .0035, depth, center, direction))
        frontier = {g for e in border for g in e.link_faces if g not in region}
        if not frontier:
            break
        region.update(frontier)
    return [(p, n) for _, _, p, n in sorted(proposals, key=lambda x: (x[1], x[0]), reverse=True)]


def _cut(bm, faces, plane, normal, clear_inner, epsilon):
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    edges = {e for f in faces for e in f.edges}
    verts = {v for e in edges for v in e.verts}
    geometry = [item for group in (verts, edges, faces) for item in sorted(group, key=lambda x: x.index)]
    bmesh.ops.bisect_plane(bm, geom=geometry, plane_co=plane,
                           plane_no=normal, dist=epsilon, clear_inner=clear_inner,
                           clear_outer=not clear_inner)


def _loop(edges):
    edges = set(edges)
    if not edges:
        raise CollarError('empty collar')
    start = min((v for e in edges for v in e.verts), key=lambda v: tuple(v.co))
    result = [start]
    current = start
    while edges:
        choices = [e for e in current.link_edges if e in edges]
        if not choices or len(choices) != (2 if len(result) == 1 else 1):
            raise CollarError('branched or disconnected collar')
        edge = choices[0]
        edges.remove(edge)
        current = edge.other_vert(current)
        if current == start:
            if edges:
                raise CollarError('multiple collars')
            break
        result.append(current)
    if current != start or len(result) < 3:
        raise CollarError('open collar')
    return result


def _patch_mesh(faces, plane, normal, span):
    patch = bmesh.new()
    try:
        ordered = sorted({v for f in faces for v in f.verts}, key=lambda v: v.index)
        verts = {v: patch.verts.new(v.co) for v in ordered}
        for face in sorted(faces, key=lambda f: f.index):
            patch.faces.new([verts[v] for v in face.verts])
        _cut(patch, list(patch.faces), plane, normal, True, span * 1e-7)
        # Small source holes completely inside the cut can be closed locally.
        holes = [e for e in patch.edges if e.is_boundary and
                 any(abs((v.co-plane).dot(normal)) > span*1e-5 for v in e.verts)]
        if holes:
            if len(holes) > 16 or any(e.calc_length() > span*.0035 for e in holes):
                raise CollarError('open source surface')
            bmesh.ops.holes_fill(patch, edges=holes, sides=8)
        _loop(e for e in patch.edges if e.is_boundary)
        if len(patch.verts)-len(patch.edges)+len(patch.faces) != 1:
            raise CollarError('source cap is not a disk')
        return patch
    except BaseException:
        patch.free()
        raise


def _simplify(patch, budget):
    """QEM collapse with a low-weight collar, then pair compatible triangles."""
    bmesh.ops.triangulate(patch, faces=list(patch.faces))
    mesh = bpy.data.meshes.new('Extremity patch')
    obj = bpy.data.objects.new('Extremity patch', mesh)
    bpy.context.collection.objects.link(obj)
    try:
        rim = [v for v in patch.verts if v.is_boundary]
        patch.to_mesh(mesh)
        group = obj.vertex_groups.new(name='Interior collapse')
        group.add(list(range(len(mesh.vertices))), 1., 'REPLACE')
        group.add([v.index for v in rim], .05, 'REPLACE')
        modifier = obj.modifiers.new('Local curvature simplification', 'DECIMATE')
        modifier.ratio = min(1., 2 * budget / max(1, len(patch.faces)))
        modifier.vertex_group = group.name
        modifier.vertex_group_factor = 10.
        deps = bpy.context.evaluated_depsgraph_get()
        patch.clear()
        patch.from_mesh(obj.evaluated_get(deps).data)
    finally:
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(mesh)
    _pair_triangles(patch)
    return _loop(e for e in patch.edges if e.is_boundary)


def _pair_triangles(patch, selected=None):
    """Augment Blender's greedy matching across short alternating triangle strips."""
    angle = math.radians(68)
    patch.verts.index_update()
    patch.faces.index_update()
    patch.normal_update()
    triangles = set(patch.faces if selected is None else selected)
    with _owned(patch.copy()) as greedy:
        greedy.faces.ensure_lookup_table()
        ordered = sorted(triangles, key=lambda f: f.index)
        merged = bmesh.ops.join_triangles(greedy, faces=[greedy.faces[f.index] for f in ordered],
                                 angle_face_threshold=angle,
                                 angle_shape_threshold=angle, cmp_sharp=False,
                                 cmp_seam=False, cmp_uvs=False)
        quads = {frozenset(v.index for v in f.verts) for f in merged['faces'] if len(f.verts)==4}
    neighbors = {f: {} for f in triangles}
    mate = {}
    for e in patch.edges:
        if not e.is_manifold:
            continue
        f, g = e.link_faces
        if f not in triangles or g not in triangles:
            continue
        verts = set(f.verts) | set(g.verts)
        if len(verts) != 4 or f.normal.dot(g.normal) < math.cos(angle):
            continue
        a, b = e.verts
        c = next(v for v in f.verts if v not in e.verts[:])
        d = next(v for v in g.verts if v not in e.verts[:])
        if patch.edges.get((c, d)):
            continue
        ring = [a.co, c.co, b.co, d.co]
        turns = [(ring[i]-ring[i-1]).cross(ring[(i+1)%4]-ring[i]) for i in range(4)]
        if any(turn.dot(turns[0]) <= 0 for turn in turns):
            continue
        neighbors[f][g] = neighbors[g][f] = e
        if frozenset(v.index for v in verts) in quads:
            mate[f], mate[g] = g, f
    for start in sorted(triangles, key=lambda f: f.index):
        if start in mate:
            continue
        queue, seen = deque([[start]]), {start}
        while queue:
            path = queue.popleft()
            end = path[-1]
            free = next((g for g in neighbors[end] if g not in mate and g != start), None)
            if free is not None:
                path.append(free)
                for a,b in zip(path[::2],path[1::2]):
                    mate[a], mate[b] = b, a
                break
            if len(path) < 9:
                for g in neighbors[end]:
                    partner = mate.get(g)
                    if partner is not None and partner not in seen and g not in path:
                        seen.add(partner)
                        queue.append(path + [g,partner])
    edges = {neighbors[f][g] for f,g in mate.items()}
    patch.edges.index_update()
    bmesh.ops.dissolve_edges(patch, edges=sorted(edges, key=lambda e: e.index), use_verts=False)


def pair_closed_source(obj, high, budget):
    """Retain an already in-budget closed surface if the field solve opens it."""
    with _owned(bmesh.new()) as bm:
        bm.from_mesh(high.data)
        span = float(np.ptp(np.asarray([v.co[:] for v in bm.verts]), axis=0).max())
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=span*1e-6)
        if any(not e.is_manifold for e in bm.edges):
            return False
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        if len(bm.faces) > 2.1*budget:
            return False
        _pair_triangles(bm)
        if len(bm.faces) > 1.2*budget or any(not v.is_manifold for v in bm.verts):
            return False
        bm.to_mesh(obj.data)
        print(f"Retained closed source on {obj.name} by pairing its in-budget triangles", flush=True)
        return True


def _stitch(bm, outer, inner):
    """Monotone zipper ordered by arc length, allowing unequal vertex counts."""
    def closest(loop, point):
        return min(range(len(loop)), key=lambda i: (loop[i].co - point).length_squared)
    k = closest(inner, outer[0].co)
    inner = inner[k:] + inner[:k]
    # Area vectors are more stable than local tangents on noisy scanned collars.
    def orientation(loop):
        origin = loop[0].co
        return sum(((v.co-origin).cross(w.co-origin) for v,w in zip(loop, loop[1:]+loop[:1])), Vector())
    if orientation(outer).dot(orientation(inner)) < 0:
        inner = inner[:1] + inner[:0:-1]
    def lengths(loop):
        result = np.cumsum([0.] + [(v.co-w.co).length for v,w in zip(loop,loop[1:]+loop[:1])])
        return result / result[-1]
    a, b = lengths(outer), lengths(inner)
    i = j = 0
    faces = []
    while i < len(outer) or j < len(inner):
        oi, ij = outer[i % len(outer)], inner[j % len(inner)]
        x = a[i+1] if i < len(outer) else math.inf
        y = b[j+1] if j < len(inner) else math.inf
        if i < len(outer) and j < len(inner) and abs(x-y) < .5*min(x-a[i], y-b[j]):
            i += 1
            j += 1
            poly = [oi, outer[i % len(outer)], inner[j % len(inner)], ij]
        elif x < y:
            i += 1
            poly = [oi, outer[i % len(outer)], ij]
        else:
            j += 1
            poly = [oi, inner[j % len(inner)], ij]
        faces.append(bm.faces.new(poly))
    return faces


def _intersections(bm, changed):
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    collisions = set()
    for i, j in tree.overlap(tree):
        if i >= j:
            continue
        f, g = bm.faces[i], bm.faces[j]
        if (f in changed or g in changed) and not set(f.verts).intersection(g.verts):
            collisions.update((f, g))
    return collisions


def _triangle_crossings(bm, allowed=()):
    """Compare tessellated geometry, including intersections across two bent quads."""
    bm.verts.index_update()
    tris = bm.calc_loop_triangles()
    indices = [tuple(l.vert.index for l in t) for t in tris]
    tree = BVHTree.FromPolygons([v.co for v in bm.verts], indices, all_triangles=True)
    crossings = {}
    for i, j in tree.overlap(tree):
        if i >= j or not set(indices[i]).isdisjoint(indices[j]):
            continue
        pair = tuple(sorted(tuple(sorted(tuple(l.vert.co) for l in tris[k])) for k in (i,j)))
        if pair not in allowed:
            crossings[pair] = (tris[i][0].face, tris[j][0].face)
    return crossings


def _validate_support(bm, baseline, prior_surface, span):
    # Re-tessellation of a nonplanar quad can introduce a crossing after all
    # displacement checks passed. Ease only those faces back onto the intact
    # pre-fit surface, or reject the candidate before it reaches obj.data.
    for _ in range(5):
        crossings = _triangle_crossings(bm, baseline)
        if not crossings:
            return
        verts = {v for pair in crossings.values() for f in pair for v in f.verts}
        updates = {}
        for v in verts:
            avg = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
            ref = prior_surface.find_nearest(v.co)[0]
            offset = .35*(avg-v.co) + .35*(ref-v.co)
            updates[v] = offset.normalized()*min(offset.length, span*.0007)
        for v, delta in updates.items():
            v.co += delta
    if _triangle_crossings(bm, baseline):
        raise CollarError('collar support introduces triangle intersections')


def _safe_displace(bm, offsets):
    """Backtrack independently at folded or intersecting faces."""
    original = {v: v.co.copy() for v in offsets}
    changed = {f for v in original for f in v.link_faces}
    bm.normal_update()
    normals = {f: f.normal.copy() for f in changed}
    for v, delta in offsets.items():
        v.co += delta
    for attempt in range(7):
        bm.normal_update()
        bad = _intersections(bm, changed)
        bad.update(f for f in changed if f.normal.dot(normals[f]) < .15)
        if not bad:
            return
        for v in {v for f in bad for v in f.verts if v in original}:
            v.co = original[v] if attempt >= 4 else v.co.lerp(original[v], .55)
    if _intersections(bm, changed):
        for v, point in original.items():
            v.co = point


def _fit_samples(bm, samples, span, *, surface=None):
    """Fit reverse nearest-face residuals. With no new support faces, keep the vertices on the source."""
    bm.faces.ensure_lookup_table()
    for _ in range(5):
        tree = BVHTree.FromBMesh(bm)
        weights, offsets = {}, {}
        for sample in samples:
            point, _, index, distance = tree.find_nearest(sample)
            if distance < span*.0012:
                continue
            for v in bm.faces[index].verts:
                w = 1 / (span*.0005 + (v.co-point).length)
                weights[v] = weights.get(v, 0.) + w
                offsets[v] = offsets.get(v, Vector()) + w*(sample-point)
        if not offsets:
            break
        moves = {v: .7*delta/weights[v] for v, delta in offsets.items()}
        if surface is not None:
            moves = {v: surface.find_nearest(v.co + step)[0] - v.co for v, step in moves.items()}
        _safe_displace(bm, moves)


def _local_field(base, tree, distances):
    """A reverse hit farther than the local face can span needs actual reconstruction."""
    if any(not v.is_manifold for v in base.verts) or any(not e.is_manifold for e in base.edges):
        return False
    reach = {face.index: max(e.calc_length() for e in face.edges) for face in base.faces}
    minimum = min(reach.values())
    return all(d <= minimum or d <= reach[tree.find_nearest(v.co)[2]] for v, d in distances.items())


def _open_folded_field(trial, surface):
    """Separate coincident corners of a collapsed solver quad, keeping the same vertex and face ordering."""
    corners = set()
    for face in trial.faces:
        if face.normal.length_squared or len(face.verts) != 4:
            continue
        a, b, c, d = face.verts
        for u, v in ((a, c), (b, d)):
            if tuple(u.co) == tuple(v.co):
                corners.update((u, v))
    proposed = {}
    for v in corners:
        centre = sum((e.other_vert(v).co for e in v.link_edges), Vector()) / len(v.link_edges)
        proposed[v] = surface.find_nearest(v.co.lerp(centre, .5))[0]
    for v, coord in proposed.items():
        v.co = coord
    if corners:
        trial.normal_update()


def _fit_intact_field(obj, trial, original, source_tree, distances, span):
    """Keep connectivity and attributes intact. Only accept a closer field in both directions."""
    samples = [v.co for v in distances]
    _open_folded_field(trial, source_tree)
    _fit_samples(trial, samples, span, surface=source_tree)
    # The solver field and trial have the same vertices and faces in mesh order.
    # Leave untouched local coordinates bit-for-bit intact and check the float32 round-trip.
    local = np.empty((len(obj.data.vertices), 3), np.float32)
    obj.data.vertices.foreach_get("co", local.ravel())
    inverse = obj.matrix_world.inverted()
    for i, (prior, current) in enumerate(zip(original.verts, trial.verts, strict=True)):
        if tuple(prior.co) != tuple(current.co):
            local[i] = inverse @ current.co
            current.co = obj.matrix_world @ Vector(local[i])
    trial.normal_update()
    if any(e.calc_length() < span*1e-7 for e in trial.edges):
        raise CollarError("local surface fit collapses edges")
    if any(not b.normal.length_squared or a.normal.length_squared and a.normal.dot(b.normal) < .15
           for a, b in zip(original.faces, trial.faces)):
        raise CollarError("local surface fit turns a face over")
    if _triangle_crossings(trial, _triangle_crossings(original)):
        raise CollarError("local surface fit intersects other faces")
    candidate = BVHTree.FromBMesh(trial)
    after = [candidate.find_nearest(point)[3] for point in samples]
    if max(after) >= max(distances.values()) or sum(d*d for d in after) >= sum(d*d for d in distances.values()):
        raise CollarError("local surface fit does not reduce peak and RMS source error")

    def forward(bm):
        errors = [source_tree.find_nearest(v.co)[3] for v in bm.verts]
        return max(errors), math.sqrt(sum(d*d for d in errors) / len(errors))

    if any(b > a + span*1e-6 for a, b in zip(forward(original), forward(trial))):
        raise CollarError("local surface fit moves vertices off the source")
    return max(after), local


def _fit_collar_support(bm, samples, surface, span):
    """Resolve subthreshold relief on the base adjoining a recovered branch.

    New vertices start on their parent face. Reverse correspondences then fit
    the poorly sampled folds that nearest-point shrinkwrap alone cannot reach.
    """
    triangles_before = {f for f in bm.faces if len(f.verts)==3}
    for level in range(3):
        bm.faces.ensure_lookup_table()
        tree = BVHTree.FromBMesh(bm)
        hits = [tree.find_nearest(p) for p in samples]
        faces = {bm.faces[i] for _, _, i, d in hits if d > span*.0032}
        if not faces:
            break
        edges = {e for f in faces for e in f.edges if e.calc_length() > span*.002}
        old = set(bm.verts)
        bm.edges.index_update()
        bmesh.ops.subdivide_edges(bm, edges=sorted(edges, key=lambda e: e.index), cuts=1, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts)>4])
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        _safe_displace(bm, {v: .65*(surface.find_nearest(v.co)[0] - v.co)
                            for v in set(bm.verts) - old})
        _fit_samples(bm, samples, span)
    candidates = {f for f in bm.faces if len(f.verts)==3 and f not in triangles_before}
    if candidates:
        _pair_triangles(bm, candidates)
    # Re-pairing nonplanar triangles can change the renderer's diagonal. A
    # remaining isolated crest needs one sample at the crest itself, rather
    # than another uniform subdivision of the surrounding cuff.
    for _ in range(2):
        bm.faces.index_update()
        bm.faces.ensure_lookup_table()
        tree = BVHTree.FromBMesh(bm)
        peaks = {}
        for sample in samples:
            _, _, index, distance = tree.find_nearest(sample)
            f = bm.faces[index]
            if .0032*span < distance < .011*span and distance > peaks.get(f, (0,))[0]:
                peaks[f] = (distance, sample)
        if not peaks:
            break
        offsets = {}
        for face, (_, point) in sorted(peaks.items(), key=lambda item: -item[1][0])[:32]:
            v = bmesh.ops.poke(bm, faces=[face])['verts'][0]
            offsets[v] = point - v.co
        _safe_displace(bm, offsets)
    final_triangles = {f for f in bm.faces if len(f.verts)==3 and f not in triangles_before}
    if final_triangles:
        neighbors = {g for f in final_triangles for e in f.edges for g in e.link_faces
                     if len(g.verts)==3}
        _pair_triangles(bm, neighbors)


def _graft(trial, source_faces, low_faces, plane, normal, span, budget, source_tree, low_tree):
    # Disjoint half-spaces reserve a strip for the seam, avoiding overlapping skins.
    gap = span * .003
    with _owned(_patch_mesh(source_faces, plane, normal, span)) as patch:
        rim = _loop(e for e in patch.edges if e.is_boundary)
        miss = max(low_tree.find_nearest(v.co)[3] for v in rim)
        if miss >= .0035 * span:
            raise CollarMismatch(miss)
        rim = _simplify(patch, budget)
        _cut(trial, low_faces, plane - normal*gap, normal, False, span * 1e-7)
        bmesh.ops.triangulate(trial, faces=[f for f in trial.faces if len(f.verts) > 4])
        outer = _loop(e for e in trial.edges if e.is_boundary)
        for v in outer:
            hit, _, _, distance = source_tree.find_nearest(v.co)
            if distance > .0035 * span:
                if distance > .007*span or (hit-plane).dot(normal) >= 0:
                    raise CollarError('base collar misses source')
                v.co = hit
        mapping = {v: trial.verts.new(v.co) for v in patch.verts}
        added = {trial.faces.new([mapping[v] for v in f.verts]) for f in patch.faces}
        inner = [mapping[v] for v in rim]
        added.update(_stitch(trial, outer, inner))
        for f in added:
            f.smooth = True
        seam = outer + inner
        bmesh.ops.smooth_vert(trial, verts=seam, factor=.12, use_axis_x=True,
                              use_axis_y=True, use_axis_z=True)
        for v in seam:
            v.co = source_tree.find_nearest(v.co)[0]
        # Pair zipper triangles with their neighbors on either side of the
        # collar. Including the transition matters when loop counts differ.
        affected = added | {f for v in seam for f in v.link_faces}
        tri = {f for f in affected if len(f.verts)==3}
        if tri:
            _pair_triangles(trial, tri)
        if any(not e.is_manifold for e in trial.edges) or any(not v.is_manifold for v in trial.verts):
            raise CollarError('non-manifold stitch')
        bmesh.ops.recalc_face_normals(trial, faces=list(trial.faces))
        trial.faces.index_update()
        trial.faces.ensure_lookup_table()
        tree = BVHTree.FromBMesh(trial)
        changed = {f for v in seam for f in v.link_faces} | {f for f in added if f.is_valid}
        for i, j in tree.overlap(tree):
            if i >= j:
                continue
            f, g = trial.faces[i], trial.faces[j]
            if (f in changed or g in changed) and not set(f.verts).intersection(g.verts):
                raise CollarError('intersecting patch or seam')
        return tree, max((v.co-plane).length for v in outer)


def repair_eroded_extremities(obj, high, *, target_budget: int, face_guide=None):
    """Return world-unit reverse distances and per-cluster rollback reasons."""
    with _owned(_world_mesh(high)) as src, _owned(_world_mesh(obj)) as base:
        span = float(np.ptp(np.asarray([v.co[:] for v in src.verts]), axis=0).max())
        bmesh.ops.remove_doubles(src, verts=list(src.verts), dist=span * 1e-6)
        src.normal_update()
        src.verts.index_update()
        src.faces.index_update()
        src_tree = BVHTree.FromBMesh(src)
        limitations = []
        if any(e.is_boundary for e in base.edges):
            with _owned(base.copy()) as sealed:
                try:
                    if _close_solver_pinholes(sealed, src, span):
                        if _triangle_crossings(sealed, _triangle_crossings(base)):
                            raise CollarError('cap intersects neighboring faces')
                        sealed.transform(obj.matrix_world.inverted_safe())
                        sealed.to_mesh(obj.data)
                        base.clear()
                        base.from_mesh(obj.data)
                        base.transform(obj.matrix_world)
                        base.normal_update()
                except (RuntimeError, ValueError) as exc:
                    limitations.append(f'{obj.name}: kept original solver boundary ({exc})')
        base.faces.index_update()
        tree = BVHTree.FromBMesh(base)
        distances = {v: tree.find_nearest(v.co)[3] for v in src.verts}
        before = max(distances.values())
        damaged = [f for f in src.faces if any(distances[v] > span*.007 for v in f.verts)]
        clusters = sorted(_components(damaged), key=lambda c: (-len(c), min(f.index for f in c)))
        excluded = _face_exclusion(face_guide, src_tree, span)
        repaired = 0
        baseline = None
        for cluster in clusters:
            if len(cluster) < 24:
                continue
            vertices = {v for f in cluster for v in f.verts}
            tip = max(vertices, key=lambda v: (distances[v], -v.index))
            if distances[tip] < .011*span or tree.find_nearest(tip.co)[3] < .007*span:
                continue
            if any(excluded(v.co) for v in vertices):
                continue
            def exterior(v):
                hit, n, _, _ = tree.find_nearest(v.co)
                if (v.co-hit).dot(n) <= 0:
                    return False
                offset = v.normal * (.00001*span)
                return src_tree.ray_cast(v.co+offset, v.normal)[0] is None
            if not any(exterior(v) for v in vertices if distances[v] > .007*span):
                continue
            seed = next(iter(tip.link_faces))
            reasons = {}
            collars = [(p, n, False) for p,n in _collars(cluster, tip, span, distances)]
            best_retry = None
            for index, (plane, normal, refit) in enumerate(collars):
                try:
                    hf = _section(seed, plane, normal, tip.co, span*.28, 6500)
                    if any(excluded(v.co) for f in hf for v in f.verts):
                        raise CollarError('face guide overlaps patch')
                    base.faces.ensure_lookup_table()
                    near = base.faces[tree.find_nearest(tip.co)[2]]
                    lf = _section(near, plane - normal*(span*.003), normal, tip.co,
                                  span*.28, max(128, int(target_budget*.22)))
                    with _owned(base.copy()) as trial:
                        trial.faces.ensure_lookup_table()
                        low_faces = [trial.faces[f.index] for f in lf]
                        local_tree = tree
                        if refit:
                            # If the best collar fell between coarse base vertices,
                            # resolve that narrow strip before retrying its cut.
                            band = {v for f in hf for v in f.verts
                                    if abs((v.co-plane).dot(normal)) < .016*span}
                            for _ in range(3):
                                band.update({w for v in band for e in v.link_edges for w in e.verts
                                             if abs((w.co-plane).dot(normal)) < .025*span})
                            samples = [v.co for v in sorted(band, key=lambda v: v.index)]
                            _fit_collar_support(trial, samples, src_tree, span)
                            trial.faces.index_update()
                            trial.faces.ensure_lookup_table()
                            local_tree = BVHTree.FromBMesh(trial)
                            near = trial.faces[local_tree.find_nearest(tip.co)[2]]
                            low_faces = _section(near, plane-normal*(span*.003), normal, tip.co,
                                                 span*.28, max(128, int(target_budget*.22))
                                                 + max(0, len(trial.faces)-len(base.faces)))
                        budget = max(40, round(target_budget * len(hf) / len(src.faces) * 1.4))
                        new_tree, radius = _graft(trial, hf, low_faces, plane, normal, span,
                                                 budget, src_tree, local_tree)
                        if max(new_tree.find_nearest(v.co)[3] for v in vertices) >= .0035*span:
                            raise CollarError('patch exceeds local error tolerance')
                        # Limit fitting to the source neighborhood around this collar.
                        reach = min(.11*span, 3*radius, 1.5*(tip.co-plane).length)
                        center = plane - normal * min(.4*reach, .75*radius)
                        local = {v for f in hf for v in f.verts if (v.co-center).length < reach}
                        frontier = list(local)
                        while frontier:
                            for e in frontier.pop().link_edges:
                                for v in e.verts:
                                    if v not in local and (v.co-center).length < reach:
                                        local.add(v)
                                        frontier.append(v)
                        samples = [v.co.copy() for v in sorted(local, key=lambda v: v.index)
                                   if not excluded(v.co)]
                        _fit_collar_support(trial, samples, src_tree, span)
                        if baseline is None:
                            baseline = _triangle_crossings(base).keys()
                        _validate_support(trial, baseline, new_tree, span)
                        final_tree = BVHTree.FromBMesh(trial)
                        if max(final_tree.find_nearest(v.co)[3] for v in vertices) >= .0035*span:
                            raise CollarError('transition exceeds local error tolerance')
                        if any(not e.is_manifold for e in trial.edges) or any(not v.is_manifold for v in trial.verts):
                            raise CollarError('invalid collar support')
                        trial.transform(obj.matrix_world.inverted_safe())
                        trial.to_mesh(obj.data)
                    base.clear()
                    base.from_mesh(obj.data)
                    base.transform(obj.matrix_world)
                    base.normal_update()
                    base.faces.index_update()
                    tree = BVHTree.FromBMesh(base)
                    baseline = None
                    print(f"Extremity graft: {len(hf)} source faces at {tuple(round(x,4) for x in tip.co)} "
                          f"through collar {tuple(round(x,4) for x in plane)}", flush=True)
                    repaired += 1
                    break
                except (ValueError, RuntimeError) as exc:
                    reasons[str(exc)] = reasons.get(str(exc), 0) + 1
                    if isinstance(exc, CollarMismatch) and exc.distance < .009*span:
                        if best_retry is None or exc.distance < best_retry[0]:
                            best_retry = (exc.distance, plane, normal)
                    if index+1 == len(collars) and best_retry and not refit:
                        collars.append((*best_retry[1:], True))
            else:
                reasons = ', '.join(sorted(reasons, key=reasons.get, reverse=True)) or 'no localized collar'
                limitations.append(f'{obj.name}: did not graft a patch at {tuple(round(x,4) for x in tip.co)} ({reasons})')
        after = max(tree.find_nearest(v.co)[3] for v in src.verts) if repaired else before
        fitted = False
        if not repaired and not face_guide and before > span*.0032 and _local_field(base, tree, distances):
            try:
                with _owned(base.copy()) as trial:
                    candidate, local = _fit_intact_field(obj, trial, base, src_tree, distances, span)
            except (ValueError, RuntimeError) as exc:
                limitations.append(f'{obj.name}: kept the solver field ({exc})')
            else:
                obj.data.vertices.foreach_set("co", local.ravel())
                obj.data.update()
                fitted = True
                after = candidate
        return dict(extremity_patches_repaired=repaired, surface_refit=fitted, max_surface_miss_before=before,
                    max_surface_miss_after=after, limitations=limitations)
