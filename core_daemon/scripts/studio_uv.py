"""Seam-based UV unwrapping, straightening, texel-density balancing and concave packing for Blender 5.2+.

Runs inside Blender's Python (uses bpy, bmesh, mathutils and numpy only).
Pure-Python helpers (margin computation, 2D minimum-area orientation, texel stats) work outside Blender for unit tests.
"""

from __future__ import annotations

import math
from collections import deque

try:
    import bmesh
    import bpy
    from mathutils import Vector
except ImportError:  # pragma: no cover - allows pure-Python unit tests outside Blender
    bmesh = None
    bpy = None
    Vector = None
import numpy as np


def uv_margin_px(atlas_size: int, *, min_bake_pad: bool = False) -> int:
    """Margin between UV islands in texels, scaling with atlas size.

    Default: 4 texels at 2048, doubled to 8 texels at 4096 (2 px at 1024).
    When min_bake_pad=True, guarantees at least bake_padding_px (size // 128, min 8).
    """
    sz = max(256, int(atlas_size))
    base = max(2, int(round(4.0 * (sz / 2048.0))))
    if min_bake_pad:
        return max(base, max(8, sz // 128))
    return base


def choose_texture_set_count(
    painted_area_m2: float,
    source_ppm: float,
    *,
    unseen_area_m2: float = 0.0,
    packing_eff: float = 0.72,
    budget_texel_density: float | None = None,
    budget_tex_max: int | None = 4096,
    max_sets: int = 4,
) -> int:
    """Return 1..max_sets texture sets needed so per-set atlases <= budget_tex_max meet the budgeted density.

    All faces (including undersides and backs) receive uniform texel density.
    """
    target_tpm = float(source_ppm)
    if budget_texel_density is not None and budget_texel_density > 0:
        target_tpm = min(target_tpm, float(budget_texel_density))
    tex_max = int(budget_tex_max) if (budget_tex_max is not None and budget_tex_max > 0) else 4096
    eff_area = float(painted_area_m2) + float(unseen_area_m2)
    if target_tpm <= 0.0 or eff_area <= 0.0 or max_sets <= 1:
        return 1
    raw = math.sqrt(eff_area / max(float(packing_eff), 0.15)) * target_tpm
    cap = float(tex_max) * 0.95
    if raw <= cap:
        return 1
    needed = int(math.ceil((raw / cap) ** 2))
    return int(min(max(1, int(max_sets)), max(2, needed)))


def partition_parts_into_sets(part_metrics: list[dict], n_sets: int) -> list[list[int]]:
    """Group whole parts into `n_sets` spatially compact clusters of similar total surface area.

    Each item in `part_metrics` has keys: `index` (int), `center` (3-tuple), `area` (float > 0).
    Returns list of lists of `index` values (non-empty, preserving every part in exactly one set).
    """
    n = len(part_metrics)
    k = max(1, min(int(n_sets), n))
    if k <= 1:
        return [[int(p["index"]) for p in part_metrics]]

    def _split_group(items: list[dict], count: int) -> list[list[dict]]:
        if count <= 1 or len(items) <= 1:
            return [items]
        pts = np.asarray([p["center"] for p in items], dtype=np.float64)
        areas = np.asarray([max(float(p["area"]), 1e-6) for p in items], dtype=np.float64)
        # Split along principal spatial axis of part centroids (weighted by area)
        mean_p = np.average(pts, axis=0, weights=areas)
        diff = pts - mean_p
        cov = (diff.T * areas) @ diff / max(float(areas.sum()), 1e-12)
        eigvals, eigvecs = np.linalg.eigh(cov)
        axis = eigvecs[:, -1]
        proj = diff @ axis
        order = np.argsort(proj)
        ordered = [items[i] for i in order]
        ord_areas = areas[order]

        left_k = count // 2
        right_k = count - left_k
        target_left = float(ord_areas.sum()) * (left_k / float(count))

        # Choose split index along spatial ordering closest to target area share, leaving >= left_k / right_k items
        cum = np.cumsum(ord_areas)
        best_s = left_k
        best_err = float("inf")
        for s in range(left_k, len(ordered) - right_k + 1):
            err = abs(float(cum[s - 1]) - target_left)
            if err < best_err:
                best_err = err
                best_s = s
        return _split_group(ordered[:best_s], left_k) + _split_group(ordered[best_s:], right_k)

    groups = _split_group(list(part_metrics), k)

    # Local boundary swap refinement: move a single boundary part to an adjacent smaller-area set if it improves
    # max/min area ratio while keeping it closer to the target cluster center than before.
    for _ in range(8):
        g_areas = [sum(max(float(p["area"]), 1e-6) for p in g) for g in groups]
        if min(g_areas) <= 0:
            break
        cur_ratio = max(g_areas) / min(g_areas)
        if cur_ratio <= 1.20:
            break
        hi_i = int(np.argmax(g_areas))
        lo_i = int(np.argmin(g_areas))
        if len(groups[hi_i]) <= 1:
            break
        lo_ctr = np.mean([p["center"] for p in groups[lo_i]], axis=0)
        hi_ctr = np.mean([p["center"] for p in groups[hi_i]], axis=0)
        best_move = None
        best_score = cur_ratio
        for pi, p in enumerate(groups[hi_i]):
            a = max(float(p["area"]), 1e-6)
            if g_areas[hi_i] - a <= 1e-6:
                continue
            new_areas = list(g_areas)
            new_areas[hi_i] -= a
            new_areas[lo_i] += a
            new_ratio = max(new_areas) / max(min(new_areas), 1e-9)
            # Only allow move if area balance improves noticeably and spatial distance isn't far worse
            d_lo = float(np.linalg.norm(np.asarray(p["center"]) - lo_ctr))
            d_hi = float(np.linalg.norm(np.asarray(p["center"]) - hi_ctr))
            if new_ratio < best_score - 0.03 and d_lo <= max(d_hi * 1.6, 1e-4):
                best_score = new_ratio
                best_move = pi
        if best_move is None:
            break
        groups[lo_i].append(groups[hi_i].pop(best_move))

    return [[int(p["index"]) for p in g] for g in groups if g]


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D convex hull, returning CCW vertices (K, 2)."""
    if len(pts) <= 2:
        return pts
    # Deduplicate lexicographically
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    p = pts[order]
    keep = np.ones(len(p), dtype=bool)
    keep[1:] = (np.abs(p[1:, 0] - p[:-1, 0]) > 1e-9) | (np.abs(p[1:, 1] - p[:-1, 1]) > 1e-9)
    p = p[keep]
    if len(p) <= 2:
        return p

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for pt in p:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0.0:
            lower.pop()
        lower.append(pt)
    upper = []
    for pt in p[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0.0:
            upper.pop()
        upper.append(pt)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def min_area_bbox_angle(pts: np.ndarray) -> float:
    """Return rotation angle (radians) that minimizes the axis-aligned bounding box area of 2D points,
    orienting the long side horizontally."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    hull = _convex_hull_2d(pts)
    if len(hull) < 3:
        d = hull[-1] - hull[0] if len(hull) == 2 else np.array([1.0, 0.0])
        return -math.atan2(float(d[1]), float(d[0]))
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    best_area = float("inf")
    best_rot = 0.0
    for ang in angles:
        c, s = math.cos(-ang), math.sin(-ang)
        rx = hull[:, 0] * c - hull[:, 1] * s
        ry = hull[:, 0] * s + hull[:, 1] * c
        w = float(rx.max() - rx.min())
        h = float(ry.max() - ry.min())
        area = w * h
        if area < best_area - 1e-12:
            best_area = area
            # Orient long axis horizontally
            best_rot = float(-ang) if w >= h else float(-ang + math.pi * 0.5)
    return best_rot


def _normalize_axis(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _planar_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned orthonormal basis (u, v) on the plane with unit normal `normal`."""
    n = _normalize_axis(normal)
    # Prefer world axes so axis-aligned faces land strictly horizontal/vertical on the texel grid
    if abs(n[2]) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif abs(n[1]) > 0.92:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif abs(n[0]) > 0.92:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = ref - np.dot(ref, n) * n
    if np.linalg.norm(u) < 1e-6:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = ref - np.dot(ref, n) * n
    u = _normalize_axis(u)
    v = _normalize_axis(np.cross(n, u))
    return u, v


def _connected_face_islands_by_seams(bm) -> list[list]:
    """Partition bm.faces into connected components that do not cross seam or non-manifold edges."""
    visited = set()
    islands = []
    for f in bm.faces:
        if f in visited:
            continue
        comp = []
        q = deque([f])
        visited.add(f)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.edges:
                if e.seam or len(e.link_faces) != 2:
                    continue
                other = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
                if other not in visited:
                    visited.add(other)
                    q.append(other)
        islands.append(comp)
    return islands


def _boundary_loops_in_component(comp_faces: list) -> tuple[list[list], set, set]:
    """Return (boundary_loops_of_verts, interior_edges, boundary_edges) for a face component."""
    fset = set(comp_faces)
    bdy_edges = set()
    int_edges = set()
    for f in comp_faces:
        for e in f.edges:
            if e in bdy_edges or e in int_edges:
                continue
            in_comp = [lf for lf in e.link_faces if lf in fset]
            if len(in_comp) == 2 and not e.seam:
                int_edges.add(e)
            else:
                bdy_edges.add(e)
    # Trace connected vertex components on boundary edges
    adj: dict = {}
    for e in bdy_edges:
        v0, v1 = e.verts[0], e.verts[1]
        adj.setdefault(v0, []).append(v1)
        adj.setdefault(v1, []).append(v0)
    seen_v = set()
    loops = []
    for v in adj:
        if v in seen_v:
            continue
        comp_v = []
        q = deque([v])
        seen_v.add(v)
        while q:
            u = q.popleft()
            comp_v.append(u)
            for nb in adj[u]:
                if nb not in seen_v:
                    seen_v.add(nb)
                    q.append(nb)
        loops.append(comp_v)
    return loops, int_edges, bdy_edges


def _seam_cost(edge, rot3, obj_center):
    """Existing length and orientation weights, evaluated only for reachable interior edges."""
    v0, v1 = edge.verts
    mid = rot3 @ (0.5 * (v0.co + v1.co))
    normal = Vector((0.0, 0.0, 0.0))
    for face in edge.link_faces:
        normal += face.normal
    world = (rot3 @ normal).normalized() if normal.length > 1e-9 else Vector((0.0, 1.0, 0.0))
    weight = 1.0 + 1.5 * max(0.0, -world.y) - 0.35 * max(0.0, world.y) - 0.25 * max(0.0, -world.z)
    if mid.y < obj_center[1]:
        weight *= 1.3
    return max(float(edge.calc_length()), 1e-6) * max(0.25, weight)


def _boundary_paths(groups, interior, edge_cost):
    """Join boundary components on the actual mesh, without crossing prior cuts.

    A single multi-source Dijkstra traverses the chart. Crossings of nearest-boundary
    regions supply the shortest connections needed for a minimum spanning tree.
    """
    import heapq

    if len(groups) < 2:
        return set()
    # For a single connection, stop as soon as the nearest target is settled.
    target = set(groups[1]) if len(groups) == 2 else None
    seeds = groups[:1] if target is not None else groups
    region = {vertex: i for i, group in enumerate(seeds) for vertex in group}
    queue = [(0.0, v.index, v) for v in region]
    heapq.heapify(queue)
    distance = dict.fromkeys(region, 0.0)
    previous, bridges = {}, {}
    settled, path = set(), set()

    def trace(v):
        while v in previous:
            v, edge = previous[v]
            if edge in path:
                break
            path.add(edge)

    while queue:
        d, _, v = heapq.heappop(queue)
        if d > distance[v]:
            continue
        if target is not None and v in target:
            trace(v)
            return path
        settled.add(v)
        for edge in v.link_edges:
            if edge not in interior:
                continue
            next_v = edge.other_vert(v)
            if next_v in settled:
                if region[v] == region[next_v]:
                    continue
                pair = tuple(sorted((region[v], region[next_v])))
                candidate = (d + edge_cost(edge) + distance[next_v], edge.index)
                if pair not in bridges or candidate < bridges[pair][0]:
                    bridges[pair] = (candidate, edge)
                continue
            if distance.get(next_v, math.inf) <= d:
                continue
            via = d + edge_cost(edge)
            if via < distance.get(next_v, math.inf):
                distance[next_v] = via
                previous[next_v] = (v, edge)
                region[next_v] = region[v]
                heapq.heappush(queue, (via, next_v.index, next_v))

    parents = list(range(len(groups)))

    def find(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    remaining = len(groups) - 1
    for (i, j), (_, edge) in sorted(bridges.items(), key=lambda item: item[1][0]):
        i, j = find(i), find(j)
        if i == j:
            continue
        parents[j] = i
        path.add(edge)
        for vertex in edge.verts:
            trace(vertex)
        remaining -= 1
        if not remaining:
            return path
    raise ValueError("UV chart boundaries are disconnected across the remaining interior edges.")


def _cut_non_disk_islands(bm, rot3, obj_center: np.ndarray, *, max_passes: int = 4) -> None:
    """Ensure every curved seam-bounded component is a clean topological disk (cuts tubes, closed shells, and high-genus parts)."""
    for _ in range(max_passes):
        islands = _connected_face_islands_by_seams(bm)
        made_cut = False
        for comp in islands:
            if len(comp) < 4:
                continue
            # Check flatness first: flat islands never need cutting unless they have holes and are projected planarly
            # (planar projection handles flat faces with holes cleanly without any cuts!)
            normals = np.array([tuple(f.normal) for f in comp], dtype=np.float64)
            areas = np.array([f.calc_area() for f in comp], dtype=np.float64)
            mean_n = _normalize_axis((normals * areas[:, None]).sum(axis=0))
            min_dot = float(np.min(normals @ mean_n))
            if min_dot > 0.9985:  # within ~3.1 degrees -> strictly planar
                continue

            loops, int_edges, bdy_edges = _boundary_loops_in_component(comp)
            if not int_edges:
                continue

            verts_set = {v for f in comp for v in f.verts}
            V = len(verts_set)
            E = len(int_edges) + len(bdy_edges)
            F = len(comp)
            chi = V - E + F  # Disk has chi == 1 and len(loops) == 1

            if len(loops) == 0:
                # Closed smooth shell (sphere, torus, pillow): cut along a silhouette plane separating +Y and -Y
                # (or along the normal axis with largest extent) so front and back become two clean low-stretch disks!
                f_centres = np.array([tuple(rot3 @ f.calc_center_median()) for f in comp], dtype=np.float64)
                span = np.ptp(f_centres, axis=0)
                # Prefer splitting front vs back (Y axis) if Y has meaningful normal spread, else dominant axis
                w_norms = np.array([tuple((rot3 @ f.normal).normalized()) for f in comp], dtype=np.float64)
                y_spread = float(w_norms[:, 1].max() - w_norms[:, 1].min())
                split_axis = 1 if y_spread > 0.8 else int(np.argmax(span))
                fset = set(comp)
                for e in int_edges:
                    lfs = [lf for lf in e.link_faces if lf in fset]
                    if len(lfs) == 2:
                        n0 = float((rot3 @ lfs[0].normal)[split_axis])
                        n1 = float((rot3 @ lfs[1].normal)[split_axis])
                        if (n0 >= 0.0) != (n1 >= 0.0):
                            e.seam = True
                            made_cut = True
                # Fallback if normal sign split didn't fire (e.g. strange geometry): cut along median coordinate
                if not made_cut:
                    med = float(np.median(f_centres[:, split_axis]))
                    for e in int_edges:
                        lfs = [lf for lf in e.link_faces if lf in fset]
                        if len(lfs) == 2:
                            c0 = float((rot3 @ lfs[0].calc_center_median())[split_axis])
                            c1 = float((rot3 @ lfs[1].calc_center_median())[split_axis])
                            if (c0 >= med) != (c1 >= med):
                                e.seam = True
                                made_cut = True
            elif len(loops) >= 2:
                for edge in _boundary_paths(loops, int_edges, lambda e: _seam_cost(e, rot3, obj_center)):
                    edge.seam = True
                    made_cut = True
            elif chi < 1:
                # Higher genus with 1 boundary loop: split along the plane orthogonal to maximum normal variance
                fset = set(comp)
                w_norms = np.array([tuple((rot3 @ f.normal).normalized()) for f in comp], dtype=np.float64)
                axis = int(np.argmax(np.ptp(w_norms, axis=0)))
                for e in int_edges:
                    lfs = [lf for lf in e.link_faces if lf in fset]
                    if len(lfs) == 2:
                        if (float((rot3 @ lfs[0].normal)[axis]) >= 0.0) != (float((rot3 @ lfs[1].normal)[axis]) >= 0.0):
                            e.seam = True
                            made_cut = True
            elif min_dot < -0.35:
                # Doubly-curved wrap (dome, visor, pillowed blade, robot body) that folds/distorts if unwrapped as one
                # disk. Developable cylinders have coplanar normals (min normal-cov eigval ~ 0) and are NOT cut here!
                fset = set(comp)
                w_norms = np.array([tuple((rot3 @ f.normal).normalized()) for f in comp], dtype=np.float64)
                if len(w_norms) >= 6:
                    cov = np.cov(w_norms.T)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    dom = eigvecs[:, -1]
                    proj = w_norms @ dom
                    # Require 3D normal spread (doubly curved, eigvals[0] > 0.02) OR opposing sides (blade pillow)
                    # AND span > 1.55 along dominant normal direction
                    if (float(eigvals[0]) > 0.02 or float(proj.max() - proj.min()) > 1.85) and float(proj.max() - proj.min()) > 1.55:
                        # Prefer splitting front vs back (Y) when Y spans both signs strongly
                        split_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64) if float(w_norms[:, 1].max() - w_norms[:, 1].min()) > 1.45 else dom
                        for e in int_edges:
                            lfs = [lf for lf in e.link_faces if lf in fset]
                            if len(lfs) == 2:
                                p0 = float(np.dot(tuple((rot3 @ lfs[0].normal).normalized()), split_dir))
                                p1 = float(np.dot(tuple((rot3 @ lfs[1].normal).normalized()), split_dir))
                                if (p0 >= 0.0) != (p1 >= 0.0):
                                    e.seam = True
                                    made_cut = True
        if not made_cut:
            break


def _close_internal_seam_darts(bm, rot3, obj_center: np.ndarray, *, max_passes: int = 6) -> None:
    """Extend open hard-edge seam darts inside a UV island to the island boundary so no hard edge remains internal.

    When a sharp ridge fades below the crease angle mid-island, `e.seam = True` leaves an open dart that
    CONFORMAL unwrap barely separates (<0.1 texel), causing the two adjacent faces to share texels with
    different tangent bases. Extending the dart along the sharpest/shortest path to the outer island border
    splits the island cleanly along the crease.
    """
    for _ in range(max_passes):
        islands = _connected_face_islands_by_seams(bm)
        made_cut = False
        for comp in islands:
            if len(comp) < 2:
                continue
            fset = set(comp)
            dart_edges = set()
            ext_bdy_verts = set()
            int_edges = set()
            for f in comp:
                for e in f.edges:
                    if e in dart_edges or e in int_edges:
                        continue
                    in_comp = [lf for lf in e.link_faces if lf in fset]
                    if len(in_comp) == 2:
                        if e.seam:
                            dart_edges.add(e)
                        else:
                            int_edges.add(e)
                    else:
                        ext_bdy_verts.add(e.verts[0])
                        ext_bdy_verts.add(e.verts[1])
            if not dart_edges or not int_edges:
                continue
            # Count dart-edge degree per vertex; dart tips are vertices not on the outer boundary
            dart_deg: dict = {}
            for e in dart_edges:
                for v in e.verts:
                    dart_deg[v] = dart_deg.get(v, 0) + 1
            tip_verts = {v for v, d in dart_deg.items() if v not in ext_bdy_verts and d == 1}
            if not tip_verts:
                tip_verts = {v for v in dart_deg if v not in ext_bdy_verts}
            if not tip_verts or not ext_bdy_verts:
                continue
            path = _boundary_paths([tip_verts, ext_bdy_verts], int_edges, lambda e: _seam_cost(e, rot3, obj_center))
            if path:
                for e in path:
                    e.seam = True
                made_cut = True
        if not made_cut:
            break


def _split_extreme_long_strips(bm, rot3, *, max_aspect: float = 8.0) -> None:
    """Split very long multi-segment tubes/strips (> max_aspect:1) ONLY at real cross-section vertex rings
    (never slicing single-segment quad diagonals into triangle shards)."""
    islands = _connected_face_islands_by_seams(bm)
    for comp in islands:
        if len(comp) < 16:
            continue
        pts = np.array([tuple(rot3 @ v.co) for f in comp for v in f.verts], dtype=np.float64)
        mean_p = pts.mean(axis=0)
        centered = pts - mean_p
        cov = (centered.T @ centered) / max(len(pts), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        long_axis = eigvecs[:, -1]
        proj = centered @ long_axis
        lo, hi = float(proj.min()), float(proj.max())
        length = hi - lo
        width_approx = math.sqrt(max(float(eigvals[-2]), 1e-12)) * 3.5
        if width_approx <= 1e-6 or length <= 1e-6:
            continue
        aspect = length / width_approx
        if aspect <= max_aspect:
            continue
        # Only split if individual faces are much shorter than total length (i.e. multiple rings exist!)
        f_spans = []
        f_proj = {}
        for f in comp:
            vp = [float(np.dot(np.asarray(rot3 @ v.co, dtype=np.float64) - mean_p, long_axis)) for v in f.verts]
            f_spans.append(max(vp) - min(vp))
            f_proj[f] = sum(vp) / len(vp)
        if float(np.median(f_spans)) > 0.35 * length:
            continue
        n_cuts = min(3, max(1, int(math.floor(aspect / (max_aspect * 0.8)))))
        fset = set(comp)
        thresholds = [lo + length * (k / (n_cuts + 1)) for k in range(1, n_cuts + 1)]
        for thr in thresholds:
            # Find edges that genuinely cross thr AND are short along long_axis (cross-section ring edges, not diagonals!)
            cand = []
            for f in comp:
                p0 = f_proj[f]
                for e in f.edges:
                    if e.seam or len(e.link_faces) != 2:
                        continue
                    other = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
                    if other not in fset:
                        continue
                    if (p0 < thr) != (f_proj[other] < thr):
                        v0p = float(np.dot(np.asarray(rot3 @ e.verts[0].co, dtype=np.float64) - mean_p, long_axis))
                        v1p = float(np.dot(np.asarray(rot3 @ e.verts[1].co, dtype=np.float64) - mean_p, long_axis))
                        if abs(v1p - v0p) < 0.12 * length:
                            cand.append(e)
            for e in cand:
                e.seam = True


def _try_straighten_strip(comp: list, uv_layer, rot3) -> bool:
    """If a curved island is a near-cylindrical / lofted rectangular strip, straighten its UV grid into a clean rectangle.

    Uses cylindrical/arc-length coordinates along the island's principal axis when all triangles keep valid
    non-flipped UVs and low distortion; otherwise leaves the existing conformal unwrap untouched.
    """
    if len(comp) < 8:
        return False
    # Check if normals all lie nearly perpendicular to one principal axis (cylinder/extruded strip signature!)
    areas = np.array([f.calc_area() for f in comp], dtype=np.float64)
    tot_a = float(areas.sum())
    if tot_a <= 1e-12:
        return False
    wn = np.array([tuple((rot3 @ f.normal).normalized()) for f in comp], dtype=np.float64)
    # Find direction minimizing weighted (wn . axis)^2 -> smallest eigenvector of sum(a_i * n_i n_i^T)
    M = (wn * areas[:, None]).T @ wn / tot_a
    eigvals, eigvecs = np.linalg.eigh(M)
    # If smallest eigenvalue < 0.08 (mean |n . axis| < ~0.28 -> faces within ~16 deg of parallel to axis),
    # this is a clean extruded / cylindrical / mildly tapered strip!
    if float(eigvals[0]) > 0.08:
        return False
    axis = _normalize_axis(eigvecs[:, 0])
    # Also verify it has a single dominant curved direction (not flat; flat islands already used planar projection)
    if float(eigvals[1]) < 0.01:
        return False

    # Current UV coordinates: check if UV bounding box fill is already very high (> 0.90) -> already rectangular!
    cur_uvs = np.array([[l[uv_layer].uv.x, l[uv_layer].uv.y] for f in comp for l in f.loops], dtype=np.float64)
    ang = min_area_bbox_angle(cur_uvs)
    c, s = math.cos(ang), math.sin(ang)
    rx = cur_uvs[:, 0] * c - cur_uvs[:, 1] * s
    ry = cur_uvs[:, 0] * s + cur_uvs[:, 1] * c
    bbox_a = max(1e-12, float((rx.max() - rx.min()) * (ry.max() - ry.min())))
    uv_a = 0.0
    for f in comp:
        ls = [l[uv_layer].uv for l in f.loops]
        for k in range(1, len(ls) - 1):
            uv_a += 0.5 * abs((ls[k].x - ls[0].x) * (ls[k + 1].y - ls[0].y) - (ls[k].y - ls[0].y) * (ls[k + 1].x - ls[0].x))
    if uv_a / bbox_a > 0.88:
        return False  # Already a clean rectangle!

    # Unroll along the cylinder axis using true 3D arc-length parameterization per UV vertex!
    # V = coordinate along `axis` (exact metres); U = unwrapped angle * local_radius around the axis centroid
    # (using BFS across non-seam edges so seam vertices get distinct U values cleanly!).
    fset = set(comp)
    pts_w = np.array([tuple(rot3 @ f.calc_center_median()) for f in comp], dtype=np.float64)
    center = (pts_w * areas[:, None]).sum(axis=0) / tot_a
    u_ref, v_ref = _planar_basis(axis)

    # Walk face-loop graph across non-seam edges to unwrap azimuthal angle continuously (no 2*pi jump!)
    loop_key = {}
    uv_nodes = []
    for f in comp:
        for l in f.loops:
            # Two loops at the same vertex belong to the same UV node iff connected without crossing a seam
            loop_key[l] = len(uv_nodes)
            uv_nodes.append(l)
    # Build loop adjacency inside component (same-face edges + non-seam shared-edge mates)
    parent = list(range(len(uv_nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for f in comp:
        for l in f.loops:
            e = l.edge
            if e.seam or len(e.link_faces) != 2:
                continue
            other = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
            if other not in fset:
                continue
            # Match endpoints at e.verts
            l_next = l.link_loop_next
            for ol in other.loops:
                if ol.vert == l.vert:
                    union(loop_key[l], loop_key[ol])
                elif ol.vert == l_next.vert:
                    union(loop_key[l_next], loop_key[ol])

    # Map each UV-vertex group to its 3D point and adjacency across triangle edges
    rep_map: dict[int, int] = {}
    node_pos: list[np.ndarray] = []
    for idx, l in enumerate(uv_nodes):
        r = find(idx)
        if r not in rep_map:
            rep_map[r] = len(node_pos)
            node_pos.append(np.asarray(rot3 @ l.vert.co, dtype=np.float64))
    n_nodes = len(node_pos)
    node_pos_arr = np.asarray(node_pos, dtype=np.float64)
    rel = node_pos_arr - center[None, :]
    z_coord = rel @ axis
    px = rel @ u_ref
    py = rel @ v_ref
    radii = np.hypot(px, py)
    mean_r = float(np.median(radii))
    if mean_r < 1e-6 or float(radii.max() / max(float(radii.min()), 1e-6)) > 2.5:
        return False  # Strongly tapered or near-axis -> keep conformal unwrap to avoid stretch
    raw_theta = np.arctan2(py, px)

    # Unwrap theta continuously by BFS along mesh edges
    adj_n: list[list[int]] = [[] for _ in range(n_nodes)]
    for f in comp:
        ids = [rep_map[find(loop_key[l])] for l in f.loops]
        k = len(ids)
        for i in range(k):
            a, b = ids[i], ids[(i + 1) % k]
            if a != b:
                adj_n[a].append(b)
                adj_n[b].append(a)
    unwrapped = np.full(n_nodes, np.nan, dtype=np.float64)
    unwrapped[0] = raw_theta[0]
    q = deque([0])
    while q:
        u = q.popleft()
        tu = unwrapped[u]
        for nb in adj_n[u]:
            if math.isnan(unwrapped[nb]):
                dt = raw_theta[nb] - raw_theta[u]
                while dt > math.pi:
                    dt -= math.tau
                while dt < -math.pi:
                    dt += math.tau
                unwrapped[nb] = tu + dt
                q.append(nb)
    if np.isnan(unwrapped).any():
        return False

    new_u = unwrapped * mean_r
    new_v = z_coord

    # Validate: every triangle must have positive, consistent orientation and non-zero UV area!
    signed_areas = []
    for f in comp:
        ids = [rep_map[find(loop_key[l])] for l in f.loops]
        for k in range(1, len(ids) - 1):
            i0, i1, i2 = ids[0], ids[k], ids[k + 1]
            sa = 0.5 * ((new_u[i1] - new_u[i0]) * (new_v[i2] - new_v[i0]) - (new_v[i1] - new_v[i0]) * (new_u[i2] - new_u[i0]))
            signed_areas.append(sa)
    sa_arr = np.asarray(signed_areas, dtype=np.float64)
    if len(sa_arr) == 0:
        return False
    if float(np.abs(sa_arr).min()) < 1e-10 * tot_a / len(sa_arr):
        return False
    # Check consistent winding (all positive or all negative)
    pos_cnt = int((sa_arr > 0).sum())
    neg_cnt = int((sa_arr < 0).sum())
    if pos_cnt > 0 and neg_cnt > 0:
        return False
    if neg_cnt > pos_cnt:
        new_u = -new_u

    # Check that bounding box fill genuinely improved!
    span_u = float(new_u.max() - new_u.min())
    span_v = float(new_v.max() - new_v.min())
    new_fill = float(np.abs(sa_arr).sum()) / max(span_u * span_v, 1e-12)
    if new_fill <= (uv_a / bbox_a) + 0.02:
        return False

    # Apply straightened rectangular UVs
    for idx, l in enumerate(uv_nodes):
        ni = rep_map[find(idx)]
        l[uv_layer].uv = (float(new_u[ni]), float(new_v[ni]))
    return True


def _island_uv_area(comp: list, uv_layer) -> float:
    area = 0.0
    for f in comp:
        ls = [l[uv_layer].uv for l in f.loops]
        for k in range(1, len(ls) - 1):
            area += 0.5 * abs((ls[k].x - ls[0].x) * (ls[k + 1].y - ls[0].y) - (ls[k].y - ls[0].y) * (ls[k + 1].x - ls[0].x))
    return area


def _island_has_zero_uv_tri(comp: list, uv_layer) -> bool:
    for f in comp:
        ls = [l[uv_layer].uv for l in f.loops]
        for k in range(1, len(ls) - 1):
            a = 0.5 * abs((ls[k].x - ls[0].x) * (ls[k + 1].y - ls[0].y) - (ls[k].y - ls[0].y) * (ls[k + 1].x - ls[0].x))
            if a <= 1e-12:
                return True
    return False


def _project_island_planar(comp: list, uv_layer, rot3, *, align_long_edge: bool = True) -> None:
    """Plain planar metric UV projection for a flat (or fallback) island, aligned to world/long axes."""
    areas = np.array([f.calc_area() for f in comp], dtype=np.float64)
    normal_matrix = rot3.inverted_safe().transposed()
    wn = np.array([tuple(normal_matrix @ f.normal) for f in comp], dtype=np.float64)
    mean_n = _normalize_axis((wn * areas[:, None]).sum(axis=0))
    u_ax, v_ax = _planar_basis(mean_n)

    loops = [l for f in comp for l in f.loops]
    pts_w = np.array([tuple(rot3 @ l.vert.co) for l in loops], dtype=np.float64)
    uv = np.column_stack((pts_w @ u_ax, pts_w @ v_ax))

    # If the face is NOT axis-aligned (or is skewed in the plane), rotate to its minimum-area bbox so straight edges
    # lie horizontal/vertical on the texel grid. For axis-aligned faces whose edges are already axis-aligned, check if
    # rotating improves bbox area significantly (> 4%).
    cur_box = float((uv[:, 0].max() - uv[:, 0].min()) * (uv[:, 1].max() - uv[:, 1].min()))
    if align_long_edge and len(uv) >= 3:
        ang = min_area_bbox_angle(uv)
        c, s = math.cos(ang), math.sin(ang)
        rx = uv[:, 0] * c - uv[:, 1] * s
        ry = uv[:, 0] * s + uv[:, 1] * c
        rot_box = float((rx.max() - rx.min()) * (ry.max() - ry.min()))
        is_axis_aligned = max(abs(mean_n[0]), abs(mean_n[1]), abs(mean_n[2])) > 0.96
        if (not is_axis_aligned and rot_box < cur_box * 0.995) or (rot_box < cur_box * 0.94):
            uv = np.column_stack((rx, ry))

    for l, (ux, vy) in zip(loops, uv):
        l[uv_layer].uv = (float(ux), float(vy))


def _align_island_to_bbox(comp: list, uv_layer) -> tuple[float, float, float]:
    """Rotate `comp`'s existing UVs to its minimum-area bounding box (long axis horizontal).
    Returns (bbox_w, bbox_h, uv_area)."""
    loops = [l for f in comp for l in f.loops]
    pts = np.array([[l[uv_layer].uv.x, l[uv_layer].uv.y] for l in loops], dtype=np.float64)
    if len(pts) < 3:
        return 0.0, 0.0, 0.0
    ang = min_area_bbox_angle(pts)
    if abs(ang) > 1e-5:
        c, s = math.cos(ang), math.sin(ang)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        nx = cx + dx * c - dy * s
        ny = cy + dx * s + dy * c
        for l, x, y in zip(loops, nx, ny):
            l[uv_layer].uv = (float(x), float(y))
        w = float(nx.max() - nx.min())
        h = float(ny.max() - ny.min())
    else:
        w = float(pts[:, 0].max() - pts[:, 0].min())
        h = float(pts[:, 1].max() - pts[:, 1].min())
    return w, h, _island_uv_area(comp, uv_layer)


def _subdivide_wasteful_islands(bm, uv_layer, *, total_uv_area: float, max_depth: int = 3) -> int:
    """Split hollow/concave low-fill islands (rings, U-rims, L-frames) and extreme-aspect slivers along clean mesh
    edges so each sub-piece rotates straight and packs tightly into a square atlas without adding UV distortion."""
    if total_uv_area <= 1e-12:
        return 0
    ref_len = math.sqrt(total_uv_area)
    splits = 0

    for _ in range(max_depth):
        islands = _connected_face_islands_by_seams(bm)
        changed = False
        for comp in islands:
            if len(comp) < 8:
                continue
            w, h, ua = _align_island_to_bbox(comp, uv_layer)
            bbox_a = w * h
            if bbox_a <= 1e-12 or ua <= 1e-12:
                continue
            fill = ua / bbox_a
            long_s, short_s = max(w, h), max(min(w, h), 1e-9)
            aspect = long_s / short_s

            need_low_fill = (fill < 0.44) and (bbox_a > 0.008 * total_uv_area)
            need_aspect = (aspect > 6.5) and (long_s > 0.42 * ref_len)
            if not (need_low_fill or need_aspect):
                continue

            # Search for the best clean cross-section cut along the island's longer UV axis (closest to 50%
            # within [15%, 85%] of the span) where actual mesh edges are short along that axis (never cutting diagonals).
            axis = 0 if w >= h else 1
            f_coord = {}
            for f in comp:
                cs = [l[uv_layer].uv[axis] for l in f.loops]
                f_coord[f] = sum(cs) / len(cs)
            vals = np.array([f_coord[f] for f in comp], dtype=np.float64)
            lo_v, hi_v = float(vals.min()), float(vals.max())
            span_v = hi_v - lo_v
            if span_v <= 1e-9:
                continue

            fset = set(comp)
            # Candidate cut positions from midpoints of short cross-edges in [0.15, 0.85] of span
            short_edge_pos = []
            for f in comp:
                for e in f.edges:
                    if e.seam or len(e.link_faces) != 2:
                        continue
                    other = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
                    if other not in fset:
                        continue
                    el = [l[uv_layer].uv[axis] for l in f.loops if l.vert in e.verts]
                    if len(el) == 2 and abs(el[1] - el[0]) <= 0.12 * span_v:
                        mid = 0.5 * (el[0] + el[1])
                        frac = (mid - lo_v) / span_v
                        if 0.14 <= frac <= 0.86:
                            short_edge_pos.append((abs(frac - 0.5), mid))
            if not short_edge_pos:
                continue
            # Pick unique candidate thresholds nearest to 50% (quantized to 2% bins)
            short_edge_pos.sort(key=lambda x: x[0])
            tried_bins = set()
            chosen_edges = None
            for _, thr in short_edge_pos:
                b = int(round((thr - lo_v) / span_v * 50.0))
                if b in tried_bins:
                    continue
                tried_bins.add(b)
                if len(tried_bins) > 6:
                    break
                cand_edges = []
                for f in comp:
                    side0 = f_coord[f] < thr
                    for e in f.edges:
                        if e.seam or len(e.link_faces) != 2:
                            continue
                        other = e.link_faces[0] if e.link_faces[1] == f else e.link_faces[1]
                        if other not in fset:
                            continue
                        if (f_coord[other] < thr) != side0:
                            el = [l[uv_layer].uv[axis] for l in f.loops if l.vert in e.verts]
                            if len(el) == 2 and abs(el[1] - el[0]) <= 0.22 * span_v:
                                cand_edges.append(e)
                if not cand_edges:
                    continue
                for e in cand_edges:
                    e.seam = True
                sub_vis = set()
                n_sub = 0
                for f in comp:
                    if f in sub_vis:
                        continue
                    n_sub += 1
                    q = deque([f])
                    sub_vis.add(f)
                    while q:
                        cur = q.popleft()
                        for e in cur.edges:
                            if e.seam or len(e.link_faces) != 2:
                                continue
                            ot = e.link_faces[0] if e.link_faces[1] == cur else e.link_faces[1]
                            if ot in fset and ot not in sub_vis:
                                sub_vis.add(ot)
                                q.append(ot)
                if 2 <= n_sub <= 4:
                    chosen_edges = cand_edges
                    break
                for e in cand_edges:
                    e.seam = False
            if chosen_edges is None:
                continue
            changed = True
            splits += 1
        if not changed:
            break

    if splits > 0:
        # Re-align every resulting sub-island to its own tight horizontal/vertical minimum-area bounding box
        for comp in _connected_face_islands_by_seams(bm):
            _align_island_to_bbox(comp, uv_layer)
    return splits


def _ensure_no_zero_area_in_island(comp: list, uv_layer, rot3) -> None:
    """Guarantee zero degenerate UV triangles inside `comp` by falling back to per-face planar metric UVs if needed."""
    if not _island_has_zero_uv_tri(comp, uv_layer):
        return
    # Try planar projection of the whole island first
    _project_island_planar(comp, uv_layer, rot3, align_long_edge=True)
    if not _island_has_zero_uv_tri(comp, uv_layer):
        return
    # Ultimate safety fallback: project each face individually onto its own metric plane (guaranteed non-zero for any 3D face!)
    offset_x = 0.0
    for f in comp:
        n = np.asarray((rot3 @ f.normal).normalized(), dtype=np.float64)
        u_ax, v_ax = _planar_basis(n)
        pts_w = np.array([tuple(rot3 @ l.vert.co) for l in f.loops], dtype=np.float64)
        uv = np.column_stack((pts_w @ u_ax, pts_w @ v_ax))
        uv[:, 0] -= uv[:, 0].min() - offset_x
        uv[:, 1] -= uv[:, 1].min()
        offset_x = float(uv[:, 0].max()) + 0.01
        for l, (ux, vy) in zip(f.loops, uv):
            l[uv_layer].uv = (float(ux), float(vy))


def _world_face_areas(comp, transform) -> np.ndarray:
    """A transformed oriented area vector works for shear, reflections and zero scale."""
    # Cross products of the columns give the cofactor matrix without inverting
    # the transform. A uniform determinant multiplier distorts anisotropic meshes.
    x, y, z = np.asarray(transform, dtype=np.float64).T
    cofactor = np.array([np.cross(y, z), np.cross(z, x), np.cross(x, y)])
    local = np.asarray([tuple(face.normal) for face in comp], dtype=np.float64)
    return np.linalg.norm(local @ cofactor, axis=1) * np.asarray([face.calc_area() for face in comp])


def unwrap_objects(
    objects,
    *,
    crease_deg: float = 43.0,
    atlas_size: int = 4096,
    margin_px: int | None = None,
    rotate_method: str = "CARDINAL",
    shape_method: str = "CONCAVE",
    split_long_aspect: float = 7.5,
) -> dict:
    """Mark hard-edge seams, unwrap flat (planar) and curved (conformal + strip-straightened) islands,
    normalize uniform texel density across every island, and pack with Blender 5.2 concave packer."""
    import time

    t0 = time.monotonic()
    crease_rad = math.radians(crease_deg)
    # Blender's pack_islands margin is applied per island side, so gap between two islands is ~2*margin.
    # Pass half of the desired texel gap with margin_method='ADD' after pre-normalizing total UV area to ~0.78.
    eff_margin_px = uv_margin_px(atlas_size) if margin_px is None else int(margin_px)
    half_margin_frac = (0.5 * float(eff_margin_px)) / float(max(256, atlas_size))

    # World center across all objects (for placing hidden seams on the back side)
    all_pts = []
    for ob in objects:
        for c in ob.bound_box:
            all_pts.append(tuple(ob.matrix_world @ Vector(c)))
    obj_center = np.mean(np.asarray(all_pts, dtype=np.float64), axis=0) if all_pts else np.zeros(3, dtype=np.float64)

    n_flat = 0
    n_curved = 0
    n_straightened = 0
    curved_objects = []

    # Step 1: Mark seams from hard edges + material borders + topological cuts on every object
    for ob in objects:
        me = ob.data
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.normal_update()
        rot3 = ob.matrix_world.to_3x3()

        for e in bm.edges:
            e.seam = False
            if not e.is_manifold or len(e.link_faces) != 2:
                e.seam = True
            else:
                f0, f1 = e.link_faces
                ang = e.calc_face_angle(0.0)
                if (not e.smooth) or ang >= crease_rad or (f0.material_index != f1.material_index):
                    e.seam = True

        # Cut closed curved shells / tubes into disks, extend any open hard-edge seam darts, and split long strips
        _cut_non_disk_islands(bm, rot3, obj_center)
        _close_internal_seam_darts(bm, rot3, obj_center)
        if split_long_aspect > 0:
            _split_extreme_long_strips(bm, rot3, max_aspect=split_long_aspect)
            _close_internal_seam_darts(bm, rot3, obj_center)

        # Classify seam-bounded islands into flat vs curved
        islands = _connected_face_islands_by_seams(bm)
        has_curved = False
        for f in bm.faces:
            f.select = False
        for comp in islands:
            areas = np.array([f.calc_area() for f in comp], dtype=np.float64)
            norms = np.array([tuple(f.normal) for f in comp], dtype=np.float64)
            mean_n = _normalize_axis((norms * areas[:, None]).sum(axis=0))
            if float(np.min(norms @ mean_n)) > 0.9985:
                n_flat += 1
            else:
                n_curved += 1
                has_curved = True
                for f in comp:
                    f.select = True
        bm.to_mesh(me)
        bm.free()
        me.update()
        if has_curved:
            curved_objects.append(ob)

    # Step 2: Unwrap curved islands in one batch via Blender CONFORMAL unwrap (no_flip=True)
    if curved_objects:
        bpy.ops.object.select_all(action="DESELECT")
        for ob in curved_objects:
            ob.select_set(True)
        bpy.context.view_layer.objects.active = curved_objects[0]
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.uv.unwrap(method="CONFORMAL", fill_holes=False, correct_aspect=True, no_flip=True)
        except TypeError:
            bpy.ops.uv.unwrap(method="CONFORMAL", fill_holes=False, correct_aspect=True)
        bpy.ops.object.mode_set(mode="OBJECT")

    # Step 3: Project flat islands planarly, straighten curved strips, align orientation,
    # and normalize every island uniformly to metric 1:1 texel density (no unseen-face shrinking).
    total_uv_area_all = 0.0
    for ob in objects:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.normal_update()
        uv_layer = bm.loops.layers.uv.verify()
        rot3 = ob.matrix_world.to_3x3()

        islands = _connected_face_islands_by_seams(bm)
        for comp in islands:
            areas = _world_face_areas(comp, rot3)
            area_3d = float(areas.sum())
            if area_3d <= 1e-14:
                continue
            norms = np.array([tuple(f.normal) for f in comp], dtype=np.float64)
            mean_n = _normalize_axis((norms * areas[:, None]).sum(axis=0))
            is_flat = float(np.min(norms @ mean_n)) > 0.9985

            if is_flat:
                _project_island_planar(comp, uv_layer, rot3, align_long_edge=True)
            else:
                if _try_straighten_strip(comp, uv_layer, rot3):
                    n_straightened += 1
                _align_island_to_bbox(comp, uv_layer)

            # Guarantee zero zero-area UV triangles on this island
            _ensure_no_zero_area_in_island(comp, uv_layer, rot3)

            # Normalize island to uniform metric 1:1 UV area == 3D world surface area across all sides
            area_uv = _island_uv_area(comp, uv_layer)
            scale_metric = math.sqrt(area_3d / area_uv) if area_uv > 1e-14 else 1.0

            loops = [l for f in comp for l in f.loops]
            cx = sum(l[uv_layer].uv.x for l in loops) / len(loops)
            cy = sum(l[uv_layer].uv.y for l in loops) / len(loops)
            for l in loops:
                l[uv_layer].uv = (
                    cx + (l[uv_layer].uv.x - cx) * scale_metric,
                    cy + (l[uv_layer].uv.y - cy) * scale_metric,
                )
            total_uv_area_all += area_3d

        bm.to_mesh(me)
        bm.free()
        me.update()

    # Step 3b: Split hollow/low-fill rings, U-rims, L-frames and extreme-aspect slivers across all objects
    n_splits = 0
    for ob in objects:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.verify()
        s = _subdivide_wasteful_islands(bm, uv_layer, total_uv_area=total_uv_area_all, max_depth=3)
        if s > 0:
            n_splits += s
            bm.to_mesh(me)
            me.update()
        bm.free()

    # Step 3c: Place every seam-bounded island at a distinct UV offset so Blender's pack_islands
    # (which detects islands by UV vertex coincidence, NOT by edge.seam!) never welds cut seams back together.
    # Also pre-scale all islands so total UV area is ~0.78 before SCALED packing.
    # For agreed array-shared objects, only canonical slice 0 (studio_array_copy <= 0) is packed;
    # slices 1..k-1 receive transferred UVs right after packing.
    pre_s = math.sqrt(0.78 / total_uv_area_all) if total_uv_area_all > 1e-12 else 1.0
    # UV storage is float32. One long strip of thousands of islands can
    # quantize a narrow bevel to a line before the packer even sees it.
    cursor_x = cursor_y = row_height = 0.0
    for ob in objects:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        uv_layer = bm.loops.layers.uv.verify()
        arr_layer = bm.faces.layers.int.get("studio_array_copy") if ob.get("studio_array_shared") else None
        for comp in _connected_face_islands_by_seams(bm):
            if arr_layer is not None and all(f[arr_layer] > 0 for f in comp):
                continue
            loops = [l for f in comp for l in f.loops]
            if not loops:
                continue
            xs = [l[uv_layer].uv.x * pre_s for l in loops]
            ys = [l[uv_layer].uv.y * pre_s for l in loops]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            width = max_x - min_x
            if cursor_x and cursor_x + width > 2.0:
                cursor_y += row_height + 0.001
                cursor_x = row_height = 0.0
            row_height = max(row_height, max_y - min_y)
            for l, x, y in zip(loops, xs, ys):
                l[uv_layer].uv = ((x - min_x) + cursor_x, (y - min_y) + cursor_y)
            cursor_x += width + 0.001
        bm.to_mesh(me)
        bm.free()
        me.update()

    # Step 4: Pack all islands across all objects with Blender 5.2 concave packer + rotation + texel margin
    pack_objects(objects, atlas_size=atlas_size, margin_px=eff_margin_px,
                 rotate_method=rotate_method, shape_method=shape_method, pre_normalized=True)

    dt = time.monotonic() - t0
    return {
        "flatIslands": n_flat,
        "curvedIslands": n_curved,
        "straightenedStrips": n_straightened,
        "wastefulSplits": n_splits,
        "marginPx": eff_margin_px,
        "marginFrac": round(eff_margin_px / float(max(256, atlas_size)), 6),
        "unwrapSeconds": round(dt, 3),
    }


def pack_objects(
    objects,
    *,
    atlas_size: int = 4096,
    margin_px: int | None = None,
    rotate_method: str = "CARDINAL",
    shape_method: str = "CONCAVE",
    pre_normalized: bool = False,
) -> None:
    """Pack existing UVs across `objects` using Blender 5.2 concave packing, rotation, and texel-scaled margin.

    Pre-normalizes islands to ~0.78 total UV area before calling margin_method='ADD' so the packer runs in a
    single fast pass (~1-4s instead of 60s for iterative FRACTION) while hitting the exact target texel margin.
    """
    eff_margin_px = uv_margin_px(atlas_size) if margin_px is None else int(margin_px)
    half_margin_frac = (0.5 * float(eff_margin_px)) / float(max(256, atlas_size))

    has_array_shared = any(bool(ob.get("studio_array_shared")) for ob in objects)

    if not pre_normalized:
        tot_uv = 0.0
        for ob in objects:
            me = ob.data
            if not me.uv_layers.active:
                continue
            bm = bmesh.new()
            bm.from_mesh(me)
            uv_layer = bm.loops.layers.uv.active
            arr_layer = bm.faces.layers.int.get("studio_array_copy") if ob.get("studio_array_shared") else None
            if uv_layer is not None:
                for f in bm.faces:
                    if arr_layer is not None and f[arr_layer] > 0:
                        continue
                    ls = [l[uv_layer].uv for l in f.loops]
                    if len(ls) >= 3:
                        p0 = ls[0]
                        for k in range(1, len(ls) - 1):
                            tot_uv += 0.5 * abs((ls[k].x - p0.x) * (ls[k + 1].y - p0.y) - (ls[k].y - p0.y) * (ls[k + 1].x - p0.x))
            bm.free()
        if tot_uv > 1e-12:
            pre_s = math.sqrt(0.78 / tot_uv)
            for ob in objects:
                me = ob.data
                if not me.uv_layers.active:
                    continue
                uv = np.empty(len(me.loops) * 2, np.float32)
                me.uv_layers.active.data.foreach_get("uv", uv)
                uv *= np.float32(pre_s)
                me.uv_layers.active.data.foreach_set("uv", uv)
                me.update()

    if has_array_shared:
        # Select only non-copy faces (studio_array_copy <= 0) on array-shared objects before entering edit mode
        for ob in objects:
            me = ob.data
            bm = bmesh.new()
            bm.from_mesh(me)
            arr_layer = bm.faces.layers.int.get("studio_array_copy") if ob.get("studio_array_shared") else None
            for f in bm.faces:
                f.select = (arr_layer is None) or (f[arr_layer] <= 0)
            bm.to_mesh(me)
            bm.free()
            me.update()

    bpy.ops.object.select_all(action="DESELECT")
    for ob in objects:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.mode_set(mode="EDIT")
    if not has_array_shared:
        bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    kwargs = {
        "margin": half_margin_frac,
        "margin_method": "ADD",
        "rotate": True,
        "rotate_method": rotate_method,
        "scale": True,
        "shape_method": shape_method,
    }
    valid = {p.identifier for p in bpy.ops.uv.pack_islands.get_rna_type().properties}
    bpy.ops.uv.pack_islands(**{k: v for k, v in kwargs.items() if k in valid})
    bpy.ops.object.mode_set(mode="OBJECT")


def _build_loop_lookup(bm, world_mat: np.ndarray, uv_layer, *, face_filter=None):
    """Build per-vertex world-space lookup of (face_normal_world, face_centroid_world, uv) for exact UV transfer.

    Handles both opposite quad triangulation diagonals (matches by vertex position, not triangle index)
    and hard/smooth UV seams (disambiguates split UVs at the same vertex by face normal + face centroid).
    """
    r3 = world_mat[:3, :3]
    t3 = world_mat[:3, 3]
    r_n = np.linalg.inv(r3).T

    vert_pts = []
    vert_loops = []
    v_to_idx: dict[int, int] = {}

    for f in bm.faces:
        if face_filter is not None and not face_filter(f):
            continue
        pts_w = np.array([r3 @ np.asarray(l.vert.co, dtype=np.float64) + t3 for l in f.loops])
        ctr_w = pts_w.mean(axis=0)
        fn_w = r_n @ np.asarray(f.normal, dtype=np.float64)
        fn_len = float(np.linalg.norm(fn_w))
        if fn_len > 1e-12:
            fn_w /= fn_len
        for l, pw in zip(f.loops, pts_w):
            vi = l.vert.index
            idx = v_to_idx.get(vi)
            if idx is None:
                idx = len(vert_pts)
                v_to_idx[vi] = idx
                vert_pts.append(pw)
                vert_loops.append([])
            vert_loops[idx].append((fn_w, ctr_w, (float(l[uv_layer].uv.x), float(l[uv_layer].uv.y))))
    if not vert_pts:
        return None, None
    return np.asarray(vert_pts, dtype=np.float64), vert_loops


def _match_loop_uv(pm: np.ndarray, fn_m: np.ndarray, ctr_m: np.ndarray, src_pts: np.ndarray, src_loops: list) -> tuple[float, float]:
    """Find the exact matching UV at vertex `pm` with face normal `fn_m` and face centroid `ctr_m`."""
    vi = int(np.argmin(np.sum((src_pts - pm) ** 2, axis=1)))
    cands = src_loops[vi]
    if len(cands) == 1:
        return cands[0][2]
    # Primary key: face normal agreement (separates hard-edge seams cleanly);
    # Secondary key: face centroid proximity (separates smooth cylinder/tube seams cleanly).
    dots = [float(np.dot(fn_s, fn_m)) for fn_s, _, _ in cands]
    max_dot = max(dots)
    best_uv = cands[0][2]
    best_cd2 = float("inf")
    for (fn_s, ctr_s, uv_s), d in zip(cands, dots):
        if d >= max_dot - 0.04:
            cd2 = float(np.sum((ctr_s - ctr_m) ** 2))
            if cd2 < best_cd2:
                best_cd2 = cd2
                best_uv = uv_s
    return best_uv


def transfer_shared_uvs(src_obj, dst_obj, transform_4x4: np.ndarray) -> bool:
    """Copy packed UVs from `src_obj` onto `dst_obj` via inverse-transform vertex+normal+centroid correspondence.

    Immune to opposite quad triangulation diagonals on mirrored copies (0 zero-area UV triangles) and preserves
    both hard-edge and smooth-edge UV seams. For mirrored copies (det < 0), reversed face winding automatically
    produces mirrored UVs and mirrored MikkTSpace tangent handedness (w = -1).
    """
    m = np.asarray(transform_4x4, dtype=np.float64)
    m_inv = np.linalg.inv(m)
    r_inv = m_inv[:3, :3]
    t_inv = m_inv[:3, 3]
    rn_inv = m[:3, :3].T  # (M_inv[:3,:3]^-1)^T == M[:3,:3]^T

    src_me = src_obj.data
    dst_me = dst_obj.data
    if not src_me.uv_layers:
        return False
    if not dst_me.uv_layers:
        dst_me.uv_layers.new(name="UVMap")

    bm_s = bmesh.new()
    bm_s.from_mesh(src_me)
    bm_s.normal_update()
    uv_s = bm_s.loops.layers.uv.verify()
    sw = np.asarray(src_obj.matrix_world, dtype=np.float64)
    src_pts, src_loops = _build_loop_lookup(bm_s, sw, uv_s)
    bm_s.free()
    if src_pts is None:
        return False

    bm_d = bmesh.new()
    bm_d.from_mesh(dst_me)
    bm_d.normal_update()
    uv_d = bm_d.loops.layers.uv.verify()
    dw = np.asarray(dst_obj.matrix_world, dtype=np.float64)
    dr = dw[:3, :3]
    dt = dw[:3, 3]
    dr_n = np.linalg.inv(dr).T

    for f in bm_d.faces:
        pts_dw = np.array([dr @ np.asarray(l.vert.co, dtype=np.float64) + dt for l in f.loops])
        pts_m = pts_dw @ r_inv.T + t_inv
        ctr_m = pts_m.mean(axis=0)
        fn_dw = dr_n @ np.asarray(f.normal, dtype=np.float64)
        fn_m = rn_inv @ fn_dw
        fn_len = float(np.linalg.norm(fn_m))
        if fn_len > 1e-12:
            fn_m /= fn_len
        for loop, pm in zip(f.loops, pts_m):
            loop[uv_d].uv = _match_loop_uv(pm, fn_m, ctr_m, src_pts, src_loops)

    bm_d.to_mesh(dst_me)
    bm_d.free()
    dst_me.update()
    return True


def transfer_array_uvs(ob, array_groups: list[dict]) -> bool:
    """Copy packed UVs from canonical slice 0 (`studio_array_copy == 0`) to rotated slices 1..count-1."""
    if not array_groups:
        return False
    from mathutils import Matrix

    grp = array_groups[-1]
    count = int(grp.get("count", 1))
    if count <= 1:
        return False
    axis = Vector(grp["axis"])
    center = np.asarray(grp["center"], dtype=np.float64)

    me = ob.data
    if not me.uv_layers:
        return False
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.normal_update()
    uv_layer = bm.loops.layers.uv.verify()
    arr_layer = bm.faces.layers.int.get("studio_array_copy")
    if arr_layer is None:
        bm.free()
        return False
    w_mat = np.asarray(ob.matrix_world, dtype=np.float64)
    src_pts, src_loops = _build_loop_lookup(bm, w_mat, uv_layer, face_filter=lambda f: f[arr_layer] == 0)
    if src_pts is None:
        bm.free()
        return False

    wr = w_mat[:3, :3]
    wt = w_mat[:3, 3]
    wr_n = np.linalg.inv(wr).T
    inv_rots = {k: np.asarray(Matrix.Rotation(-k * math.tau / count, 3, axis), dtype=np.float64) for k in range(1, count)}

    for f in bm.faces:
        sl = int(f[arr_layer])
        if sl <= 0 or sl not in inv_rots:
            continue
        r_inv = inv_rots[sl]
        pts_w = np.array([wr @ np.asarray(l.vert.co, dtype=np.float64) + wt for l in f.loops])
        pts_m = (pts_w - center) @ r_inv.T + center
        ctr_m = pts_m.mean(axis=0)
        fn_w = wr_n @ np.asarray(f.normal, dtype=np.float64)
        fn_m = r_inv @ fn_w
        fn_len = float(np.linalg.norm(fn_m))
        if fn_len > 1e-12:
            fn_m /= fn_len
        for loop, pm in zip(f.loops, pts_m):
            loop[uv_layer].uv = _match_loop_uv(pm, fn_m, ctr_m, src_pts, src_loops)

    bm.to_mesh(me)
    bm.free()
    me.update()
    return True
