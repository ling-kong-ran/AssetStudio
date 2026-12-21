"""Surface-constrained Quad Mesh Fairing & Flow Optimizer for Blender (`bpy` + `bmesh` + `mathutils` + `numpy`).

Implements three foundational quad-topology optimization algorithms:
  1. Tangential Edge-Loop Fairing (`fair_quad_edge_loops`):
     Measures tangent-plane turning angles along quad edge loops and removes
     high-frequency edge jitter while locking vertices to the reference surface BVH
     and preserving sharp creases (sliding only along crease tangents).
  2. Checkerboard Area & Orthogonality Equalization (`equalize_quad_grid`):
     Relaxes quad aspect ratios, area variance, and interior corner angles toward
     uniform 90-degree checkerboard quads with fold-over protection and surface lock.
  3. Guide-Curve Flow Alignment (`align_flow_to_guides`):
     Aligns nearby quad edge chains smoothly onto user/anatomy/feature 3D guide curves.

Zero external pip dependencies — runs natively inside Blender's bundled Python.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _build_surface_bvh_world(obj: bpy.types.Object) -> BVHTree:
    """Build a world-space BVHTree from an object's evaluated mesh."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    try:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bvh = BVHTree.FromBMesh(bm)
        bm.free()
        return bvh
    finally:
        eval_obj.to_mesh_clear()


def _build_surface_bvh_from_bmesh(bm: bmesh.types.BMesh) -> BVHTree:
    """Build a local-space BVHTree snapshot of a BMesh."""
    snap = bm.copy()
    try:
        bmesh.ops.triangulate(snap, faces=list(snap.faces))
        return BVHTree.FromBMesh(snap)
    finally:
        snap.free()


def _opposite_edge_pairs(v: bmesh.types.BMVert) -> list[tuple[bmesh.types.BMVert, bmesh.types.BMVert]]:
    """For a regular valence-4 quad interior vertex, return its 2 pairs of opposite neighbors."""
    if v.is_boundary or len(v.link_edges) != 4 or len(v.link_faces) != 4:
        return []
    if not all(len(f.verts) == 4 for f in v.link_faces):
        return []
    # Walk cyclic order around v via shared quad faces
    e0 = v.link_edges[0]
    ordered_edges = [e0]
    cur_e = e0
    visited_f: set[bmesh.types.BMFace] = set()
    for _ in range(3):
        next_e = None
        for f in cur_e.link_faces:
            if f in visited_f:
                continue
            visited_f.add(f)
            # Find the other edge of f incident to v
            for fe in f.edges:
                if fe is not cur_e and v in fe.verts:
                    next_e = fe
                    break
            if next_e is not None:
                break
        if next_e is None or next_e in ordered_edges:
            return []
        ordered_edges.append(next_e)
        cur_e = next_e
    n0 = ordered_edges[0].other_vert(v)
    n1 = ordered_edges[1].other_vert(v)
    n2 = ordered_edges[2].other_vert(v)
    n3 = ordered_edges[3].other_vert(v)
    return [(n0, n2), (n1, n3)]


def _tangent_turning_angle_deg(
    p_prev: Vector,
    p_curr: Vector,
    p_next: Vector,
    normal: Vector,
) -> float:
    """Turning angle in degrees between incoming & outgoing loop edges projected to tangent plane."""
    v_in = p_curr - p_prev
    v_out = p_next - p_curr
    v_in_t = v_in - normal * v_in.dot(normal)
    v_out_t = v_out - normal * v_out.dot(normal)
    l1 = v_in_t.length
    l2 = v_out_t.length
    if l1 < 1e-8 or l2 < 1e-8:
        return 0.0
    cos_a = max(-1.0, min(1.0, v_in_t.dot(v_out_t) / (l1 * l2)))
    return math.degrees(math.acos(cos_a))


def _quad_metrics_bmesh(bm: bmesh.types.BMesh) -> dict[str, float]:
    """Compute fast inline topology quality stats on a BMesh."""
    bm.normal_update()
    turn_angles: list[float] = []
    for v in bm.verts:
        pairs = _opposite_edge_pairs(v)
        if not pairs:
            continue
        n = v.normal.normalized() if v.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))
        for va, vb in pairs:
            turn_angles.append(_tangent_turning_angle_deg(va.co, v.co, vb.co, n))

    areas: list[float] = []
    angle_devs: list[float] = []
    aspects: list[float] = []
    for f in bm.faces:
        if len(f.verts) != 4:
            continue
        areas.append(float(f.calc_area()))
        vs = [v.co for v in f.verts]
        lens = [(vs[(i + 1) % 4] - vs[i]).length for i in range(4)]
        mn_l = min(lens)
        mx_l = max(lens)
        aspects.append(mx_l / max(mn_l, 1e-8))
        for i in range(4):
            a = vs[(i - 1) % 4] - vs[i]
            b = vs[(i + 1) % 4] - vs[i]
            la, lb = a.length, b.length
            if la > 1e-8 and lb > 1e-8:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, a.dot(b) / (la * lb)))))
                angle_devs.append(abs(ang - 90.0))

    def _p95(vals: list[float]) -> float:
        return float(np.percentile(vals, 95)) if vals else 0.0

    def _mean(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    area_cv = 0.0
    if len(areas) >= 2:
        arr = np.asarray(areas, dtype=np.float64)
        mu = float(arr.mean())
        if mu > 1e-12:
            area_cv = float(arr.std() / mu)

    return {
        "turnJitterMeanDeg": round(_mean(turn_angles), 3),
        "turnJitterP95Deg": round(_p95(turn_angles), 3),
        "quadAreaCV": round(area_cv, 4),
        "quadAngleDevMeanDeg": round(_mean(angle_devs), 3),
        "quadAngleDevP95Deg": round(_p95(angle_devs), 3),
        "quadAspectP95": round(_p95(aspects), 3),
    }


def _classify_vertex_constraints(
    bm: bmesh.types.BMesh,
    *,
    preserve_sharp_deg: float = 42.0,
    pin_boundaries: bool = True,
    pinned_indices: set[int] | None = None,
) -> tuple[set[int], dict[int, Vector]]:
    """Return (pinned_vert_indices, crease_tangent_by_vert_index).

    - Boundary vertices (when pin_boundaries=True) and corners with >=3 sharp edges are pinned.
    - Vertices sitting on a single sharp edge chain (exactly 2 sharp incident edges) get a
      unit crease tangent so they may slide smoothly along the sharp feature without rounding it.
    """
    pinned: set[int] = set(pinned_indices or ())
    crease_tangents: dict[int, Vector] = {}
    sharp_rad = math.radians(max(5.0, min(175.0, float(preserve_sharp_deg))))

    sharp_edges: set[bmesh.types.BMEdge] = set()
    for e in bm.edges:
        if e.is_boundary:
            sharp_edges.add(e)
            continue
        if not e.smooth or e.seam:
            sharp_edges.add(e)
            continue
        if len(e.link_faces) == 2:
            n0 = e.link_faces[0].normal
            n1 = e.link_faces[1].normal
            if n0.length > 1e-8 and n1.length > 1e-8:
                ang = n0.angle(n1)
                if ang >= sharp_rad:
                    sharp_edges.add(e)

    bm.verts.ensure_lookup_table()
    for v in bm.verts:
        if v.index in pinned:
            continue
        if v.is_boundary and pin_boundaries:
            pinned.add(v.index)
            continue
        inc_sharp = [e for e in v.link_edges if e in sharp_edges]
        if len(inc_sharp) >= 3 or len(inc_sharp) == 1:
            pinned.add(v.index)
        elif len(inc_sharp) == 2:
            p0 = inc_sharp[0].other_vert(v).co
            p1 = inc_sharp[1].other_vert(v).co
            tang = p1 - p0
            if tang.length > 1e-8:
                crease_tangents[v.index] = tang.normalized()
            else:
                pinned.add(v.index)

    return pinned, crease_tangents


def _move_preserves_quad_orientation(v: bmesh.types.BMVert, new_co: Vector) -> bool:
    """Prevent inverted / folded quads during relaxation."""
    old_co = v.co.copy()
    old_normals = [f.normal.copy() for f in v.link_faces]
    v.co = new_co
    ok = True
    for f, old_n in zip(v.link_faces, old_normals):
        f.normal_update()
        if f.calc_area() < 1e-12:
            ok = False
            break
        if old_n.length > 1e-8 and f.normal.dot(old_n) < 0.25:
            ok = False
            break
    v.co = old_co
    for f in v.link_faces:
        f.normal_update()
    return ok


def _pinned_indices_from_vgroups(obj: bpy.types.Object, pin_vgroups: Sequence[str] | None) -> set[int]:
    if not pin_vgroups:
        return set()
    wanted = {obj.vertex_groups[name].index for name in pin_vgroups if name in obj.vertex_groups}
    if not wanted:
        return set()
    pinned: set[int] = set()
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group in wanted and g.weight > 0.25:
                pinned.add(v.index)
                break
    return pinned


def fair_quad_edge_loops(
    bm: bmesh.types.BMesh,
    surface_bvh: BVHTree,
    *,
    iterations: int = 8,
    strength: float = 0.45,
    preserve_sharp_deg: float = 42.0,
    pin_boundaries: bool = True,
    pinned_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Tangential edge-loop turning-angle fairing locked to `surface_bvh` (in-place on BMesh)."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    pinned, creases = _classify_vertex_constraints(
        bm,
        preserve_sharp_deg=preserve_sharp_deg,
        pin_boundaries=pin_boundaries,
        pinned_indices=pinned_indices,
    )
    lam = max(0.05, min(0.85, float(strength)))
    moved_count = 0

    for _ in range(max(1, int(iterations))):
        bm.normal_update()
        proposals: dict[int, Vector] = {}
        for v in bm.verts:
            idx = v.index
            if idx in pinned:
                continue
            n = v.normal.normalized() if v.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))

            if idx in creases:
                # Slide strictly along crease tangent toward midpoint of the 2 sharp neighbors
                tang = creases[idx]
                disp_acc = Vector((0.0, 0.0, 0.0))
                cnt = 0
                for e in v.link_edges:
                    d = e.other_vert(v).co - v.co
                    if abs(d.normalized().dot(tang)) > 0.7 if d.length > 1e-8 else False:
                        disp_acc += d
                        cnt += 1
                if cnt == 2:
                    step = tang * (disp_acc.dot(tang) * 0.5 * lam)
                    cand = v.co + step
                    loc, _, _, _ = surface_bvh.find_nearest(cand)
                    if loc is not None:
                        proposals[idx] = loc
                continue

            pairs = _opposite_edge_pairs(v)
            if pairs:
                # Curvature-adaptive tangential fairing along BOTH quad loop directions
                disp_sum = Vector((0.0, 0.0, 0.0))
                w_sum = 0.0
                for va, vb in pairs:
                    turn_deg = _tangent_turning_angle_deg(va.co, v.co, vb.co, n)
                    # Higher weight on jagged high-turning-angle loops
                    w = 1.0 + min(2.0, turn_deg / 25.0)
                    mid = 0.5 * (va.co + vb.co)
                    d = mid - v.co
                    d_tan = d - n * d.dot(n)
                    disp_sum += d_tan * w
                    w_sum += w
                step = (disp_sum / max(w_sum, 1e-8)) * lam
            else:
                # Irregular pole: gentle tangential Laplacian relaxation
                nbrs = [e.other_vert(v).co for e in v.link_edges]
                if not nbrs:
                    continue
                avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / float(len(nbrs))
                d = avg - v.co
                step = (d - n * d.dot(n)) * (lam * 0.45)

            if step.length < 1e-9:
                continue
            cand = v.co + step
            loc, _, _, _ = surface_bvh.find_nearest(cand)
            if loc is not None:
                proposals[idx] = loc

        for idx, new_co in proposals.items():
            v = bm.verts[idx]
            if _move_preserves_quad_orientation(v, new_co):
                v.co = new_co
                moved_count += 1

    bm.normal_update()
    return {"movedUpdates": moved_count, "iterations": int(iterations)}


def equalize_quad_grid(
    bm: bmesh.types.BMesh,
    surface_bvh: BVHTree,
    *,
    iterations: int = 6,
    strength: float = 0.35,
    preserve_sharp_deg: float = 42.0,
    pin_boundaries: bool = True,
    pinned_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Equalize quad sizes and internal 90-degree orthogonality on the surface tangent plane."""
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    pinned, creases = _classify_vertex_constraints(
        bm,
        preserve_sharp_deg=preserve_sharp_deg,
        pin_boundaries=pin_boundaries,
        pinned_indices=pinned_indices,
    )
    lam = max(0.05, min(0.75, float(strength)))
    moved_count = 0

    for _ in range(max(1, int(iterations))):
        bm.normal_update()
        proposals: dict[int, Vector] = {}
        for v in bm.verts:
            idx = v.index
            if idx in pinned or idx in creases:
                continue
            if not v.link_faces:
                continue
            n = v.normal.normalized() if v.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))

            # Area-weighted quad centroid + parallelogram orthogonality target
            target_sum = Vector((0.0, 0.0, 0.0))
            weight_sum = 0.0
            for f in v.link_faces:
                area = max(1e-9, float(f.calc_area()))
                f_verts = list(f.verts)
                center = sum((fv.co for fv in f_verts), Vector((0.0, 0.0, 0.0))) / float(len(f_verts))
                if len(f_verts) == 4:
                    k = f_verts.index(v)
                    a = f_verts[(k - 1) % 4].co
                    opp = f_verts[(k + 2) % 4].co
                    b = f_verts[(k + 1) % 4].co
                    # Parallelogram target moves v so (v,a,opp,b) tends toward a balanced rectangle
                    p_para = a + b - opp
                    q_target = center * 0.65 + p_para * 0.35
                else:
                    q_target = center
                target_sum += q_target * area
                weight_sum += area

            if weight_sum < 1e-12:
                continue
            ideal = target_sum / weight_sum
            d = ideal - v.co
            step = (d - n * d.dot(n)) * lam
            if step.length < 1e-9:
                continue
            cand = v.co + step
            loc, _, _, _ = surface_bvh.find_nearest(cand)
            if loc is not None:
                proposals[idx] = loc

        for idx, new_co in proposals.items():
            v = bm.verts[idx]
            if _move_preserves_quad_orientation(v, new_co):
                v.co = new_co
                moved_count += 1

    bm.normal_update()
    return {"movedUpdates": moved_count, "iterations": int(iterations)}


def align_flow_to_guides(
    bm: bmesh.types.BMesh,
    surface_bvh: BVHTree,
    guide_curves: Sequence[Sequence[Sequence[float]]],
    *,
    influence_radius: float = 0.08,
    iterations: int = 4,
    strength: float = 0.35,
    pinned_indices: set[int] | None = None,
) -> dict[str, Any]:
    """Pull nearby quad edge loops smoothly onto 3D feature / joint guide polylines."""
    segments: list[tuple[Vector, Vector, Vector]] = []
    for curve in guide_curves:
        pts = [Vector((float(p[0]), float(p[1]), float(p[2]))) for p in curve]
        for i in range(len(pts) - 1):
            d = pts[i + 1] - pts[i]
            if d.length > 1e-7:
                segments.append((pts[i], pts[i + 1], d.normalized()))
    if not segments:
        return {"alignedUpdates": 0, "segments": 0}

    bm.verts.ensure_lookup_table()
    pinned = set(pinned_indices or ())
    rad = max(1e-4, float(influence_radius))
    lam = max(0.05, min(0.8, float(strength)))
    aligned = 0

    for _ in range(max(1, int(iterations))):
        bm.normal_update()
        proposals: dict[int, Vector] = {}
        for v in bm.verts:
            if v.index in pinned or v.is_boundary:
                continue
            # Find nearest segment point and tangent
            best_dist = rad
            best_pt: Vector | None = None
            best_tan: Vector | None = None
            for p0, p1, tang in segments:
                ab = p1 - p0
                t = max(0.0, min(1.0, (v.co - p0).dot(ab) / max(ab.length_squared, 1e-12)))
                q = p0 + ab * t
                dist = (v.co - q).length
                if dist < best_dist:
                    best_dist = dist
                    best_pt = q
                    best_tan = tang
            if best_pt is None or best_tan is None:
                continue

            falloff = 1.0 - (best_dist / rad)
            falloff = falloff * falloff
            n = v.normal.normalized() if v.normal.length > 1e-8 else Vector((0.0, 0.0, 1.0))

            # Snap component perpendicular to guide tangent (pulls loop onto guide curve)
            delta = best_pt - v.co
            delta_perp = delta - best_tan * delta.dot(best_tan)
            step = (delta_perp - n * delta_perp.dot(n)) * (lam * falloff)

            # Align the most guide-parallel opposite edge pair straight along guide tangent
            pairs = _opposite_edge_pairs(v)
            if pairs:
                best_pair = max(
                    pairs,
                    key=lambda pr: abs((pr[1].co - pr[0].co).normalized().dot(best_tan))
                    if (pr[1].co - pr[0].co).length > 1e-8
                    else 0.0,
                )
                mid = 0.5 * (best_pair[0].co + best_pair[1].co)
                d_mid = mid - v.co
                step += (d_mid - n * d_mid.dot(n)) * (0.4 * lam * falloff)

            if step.length < 1e-9:
                continue
            loc, _, _, _ = surface_bvh.find_nearest(v.co + step)
            if loc is not None:
                proposals[v.index] = loc

        for idx, new_co in proposals.items():
            v = bm.verts[idx]
            if _move_preserves_quad_orientation(v, new_co):
                v.co = new_co
                aligned += 1

    bm.normal_update()
    return {"alignedUpdates": aligned, "segments": len(segments)}


def optimize_quad_topology(
    obj: bpy.types.Object,
    *,
    target_surface_obj: bpy.types.Object | None = None,
    fair_iters: int = 8,
    equalize_iters: int = 6,
    fair_strength: float = 0.45,
    equalize_strength: float = 0.32,
    preserve_sharp_deg: float = 42.0,
    pin_boundaries: bool = True,
    pin_vgroups: Sequence[str] | None = None,
    guide_curves: Sequence[Sequence[Sequence[float]]] | None = None,
    guide_radius: float = 0.08,
    max_drift_ratio: float | None = None,
) -> dict[str, Any]:
    """Run full surface-locked quad fairing + checkerboard equalization (+ optional guide curves).

    If `max_drift_ratio` is given (fraction of mesh bounding diagonal) and optimization
    exceeds it, changes are safely rolled back.
    """
    if obj.type != "MESH" or not obj.data.polygons:
        return {"ok": False, "reason": "Object is not a non-empty mesh"}

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    # Work in world space if an external target object is supplied, else local space
    use_world = target_surface_obj is not None and target_surface_obj is not obj
    mat_w = obj.matrix_world.copy()
    mat_inv = mat_w.inverted_safe()
    if use_world:
        bm.transform(mat_w)
        surface_bvh = _build_surface_bvh_world(target_surface_obj)
    else:
        surface_bvh = _build_surface_bvh_from_bmesh(bm)

    orig_coords = [v.co.copy() for v in bm.verts]
    before = _quad_metrics_bmesh(bm)
    pinned_vg = _pinned_indices_from_vgroups(obj, pin_vgroups)

    fair_res = fair_quad_edge_loops(
        bm,
        surface_bvh,
        iterations=fair_iters,
        strength=fair_strength,
        preserve_sharp_deg=preserve_sharp_deg,
        pin_boundaries=pin_boundaries,
        pinned_indices=pinned_vg,
    )
    eq_res = equalize_quad_grid(
        bm,
        surface_bvh,
        iterations=equalize_iters,
        strength=equalize_strength,
        preserve_sharp_deg=preserve_sharp_deg,
        pin_boundaries=pin_boundaries,
        pinned_indices=pinned_vg,
    )
    guide_res = None
    if guide_curves:
        guide_res = align_flow_to_guides(
            bm,
            surface_bvh,
            guide_curves,
            influence_radius=guide_radius,
            pinned_indices=pinned_vg,
        )
        # Light final fairing pass to blend guide alignment smoothly
        fair_quad_edge_loops(
            bm,
            surface_bvh,
            iterations=2,
            strength=fair_strength * 0.6,
            preserve_sharp_deg=preserve_sharp_deg,
            pin_boundaries=pin_boundaries,
            pinned_indices=pinned_vg,
        )

    after = _quad_metrics_bmesh(bm)

    # Measure drift from reference surface BVH
    drifts: list[float] = []
    for v in bm.verts:
        loc, _, _, dist = surface_bvh.find_nearest(v.co)
        drifts.append(float(dist) if loc is not None else 0.0)
    max_drift = float(max(drifts)) if drifts else 0.0
    mean_drift = float(np.mean(drifts)) if drifts else 0.0

    # Compute bounding diagonal for drift safety guard
    coords_np = np.array([tuple(v.co) for v in bm.verts], dtype=np.float64)
    diag = float(np.linalg.norm(coords_np.max(axis=0) - coords_np.min(axis=0))) if len(coords_np) else 1.0
    rolled_back = False
    if max_drift_ratio is not None and max_drift > float(max_drift_ratio) * max(diag, 1e-6):
        for v, oc in zip(bm.verts, orig_coords):
            v.co = oc
        rolled_back = True
        after = before

    if not rolled_back:
        if use_world:
            bm.transform(mat_inv)
        bm.to_mesh(obj.data)
        obj.data.update()
    bm.free()

    return {
        "ok": True,
        "objectName": obj.name,
        "rolledBack": rolled_back,
        "before": before,
        "after": after,
        "maxSurfaceDrift": round(max_drift, 6),
        "meanSurfaceDrift": round(mean_drift, 6),
        "fairUpdates": fair_res["movedUpdates"],
        "equalizeUpdates": eq_res["movedUpdates"],
        "guideAlignment": guide_res,
    }
