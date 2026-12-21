"""Transactional Quad Topology Editing Primitives Kit (`bridges/assetstudio_quad_kit.py`).

Counterpart to `assetstudio_hardsurface_kit.py`, providing safe, high-level pure-quad
topology primitives that AI modeling scripts and automated pipelines can invoke inside
Blender without risking non-manifold geometry, stray triangles, or broken edge flow:

  - `QuadTransaction`: snapshot + automatic rollback guard enforcing all-quad & manifold invariants
  - Pure-quad density transitions:
      * `build_transition_3to1_patch` / `refine_strip_with_3to1_caps` (canonical 3->1 / 1->3->1)
      * `build_transition_2to1_patch` (canonical 2->1 pure-quad step)
      * `build_transition_4to2_patch` (canonical symmetric 4->2 pure-quad reduction)
  - Loop tracing & concentric loop insertion:
      * `trace_face_loop`, `trace_edge_loop`
      * `insert_concentric_loop_patch` (turns any quad disk region into concentric rings)
  - Pole inspection & migration:
      * `find_poles` (classifies N-poles v3, E-poles v5, high-poles v6+ with curvature stress)
      * `shift_pole` (pure-quad edge spin migrating a pole off creases/joints onto safe regions)

Zero external pip dependencies — pure `bpy`, `bmesh`, `mathutils`, `numpy`.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


class TopologyViolationError(RuntimeError):
    """Raised by `QuadTransaction` when a topological edit breaks invariants (after rollback)."""


def validate_quad_bmesh(
    bm: bmesh.types.BMesh,
    *,
    require_all_quad: bool = True,
    require_manifold: bool = True,
    min_face_area: float = 1e-10,
) -> dict[str, Any]:
    """Check manifoldness, quad-only faces, and non-degenerate area on a BMesh."""
    quads = 0
    tris = 0
    ngons = 0
    zero_area = 0
    for f in bm.faces:
        n = len(f.verts)
        if n == 4:
            quads += 1
        elif n == 3:
            tris += 1
        else:
            ngons += 1
        if f.calc_area() < min_face_area:
            zero_area += 1

    non_manifold = sum(1 for e in bm.edges if len(e.link_faces) > 2 or len(e.link_faces) == 0)
    boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)

    violations: list[str] = []
    if require_all_quad and (tris > 0 or ngons > 0):
        violations.append(f"non-quad faces present (tris={tris}, ngons={ngons})")
    if require_manifold and non_manifold > 0:
        violations.append(f"non-manifold edges present (count={non_manifold})")
    if zero_area > 0:
        violations.append(f"degenerate zero-area faces present (count={zero_area})")

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "totalFaces": len(bm.faces),
        "quads": quads,
        "tris": tris,
        "ngons": ngons,
        "nonManifoldEdges": non_manifold,
        "boundaryEdges": boundary,
        "zeroAreaFaces": zero_area,
    }


class QuadTransaction:
    """Context manager guaranteeing manifold + all-quad integrity via snapshot rollback.

    Usage:
        with QuadTransaction(obj) as bm:
            ... # mutate bm
    """

    def __init__(
        self,
        obj: bpy.types.Object,
        *,
        require_all_quad: bool = True,
        require_manifold: bool = True,
        recalc_normals: bool = True,
    ) -> None:
        if obj.type != "MESH":
            raise TypeError(f"QuadTransaction requires a MESH object, got {obj.type}")
        self.obj = obj
        self.require_all_quad = require_all_quad
        self.require_manifold = require_manifold
        self.recalc_normals = recalc_normals
        self._bm: bmesh.types.BMesh | None = None
        self._snapshot: bmesh.types.BMesh | None = None
        self.report: dict[str, Any] = {}

    def __enter__(self) -> bmesh.types.BMesh:
        bm = bmesh.new()
        bm.from_mesh(self.obj.data)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        self._bm = bm
        self._snapshot = bm.copy()
        return bm

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        assert self._bm is not None and self._snapshot is not None
        try:
            if exc_type is not None:
                # Roll back on any exception inside the with-block
                self._snapshot.to_mesh(self.obj.data)
                self.obj.data.update()
                return False

            if self.recalc_normals and len(self._bm.faces) > 0:
                bmesh.ops.recalc_face_normals(self._bm, faces=list(self._bm.faces))
            self._bm.normal_update()
            self.report = validate_quad_bmesh(
                self._bm,
                require_all_quad=self.require_all_quad,
                require_manifold=self.require_manifold,
            )
            if not self.report["valid"]:
                self._snapshot.to_mesh(self.obj.data)
                self.obj.data.update()
                raise TopologyViolationError(
                    f"QuadTransaction rolled back on '{self.obj.name}': " + "; ".join(self.report["violations"])
                )
            self._bm.to_mesh(self.obj.data)
            self.obj.data.update()
            return False
        finally:
            self._bm.free()
            self._snapshot.free()
            self._bm = None
            self._snapshot = None


# ---------------------------------------------------------------------------
# Pure-Quad Density Transition Primitives (3->1, 2->1, 4->2)
# ---------------------------------------------------------------------------

def build_transition_3to1_patch(
    bm: bmesh.types.BMesh,
    top_verts: Sequence[bmesh.types.BMVert],
    bot_verts: Sequence[bmesh.types.BMVert],
) -> list[bmesh.types.BMFace]:
    """Build the canonical 4-quad pure-quad 3->1 density reduction patch.

    Connects 3 top edges (`top_verts` = [t0, t1, t2, t3]) to 1 bottom edge
    (`bot_verts` = [b0, b1]) with side edges (t0, b0) and (t3, b1):
        t0 --- t1 --- t2 --- t3
        |     /  \\           |
        |    m0--m1          |
        |   /      \\         |
        b0 ---------------- b1
    Produces 4 quads, 0 triangles, 2 interior valence-3 vertices (m0, m1).
    """
    if len(top_verts) != 4 or len(bot_verts) != 2:
        raise ValueError("build_transition_3to1_patch requires 4 top_verts (3 edges) and 2 bot_verts (1 edge)")
    t0, t1, t2, t3 = top_verts
    b0, b1 = bot_verts

    p_m0 = t1.co * 0.55 + b0.co * 0.30 + b1.co * 0.15
    p_m1 = t2.co * 0.55 + b1.co * 0.30 + b0.co * 0.15
    m0 = bm.verts.new(p_m0)
    m1 = bm.verts.new(p_m1)

    faces = [
        bm.faces.new((t0, b0, m0, t1)),
        bm.faces.new((t1, m0, m1, t2)),
        bm.faces.new((t2, m1, b1, t3)),
        bm.faces.new((b0, b1, m1, m0)),
    ]
    return faces


def build_transition_2to1_patch(
    bm: bmesh.types.BMesh,
    top_verts: Sequence[bmesh.types.BMVert],
    bot_verts: Sequence[bmesh.types.BMVert],
    left_mid_vert: bmesh.types.BMVert,
) -> list[bmesh.types.BMFace]:
    """Build the canonical 3-quad pure-quad 2->1 density step patch.

    Boundary has 6 edges (even parity):
      - Top (2 edges):    [t0, t1, t2]
      - Left (2 edges):   [t0, left_mid_vert, b0]
      - Bottom (1 edge):  [b0, b1]
      - Right (1 edge):   [t2, b1]
    Produces 3 quads sharing 1 interior vertex `m`.
    """
    if len(top_verts) != 3 or len(bot_verts) != 2:
        raise ValueError("build_transition_2to1_patch requires 3 top_verts and 2 bot_verts")
    t0, t1, t2 = top_verts
    b0, b1 = bot_verts
    l1 = left_mid_vert

    p_m = (t1.co + l1.co + b1.co) / 3.0
    m = bm.verts.new(p_m)
    return [
        bm.faces.new((t0, l1, m, t1)),
        bm.faces.new((l1, b0, b1, m)),
        bm.faces.new((t1, m, b1, t2)),
    ]


def build_transition_4to2_patch(
    bm: bmesh.types.BMesh,
    top_verts: Sequence[bmesh.types.BMVert],
    bot_verts: Sequence[bmesh.types.BMVert],
) -> list[bmesh.types.BMFace]:
    """Build the canonical bilaterally symmetric 6-quad pure-quad 4->2 reduction patch.

    Connects 4 top edges (`top_verts` = [t0, t1, t2, t3, t4]) to 2 bottom edges
    (`bot_verts` = [b0, b1, b2]) with side edges (t0, b0) and (t4, b2).
    Produces 6 quads, 3 interior vertices (p0, pc, p1), exact topological disk (V-E+F=1).
    """
    if len(top_verts) != 5 or len(bot_verts) != 3:
        raise ValueError("build_transition_4to2_patch requires 5 top_verts (4 edges) and 3 bot_verts (2 edges)")
    t0, t1, t2, t3, t4 = top_verts
    b0, b1, b2 = bot_verts

    p0 = bm.verts.new(t1.co * 0.50 + b0.co * 0.30 + b1.co * 0.20)
    pc = bm.verts.new(t2.co * 0.50 + b1.co * 0.50)
    p1 = bm.verts.new(t3.co * 0.50 + b2.co * 0.30 + b1.co * 0.20)

    return [
        bm.faces.new((t0, b0, p0, t1)),
        bm.faces.new((t1, p0, pc, t2)),
        bm.faces.new((p0, b0, b1, pc)),
        bm.faces.new((t2, pc, p1, t3)),
        bm.faces.new((pc, b1, b2, p1)),
        bm.faces.new((t3, p1, b2, t4)),
    ]


def _order_quad_strip_rails(
    faces: list[bmesh.types.BMFace],
) -> tuple[list[bmesh.types.BMVert], list[bmesh.types.BMVert]]:
    """Given an ordered open chain of K >= 2 adjacent quads, return (left_rail, right_rail)
    each of length K+1 so that quad i has vertices (left[i], right[i], right[i+1], left[i+1]).
    """
    if len(faces) < 2:
        raise ValueError("Quad strip requires at least 2 adjacent quad faces")
    for f in faces:
        if len(f.verts) != 4:
            raise ValueError("All faces in strip must be quads")

    # Find shared edges between consecutive faces f[i] and f[i+1]
    shared_edges: list[bmesh.types.BMEdge] = []
    for i in range(len(faces) - 1):
        common = set(faces[i].edges).intersection(faces[i + 1].edges)
        if len(common) != 1:
            raise ValueError(f"Strip faces at index {i} and {i+1} do not share exactly 1 edge")
        shared_edges.append(next(iter(common)))

    # Orient the first shared edge (l1, r1) from face[0]'s loop order
    f0 = faces[0]
    e0 = shared_edges[0]
    fv0 = list(f0.verts)
    # Find indices of e0's verts in f0
    v_a, v_b = e0.verts
    ia, ib = fv0.index(v_a), fv0.index(v_b)
    if (ia + 1) % 4 == ib:
        # Directed edge inside f0 is v_a -> v_b, so opposite edge is fv0[(ib+1)%4] -> fv0[(ib+2)%4]
        r1, l1 = v_a, v_b
        l0, r0 = fv0[(ib + 1) % 4], fv0[(ib + 2) % 4]
    elif (ib + 1) % 4 == ia:
        r1, l1 = v_b, v_a
        l0, r0 = fv0[(ia + 1) % 4], fv0[(ia + 2) % 4]
    else:
        raise ValueError("Shared edge is not consecutive in quad face[0]")

    left = [l0, l1]
    right = [r0, r1]

    for i in range(1, len(faces)):
        fi = faces[i]
        fvi = list(fi.verts)
        cur_l, cur_r = left[-1], right[-1]
        il, ir = fvi.index(cur_l), fvi.index(cur_r)
        if (il + 1) % 4 == ir:
            next_r = fvi[(ir + 1) % 4]
            next_l = fvi[(ir + 2) % 4]
        elif (ir + 1) % 4 == il:
            next_l = fvi[(il + 1) % 4]
            next_r = fvi[(il + 2) % 4]
        else:
            raise ValueError(f"Cannot advance strip orientation at face {i}")
        left.append(next_l)
        right.append(next_r)

    return left, right


def refine_strip_with_3to1_caps(
    obj: bpy.types.Object,
    ordered_face_indices: Sequence[int],
    *,
    project_to_surface: bool = True,
) -> dict[str, Any]:
    """Locally triple quad density along an open strip of K >= 3 adjacent quads,
    capping both ends with canonical pure-quad 1->3 and 3->1 transitions so
    all surrounding faces outside the strip stay 100% untouched, all-quad, and manifold.
    """
    if len(ordered_face_indices) < 3:
        raise ValueError("refine_strip_with_3to1_caps requires at least 3 adjacent quad face indices")

    with QuadTransaction(obj, require_all_quad=True, require_manifold=True) as bm:
        surface_bvh = None
        if project_to_surface:
            snap = bm.copy()
            bmesh.ops.triangulate(snap, faces=list(snap.faces))
            surface_bvh = BVHTree.FromBMesh(snap)
            snap.free()

        strip_faces = [bm.faces[i] for i in ordered_face_indices]
        left, right = _order_quad_strip_rails(strip_faces)
        k = len(strip_faces)  # rails have length k+1

        # Delete the original strip faces and remove the k-1 orphaned interior rung edges
        bmesh.ops.delete(bm, geom=strip_faces, context="FACES_ONLY")
        for r in range(1, k):
            rung = bm.edges.get((left[r], right[r]))
            if rung is not None and len(rung.link_faces) == 0:
                bm.edges.remove(rung)

        # Create 2 interior longitudinal vertex rails at 1/3 and 2/3 across rows 1 .. k-1
        mid_a: list[bmesh.types.BMVert] = []
        mid_b: list[bmesh.types.BMVert] = []
        new_verts: list[bmesh.types.BMVert] = []
        for r in range(1, k):
            pa = left[r].co.lerp(right[r].co, 1.0 / 3.0)
            pb = left[r].co.lerp(right[r].co, 2.0 / 3.0)
            va = bm.verts.new(pa)
            vb = bm.verts.new(pb)
            mid_a.append(va)
            mid_b.append(vb)
            new_verts.extend((va, vb))

        created_faces: list[bmesh.types.BMFace] = []
        # 1. Start cap (row 0 -> row 1): 1 edge [left[0], right[0]] -> 3 edges [left[1], mid_a[0], mid_b[0], right[1]]
        cap_start = build_transition_3to1_patch(
            bm,
            top_verts=[left[1], mid_a[0], mid_b[0], right[1]],
            bot_verts=[left[0], right[0]],
        )
        created_faces.extend(cap_start)

        # 2. Middle 3-wide parallel quad strips (rows 1 .. k-2 -> 2 .. k-1)
        for idx in range(k - 2):
            r0 = idx + 1
            r1 = idx + 2
            row0 = [left[r0], mid_a[idx], mid_b[idx], right[r0]]
            row1 = [left[r1], mid_a[idx + 1], mid_b[idx + 1], right[r1]]
            for c in range(3):
                created_faces.append(bm.faces.new((row0[c], row0[c + 1], row1[c + 1], row1[c])))

        # 3. End cap (row k-1 -> row k): 3 edges -> 1 edge [left[k], right[k]]
        cap_end = build_transition_3to1_patch(
            bm,
            top_verts=[left[k - 1], mid_a[-1], mid_b[-1], right[k - 1]],
            bot_verts=[left[k], right[k]],
        )
        created_faces.extend(cap_end)

        if surface_bvh is not None:
            touched = set(new_verts)
            for f in cap_start + cap_end:
                for v in f.verts:
                    if v not in left and v not in right:
                        touched.add(v)
            for v in touched:
                loc, _, _, _ = surface_bvh.find_nearest(v.co)
                if loc is not None:
                    v.co = loc

        bm.faces.ensure_lookup_table()
        added_count = len(created_faces)

    return {
        "ok": True,
        "objectName": obj.name,
        "inputStripQuads": k,
        "createdQuads": added_count,
        "totalFaces": len(obj.data.polygons),
    }


# ---------------------------------------------------------------------------
# Edge & Face Loop Tracing
# ---------------------------------------------------------------------------

def _opposite_edge_in_quad(face: bmesh.types.BMFace, edge: bmesh.types.BMEdge) -> bmesh.types.BMEdge | None:
    if len(face.verts) != 4:
        return None
    ev = set(edge.verts)
    for fe in face.edges:
        if fe is not edge and ev.isdisjoint(fe.verts):
            return fe
    return None


def trace_face_loop(obj_or_bm: bpy.types.Object | bmesh.types.BMesh, seed_edge_idx: int) -> dict[str, Any]:
    """Trace the maximal quad face-loop strip crossing `seed_edge_idx` in both directions."""
    owns_bm = isinstance(obj_or_bm, bpy.types.Object)
    if owns_bm:
        bm = bmesh.new()
        bm.from_mesh(obj_or_bm.data)
    else:
        bm = obj_or_bm
    try:
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        if seed_edge_idx < 0 or seed_edge_idx >= len(bm.edges):
            raise IndexError(f"seed_edge_idx {seed_edge_idx} out of range (0..{len(bm.edges)-1})")
        seed_e = bm.edges[seed_edge_idx]

        def _walk(start_edge: bmesh.types.BMEdge, start_face: bmesh.types.BMFace) -> tuple[list[int], list[int], bool]:
            f_ids: list[int] = []
            e_ids: list[int] = []
            cur_e = start_edge
            cur_f: bmesh.types.BMFace | None = start_face
            seen_f: set[int] = set()
            closed = False
            while cur_f is not None and len(cur_f.verts) == 4:
                if cur_f.index in seen_f:
                    closed = True
                    break
                seen_f.add(cur_f.index)
                f_ids.append(cur_f.index)
                opp = _opposite_edge_in_quad(cur_f, cur_e)
                if opp is None:
                    break
                e_ids.append(opp.index)
                if opp is seed_e:
                    closed = True
                    break
                next_fs = [f for f in opp.link_faces if f is not cur_f and len(f.verts) == 4]
                if len(next_fs) != 1:
                    break
                cur_e = opp
                cur_f = next_fs[0]
            return f_ids, e_ids, closed

        quad_adj = [f for f in seed_e.link_faces if len(f.verts) == 4]
        if not quad_adj:
            return {"faceIndices": [], "ringEdgeIndices": [seed_edge_idx], "isClosed": False}

        fwd_f, fwd_e, closed = _walk(seed_e, quad_adj[0])
        if closed or len(quad_adj) < 2:
            ring_edges = [seed_edge_idx] + fwd_e[:-1] if (closed and fwd_e and fwd_e[-1] == seed_edge_idx) else [seed_edge_idx] + fwd_e
            return {"faceIndices": fwd_f, "ringEdgeIndices": ring_edges, "isClosed": closed}

        bwd_f, bwd_e, _ = _walk(seed_e, quad_adj[1])
        all_faces = list(reversed(bwd_f)) + fwd_f
        all_edges = list(reversed(bwd_e)) + [seed_edge_idx] + fwd_e
        return {"faceIndices": all_faces, "ringEdgeIndices": all_edges, "isClosed": False}
    finally:
        if owns_bm:
            bm.free()


def trace_edge_loop(obj_or_bm: bpy.types.Object | bmesh.types.BMesh, seed_edge_idx: int) -> dict[str, Any]:
    """Trace the maximal edge loop continuing straight across regular valence-4 quad vertices."""
    owns_bm = isinstance(obj_or_bm, bpy.types.Object)
    if owns_bm:
        bm = bmesh.new()
        bm.from_mesh(obj_or_bm.data)
    else:
        bm = obj_or_bm
    try:
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        if seed_edge_idx < 0 or seed_edge_idx >= len(bm.edges):
            raise IndexError(f"seed_edge_idx {seed_edge_idx} out of range")
        seed_e = bm.edges[seed_edge_idx]

        def _next_straight_edge(v: bmesh.types.BMVert, incoming: bmesh.types.BMEdge) -> bmesh.types.BMEdge | None:
            if len(v.link_edges) != 4 or len(v.link_faces) != 4:
                return None
            shared = set(incoming.link_faces)
            candidates = [e for e in v.link_edges if e is not incoming and shared.isdisjoint(e.link_faces)]
            return candidates[0] if len(candidates) == 1 else None

        def _walk_dir(start_e: bmesh.types.BMEdge, start_v: bmesh.types.BMVert) -> tuple[list[int], list[int], bool]:
            e_list: list[int] = []
            v_list: list[int] = [start_v.index]
            cur_e = start_e
            cur_v = start_v
            seen = {start_e.index}
            while True:
                nxt = _next_straight_edge(cur_v, cur_e)
                if nxt is None:
                    return e_list, v_list, False
                if nxt.index == seed_e.index:
                    return e_list, v_list, True
                if nxt.index in seen:
                    return e_list, v_list, False
                seen.add(nxt.index)
                e_list.append(nxt.index)
                cur_v = nxt.other_vert(cur_v)
                v_list.append(cur_v.index)
                cur_e = nxt

        v0, v1 = seed_e.verts
        fe, fv, closed = _walk_dir(seed_e, v1)
        if closed:
            return {"edgeIndices": [seed_e.index] + fe, "vertIndices": [v0.index] + fv[:-1], "isClosed": True}
        be, bv, _ = _walk_dir(seed_e, v0)
        return {
            "edgeIndices": list(reversed(be)) + [seed_e.index] + fe,
            "vertIndices": list(reversed(bv)) + fv,
            "isClosed": False,
        }
    finally:
        if owns_bm:
            bm.free()


# ---------------------------------------------------------------------------
# Concentric Closed Loop Patch Insertion (Joints, Sockets, Hard-Surface Ports)
# ---------------------------------------------------------------------------

def insert_concentric_loop_patch(
    obj: bpy.types.Object,
    face_indices: Sequence[int],
    *,
    rings: int = 2,
    thickness: float | None = None,
    inset_ratio: float = 0.22,
    project_to_surface: bool = True,
) -> dict[str, Any]:
    """Convert any connected quad disk region into concentric closed quad loops.

    Preserves 100% quad connectivity with surrounding mesh and snaps newly created
    ring vertices back onto the original surface BVH so curvature is preserved.
    Ideal for shoulder sockets, knee caps, eye/mouth rings, and hard-surface cutouts.
    """
    if not face_indices:
        raise ValueError("face_indices must be non-empty")
    n_rings = max(1, min(6, int(rings)))

    with QuadTransaction(obj, require_all_quad=True, require_manifold=True) as bm:
        surface_bvh = None
        if project_to_surface:
            snap = bm.copy()
            bmesh.ops.triangulate(snap, faces=list(snap.faces))
            surface_bvh = BVHTree.FromBMesh(snap)
            snap.free()

        region = [bm.faces[i] for i in sorted(set(face_indices))]
        # Estimate patch span for automatic thickness when thickness is None
        coords = [v.co for f in region for v in f.verts]
        mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
        mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
        span = max((mx - mn).length, 1e-4)
        step_t = float(thickness) if thickness is not None else (span * float(inset_ratio) / float(n_rings))

        inner_faces = region
        all_new_faces: list[bmesh.types.BMFace] = []
        for _ in range(n_rings):
            ret = bmesh.ops.inset_region(
                bm,
                faces=inner_faces,
                thickness=step_t,
                depth=0.0,
                use_boundary=True,
                use_even_offset=True,
                use_interpolate=True,
                use_relative_offset=False,
                use_edge_rail=False,
                use_outset=False,
            )
            ring_faces = list(ret.get("faces") or [])
            all_new_faces.extend(ring_faces)

        if surface_bvh is not None:
            touched = {v for f in all_new_faces + inner_faces for v in f.verts}
            for v in touched:
                loc, _, _, _ = surface_bvh.find_nearest(v.co)
                if loc is not None:
                    v.co = loc

        new_ring_count = len(all_new_faces)

    return {
        "ok": True,
        "objectName": obj.name,
        "ringsInserted": n_rings,
        "newRingQuads": new_ring_count,
        "totalFaces": len(obj.data.polygons),
    }


# ---------------------------------------------------------------------------
# Pole Discovery & Pure-Quad Pole Migration
# ---------------------------------------------------------------------------

def find_poles(
    obj_or_bm: bpy.types.Object | bmesh.types.BMesh,
    *,
    high_curvature_deg: float = 28.0,
) -> list[dict[str, Any]]:
    """Find all irregular interior quad vertices (valence != 4) with world coords & stress info."""
    owns_bm = isinstance(obj_or_bm, bpy.types.Object)
    mat_w = obj_or_bm.matrix_world.copy() if owns_bm else None
    if owns_bm:
        bm = bmesh.new()
        bm.from_mesh(obj_or_bm.data)
    else:
        bm = obj_or_bm
    try:
        bm.verts.ensure_lookup_table()
        bm.normal_update()
        poles: list[dict[str, Any]] = []
        for v in bm.verts:
            if v.is_boundary:
                continue
            val = len(v.link_edges)
            if val == 4:
                continue
            # Estimate local dihedral curvature around v
            max_dih = 0.0
            for e in v.link_edges:
                if len(e.link_faces) == 2:
                    n0, n1 = e.link_faces[0].normal, e.link_faces[1].normal
                    if n0.length > 1e-8 and n1.length > 1e-8:
                        max_dih = max(max_dih, math.degrees(n0.angle(n1)))
            w_co = (mat_w @ v.co) if mat_w is not None else v.co
            kind = "n_pole_v3" if val == 3 else ("e_pole_v5" if val == 5 else f"high_pole_v{val}")
            poles.append(
                {
                    "vertIndex": v.index,
                    "valence": val,
                    "kind": kind,
                    "worldPos": [round(float(w_co.x), 5), round(float(w_co.y), 5), round(float(w_co.z), 5)],
                    "maxDihedralDeg": round(max_dih, 2),
                    "highStress": max_dih >= float(high_curvature_deg) or val >= 6,
                    "incidentEdges": [e.index for e in v.link_edges],
                }
            )
        return poles
    finally:
        if owns_bm:
            bm.free()


def shift_pole(
    obj: bpy.types.Object,
    edge_idx: int,
    *,
    spin_ccw: bool = True,
    relax_1ring: bool = True,
) -> dict[str, Any]:
    """Migrate a pole across 2 adjacent quads via pure-quad edge spin (`QuadTransaction`-guarded).

    Given an interior edge `e = (u, v)` shared by 2 quads `Q1 = (u, v, a, b)` and `Q2 = (v, u, c, d)`:
      - Spinning `e` CCW replaces `e` with `(b, c)`: valence(u) -= 1, valence(v) -= 1,
        valence(b) += 1, valence(c) += 1.
      - Spinning `e` CW replaces `e` with `(a, d)`: valence(u) -= 1, valence(v) -= 1,
        valence(a) += 1, valence(d) += 1.
    Always preserves 100% quads and manifoldness; rolls back automatically if the spun edge
    already exists or produces an inverted/degenerate quad.
    """
    with QuadTransaction(obj, require_all_quad=True, require_manifold=True) as bm:
        surface_bvh = None
        if relax_1ring:
            snap = bm.copy()
            bmesh.ops.triangulate(snap, faces=list(snap.faces))
            surface_bvh = BVHTree.FromBMesh(snap)
            snap.free()

        bm.edges.ensure_lookup_table()
        if edge_idx < 0 or edge_idx >= len(bm.edges):
            raise IndexError(f"edge_idx {edge_idx} out of range")
        e = bm.edges[edge_idx]
        if len(e.link_faces) != 2:
            raise ValueError("shift_pole requires an interior edge shared by exactly 2 quads")
        f1, f2 = e.link_faces[0], e.link_faces[1]
        if len(f1.verts) != 4 or len(f2.verts) != 4:
            raise ValueError("shift_pole requires both adjacent faces to be quads")

        u, v = e.verts[0], e.verts[1]
        # Order vertices of f1 so (u -> v) is consecutive
        fv1 = list(f1.verts)
        iu1 = fv1.index(u)
        if fv1[(iu1 + 1) % 4] == v:
            a = fv1[(iu1 + 2) % 4]
            b = fv1[(iu1 + 3) % 4]
        else:
            # Flip (u, v) so u->v is forward in f1
            u, v = v, u
            iu1 = fv1.index(u)
            a = fv1[(iu1 + 2) % 4]
            b = fv1[(iu1 + 3) % 4]

        # In f2, edge goes v -> u for consistent winding
        fv2 = list(f2.verts)
        iv2 = fv2.index(v)
        if fv2[(iv2 + 1) % 4] == u:
            d = fv2[(iv2 + 2) % 4]
            c = fv2[(iv2 + 3) % 4]
        else:
            # Inconsistent winding between f1 and f2 — normalize
            iu2 = fv2.index(u)
            c = fv2[(iu2 + 2) % 4]
            d = fv2[(iu2 + 3) % 4]

        # Outer 6-gon in CCW order: (u, d, c, v, a, b)
        if len({u, d, c, v, a, b}) != 6:
            raise ValueError("Adjacent quads share more than one edge; cannot spin safely")

        new_pair = (b, c) if spin_ccw else (a, d)
        if bm.edges.get(new_pair) is not None:
            raise ValueError("Target spun diagonal edge already exists; spin would be non-manifold")

        before_valences = {
            "u": len(u.link_edges),
            "v": len(v.link_edges),
            "targetA": len(new_pair[0].link_edges),
            "targetB": len(new_pair[1].link_edges),
        }

        bmesh.ops.delete(bm, geom=[f1, f2], context="FACES_ONLY")
        if e.is_valid:
            bm.edges.remove(e)

        if spin_ccw:
            q_new1 = bm.faces.new((u, d, c, b))
            q_new2 = bm.faces.new((b, c, v, a))
        else:
            q_new1 = bm.faces.new((u, d, a, b))
            q_new2 = bm.faces.new((a, d, c, v))

        if surface_bvh is not None:
            for vv in (u, v, a, b, c, d):
                if vv.is_boundary:
                    continue
                nbrs = [ee.other_vert(vv).co for ee in vv.link_edges]
                if nbrs:
                    avg = sum(nbrs, Vector((0.0, 0.0, 0.0))) / float(len(nbrs))
                    cand = vv.co.lerp(avg, 0.25)
                    loc, _, _, _ = surface_bvh.find_nearest(cand)
                    if loc is not None:
                        vv.co = loc

        bm.normal_update()
        after_valences = {
            "u": len(u.link_edges),
            "v": len(v.link_edges),
            "targetA": len(new_pair[0].link_edges),
            "targetB": len(new_pair[1].link_edges),
        }
        _ = (q_new1, q_new2)

    return {
        "ok": True,
        "objectName": obj.name,
        "spinDirection": "ccw" if spin_ccw else "cw",
        "beforeValences": before_valences,
        "afterValences": after_valences,
    }
